//! Block-draft CUDA kernels and CPU references (SW-7353 AC1), runtime-compiled from
//! [`BLOCK_DRAFT_KERNELS_SRC`] through the [`nvrtc`](crate::nvrtc) seam.
//!
//! Includes:
//! * [`top_k_ascending`] — fused warp/block split-K top-`k` (`1 <= k <= 64`) over `[n, width]`
//!   (`F32` / `BF16`), returning ascending token IDs (`[n, k]` `U32`) and matching values
//!   (`[n, k]` `F32`).
//! * [`convolve2`] — fused 2-tap grouped causal dynamic convolution (`F32` / `BF16`) without
//!   per-tap zero-pad `cat` allocations, supporting both standalone `[B, T, 2, G]` and prepared
//!   5D `[B, T, stages, 2, G]` layouts.
//! * [`greedy_chain`] — on-device sequential greedy linear walk over `[n, k]` candidate IDs and
//!   `[n, k, k]` scores without host sync.
//! * [`write_ring_rows_at`] and [`dflash_block_attention`] — static circular ring KV writes and
//!   chunked deterministic attention over `[ctx_k/v (cap), blk_k/v (T)]`, reading the ring write
//!   counter `state[0]` on the device for CUDA-graph replay.

#[cfg(feature = "cuda")]
use candle_core::Shape;
use candle_core::{DType, Device, Tensor};

use crate::nvrtc::{cuda_grid_fits, KernelSource};

/// Runtime-compiled CUDA kernel source for block-draft acceleration.
pub const BLOCK_DRAFT_KERNELS_SRC: KernelSource = KernelSource {
    name: "candle_quant_kernels_block_draft_v1",
    src: include_str!("block_draft_kernels.cu"),
    cc_floor: (7, 0),
};

/// Maximum `k` served by the warp-shuffle top-`k` and greedy-chain kernels.
pub const BLOCK_DRAFT_TOPK_MAX: usize = 64;

/// Columns processed per partial block in `topk_partial_*`.
pub const BLOCK_DRAFT_TOPK_COLS_PER_BLOCK: usize = 4096;

/// Threads per partial/merge top-`k` block.
#[cfg(feature = "cuda")]
const TOPK_THREADS: u32 = 128;

/// Keys per deterministic chunk in `dflash_block_attn_*`.
pub const DFLASH_ATTN_CHUNK: usize = 64;

/// Threads per block of `dflash_block_attn_{partial,combine}`.
const DFLASH_ATTN_THREADS: u32 = 256;

/// Widest key/value head dimension served by `dflash_block_attention`.
pub const DFLASH_ATTN_MAX_HEAD_DIM: usize = 1024;

/// Most query heads one partial block serves.
pub const DFLASH_ATTN_MAX_GROUP_TILE: usize = 8;

/// Standard shared memory budget per partial block (48 KiB).
const DFLASH_ATTN_SHARED_LIMIT: usize = 48 * 1024;

fn msg(text: String) -> candle_core::Error {
    candle_core::Error::Msg(text)
}

fn value_slices(value_dim: usize) -> usize {
    let pairs = value_dim.div_ceil(2).max(1);
    let threads = DFLASH_ATTN_THREADS as usize;
    if pairs >= threads {
        1
    } else {
        threads / pairs
    }
}

fn partial_shared_bytes(tile: usize, key_dim: usize, value_dim: usize) -> usize {
    let region = key_dim.max(value_slices(value_dim) * value_dim);
    tile * (region + DFLASH_ATTN_CHUNK) * 4
}

/// Number of grouped query heads per partial block that fit registers and shared memory.
pub fn dflash_group_tile(groups: usize, key_dim: usize, value_dim: usize) -> usize {
    let mut tile = groups.clamp(1, DFLASH_ATTN_MAX_GROUP_TILE);
    while tile > 1 && partial_shared_bytes(tile, key_dim, value_dim) > DFLASH_ATTN_SHARED_LIMIT {
        tile -= 1;
    }
    tile
}

/// Device bytes needed for `dflash_block_attention`'s partial softmax workspace.
pub fn dflash_block_attn_workspace_bytes(
    batch: usize,
    heads: usize,
    blk_len: usize,
    cap: usize,
    value_dim: usize,
) -> usize {
    let chunks = cap.saturating_add(blk_len).div_ceil(DFLASH_ATTN_CHUNK);
    batch
        .saturating_mul(blk_len)
        .saturating_mul(heads)
        .saturating_mul(chunks)
        .saturating_mul(value_dim.saturating_add(2))
        .saturating_mul(4)
}

// ---------------------------------------------------------------------------------------------
// Pure validation plans
// ---------------------------------------------------------------------------------------------

/// Validated launch plan for [`top_k_ascending`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopKPlan {
    pub rows: usize,
    pub width: usize,
    pub k: usize,
    pub chunks: usize,
    pub dtype: DType,
}

/// Validate operands for [`top_k_ascending`]. `requested_k` is clamped to `width` (`1..=64`).
pub fn check_topk(logits: &Tensor, requested_k: usize) -> candle_core::Result<TopKPlan> {
    let (rows, width) = logits.dims2()?;
    let k = requested_k.min(width);
    if rows == 0 || k == 0 {
        return Err(msg(format!(
            "top_k_ascending: non-empty [rows, width] and k >= 1 required (got [{rows}, {width}], k={requested_k})"
        )));
    }
    if k > BLOCK_DRAFT_TOPK_MAX {
        return Err(msg(format!(
            "top_k_ascending: k={k} exceeds maximum {BLOCK_DRAFT_TOPK_MAX}"
        )));
    }
    let dtype = logits.dtype();
    if !matches!(dtype, DType::F32 | DType::BF16) {
        return Err(msg(format!(
            "top_k_ascending: expected F32 or BF16 logits, got {dtype:?}"
        )));
    }
    let chunks = width.div_ceil(BLOCK_DRAFT_TOPK_COLS_PER_BLOCK).max(1);
    if i32::try_from(width).is_err()
        || i32::try_from(k).is_err()
        || i32::try_from(chunks * k).is_err()
        || !cuda_grid_fits([chunks, rows, 1])
        || (chunks > 1 && !cuda_grid_fits([rows, 1, 1]))
    {
        return Err(msg(format!(
            "top_k_ascending: shape [{rows}, {width}] (chunks={chunks}, k={k}) exceeds launch limits"
        )));
    }
    Ok(TopKPlan {
        rows,
        width,
        k,
        chunks,
        dtype,
    })
}

/// Validated launch plan for [`convolve2`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Convolve2Plan {
    pub batch: usize,
    pub seq_len: usize,
    pub hidden_size: usize,
    pub groups: usize,
    pub group_size: usize,
    pub stages: usize,
    pub stage: usize,
    pub dtype: DType,
}

/// Validate operands for [`convolve2`]. Supports 4D `dyn_w: [B, T, 2, G]` (`stage == 0`) and
/// 5D `dyn_w: [B, T, stages, 2, G]` (`stage < stages`).
pub fn check_convolve2(
    hidden: &Tensor,
    base: &Tensor,
    dyn_w: &Tensor,
    group_size: usize,
    stage: usize,
) -> candle_core::Result<Convolve2Plan> {
    let (batch, seq_len, hidden_size) = hidden.dims3()?;
    if batch == 0
        || seq_len == 0
        || hidden_size == 0
        || group_size == 0
        || hidden_size % group_size != 0
    {
        return Err(msg(format!(
            "convolve2: incompatible geometry hidden={:?} group_size={group_size}",
            hidden.dims()
        )));
    }
    let groups = hidden_size / group_size;
    let (taps, bh) = base.dims2()?;
    if taps != 2 || bh != hidden_size {
        return Err(msg(format!(
            "convolve2: base {:?} must be [2, {hidden_size}]",
            base.dims()
        )));
    }
    let stages = match dyn_w.dims() {
        [db, dt, 2, dg] if *db == batch && *dt == seq_len && *dg == groups && stage == 0 => 1,
        [db, dt, st, 2, dg]
            if *db == batch && *dt == seq_len && *st > 0 && stage < *st && *dg == groups =>
        {
            *st
        }
        other => {
            return Err(msg(format!(
                "convolve2: dyn_w {other:?} incompatible with [{batch}, {seq_len}, .., 2, {groups}] at stage {stage}"
            )));
        }
    };
    let dtype = hidden.dtype();
    if base.dtype() != dtype || dyn_w.dtype() != dtype || !matches!(dtype, DType::F32 | DType::BF16)
    {
        return Err(msg(format!(
            "convolve2: operands must share F32/BF16 dtype, got {:?}/{:?}/{:?}",
            dtype,
            base.dtype(),
            dyn_w.dtype()
        )));
    }
    let same = |t: &Tensor| t.device().same_device(hidden.device());
    if !(same(base) && same(dyn_w)) {
        return Err(msg("convolve2: operands on different devices".into()));
    }
    if i32::try_from(batch).is_err()
        || i32::try_from(seq_len).is_err()
        || i32::try_from(hidden_size).is_err()
        || i32::try_from(groups).is_err()
        || i32::try_from(group_size).is_err()
        || i32::try_from(stages).is_err()
    {
        return Err(msg("convolve2: dimensions overflow launch limits".into()));
    }
    Ok(Convolve2Plan {
        batch,
        seq_len,
        hidden_size,
        groups,
        group_size,
        stages,
        stage,
        dtype,
    })
}

/// Validated launch plan for [`greedy_chain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GreedyChainPlan {
    pub rows: usize,
    pub k: usize,
}

/// Validate operands for [`greedy_chain`]: `cand: [n, k] U32`, `table: [n, k, k] F32`.
pub fn check_greedy_chain(cand: &Tensor, table: &Tensor) -> candle_core::Result<GreedyChainPlan> {
    let (rows, k) = cand.dims2()?;
    let (tr, tk0, tk1) = table.dims3()?;
    if rows == 0 || k == 0 || k > BLOCK_DRAFT_TOPK_MAX || tr != rows || tk0 != k || tk1 != k {
        return Err(msg(format!(
            "greedy_chain: cand {:?} and table {:?} must be [n>=1, 1<=k<=64] / [n, k, k]",
            cand.dims(),
            table.dims()
        )));
    }
    if cand.dtype() != DType::U32 || table.dtype() != DType::F32 {
        return Err(msg(format!(
            "greedy_chain: expected U32 cand and F32 table, got {:?}/{:?}",
            cand.dtype(),
            table.dtype()
        )));
    }
    if !cand.device().same_device(table.device()) {
        return Err(msg("greedy_chain: operands on different devices".into()));
    }
    if i32::try_from(rows).is_err() || i32::try_from(k).is_err() {
        return Err(msg("greedy_chain: dimensions overflow launch limits".into()));
    }
    Ok(GreedyChainPlan { rows, k })
}

/// Attention policy for [`dflash_block_attention`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DFlashAttnSpec {
    pub scale: f32,
    pub window: Option<usize>,
    pub causal: bool,
}

/// Validated geometry for [`dflash_block_attention`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DFlashAttnPlan {
    pub batch: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub blk_len: usize,
    pub cap: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub dtype: DType,
    pub chunks: usize,
}

/// Validate operands for [`dflash_block_attention`].
pub fn check_dflash_block_attention(
    q: &Tensor,
    ctx_k: &Tensor,
    ctx_v: &Tensor,
    blk_k: &Tensor,
    blk_v: &Tensor,
    state: &Tensor,
) -> candle_core::Result<DFlashAttnPlan> {
    let (batch, heads, blk_len, key_dim) = q.dims4()?;
    let (ckb, ckh, cap, ckd) = ctx_k.dims4()?;
    let (cvb, cvh, cvcap, value_dim) = ctx_v.dims4()?;
    let (bkb, bkh, bklen, bkd) = blk_k.dims4()?;
    let (bvb, bvh, bvlen, bvd) = blk_v.dims4()?;
    if ckb != batch
        || cvb != batch
        || bkb != batch
        || bvb != batch
        || ckh != cvh
        || bkh != cvh
        || bvh != cvh
        || cvcap != cap
        || bklen != blk_len
        || bvlen != blk_len
        || ckd != key_dim
        || bkd != key_dim
        || bvd != value_dim
    {
        return Err(msg(format!(
            "dflash_block_attention: mismatched shapes q={:?}, ctx_k={:?}, ctx_v={:?}, blk_k={:?}, blk_v={:?}",
            q.dims(),
            ctx_k.dims(),
            ctx_v.dims(),
            blk_k.dims(),
            blk_v.dims(),
        )));
    }
    let kv_heads = ckh;
    if batch == 0 || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || blk_len == 0 {
        return Err(msg(format!(
            "dflash_block_attention: invalid heads/batch {batch}/{heads}/{kv_heads}/{blk_len}"
        )));
    }
    if key_dim == 0
        || value_dim == 0
        || key_dim > DFLASH_ATTN_MAX_HEAD_DIM
        || value_dim > DFLASH_ATTN_MAX_HEAD_DIM
    {
        return Err(msg(format!(
            "dflash_block_attention: unsupported head dims {key_dim}/{value_dim}"
        )));
    }
    let dtype = q.dtype();
    if ctx_k.dtype() != dtype
        || ctx_v.dtype() != dtype
        || blk_k.dtype() != dtype
        || blk_v.dtype() != dtype
        || !matches!(dtype, DType::F32 | DType::BF16)
    {
        return Err(msg(format!(
            "dflash_block_attention: operands must share F32/BF16 dtype, got {dtype:?}"
        )));
    }
    if state.dtype() != DType::U32 || state.elem_count() == 0 {
        return Err(msg(
            "dflash_block_attention: state must be non-empty U32 tensor".into(),
        ));
    }
    let same = |t: &Tensor| t.device().same_device(q.device());
    if !(same(ctx_k) && same(ctx_v) && same(blk_k) && same(blk_v) && same(state)) {
        return Err(msg(
            "dflash_block_attention: operands on different devices".into()
        ));
    }
    let chunks = cap
        .saturating_add(blk_len)
        .div_ceil(DFLASH_ATTN_CHUNK)
        .max(1);
    let groups = heads / kv_heads;
    let tile = dflash_group_tile(groups, key_dim, value_dim);
    let tiles = groups.div_ceil(tile);
    let bm = batch * blk_len;
    if i32::try_from(cap).is_err()
        || i32::try_from(blk_len).is_err()
        || i32::try_from(heads).is_err()
        || i32::try_from(chunks).is_err()
        || !cuda_grid_fits([chunks, kv_heads * tiles, bm])
        || !cuda_grid_fits([heads, bm, 1])
    {
        return Err(msg(
            "dflash_block_attention: geometry exceeds CUDA launch limits".into(),
        ));
    }
    Ok(DFlashAttnPlan {
        batch,
        heads,
        kv_heads,
        blk_len,
        cap,
        key_dim,
        value_dim,
        dtype,
        chunks,
    })
}

// ---------------------------------------------------------------------------------------------
// CPU references & dispatchers
// ---------------------------------------------------------------------------------------------

fn score_better(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    match (va.is_nan(), vb.is_nan()) {
        (true, false) => false,
        (false, true) => true,
        (false, false) if va != vb => va > vb,
        _ => ia < ib,
    }
}

/// Top-`k` token indices and values per row of `logits: [n, width]`, ordered ascending by token ID.
pub fn top_k_ascending(logits: &Tensor, k: usize) -> candle_core::Result<(Tensor, Tensor)> {
    let plan = check_topk(logits, k)?;
    match logits.device() {
        Device::Cpu => {
            let f = logits.to_dtype(DType::F32)?.contiguous()?;
            let flat = f.flatten_all()?.to_vec1::<f32>()?;
            let mut ids = Vec::with_capacity(plan.rows * plan.k);
            let mut vals = Vec::with_capacity(plan.rows * plan.k);
            for row in flat.chunks_exact(plan.width) {
                let mut pairs: Vec<(u32, f32)> = row
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i as u32, v))
                    .collect();
                pairs.sort_by(|&(ia, va), &(ib, vb)| {
                    if ia == ib {
                        std::cmp::Ordering::Equal
                    } else if score_better(va, ia, vb, ib) {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Greater
                    }
                });
                pairs.truncate(plan.k);
                pairs.sort_unstable_by_key(|&(id, _)| id);
                for (id, val) in pairs {
                    ids.push(id);
                    vals.push(val);
                }
            }
            let cand = Tensor::from_vec(ids, (plan.rows, plan.k), &Device::Cpu)?;
            let uvals = Tensor::from_vec(vals, (plan.rows, plan.k), &Device::Cpu)?;
            Ok((cand, uvals))
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda_impl::top_k_ascending(logits, plan),
        other => Err(msg(format!("top_k_ascending: no kernel for {other:?}"))),
    }
}

/// Grouped 2-tap causal dynamic convolution in `f32` accumulation, returned in `hidden`'s dtype.
pub fn convolve2(
    hidden: &Tensor,
    base: &Tensor,
    dyn_w: &Tensor,
    group_size: usize,
    stage: usize,
) -> candle_core::Result<Tensor> {
    let plan = check_convolve2(hidden, base, dyn_w, group_size, stage)?;
    match hidden.device() {
        Device::Cpu => {
            let h_f32 = hidden
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let b_f32 = base.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let d_f32 = dyn_w
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let (bsz, seq_len, hdim, gs, groups) = (
                plan.batch,
                plan.seq_len,
                plan.hidden_size,
                plan.group_size,
                plan.groups,
            );
            let mut out = vec![0f32; bsz * seq_len * hdim];
            for b in 0..bsz {
                for t in 0..seq_len {
                    let bt = b * seq_len + t;
                    let d_base = (bt * plan.stages + plan.stage) * 2 * groups;
                    for c in 0..hdim {
                        let g = c / gs;
                        let w0 = b_f32[c] + d_f32[d_base + g];
                        let mut acc = w0 * h_f32[bt * hdim + c];
                        if t > 0 {
                            let w1 = b_f32[hdim + c] + d_f32[d_base + groups + g];
                            acc = w1.mul_add(h_f32[(bt - 1) * hdim + c], acc);
                        }
                        out[bt * hdim + c] = acc;
                    }
                }
            }
            Tensor::from_vec(out, (bsz, seq_len, hdim), &Device::Cpu)?.to_dtype(plan.dtype)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda_impl::convolve2(hidden, base, dyn_w, plan),
        other => Err(msg(format!("convolve2: no kernel for {other:?}"))),
    }
}

/// On-device sequential greedy linear walk over `cand: [n, k] U32` and `table: [n, k, k] F32`
/// returning `[1, n] U32`.
pub fn greedy_chain(cand: &Tensor, table: &Tensor) -> candle_core::Result<Tensor> {
    let plan = check_greedy_chain(cand, table)?;
    match cand.device() {
        Device::Cpu => {
            let c_host = cand.flatten_all()?.to_vec1::<u32>()?;
            let t_host = table.flatten_all()?.to_vec1::<f32>()?;
            let mut out = Vec::with_capacity(plan.rows);
            let mut sender = 0usize;
            for row in 0..plan.rows {
                let row_scores =
                    &t_host[(row * plan.k + sender) * plan.k..(row * plan.k + sender + 1) * plan.k];
                let mut best_col = 0usize;
                for col in 1..plan.k {
                    if score_better(
                        row_scores[col],
                        col as u32,
                        row_scores[best_col],
                        best_col as u32,
                    ) {
                        best_col = col;
                    }
                }
                out.push(c_host[row * plan.k + best_col]);
                sender = best_col;
            }
            Tensor::from_vec(out, (1, plan.rows), &Device::Cpu)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda_impl::greedy_chain(cand, table, plan),
        other => Err(msg(format!("greedy_chain: no kernel for {other:?}"))),
    }
}

fn host_state0(state: &Tensor) -> candle_core::Result<usize> {
    let v = state.flatten_all()?.to_vec1::<u32>()?;
    Ok(v[0] as usize)
}

/// Write `src` rows `[.., rows, ..]` into static circular ring `dst` `[.., cap, ..]` along axis
/// `dim` starting at modular slot `state[0] % cap`. Both `dst` and `src` must be contiguous.
pub fn write_ring_rows_at(
    dst: &Tensor,
    src: &Tensor,
    state: &Tensor,
    dim: usize,
) -> candle_core::Result<()> {
    let ddims = dst.dims();
    let sdims = src.dims();
    if ddims.len() != sdims.len() || dim >= ddims.len() {
        return Err(msg(format!(
            "write_ring_rows_at: incompatible shapes dst={ddims:?}, src={sdims:?}, dim={dim}"
        )));
    }
    for (ax, (&d, &s)) in ddims.iter().zip(sdims).enumerate() {
        if ax != dim && d != s {
            return Err(msg(format!(
                "write_ring_rows_at: axis {ax} differs ({d} vs {s})"
            )));
        }
    }
    if dst.dtype() != src.dtype() {
        return Err(msg(format!(
            "write_ring_rows_at: dtype mismatch ({:?} vs {:?})",
            dst.dtype(),
            src.dtype()
        )));
    }
    if !dst.is_contiguous() || !src.is_contiguous() {
        return Err(msg(
            "write_ring_rows_at: dst and src must be contiguous".into()
        ));
    }
    if state.dtype() != DType::U32 || state.elem_count() == 0 {
        return Err(msg(
            "write_ring_rows_at: state must be a non-empty U32 tensor".into(),
        ));
    }
    let same = dst.device().same_device(src.device()) && dst.device().same_device(state.device());
    if !same {
        return Err(msg(
            "write_ring_rows_at: operands on different devices".into()
        ));
    }
    let outer: usize = ddims[..dim].iter().product::<usize>().max(1);
    let inner: usize = ddims[dim + 1..].iter().product::<usize>().max(1);
    let cap = ddims[dim];
    let rows = sdims[dim];
    if cap == 0 || rows == 0 {
        return Ok(());
    }
    match dst.device() {
        Device::Cpu => {
            let at = host_state0(state)?;
            for r in 0..rows {
                let slot = (at + r) % cap;
                let row = src.narrow(dim, r, 1)?.contiguous()?;
                dst.slice_set(&row, dim, slot)?;
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => dst.inplace_op3(
            src,
            state,
            &cuda_impl::WriteRingRowsAt {
                outer,
                rows,
                inner,
                cap,
            },
        ),
        other => {
            let _ = (outer, inner);
            Err(msg(format!("write_ring_rows_at: no kernel for {other:?}")))
        }
    }
}

fn ring_params(total: usize, cap: usize) -> (usize, usize) {
    if cap == 0 {
        (0, 0)
    } else if total <= cap {
        (total, 0)
    } else {
        (cap, total % cap)
    }
}

fn dflash_visible_range(
    filled: usize,
    i: usize,
    blk_len: usize,
    window: Option<usize>,
    causal: bool,
) -> (usize, usize) {
    let pos = filled + i;
    let hi = if causal { pos + 1 } else { filled + blk_len };
    let lo = match window {
        Some(w) if w > 0 => (pos + 1).saturating_sub(w),
        _ => 0,
    };
    (lo, hi)
}

/// Chunked host reference of [`dflash_block_attention`] matching the CUDA kernel's exact chunked
/// reduction order in `f32`.
pub fn dflash_block_attn_reference(
    q: &Tensor,
    ctx_k: &Tensor,
    ctx_v: &Tensor,
    blk_k: &Tensor,
    blk_v: &Tensor,
    total_appended: usize,
    spec: DFlashAttnSpec,
) -> candle_core::Result<Tensor> {
    let (batch, heads, blk_len, key_dim) = q.dims4()?;
    let (_, kv_heads, cap, _) = ctx_k.dims4()?;
    let value_dim = blk_v.dim(3)?;
    let (filled, oldest) = ring_params(total_appended, cap);
    let (q_h, ck_h, cv_h, bk_h, bv_h) = (
        q.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        ctx_k
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
        ctx_v
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
        blk_k
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
        blk_v
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
    );
    let groups = heads / kv_heads;
    let pairs = value_dim.div_ceil(2).max(1);
    let slices = value_slices(value_dim);
    let mut out = vec![0f32; batch * heads * blk_len * value_dim];

    for b in 0..batch {
        for h in 0..heads {
            let kvh = h / groups;
            let ctx_kb = &ck_h[(b * kv_heads + kvh) * cap * key_dim..];
            let ctx_vb = &cv_h[(b * kv_heads + kvh) * cap * value_dim..];
            let blk_kb = &bk_h[(b * kv_heads + kvh) * blk_len * key_dim..];
            let blk_vb = &bv_h[(b * kv_heads + kvh) * blk_len * value_dim..];
            for i in 0..blk_len {
                let qrow = &q_h[(((b * heads + h) * blk_len + i) * key_dim)..];
                let (lo, hi) = dflash_visible_range(filled, i, blk_len, spec.window, spec.causal);
                let c_lo = lo / DFLASH_ATTN_CHUNK;
                let c_hi = (hi - 1) / DFLASH_ATTN_CHUNK;
                let mut partials = Vec::with_capacity(c_hi - c_lo + 1);
                let mut global_max = f32::NEG_INFINITY;
                for c in c_lo..=c_hi {
                    let k0 = c * DFLASH_ATTN_CHUNK;
                    let k1 = (k0 + DFLASH_ATTN_CHUNK).min(hi);
                    let ks = k0.max(lo);
                    let mut scores = Vec::with_capacity(k1 - ks);
                    let mut cm = f32::NEG_INFINITY;
                    for u in ks..k1 {
                        let krow = if u < filled {
                            let idx = (oldest + u) % cap;
                            &ctx_kb[idx * key_dim..(idx + 1) * key_dim]
                        } else {
                            let idx = u - filled;
                            &blk_kb[idx * key_dim..(idx + 1) * key_dim]
                        };
                        let mut dot = 0.0f32;
                        for d in 0..key_dim {
                            dot = qrow[d].mul_add(krow[d], dot);
                        }
                        let s = dot * spec.scale;
                        cm = cm.max(s);
                        scores.push(s);
                    }
                    let mut probs = Vec::with_capacity(scores.len());
                    let mut csum = 0.0f32;
                    for s in scores {
                        let p = (s - cm).exp();
                        csum += p;
                        probs.push(p);
                    }
                    let mut cacc = vec![0.0f32; value_dim];
                    let a0 = ks - k0;
                    let a1 = k1 - k0;
                    for sl in 0..slices {
                        let j0 = (sl * DFLASH_ATTN_CHUNK / slices).max(a0);
                        let j1 = ((sl + 1) * DFLASH_ATTN_CHUNK / slices).min(a1);
                        if j0 >= j1 {
                            continue;
                        }
                        for p in 0..pairs {
                            for e in 0..2 {
                                let d = 2 * p + e;
                                if d >= value_dim {
                                    continue;
                                }
                                let mut s_acc = 0.0f32;
                                for t in j0..j1 {
                                    let u = k0 + t;
                                    let vrow = if u < filled {
                                        let idx = (oldest + u) % cap;
                                        &ctx_vb[idx * value_dim..(idx + 1) * value_dim]
                                    } else {
                                        let idx = u - filled;
                                        &blk_vb[idx * value_dim..(idx + 1) * value_dim]
                                    };
                                    s_acc = probs[t - a0].mul_add(vrow[d], s_acc);
                                }
                                cacc[d] += s_acc;
                            }
                        }
                    }
                    global_max = global_max.max(cm);
                    partials.push((cm, csum, cacc));
                }
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; value_dim];
                for (cm, csum, cacc) in partials {
                    let e = (cm - global_max).exp();
                    l += csum * e;
                    for d in 0..value_dim {
                        acc[d] = cacc[d].mul_add(e, acc[d]);
                    }
                }
                let dst = &mut out[(((b * heads + h) * blk_len + i) * value_dim)..];
                for d in 0..value_dim {
                    dst[d] = acc[d] / l;
                }
            }
        }
    }
    Tensor::from_vec(out, (batch, heads, blk_len, value_dim), q.device())?.to_dtype(q.dtype())
}

/// Deterministic chunked attention over static circular context `(ctx_k, ctx_v)` and block
/// `(blk_k, blk_v)`, reading `state[0]` on the device.
pub fn dflash_block_attention(
    q: &Tensor,
    ctx_k: &Tensor,
    ctx_v: &Tensor,
    blk_k: &Tensor,
    blk_v: &Tensor,
    state: &Tensor,
    spec: DFlashAttnSpec,
) -> candle_core::Result<Tensor> {
    let _plan = check_dflash_block_attention(q, ctx_k, ctx_v, blk_k, blk_v, state)?;
    match q.device() {
        Device::Cpu => {
            let total_appended = host_state0(state)?;
            dflash_block_attn_reference(q, ctx_k, ctx_v, blk_k, blk_v, total_appended, spec)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => {
            cuda_impl::dflash_block_attention(q, ctx_k, ctx_v, blk_k, blk_v, state, spec, _plan)
        }
        other => Err(msg(format!(
            "dflash_block_attention: no kernel for {other:?}"
        ))),
    }
}

/// Whether `BLOCK_DRAFT_KERNELS_SRC` compiles and loads for `device`.
pub fn available(device: &Device) -> Result<(), String> {
    match device {
        Device::Cpu => Ok(()),
        #[cfg(feature = "cuda")]
        Device::Cuda(dev) => BLOCK_DRAFT_KERNELS_SRC
            .compiled(dev)
            .map(|_| ())
            .map_err(|e| e.to_string()),
        other => Err(format!("block_draft_kernels: no kernel for {other:?}")),
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use candle_core::backend::BackendStorage;
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::CudaDType;
    use candle_core::op::BackpropOp;
    use candle_core::{CudaStorage, InplaceOp3, Storage};

    fn drv(e: impl std::fmt::Debug) -> candle_core::Error {
        candle_core::Error::Cuda(format!("block_draft kernel: {e:?}").into())
    }

    fn function(
        dev: &candle_core::CudaDevice,
        name: &str,
    ) -> candle_core::Result<candle_core::cuda_backend::cudarc::driver::CudaFunction> {
        let module = BLOCK_DRAFT_KERNELS_SRC
            .compiled(dev)
            .map_err(|e| msg(e.to_string()))?;
        module.function(name).map_err(|e| msg(e.to_string()))
    }

    fn cuda_storage(storage: &Storage) -> candle_core::Result<&CudaStorage> {
        match storage {
            Storage::Cuda(c) => Ok(c),
            _ => Err(msg("block_draft_kernels: expected a CUDA tensor".into())),
        }
    }

    fn topk_typed<T: CudaDType + candle_core::cuda_backend::cudarc::driver::DeviceRepr>(
        logits: &Tensor,
        plan: TopKPlan,
        suffix: &str,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let logits = logits.contiguous()?;
        let (ls, ll) = logits.storage_and_layout();
        let lc = cuda_storage(&ls)?;
        let dev = lc.device.clone();
        let l_slice = lc.as_cuda_slice::<T>()?.slice(ll.start_offset()..);
        let stream = dev.cuda_stream();

        let (rows, width, k, chunks) = (
            plan.rows,
            plan.width as i32,
            plan.k as i32,
            plan.chunks as i32,
        );
        let out_len = plan.rows * plan.k;
        // SAFETY: partial/merge kernels write all [rows, k] entries.
        let out_ids = unsafe { dev.alloc::<u32>(out_len) }?;
        let out_vals = unsafe { dev.alloc::<f32>(out_len) }?;

        let partial = function(&dev, &format!("topk_partial_{suffix}"))?;
        let cfg1 = LaunchConfig {
            grid_dim: (plan.chunks as u32, rows as u32, 1),
            block_dim: (TOPK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        if plan.chunks == 1 {
            let mut b = stream.launch_builder(&partial);
            b.arg(&l_slice)
                .arg(&out_ids)
                .arg(&out_vals)
                .arg(&width)
                .arg(&k)
                .arg(&chunks);
            // SAFETY: argument list matches `topk_partial_*` in `block_draft_kernels.cu`.
            unsafe { b.launch(cfg1) }.map_err(drv)?;
        } else {
            let part_len = plan.rows * plan.chunks * plan.k;
            // SAFETY: stage 1 writes every partial cell consumed by stage 2.
            let part_ids = unsafe { dev.alloc::<u32>(part_len) }?;
            let part_vals = unsafe { dev.alloc::<f32>(part_len) }?;
            let mut b = stream.launch_builder(&partial);
            b.arg(&l_slice)
                .arg(&part_ids)
                .arg(&part_vals)
                .arg(&width)
                .arg(&k)
                .arg(&chunks);
            // SAFETY: argument list matches `topk_partial_*`.
            unsafe { b.launch(cfg1) }.map_err(drv)?;

            let merge = function(&dev, "topk_merge_f32")?;
            let total = (plan.chunks * plan.k) as i32;
            let cfg2 = LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (TOPK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut b2 = stream.launch_builder(&merge);
            b2.arg(&part_ids)
                .arg(&part_vals)
                .arg(&out_ids)
                .arg(&out_vals)
                .arg(&total)
                .arg(&k);
            // SAFETY: argument list matches `topk_merge_f32`.
            unsafe { b2.launch(cfg2) }.map_err(drv)?;
            drop(part_ids);
            drop(part_vals);
        }

        let ids_t = Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out_ids, dev.clone())),
            Shape::from((plan.rows, plan.k)),
            BackpropOp::none(),
            false,
        );
        let vals_t = Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out_vals, dev)),
            Shape::from((plan.rows, plan.k)),
            BackpropOp::none(),
            false,
        );
        Ok((ids_t, vals_t))
    }

    pub(super) fn top_k_ascending(
        logits: &Tensor,
        plan: TopKPlan,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        match plan.dtype {
            DType::F32 => topk_typed::<f32>(logits, plan, "f32"),
            _ => topk_typed::<half::bf16>(logits, plan, "bf16"),
        }
    }

    fn convolve2_typed<T: CudaDType + candle_core::cuda_backend::cudarc::driver::DeviceRepr>(
        hidden: &Tensor,
        base: &Tensor,
        dyn_w: &Tensor,
        plan: Convolve2Plan,
        suffix: &str,
    ) -> candle_core::Result<Tensor> {
        let hidden = hidden.contiguous()?;
        let base = base.contiguous()?;
        let dyn_w = dyn_w.contiguous()?;
        let (hs, hl) = hidden.storage_and_layout();
        let (bs, bl) = base.storage_and_layout();
        let (ds, dl) = dyn_w.storage_and_layout();
        let (hc, bc, dc) = (cuda_storage(&hs)?, cuda_storage(&bs)?, cuda_storage(&ds)?);
        let dev = hc.device.clone();
        let h_slice = hc.as_cuda_slice::<T>()?.slice(hl.start_offset()..);
        let b_slice = bc.as_cuda_slice::<T>()?.slice(bl.start_offset()..);
        let d_slice = dc.as_cuda_slice::<T>()?.slice(dl.start_offset()..);

        let n = plan.batch * plan.seq_len * plan.hidden_size;
        // SAFETY: `dynamic_conv2_*` writes all `n` elements.
        let out = unsafe { dev.alloc::<T>(n) }?;
        let block = 256u32;
        let blocks = n.div_ceil(block as usize).clamp(1, 65535) as u32;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bsz, seq_len, hdim, groups, gs, stages, stage) = (
            plan.batch as i32,
            plan.seq_len as i32,
            plan.hidden_size as i32,
            plan.groups as i32,
            plan.group_size as i32,
            plan.stages as i32,
            plan.stage as i32,
        );
        let f = function(&dev, &format!("dynamic_conv2_{suffix}"))?;
        let stream = dev.cuda_stream();
        let mut b = stream.launch_builder(&f);
        b.arg(&h_slice)
            .arg(&b_slice)
            .arg(&d_slice)
            .arg(&out)
            .arg(&bsz)
            .arg(&seq_len)
            .arg(&hdim)
            .arg(&groups)
            .arg(&gs)
            .arg(&stages)
            .arg(&stage);
        // SAFETY: argument list matches `dynamic_conv2_*`.
        unsafe { b.launch(cfg) }.map_err(drv)?;
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev)),
            Shape::from((plan.batch, plan.seq_len, plan.hidden_size)),
            BackpropOp::none(),
            false,
        ))
    }

    pub(super) fn convolve2(
        hidden: &Tensor,
        base: &Tensor,
        dyn_w: &Tensor,
        plan: Convolve2Plan,
    ) -> candle_core::Result<Tensor> {
        match plan.dtype {
            DType::F32 => convolve2_typed::<f32>(hidden, base, dyn_w, plan, "f32"),
            _ => convolve2_typed::<half::bf16>(hidden, base, dyn_w, plan, "bf16"),
        }
    }

    pub(super) fn greedy_chain(
        cand: &Tensor,
        table: &Tensor,
        plan: GreedyChainPlan,
    ) -> candle_core::Result<Tensor> {
        let cand = cand.contiguous()?;
        let table = table.contiguous()?;
        let (cs, cl) = cand.storage_and_layout();
        let (ts, tl) = table.storage_and_layout();
        let (cc, tc) = (cuda_storage(&cs)?, cuda_storage(&ts)?);
        let dev = cc.device.clone();
        let c_slice = cc.as_cuda_slice::<u32>()?.slice(cl.start_offset()..);
        let t_slice = tc.as_cuda_slice::<f32>()?.slice(tl.start_offset()..);
        // SAFETY: `greedy_chain_f32` writes all `plan.rows` ids.
        let out = unsafe { dev.alloc::<u32>(plan.rows) }?;
        let f = function(&dev, "greedy_chain_f32")?;
        let stream = dev.cuda_stream();
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n, k) = (plan.rows as i32, plan.k as i32);
        let mut b = stream.launch_builder(&f);
        b.arg(&c_slice).arg(&t_slice).arg(&out).arg(&n).arg(&k);
        // SAFETY: argument list matches `greedy_chain_f32`.
        unsafe { b.launch(cfg) }.map_err(drv)?;
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev)),
            Shape::from((1, plan.rows)),
            BackpropOp::none(),
            false,
        ))
    }

    pub(super) struct WriteRingRowsAt {
        pub(super) outer: usize,
        pub(super) rows: usize,
        pub(super) inner: usize,
        pub(super) cap: usize,
    }

    impl InplaceOp3 for WriteRingRowsAt {
        fn name(&self) -> &'static str {
            "write_ring_rows_at"
        }

        fn cpu_fwd(
            &self,
            _: &mut candle_core::CpuStorage,
            _: &candle_core::Layout,
            _: &candle_core::CpuStorage,
            _: &candle_core::Layout,
            _: &candle_core::CpuStorage,
            _: &candle_core::Layout,
        ) -> candle_core::Result<()> {
            Err(msg("write_ring_rows_at: CPU path uses slice_set".into()))
        }

        fn cuda_fwd(
            &self,
            dst: &mut CudaStorage,
            dl: &candle_core::Layout,
            src: &CudaStorage,
            sl: &candle_core::Layout,
            state: &CudaStorage,
            stl: &candle_core::Layout,
        ) -> candle_core::Result<()> {
            let dev = dst.device.clone();
            let dtype = dst.dtype();
            let state = state.as_cuda_slice::<u32>()?.slice(stl.start_offset()..);
            let n = self.outer * self.rows * self.inner;
            let block = 256u32;
            let blocks = n.div_ceil(block as usize).clamp(1, 65535) as u32;
            let cfg = LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: 0,
            };
            let (outer, rows, inner, cap) = (
                self.outer as u64,
                self.rows as u64,
                self.inner as u64,
                self.cap as u64,
            );
            let stream = dev.cuda_stream();
            let dst_off = dl.start_offset();
            macro_rules! run {
                ($t:ty, $kernel:literal) => {{
                    let s = src.as_cuda_slice::<$t>()?.slice(sl.start_offset()..);
                    let f = function(&dev, $kernel)?;
                    let mut d = dst.as_cuda_slice_mut::<$t>()?.slice_mut(dst_off..);
                    let mut b = stream.launch_builder(&f);
                    b.arg(&mut d)
                        .arg(&s)
                        .arg(&state)
                        .arg(&outer)
                        .arg(&rows)
                        .arg(&inner)
                        .arg(&cap);
                    // SAFETY: argument list matches `write_ring_rows_at_*`.
                    unsafe { b.launch(cfg) }.map_err(drv)?;
                    Ok(())
                }};
            }
            match dtype {
                DType::F32 => run!(f32, "write_ring_rows_at_u32"),
                DType::U32 => run!(u32, "write_ring_rows_at_u32"),
                DType::BF16 => run!(half::bf16, "write_ring_rows_at_u16"),
                DType::F16 => run!(half::f16, "write_ring_rows_at_u16"),
                other => Err(msg(format!(
                    "write_ring_rows_at: dtype {other:?} is not served"
                ))),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dflash_attn_typed<
        T: CudaDType + candle_core::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        q: &Tensor,
        ctx_k: &Tensor,
        ctx_v: &Tensor,
        blk_k: &Tensor,
        blk_v: &Tensor,
        state: &Tensor,
        spec: DFlashAttnSpec,
        plan: DFlashAttnPlan,
        suffix: &str,
    ) -> candle_core::Result<Tensor> {
        let q = q.contiguous()?;
        let ctx_k = ctx_k.contiguous()?;
        let ctx_v = ctx_v.contiguous()?;
        let blk_k = blk_k.contiguous()?;
        let blk_v = blk_v.contiguous()?;
        let (qs, ql) = q.storage_and_layout();
        let (cks, ckl) = ctx_k.storage_and_layout();
        let (cvs, cvl) = ctx_v.storage_and_layout();
        let (bks, bkl) = blk_k.storage_and_layout();
        let (bvs, bvl) = blk_v.storage_and_layout();
        let (ss, sl) = state.storage_and_layout();
        let (qc, ckc, cvc, bkc, bvc, sc) = (
            cuda_storage(&qs)?,
            cuda_storage(&cks)?,
            cuda_storage(&cvs)?,
            cuda_storage(&bks)?,
            cuda_storage(&bvs)?,
            cuda_storage(&ss)?,
        );
        let dev = qc.device.clone();
        let q_slice = qc.as_cuda_slice::<T>()?.slice(ql.start_offset()..);
        let ck_slice = ckc.as_cuda_slice::<T>()?.slice(ckl.start_offset()..);
        let cv_slice = cvc.as_cuda_slice::<T>()?.slice(cvl.start_offset()..);
        let bk_slice = bkc.as_cuda_slice::<T>()?.slice(bkl.start_offset()..);
        let bv_slice = bvc.as_cuda_slice::<T>()?.slice(bvl.start_offset()..);
        let s_slice = sc.as_cuda_slice::<u32>()?.slice(sl.start_offset()..);

        let bm = plan.batch * plan.blk_len;
        let ws_len = bm * plan.heads * plan.chunks * (plan.value_dim + 2);
        // SAFETY: partial writes every visible chunk cell read by combine.
        let ws = unsafe { dev.alloc::<f32>(ws_len) }?;
        let out = unsafe { dev.alloc::<T>(bm * plan.heads * plan.value_dim) }?;

        let (heads, kv_heads, blk_len, cap, dk, dv, chunks) = (
            plan.heads as i32,
            plan.kv_heads as i32,
            plan.blk_len as i32,
            plan.cap as i32,
            plan.key_dim as i32,
            plan.value_dim as i32,
            plan.chunks as i32,
        );
        let scale = spec.scale;
        let window = spec
            .window
            .map(|w| i32::try_from(w).unwrap_or(i32::MAX))
            .unwrap_or(0);
        let causal = i32::from(spec.causal);

        let groups = plan.heads / plan.kv_heads;
        let tile = dflash_group_tile(groups, plan.key_dim, plan.value_dim);
        let tiles = groups.div_ceil(tile);
        let shared = partial_shared_bytes(tile, plan.key_dim, plan.value_dim);
        let stream = dev.cuda_stream();

        let partial = function(&dev, &format!("dflash_block_attn_partial_{suffix}"))?;
        let cfg1 = LaunchConfig {
            grid_dim: (
                plan.chunks as u32,
                (plan.kv_heads * tiles) as u32,
                bm as u32,
            ),
            block_dim: (DFLASH_ATTN_THREADS, 1, 1),
            shared_mem_bytes: shared as u32,
        };
        let tile_i32 = tile as i32;
        let mut b1 = stream.launch_builder(&partial);
        b1.arg(&q_slice)
            .arg(&ck_slice)
            .arg(&cv_slice)
            .arg(&bk_slice)
            .arg(&bv_slice)
            .arg(&s_slice)
            .arg(&ws)
            .arg(&heads)
            .arg(&kv_heads)
            .arg(&blk_len)
            .arg(&cap)
            .arg(&dk)
            .arg(&dv)
            .arg(&scale)
            .arg(&window)
            .arg(&causal)
            .arg(&chunks)
            .arg(&tile_i32);
        // SAFETY: argument list matches `dflash_block_attn_partial_*`.
        unsafe { b1.launch(cfg1) }.map_err(drv)?;

        let combine = function(&dev, &format!("dflash_block_attn_combine_{suffix}"))?;
        let cfg2 = LaunchConfig {
            grid_dim: (plan.heads as u32, bm as u32, 1),
            block_dim: (DFLASH_ATTN_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b2 = stream.launch_builder(&combine);
        b2.arg(&ws)
            .arg(&s_slice)
            .arg(&out)
            .arg(&heads)
            .arg(&blk_len)
            .arg(&cap)
            .arg(&dv)
            .arg(&window)
            .arg(&causal)
            .arg(&chunks);
        // SAFETY: argument list matches `dflash_block_attn_combine_*`.
        unsafe { b2.launch(cfg2) }.map_err(drv)?;
        drop(ws);
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev)),
            Shape::from((plan.batch, plan.heads, plan.blk_len, plan.value_dim)),
            BackpropOp::none(),
            false,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dflash_block_attention(
        q: &Tensor,
        ctx_k: &Tensor,
        ctx_v: &Tensor,
        blk_k: &Tensor,
        blk_v: &Tensor,
        state: &Tensor,
        spec: DFlashAttnSpec,
        plan: DFlashAttnPlan,
    ) -> candle_core::Result<Tensor> {
        match plan.dtype {
            DType::F32 => launch_dflash_attn_typed::<f32>(
                q, ctx_k, ctx_v, blk_k, blk_v, state, spec, plan, "f32",
            ),
            _ => launch_dflash_attn_typed::<half::bf16>(
                q, ctx_k, ctx_v, blk_k, blk_v, state, spec, plan, "bf16",
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(dims: &[usize], seed: u32, scale: f32) -> Tensor {
        let n: usize = dims.iter().product();
        let mut x = seed.max(1);
        let data: Vec<f32> = (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                ((x % 2001) as f32 / 1000.0 - 1.0) * scale
            })
            .collect();
        Tensor::from_vec(data, dims, &Device::Cpu).unwrap()
    }

    #[test]
    fn kernel_source_is_registered_and_plans_validate() {
        assert!(crate::NVRTC_SOURCES.contains(&BLOCK_DRAFT_KERNELS_SRC));
        let ok = Tensor::zeros((2, 128), DType::F32, &Device::Cpu).unwrap();
        let p = check_topk(&ok, 16).unwrap();
        assert_eq!((p.rows, p.width, p.k, p.chunks), (2, 128, 16, 1));
        assert!(check_topk(&ok, 65).is_err());
        assert!(check_topk(&ok, 0).is_err());
        let wide = Tensor::zeros((1, 248_320), DType::BF16, &Device::Cpu).unwrap();
        let pw = check_topk(&wide, 16).unwrap();
        assert_eq!(pw.chunks, 248_320usize.div_ceil(4096));

        let q = Tensor::zeros((1, 32, 8, 128), DType::BF16, &Device::Cpu).unwrap();
        let ck = Tensor::zeros((1, 8, 2047, 128), DType::BF16, &Device::Cpu).unwrap();
        let bk = Tensor::zeros((1, 8, 8, 128), DType::BF16, &Device::Cpu).unwrap();
        let st = Tensor::zeros(1, DType::U32, &Device::Cpu).unwrap();
        let ap = check_dflash_block_attention(&q, &ck, &ck, &bk, &bk, &st).unwrap();
        assert_eq!(ap.chunks, (2047 + 8usize).div_ceil(64));
        assert_eq!(
            dflash_block_attn_workspace_bytes(1, 32, 8, 2047, 128),
            8 * 32 * ap.chunks * 130 * 4
        );
    }

    #[test]
    fn top_k_ascending_handles_ties_nans_and_large_widths() {
        let data = vec![
            5.0,
            5.0,
            f32::NAN,
            3.0,
            -10.0,
            5.0, // row 0: ties at 5.0 -> indices 0,1,5
            f32::NAN,
            f32::NEG_INFINITY,
            -1.0,
            -1.0,
            -2.0,
            f32::NAN, // row 1: negative & NaNs
        ];
        let logits = Tensor::from_vec(data, (2, 6), &Device::Cpu).unwrap();
        let (ids, vals) = top_k_ascending(&logits, 4).unwrap();
        assert_eq!(
            ids.to_vec2::<u32>().unwrap(),
            vec![vec![0, 1, 3, 5], vec![1, 2, 3, 4]]
        );
        let v = vals.to_vec2::<f32>().unwrap();
        assert_eq!(v[0], vec![5.0, 5.0, 3.0, 5.0]);
        assert_eq!(v[1][0], f32::NEG_INFINITY);
        assert_eq!(v[1][1..], [-1.0, -1.0, -2.0]);

        let huge = ramp(&[3, 5000], 99, 5.0);
        let (ids, vals) = top_k_ascending(&huge, 48).unwrap();
        assert_eq!(ids.dims(), &[3, 48]);
        assert_eq!(vals.dims(), &[3, 48]);
        for row in ids.to_vec2::<u32>().unwrap() {
            assert!(row.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn convolve2_and_greedy_chain_match_reference() {
        let x = ramp(&[2, 5, 32], 13, 1.0);
        let base = ramp(&[2, 32], 17, 1.0);
        let dyn5 = ramp(&[2, 5, 2, 2, 4], 23, 1.0);
        for stage in [0usize, 1] {
            let got = convolve2(&x, &base, &dyn5, 8, stage)
                .unwrap()
                .to_vec3::<f32>()
                .unwrap();
            let dyn4 = dyn5.narrow(2, stage, 1).unwrap().squeeze(2).unwrap();
            let got4 = convolve2(&x, &base, &dyn4, 8, 0)
                .unwrap()
                .to_vec3::<f32>()
                .unwrap();
            assert_eq!(got, got4);
        }

        let cand = Tensor::from_vec(
            vec![10u32, 20, 30, 40, 11, 21, 31, 41],
            (2, 4),
            &Device::Cpu,
        )
        .unwrap();
        let table = Tensor::from_vec(
            vec![
                // row 0 sender 0 picks col 2 (id 30), equal tie at col 3 broken lower
                1.0f32, 2.0, 9.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                // row 1 sender 2 (from row 0!) picks col 1 (id 21)
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 8.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0,
            ],
            (2, 4, 4),
            &Device::Cpu,
        )
        .unwrap();
        let chain = greedy_chain(&cand, &table).unwrap();
        assert_eq!(chain.to_vec2::<u32>().unwrap(), vec![vec![30, 21]]);
    }

    #[test]
    fn ring_attention_reference_matches_linear_chronological_softmax() {
        let (b, h, hkv, cap, t, d) = (1, 4, 2, 70, 5, 16);
        let q = ramp(&[b, h, t, d], 11, 1.0);
        let ring_k = Tensor::zeros((b, hkv, cap, d), DType::F32, &Device::Cpu).unwrap();
        let ring_v = Tensor::zeros((b, hkv, cap, d), DType::F32, &Device::Cpu).unwrap();
        // Write 95 rows in chunks so ring wraps across 70 capacity (oldest = 25, filled = 70).
        let stream_k = ramp(&[b, hkv, 95, d], 29, 1.0);
        let stream_v = ramp(&[b, hkv, 95, d], 41, 1.0);
        let mut total = 0usize;
        for chunk in [30, 40, 25] {
            let st = Tensor::new(&[total as u32], &Device::Cpu).unwrap();
            let k_chunk = stream_k
                .narrow(2, total, chunk)
                .unwrap()
                .contiguous()
                .unwrap();
            let v_chunk = stream_v
                .narrow(2, total, chunk)
                .unwrap()
                .contiguous()
                .unwrap();
            write_ring_rows_at(&ring_k, &k_chunk, &st, 2).unwrap();
            write_ring_rows_at(&ring_v, &v_chunk, &st, 2).unwrap();
            total += chunk;
        }
        let blk_k = ramp(&[b, hkv, t, d], 53, 1.0);
        let blk_v = ramp(&[b, hkv, t, d], 61, 1.0);
        let state = Tensor::new(&[total as u32], &Device::Cpu).unwrap();
        let spec = DFlashAttnSpec {
            scale: (d as f32).powf(-0.5),
            window: Some(cap + 1),
            causal: false,
        };
        let got = dflash_block_attention(&q, &ring_k, &ring_v, &blk_k, &blk_v, &state, spec)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // Naive unchunked comparison over chronological last 70 rows of stream + blk.
        let tail_k = stream_k.narrow(2, 95 - cap, cap).unwrap();
        let tail_v = stream_v.narrow(2, 95 - cap, cap).unwrap();
        let full_k = Tensor::cat(&[&tail_k, &blk_k], 2).unwrap();
        let full_v = Tensor::cat(&[&tail_v, &blk_v], 2).unwrap();
        let qh = q.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let kh = full_k.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let vh = full_v.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for hi in 0..h {
            let kvh = hi / (h / hkv);
            for i in 0..t {
                let lo = (cap + i + 1).saturating_sub(cap + 1);
                let mut scores = Vec::new();
                for j in lo..(cap + t) {
                    let mut dot = 0.0f64;
                    for e in 0..d {
                        dot += f64::from(qh[(hi * t + i) * d + e])
                            * f64::from(kh[(kvh * (cap + t) + j) * d + e]);
                    }
                    scores.push(dot * f64::from(spec.scale));
                }
                let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                let l: f64 = w.iter().sum();
                for e in 0..d {
                    let want = (lo..(cap + t))
                        .zip(&w)
                        .map(|(j, p)| p * f64::from(vh[(kvh * (cap + t) + j) * d + e]))
                        .sum::<f64>()
                        / l;
                    let at = got[(hi * t + i) * d + e] as f64;
                    assert!((at - want).abs() <= 2e-5 * (1.0 + want.abs()));
                }
            }
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::*;
    use crate::nvrtc::{device_compute_cap, nvrtc_arch_for, ptx_entry_points};
    use candle_core::cuda_backend::cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

    fn cuda_dev() -> Option<Device> {
        Device::new_cuda(0).ok()
    }

    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_block_draft_kernels_compile_without_local_memory() {
        let Some(dev) = cuda_dev() else { return };
        let Device::Cuda(cdev) = &dev else { return };
        let cap = device_compute_cap(cdev).unwrap();
        let arch = nvrtc_arch_for(cap);
        let opts = CompileOptions {
            arch,
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(BLOCK_DRAFT_KERNELS_SRC.src, opts).unwrap();
        let ptx_src = ptx.to_src();
        let entries = ptx_entry_points(&ptx_src);
        assert!(entries.len() >= 10, "entries={entries:?}");
        assert!(
            !ptx_src.contains(".local "),
            "unexpected per-thread local memory in block_draft_kernels PTX"
        );
        available(&dev).unwrap();
    }

    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_block_draft_kernels_match_cpu_references() {
        let Some(dev) = cuda_dev() else { return };
        for width in [64usize, 5000, 65_536] {
            for k in [4usize, 16, 48, 64] {
                if k > width {
                    continue;
                }
                for dtype in [DType::F32, DType::BF16] {
                    let logits_cpu = Tensor::from_vec(
                        (0..3 * width)
                            .map(|i| ((i * 37) % 1000) as f32 * 0.01 - 5.0)
                            .collect::<Vec<_>>(),
                        (3, width),
                        &Device::Cpu,
                    )
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                    let logits_gpu = logits_cpu.to_device(&dev).unwrap();
                    let (ci, cv) = top_k_ascending(&logits_cpu, k).unwrap();
                    let (gi, gv) = top_k_ascending(&logits_gpu, k).unwrap();
                    assert_eq!(
                        ci.to_vec2::<u32>().unwrap(),
                        gi.to_vec2::<u32>().unwrap(),
                        "width={width} k={k} dtype={dtype:?}"
                    );
                    assert_eq!(
                        cv.to_vec2::<f32>().unwrap(),
                        gv.to_vec2::<f32>().unwrap(),
                        "vals width={width} k={k} dtype={dtype:?}"
                    );
                }
            }
        }
        // Greedy chain + DynamicConv2 + Ring attention parity on GPU
        for dtype in [DType::F32, DType::BF16] {
            let x = Tensor::rand(-1.0f32, 1.0, (1, 8, 64), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let base = Tensor::rand(-1.0f32, 1.0, (2, 64), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let dyn_w = Tensor::rand(-1.0f32, 1.0, (1, 8, 2, 2, 4), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            for stage in [0, 1] {
                let cpu_out = convolve2(&x, &base, &dyn_w, 16, stage).unwrap();
                let gpu_out = convolve2(
                    &x.to_device(&dev).unwrap(),
                    &base.to_device(&dev).unwrap(),
                    &dyn_w.to_device(&dev).unwrap(),
                    16,
                    stage,
                )
                .unwrap();
                let diff = (cpu_out.to_dtype(DType::F32).unwrap()
                    - gpu_out
                        .to_device(&Device::Cpu)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap())
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
                let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
                assert!(
                    diff <= tol,
                    "convolve2 {dtype:?} stage {stage}: diff={diff}"
                );
            }
        }
        let cand =
            Tensor::from_vec(vec![3u32, 7, 11, 15, 2, 6, 9, 13], (2, 4), &Device::Cpu).unwrap();
        let table = Tensor::rand(-2.0f32, 2.0, (2, 4, 4), &Device::Cpu).unwrap();
        assert_eq!(
            greedy_chain(&cand, &table)
                .unwrap()
                .to_vec2::<u32>()
                .unwrap(),
            greedy_chain(
                &cand.to_device(&dev).unwrap(),
                &table.to_device(&dev).unwrap()
            )
            .unwrap()
            .to_vec2::<u32>()
            .unwrap()
        );
        // DFlash ring writes + ring attention (wrapped state, causal + non-causal)
        for dtype in [DType::F32, DType::BF16] {
            let (b, h, hkv, cap, t, d) = (1, 4, 2, 70, 8, 64);
            let q = Tensor::rand(-1.0f32, 1.0, (b, h, t, d), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let stream_k = Tensor::rand(-1.0f32, 1.0, (b, hkv, 95, d), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let stream_v = Tensor::rand(-1.0f32, 1.0, (b, hkv, 95, d), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let ck = Tensor::zeros((b, hkv, cap, d), dtype, &Device::Cpu).unwrap();
            let cv = Tensor::zeros((b, hkv, cap, d), dtype, &Device::Cpu).unwrap();
            let gk = Tensor::zeros((b, hkv, cap, d), dtype, &dev).unwrap();
            let gv = Tensor::zeros((b, hkv, cap, d), dtype, &dev).unwrap();
            let mut written = 0usize;
            for chunk in [30, 40, 25] {
                let kc = stream_k
                    .narrow(2, written, chunk)
                    .unwrap()
                    .contiguous()
                    .unwrap();
                let vc = stream_v
                    .narrow(2, written, chunk)
                    .unwrap()
                    .contiguous()
                    .unwrap();
                let st_cpu = Tensor::new(&[written as u32], &Device::Cpu).unwrap();
                let st_gpu = Tensor::new(&[written as u32], &dev).unwrap();
                write_ring_rows_at(&ck, &kc, &st_cpu, 2).unwrap();
                write_ring_rows_at(&cv, &vc, &st_cpu, 2).unwrap();
                write_ring_rows_at(&gk, &kc.to_device(&dev).unwrap(), &st_gpu, 2).unwrap();
                write_ring_rows_at(&gv, &vc.to_device(&dev).unwrap(), &st_gpu, 2).unwrap();
                written += chunk;
            }
            let bk = Tensor::rand(-1.0f32, 1.0, (b, hkv, t, d), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let bv = Tensor::rand(-1.0f32, 1.0, (b, hkv, t, d), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let st = Tensor::new(&[95u32], &Device::Cpu).unwrap();
            let st_dev = st.to_device(&dev).unwrap();
            let q_dev = q.to_device(&dev).unwrap();
            let bk_dev = bk.to_device(&dev).unwrap();
            let bv_dev = bv.to_device(&dev).unwrap();
            for causal in [false, true] {
                let spec = DFlashAttnSpec {
                    scale: 0.125,
                    window: Some(cap + 1),
                    causal,
                };
                let ref_out = dflash_block_attention(&q, &ck, &cv, &bk, &bv, &st, spec).unwrap();
                let gpu_out =
                    dflash_block_attention(&q_dev, &gk, &gv, &bk_dev, &bv_dev, &st_dev, spec)
                        .unwrap()
                        .to_device(&Device::Cpu)
                        .unwrap();
                let diff = (ref_out.to_dtype(DType::F32).unwrap()
                    - gpu_out.to_dtype(DType::F32).unwrap())
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
                let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
                assert!(
                    diff <= tol,
                    "dflash_block_attention {dtype:?} causal={causal}: diff={diff}"
                );
            }
        }
    }
}
