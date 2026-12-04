//! Single-dispatch Gated DeltaNet tree verification kernels (SW-F391 / SW-7354), nvrtc-compiled
//! from [`GDN_TREE_KERNELS_SRC`] through the [`nvrtc`](crate::nvrtc) seam.
//!
//! Replaces level-by-level `gated_delta_step` dispatches and per-layer `[R, Hv, Dv, Dk]` state
//! allocation (`2.3–2.5 GiB` on 27B) with:
//!
//! - [`gdn_tree_conv_silu`] / [`gdn_tree_conv_silu_into`] — single-dispatch causal depthwise conv +
//!   SiLU tracing tree ancestor history directly from `parents: [R]` (`u32`, `u32::MAX` for root);
//! - [`gdn_tree_recurrence`] — single-dispatch fused topological GDN recurrence holding intermediate
//!   states `[0..R]` inside warp-private dynamic shared memory (`0 B` global intermediate state
//!   workspace), writing only `y: [1, R, Hv, Dv]`;
//! - [`gdn_tree_attn_mask`] — in-place device-position additive attention mask `[1, 1, P, kv_cap]`
//!   from `vis: [P, P]` (`u32`) and `base_pos: [1]` (`u32`) for bucketed CUDA-graphed tree attention.

use candle_core::{DType, Device, Tensor};

use crate::gated_delta::GatedDeltaState;
use crate::nvrtc::KernelSource;

/// The single-dispatch GDN tree verification kernel source; compiled once per device on first use.
pub const GDN_TREE_KERNELS_SRC: KernelSource = KernelSource {
    name: "candle_quant_kernels_gdn_tree_v1",
    src: include_str!("gdn_tree_kernels.cu"),
    cc_floor: (7, 0),
};

/// Maximum kernel tap width supported by the shared-memory conv window loader.
pub const GDN_TREE_MAX_CONV_K: usize = 16;

/// Hardware default per-block dynamic shared memory ceiling (48 KiB, zero opt-in attribute).
pub const GDN_TREE_SHARED_LIMIT_BYTES: usize = 48 * 1024;

/// Maximum padded tree rows allowed in one [`gdn_tree_recurrence`] dispatch for the shared-memory
/// budget at key-head dim `dk`.
pub fn gdn_tree_max_rows_for_dk(dk: usize) -> usize {
    if !gdn_tree_serves_key_dim(dk) {
        return 0;
    }
    let rows_per_block = gdn_tree_rows_per_block(dk);
    GDN_TREE_SHARED_LIMIT_BYTES / (rows_per_block * dk * std::mem::size_of::<f32>())
}

/// Number of `(hv, dv)` rows served per threadblock for key-head width `dk`.
pub fn gdn_tree_rows_per_block(dk: usize) -> usize {
    if dk == 256 {
        1
    } else if gdn_tree_serves_key_dim(dk) {
        2
    } else {
        0
    }
}

/// Whether [`gdn_tree_recurrence`] serves key-head width `dk` in shared memory (powers of two in
/// `1..=256`, covering synthetic tests as well as production `32..=256` widths).
pub fn gdn_tree_serves_key_dim(dk: usize) -> bool {
    dk.is_power_of_two() && (1..=256).contains(&dk)
}

/// Validate and summarize one [`gdn_tree_conv_silu`] / [`gdn_tree_conv_silu_into`] launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeConvPlan {
    /// Tree node rows `R`.
    pub rows: usize,
    /// Conv channel width `C`.
    pub channels: usize,
    /// Conv tap count `K`.
    pub kernel_size: usize,
    /// Operand dtype (`BF16` or `F32`).
    pub dtype: DType,
}

/// Validate and summarize one [`gdn_tree_recurrence`] launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeRecurrencePlan {
    /// Tree rows `R`.
    pub rows: usize,
    /// Key/query head count `Hk`.
    pub hk: usize,
    /// Value head count `Hv`.
    pub hv: usize,
    /// Value head dim `Dv`.
    pub dv: usize,
    /// Key head dim `Dk`.
    pub dk: usize,
    /// Warps (`(hv, dv)` rows) per CUDA threadblock.
    pub rows_per_block: usize,
    /// Dynamic shared memory bytes per threadblock.
    pub shared_mem_bytes: usize,
    /// CUDA grid X block count.
    pub grid_x: usize,
}

/// Validate and summarize one [`gdn_tree_attn_mask`] launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeMaskPlan {
    /// Padded physical tree query rows `P`.
    pub padded_rows: usize,
    /// Static KV cache column capacity `kv_cap`.
    pub kv_capacity: usize,
    /// Mask output dtype (`BF16` or `F32`).
    pub dtype: DType,
}

fn msg(text: String) -> candle_core::Error {
    candle_core::Error::Msg(text)
}

/// Whether the single-dispatch GDN tree kernels serve `device` (CUDA where NVRTC compiles).
pub fn gdn_tree_available(device: &Device) -> Result<(), String> {
    match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(dev) => GDN_TREE_KERNELS_SRC
            .compiled(dev)
            .map(|_| ())
            .map_err(|e| e.to_string()),
        other => Err(format!("gdn_tree: no kernel for {other:?}")),
    }
}

/// Telemetry label of why the GDN tree kernels cannot serve `device`; `None` when they can.
pub fn gdn_tree_unavailable_label(device: &Device) -> Option<&'static str> {
    match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(dev) => GDN_TREE_KERNELS_SRC.compiled(dev).err().map(|e| e.label()),
        _ => Some("not_cuda"),
    }
}

/// Validate a [`gdn_tree_conv_silu`] shape tuple `(state, x, weight, parents)` before dispatch.
pub fn check_tree_conv_silu(
    state: &Tensor,
    x: &Tensor,
    weight: &Tensor,
    parents: &Tensor,
) -> candle_core::Result<TreeConvPlan> {
    let (xb, rows, channels) = x.dims3()?;
    let (wc, k) = weight.dims2()?;
    if xb != 1 || rows == 0 || channels == 0 || wc != channels || k == 0 {
        return Err(msg(format!(
            "gdn_tree_conv_silu: invalid x {:?} / weight {:?}",
            x.dims(),
            weight.dims()
        )));
    }
    if k > GDN_TREE_MAX_CONV_K {
        return Err(msg(format!(
            "gdn_tree_conv_silu: conv kernel width {k} exceeds {GDN_TREE_MAX_CONV_K}"
        )));
    }
    if state.dims() != [1, k - 1, channels] {
        return Err(msg(format!(
            "gdn_tree_conv_silu: state {:?} must be [1, {}, {channels}]",
            state.dims(),
            k - 1
        )));
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::BF16 | DType::F32)
        || state.dtype() != dtype
        || weight.dtype() != dtype
    {
        return Err(msg(format!(
            "gdn_tree_conv_silu: state/x/weight must share BF16 or F32, got {:?}/{:?}/{:?}",
            state.dtype(),
            dtype,
            weight.dtype()
        )));
    }
    if parents.dtype() != DType::U32 || parents.dims() != [rows] {
        return Err(msg(format!(
            "gdn_tree_conv_silu: parents {:?} ({:?}) must be [{rows}] U32",
            parents.dims(),
            parents.dtype()
        )));
    }
    if !state.device().same_device(x.device())
        || !weight.device().same_device(x.device())
        || !parents.device().same_device(x.device())
    {
        return Err(msg(
            "gdn_tree_conv_silu: operands on different devices".into()
        ));
    }
    Ok(TreeConvPlan {
        rows,
        channels,
        kernel_size: k,
        dtype,
    })
}

/// Validate a [`gdn_tree_recurrence`] call before dispatch.
pub fn check_tree_recurrence(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    parents: &Tensor,
    state: GatedDeltaState<'_>,
) -> candle_core::Result<TreeRecurrencePlan> {
    let (b, rows, hk, dk) = q.dims4()?;
    let (vb, vt, hv, dv) = v.dims4()?;
    if b != 1 || rows == 0 || k.dims() != q.dims() || (vb, vt) != (1, rows) {
        return Err(msg(format!(
            "gdn_tree_recurrence: q {:?} / k {:?} / v {:?} disagree (require B = 1, R > 0)",
            q.dims(),
            k.dims(),
            v.dims()
        )));
    }
    if hk == 0 || dv == 0 || hv % hk != 0 || !gdn_tree_serves_key_dim(dk) {
        return Err(msg(format!(
            "gdn_tree_recurrence: Hk {hk} / Hv {hv} / Dv {dv} / Dk {dk} not served"
        )));
    }
    if g.dims() != [1, rows, hv] || beta.dims() != [1, rows, hv] {
        return Err(msg(format!(
            "gdn_tree_recurrence: g {:?} / beta {:?} must be [1, {rows}, {hv}]",
            g.dims(),
            beta.dims()
        )));
    }
    if parents.dtype() != DType::U32 || parents.dims() != [rows] {
        return Err(msg(format!(
            "gdn_tree_recurrence: parents {:?} ({:?}) must be [{rows}] U32",
            parents.dims(),
            parents.dtype()
        )));
    }
    for (name, t) in [("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)] {
        if t.dtype() != DType::F32 {
            return Err(msg(format!("gdn_tree_recurrence: {name} must be F32")));
        }
        if !t.device().same_device(q.device()) {
            return Err(msg(
                "gdn_tree_recurrence: operands on different devices".into()
            ));
        }
    }
    if !parents.device().same_device(q.device()) {
        return Err(msg(
            "gdn_tree_recurrence: parents on a different device".into()
        ));
    }
    let slot = [1, hv, dv, dk];
    match state {
        GatedDeltaState::Zero => {}
        GatedDeltaState::Tensor(s)
            if s.dims() == slot
                && s.is_contiguous()
                && s.dtype() == DType::F32
                && s.device().same_device(q.device()) => {}
        GatedDeltaState::Slot { ring, index }
            if ring.dims().len() == 5
                && ring.dims()[1..] == slot
                && ring.is_contiguous()
                && ring.dtype() == DType::F32
                && ring.device().same_device(q.device())
                && index.dtype() == DType::U32
                && index.elem_count() >= 1
                && index.device().same_device(q.device()) => {}
        other => {
            return Err(msg(format!(
                "gdn_tree_recurrence: incompatible F32 state {other:?} for {slot:?}"
            )))
        }
    }

    let rows_per_block = gdn_tree_rows_per_block(dk);
    let shared_mem_bytes = rows_per_block
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(dk))
        .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| msg("gdn_tree_recurrence: shared memory size overflow".into()))?;
    if shared_mem_bytes > GDN_TREE_SHARED_LIMIT_BYTES {
        return Err(msg(format!(
            "gdn_tree_recurrence: {rows} rows × Dk {dk} needs {shared_mem_bytes} B > {} B limit",
            GDN_TREE_SHARED_LIMIT_BYTES
        )));
    }
    let total_rows = hv * dv;
    let grid_x = total_rows.div_ceil(rows_per_block);
    Ok(TreeRecurrencePlan {
        rows,
        hk,
        hv,
        dv,
        dk,
        rows_per_block,
        shared_mem_bytes,
        grid_x,
    })
}

/// Validate [`gdn_tree_attn_mask`] before dispatch.
pub fn check_tree_attn_mask(
    vis: &Tensor,
    base_pos: &Tensor,
    mask_out: &Tensor,
) -> candle_core::Result<TreeMaskPlan> {
    let (b, h, padded_rows, kv_capacity) = mask_out.dims4()?;
    if b != 1 || h != 1 || padded_rows == 0 || kv_capacity == 0 || !mask_out.is_contiguous() {
        return Err(msg(format!(
            "gdn_tree_attn_mask: mask_out {:?} must be contiguous [1, 1, P > 0, kv_cap > 0]",
            mask_out.dims()
        )));
    }
    let dtype = mask_out.dtype();
    if !matches!(dtype, DType::BF16 | DType::F32) {
        return Err(msg(format!(
            "gdn_tree_attn_mask: mask_out must be BF16 or F32, got {dtype:?}"
        )));
    }
    if vis.dtype() != DType::U32 || vis.elem_count() != padded_rows * padded_rows {
        return Err(msg(format!(
            "gdn_tree_attn_mask: vis {:?} ({:?}) must hold {} U32 entries",
            vis.dims(),
            vis.dtype(),
            padded_rows * padded_rows
        )));
    }
    if base_pos.dtype() != DType::U32 || base_pos.elem_count() == 0 {
        return Err(msg(
            "gdn_tree_attn_mask: base_pos must be a non-empty U32 tensor".into(),
        ));
    }
    if !vis.device().same_device(mask_out.device())
        || !base_pos.device().same_device(mask_out.device())
    {
        return Err(msg(
            "gdn_tree_attn_mask: operands on different devices".into()
        ));
    }
    Ok(TreeMaskPlan {
        padded_rows,
        kv_capacity,
        dtype,
    })
}

/// Compute topological conv input window indices over `cat = [state(K - 1) ; x(R)]` from
/// `parents` (`u32::MAX` for root, `parent < row` for every non-root row). Used by CPU tests
/// and callers inspecting replay windows without duplicating backtracking logic.
pub fn tree_conv_windows_from_parents(
    parents: &[u32],
    k: usize,
) -> candle_core::Result<Vec<Vec<usize>>> {
    if k == 0 {
        return Err(msg("tree_conv_windows_from_parents: k must be >= 1".into()));
    }
    let tail = k - 1;
    let mut windows = Vec::with_capacity(parents.len());
    for r in 0..parents.len() {
        let mut back = vec![0usize; k];
        let mut cur: i32 = r as i32;
        let mut pre: i32 = tail as i32 - 1;
        for j in (0..k).rev() {
            if cur >= 0 {
                let u = cur as usize;
                back[j] = tail + u;
                let par = parents[u];
                cur = if (par as usize) < u { par as i32 } else { -1 };
            } else {
                back[j] = pre.max(0) as usize;
                pre -= 1;
            }
        }
        windows.push(back);
    }
    Ok(windows)
}

/// Single-dispatch causal depthwise conv + SiLU over a topological tree (`B = 1`), writing into
/// preallocated `cat_out` `[1, K - 1 + R, C]` and `out` `[1, R, C]` buffers (graph-capture safe,
/// zero escaping allocations).
pub fn gdn_tree_conv_silu_into(
    state: &Tensor,
    x: &Tensor,
    weight: &Tensor,
    parents: &Tensor,
    cat_out: &Tensor,
    out: &Tensor,
) -> candle_core::Result<()> {
    let plan = check_tree_conv_silu(state, x, weight, parents)?;
    let expected_cat = [1, plan.kernel_size - 1 + plan.rows, plan.channels];
    let expected_out = [1, plan.rows, plan.channels];
    if cat_out.dims() != expected_cat
        || out.dims() != expected_out
        || cat_out.dtype() != plan.dtype
        || out.dtype() != plan.dtype
        || !cat_out.is_contiguous()
        || !out.is_contiguous()
        || !cat_out.device().same_device(x.device())
        || !out.device().same_device(x.device())
    {
        return Err(msg(format!(
            "gdn_tree_conv_silu_into: outputs cat {:?} / out {:?} disagree with {expected_cat:?} / {expected_out:?}",
            cat_out.dims(),
            out.dims()
        )));
    }
    match x.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda_impl::conv_silu_into(state, x, weight, parents, cat_out, out, plan),
        other => Err(msg(format!(
            "gdn_tree_conv_silu_into: no kernel for {other:?}"
        ))),
    }
}

/// Single-dispatch causal depthwise conv + SiLU over a topological tree (`B = 1`), allocating and
/// returning `(cat, out)`.
pub fn gdn_tree_conv_silu(
    state: &Tensor,
    x: &Tensor,
    weight: &Tensor,
    parents: &Tensor,
) -> candle_core::Result<(Tensor, Tensor)> {
    let plan = check_tree_conv_silu(state, x, weight, parents)?;
    let cat = Tensor::zeros(
        (1, plan.kernel_size - 1 + plan.rows, plan.channels),
        plan.dtype,
        x.device(),
    )?;
    let out = Tensor::zeros((1, plan.rows, plan.channels), plan.dtype, x.device())?;
    gdn_tree_conv_silu_into(state, x, weight, parents, &cat, &out)?;
    Ok((cat, out))
}

/// Single-dispatch fused Gated DeltaNet tree recurrence (`B = 1`) over `R` topological rows.
///
/// Intermediate row states stay in warp-private shared memory (`0 B` global state allocation) and
/// `state` is never mutated; returns `y: [1, R, Hv, Dv]` (`F32`).
pub fn gdn_tree_recurrence(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    parents: &Tensor,
    state: GatedDeltaState<'_>,
) -> candle_core::Result<Tensor> {
    let _plan = check_tree_recurrence(q, k, v, g, beta, parents, state)?;
    match q.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda_impl::recurrence(q, k, v, g, beta, parents, state, _plan),
        other => Err(msg(format!("gdn_tree_recurrence: no kernel for {other:?}"))),
    }
}

/// Populate `mask_out: [1, 1, P, kv_cap]` in place from `vis: [P, P]` (`U32`) and `base_pos: [1]`
/// (`U32`). Runs the CUDA kernel on `Device::Cuda` and a host copy into `mask_out` on other
/// devices.
pub fn gdn_tree_attn_mask(
    vis: &Tensor,
    base_pos: &Tensor,
    mask_out: &Tensor,
) -> candle_core::Result<()> {
    let plan = check_tree_attn_mask(vis, base_pos, mask_out)?;
    match mask_out.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda_impl::attn_mask(vis, base_pos, mask_out, plan),
        _ => cpu_attn_mask(vis, base_pos, mask_out, plan),
    }
}

fn cpu_attn_mask(
    vis: &Tensor,
    base_pos: &Tensor,
    mask_out: &Tensor,
    plan: TreeMaskPlan,
) -> candle_core::Result<()> {
    const MASK_NEG: f32 = -1e30;
    let vis_u32 = vis.flatten_all()?.to_vec1::<u32>()?;
    let base = base_pos.flatten_all()?.to_vec1::<u32>()?[0] as usize;
    let p = plan.padded_rows;
    let cap = plan.kv_capacity;
    let mut vals = vec![MASK_NEG; p * cap];
    for q in 0..p {
        let row_off = q * cap;
        let prefix = base.min(cap);
        vals[row_off..row_off + prefix].fill(0.0);
        let end = (base + p).min(cap);
        for c in prefix..end {
            if vis_u32[q * p + (c - base)] != 0 {
                vals[row_off + c] = 0.0;
            }
        }
    }
    let src = Tensor::from_vec(vals, (1, 1, p, cap), mask_out.device())?.to_dtype(plan.dtype)?;
    mask_out.slice_set(&src, 0, 0)?;
    Ok(())
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use candle_core::cuda_backend::cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
    use candle_core::op::BackpropOp;
    use candle_core::{CudaStorage, Shape, Storage};

    fn drv(e: impl std::fmt::Debug) -> candle_core::Error {
        candle_core::Error::Cuda(format!("gdn_tree kernel: {e:?}").into())
    }

    fn u32_address(
        x: &Tensor,
        stream: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
    ) -> candle_core::Result<u64> {
        let (storage, layout) = x.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            return Err(msg("gdn_tree: expected CUDA tensor".into()));
        };
        let s = c.as_cuda_slice::<u32>()?;
        let ptr = s.device_ptr(stream).0 + (layout.start_offset() * 4) as u64;
        Ok(ptr)
    }

    fn float_address(
        x: &Tensor,
        stream: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
    ) -> candle_core::Result<u64> {
        let (storage, layout) = x.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            return Err(msg("gdn_tree: expected CUDA tensor".into()));
        };
        let at = layout.start_offset();
        let ptr = match x.dtype() {
            DType::F32 => {
                let s = c.as_cuda_slice::<f32>()?;
                s.device_ptr(stream).0 + (at * 4) as u64
            }
            DType::BF16 => {
                let s = c.as_cuda_slice::<half::bf16>()?;
                s.device_ptr(stream).0 + (at * 2) as u64
            }
            other => return Err(msg(format!("gdn_tree: unexpected dtype {other:?}"))),
        };
        Ok(ptr)
    }

    pub(super) fn conv_silu_into(
        state: &Tensor,
        x: &Tensor,
        weight: &Tensor,
        parents: &Tensor,
        cat_out: &Tensor,
        out: &Tensor,
        plan: TreeConvPlan,
    ) -> candle_core::Result<()> {
        let Device::Cuda(dev) = x.device() else {
            unreachable!("dispatched on CUDA")
        };
        let module = GDN_TREE_KERNELS_SRC
            .compiled(dev)
            .map_err(|e| msg(e.to_string()))?;
        let fname = match plan.dtype {
            DType::BF16 => "gdn_tree_conv_silu_bf16",
            DType::F32 => "gdn_tree_conv_silu_f32",
            other => {
                return Err(msg(format!(
                    "gdn_tree_conv_silu: unsupported dtype {other:?}"
                )))
            }
        };
        let f = module.function(fname).map_err(|e| msg(e.to_string()))?;
        let (state, x, weight, parents) = (
            state.contiguous()?,
            x.contiguous()?,
            weight.contiguous()?,
            parents.contiguous()?,
        );
        let stream = dev.cuda_stream();
        let (sp, xp, wp, pp, cp, op) = (
            float_address(&state, &stream)?,
            float_address(&x, &stream)?,
            float_address(&weight, &stream)?,
            u32_address(&parents, &stream)?,
            float_address(cat_out, &stream)?,
            float_address(out, &stream)?,
        );
        let cfg = LaunchConfig {
            grid_dim: (
                plan.channels.div_ceil(256) as u32,
                (plan.rows + plan.kernel_size - 1) as u32,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let dims = [
            plan.rows as i32,
            plan.channels as i32,
            plan.kernel_size as i32,
        ];
        let mut builder = stream.launch_builder(&f);
        builder
            .arg(&sp)
            .arg(&xp)
            .arg(&wp)
            .arg(&pp)
            .arg(&cp)
            .arg(&op);
        for d in &dims {
            builder.arg(d);
        }
        // SAFETY: all input pointers come from live contiguous CUDA storage pinned for the
        // duration of this call and `cat_out`/`out` cover the exact checked [1, K-1+R, C] /
        // [1, R, C] extents written by `gdn_tree_conv_silu_*`.
        unsafe { builder.launch(cfg) }.map_err(drv)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn recurrence(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        parents: &Tensor,
        state: GatedDeltaState<'_>,
        plan: TreeRecurrencePlan,
    ) -> candle_core::Result<Tensor> {
        let Device::Cuda(dev) = q.device() else {
            unreachable!("dispatched on CUDA")
        };
        let module = GDN_TREE_KERNELS_SRC
            .compiled(dev)
            .map_err(|e| msg(e.to_string()))?;
        let small = plan.dk < 32;
        let fname = if small {
            "gdn_tree_recurrence_f32_small".to_string()
        } else {
            format!("gdn_tree_recurrence_f32_dk{}", plan.dk)
        };
        let f = module.function(&fname).map_err(|e| msg(e.to_string()))?;
        let (q, k, v, g, beta, parents) = (
            q.contiguous()?,
            k.contiguous()?,
            v.contiguous()?,
            g.contiguous()?,
            beta.contiguous()?,
            parents.contiguous()?,
        );
        let stream = dev.cuda_stream();
        let (src, src_index, src_slots, has_state) = match state {
            GatedDeltaState::Zero => (0u64, 0u64, 0u64, 0i32),
            GatedDeltaState::Tensor(s) => (float_address(s, &stream)?, 0, 1, 1),
            GatedDeltaState::Slot { ring, index } => (
                float_address(ring, &stream)?,
                u32_address(index, &stream)?,
                ring.dim(0)? as u64,
                1,
            ),
        };
        let (pp, qp, kp, vp, gp, bp) = (
            u32_address(&parents, &stream)?,
            float_address(&q, &stream)?,
            float_address(&k, &stream)?,
            float_address(&v, &stream)?,
            float_address(&g, &stream)?,
            float_address(&beta, &stream)?,
        );
        let n = plan.rows * plan.hv * plan.dv;
        // SAFETY: `gdn_tree_recurrence_f32` writes every `[1, R, Hv, Dv]` output element once.
        let y = unsafe { dev.alloc::<f32>(n) }?;
        let yp = y.device_ptr(&stream).0;
        let cfg = LaunchConfig {
            grid_dim: (plan.grid_x as u32, 1, 1),
            block_dim: ((plan.rows_per_block * 32) as u32, 1, 1),
            shared_mem_bytes: plan.shared_mem_bytes as u32,
        };
        let dims = [
            plan.rows as i32,
            plan.hk as i32,
            plan.hv as i32,
            plan.dv as i32,
        ];
        let mut builder = stream.launch_builder(&f);
        builder
            .arg(&src)
            .arg(&src_index)
            .arg(&src_slots)
            .arg(&has_state)
            .arg(&pp)
            .arg(&qp)
            .arg(&kp)
            .arg(&vp)
            .arg(&gp)
            .arg(&bp)
            .arg(&yp);
        for d in &dims {
            builder.arg(d);
        }
        let dk_i = plan.dk as i32;
        if small {
            builder.arg(&dk_i);
        }
        // SAFETY: all input/state/output device buffers match checked shapes and shared memory
        // fit (`shared_mem_bytes <= GDN_TREE_SHARED_LIMIT_BYTES`) and stay live during launch.
        unsafe { builder.launch(cfg) }.map_err(drv)?;
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(y, dev.clone())),
            Shape::from((1, plan.rows, plan.hv, plan.dv)),
            BackpropOp::none(),
            false,
        ))
    }

    pub(super) fn attn_mask(
        vis: &Tensor,
        base_pos: &Tensor,
        mask_out: &Tensor,
        plan: TreeMaskPlan,
    ) -> candle_core::Result<()> {
        let Device::Cuda(dev) = mask_out.device() else {
            unreachable!("dispatched on CUDA")
        };
        let module = GDN_TREE_KERNELS_SRC
            .compiled(dev)
            .map_err(|e| msg(e.to_string()))?;
        let fname = match plan.dtype {
            DType::BF16 => "gdn_tree_attn_mask_bf16",
            DType::F32 => "gdn_tree_attn_mask_f32",
            other => {
                return Err(msg(format!(
                    "gdn_tree_attn_mask: unsupported dtype {other:?}"
                )))
            }
        };
        let f = module.function(fname).map_err(|e| msg(e.to_string()))?;
        let (vis, base_pos) = (vis.contiguous()?, base_pos.contiguous()?);
        let stream = dev.cuda_stream();
        let (vp, bp, mp) = (
            u32_address(&vis, &stream)?,
            u32_address(&base_pos, &stream)?,
            float_address(mask_out, &stream)?,
        );
        let n = plan.padded_rows * plan.kv_capacity;
        let blocks = n.div_ceil(256).clamp(1, 1 << 20) as u32;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let p_i = plan.padded_rows as i32;
        let kv_i = plan.kv_capacity as i32;
        let mut builder = stream.launch_builder(&f);
        builder.arg(&vp).arg(&bp).arg(&mp).arg(&p_i).arg(&kv_i);
        // SAFETY: `vis` covers `P * P` u32s, `base_pos` covers >= 1 u32, and `mask_out` covers the
        // contiguous `[1, 1, P, kv_capacity]` destination tensor.
        unsafe { builder.launch(cfg) }.map_err(drv)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_memory_and_key_dim_plans_stay_within_hardware_limit() {
        assert!(!gdn_tree_serves_key_dim(0));
        assert!(!gdn_tree_serves_key_dim(3));
        assert!(gdn_tree_serves_key_dim(4));
        assert!(gdn_tree_serves_key_dim(16));
        assert!(gdn_tree_serves_key_dim(32));
        assert!(gdn_tree_serves_key_dim(64));
        assert!(gdn_tree_serves_key_dim(128));
        assert!(gdn_tree_serves_key_dim(256));
        assert!(!gdn_tree_serves_key_dim(512));

        // 27B dimensions: Hk=16, Hv=48, Dv=128, Dk=128 across max padded bucket P=17.
        assert!(gdn_tree_max_rows_for_dk(128) >= 17);
        assert!(gdn_tree_max_rows_for_dk(256) >= 17);
        let q = Tensor::zeros((1, 17, 16, 128), DType::F32, &Device::Cpu).unwrap();
        let k = Tensor::zeros((1, 17, 16, 128), DType::F32, &Device::Cpu).unwrap();
        let v = Tensor::zeros((1, 17, 48, 128), DType::F32, &Device::Cpu).unwrap();
        let g = Tensor::zeros((1, 17, 48), DType::F32, &Device::Cpu).unwrap();
        let beta = Tensor::zeros((1, 17, 48), DType::F32, &Device::Cpu).unwrap();
        let mut parent_vec = vec![u32::MAX];
        parent_vec.extend(0u32..16u32);
        let parents = Tensor::from_vec(parent_vec, (17,), &Device::Cpu).unwrap();
        let plan = check_tree_recurrence(&q, &k, &v, &g, &beta, &parents, GatedDeltaState::Zero)
            .expect("17 rows x Dk=128 must fit 48 KiB default shared memory");
        assert_eq!(plan.rows_per_block, 2);
        assert_eq!(plan.shared_mem_bytes, 2 * 17 * 128 * 4);
        assert!(plan.shared_mem_bytes <= GDN_TREE_SHARED_LIMIT_BYTES);
        assert_eq!(plan.grid_x, (48 * 128) / 2);

        // Exceeding 48 KiB dynamic shared memory is rejected cleanly before dispatch.
        let too_wide = 50usize;
        let q2 = Tensor::zeros((1, too_wide, 16, 128), DType::F32, &Device::Cpu).unwrap();
        let k2 = Tensor::zeros((1, too_wide, 16, 128), DType::F32, &Device::Cpu).unwrap();
        let v2 = Tensor::zeros((1, too_wide, 48, 128), DType::F32, &Device::Cpu).unwrap();
        let g2 = Tensor::zeros((1, too_wide, 48), DType::F32, &Device::Cpu).unwrap();
        let b2 = Tensor::zeros((1, too_wide, 48), DType::F32, &Device::Cpu).unwrap();
        let p2 = Tensor::zeros((too_wide,), DType::U32, &Device::Cpu).unwrap();
        assert!(
            check_tree_recurrence(&q2, &k2, &v2, &g2, &b2, &p2, GatedDeltaState::Zero).is_err()
        );
    }

    #[test]
    fn tree_conv_windows_from_parents_matches_tree_plan() {
        // Root 0, children 1 & 2 of 0, child 3 of 2, K=4 -> cat indices [0,1,2 | 3,4,5,6]
        let parents = [u32::MAX, 0, 0, 2];
        let windows = tree_conv_windows_from_parents(&parents, 4).unwrap();
        assert_eq!(
            windows,
            vec![
                vec![0, 1, 2, 3], // row 0: history [0,1,2] + row 0 (3)
                vec![1, 2, 3, 4], // row 1: history [1,2] + row 0 (3) + row 1 (4)
                vec![1, 2, 3, 5], // row 2: history [1,2] + row 0 (3) + row 2 (5)
                vec![2, 3, 5, 6], // row 3: history [2] + row 0 (3) + row 2 (5) + row 3 (6)
            ]
        );
    }

    #[test]
    fn cpu_attn_mask_respects_prefix_tree_visibility_and_tail_padding() {
        // 3 active rows in a 4-row bucket over kv_cap = 8 at base = 2:
        // rows: 0 (root), 1 (child of 0), 2 (child of 1), 3 (dummy padding self-only)
        let p = 4usize;
        let cap = 8usize;
        let mut vis = vec![0u32; p * p];
        vis[0] = 1; // 0 sees 0
        vis[p] = 1;
        vis[p + 1] = 1; // 1 sees 0, 1
        vis[2 * p] = 1;
        vis[2 * p + 1] = 1;
        vis[2 * p + 2] = 1; // 2 sees 0, 1, 2
        vis[3 * p + 3] = 1; // 3 (dummy) sees only 3
        let vis_t = Tensor::from_vec(vis, (p, p), &Device::Cpu).unwrap();
        let base_t = Tensor::from_vec(vec![2u32], (1,), &Device::Cpu).unwrap();
        let mask_out = Tensor::zeros((1, 1, p, cap), DType::F32, &Device::Cpu).unwrap();
        gdn_tree_attn_mask(&vis_t, &base_t, &mask_out).unwrap();
        let got = mask_out
            .reshape((p, cap))
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        // Prefix cols 0..2 always 0.0; tree cols 2..6 follow vis; tail cols 6..8 masked.
        assert_eq!(
            got[0],
            vec![0.0, 0.0, 0.0, -1e30, -1e30, -1e30, -1e30, -1e30]
        );
        assert_eq!(got[1], vec![0.0, 0.0, 0.0, 0.0, -1e30, -1e30, -1e30, -1e30]);
        assert_eq!(got[2], vec![0.0, 0.0, 0.0, 0.0, 0.0, -1e30, -1e30, -1e30]);
        // Dummy row 3 only attends prefix [0, 1] and itself at column base + 3 = 5.
        assert_eq!(
            got[3],
            vec![0.0, 0.0, -1e30, -1e30, -1e30, 0.0, -1e30, -1e30]
        );
    }
}
