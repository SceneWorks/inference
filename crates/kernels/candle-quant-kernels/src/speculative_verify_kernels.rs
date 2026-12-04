//! On-device masked/penalized token sampling and exact linear/tree speculative verification CUDA
//! kernels (SW-7356 AC1), runtime-compiled from [`SPECULATIVE_VERIFY_KERNELS_SRC`] through the
//! [`nvrtc`](crate::nvrtc) seam.
//!
//! Includes:
//! * [`prepare_masked_penalized_f32`] — applies packed `u32` constraint bitmasks (LSB-first per
//!   32-bit word) and history repetition/presence penalties across `[rows, vocab]` F32 logits in
//!   one pass (or mask -> repetition -> presence when CTRL repetition penalty is active).
//! * [`shape_and_sample_f32`] — fused single-block-per-row masked argmax / temperature + radix
//!   `top_k` / radix `top_p` normalization and SplitMix64 sampling (`probs_out` and/or `ids_out`),
//!   with zero `.local` memory.
//! * [`verify_linear_f32`] — exact Leviathan/Chen linear speculative verification on-device
//!   supporting point-mass, dense, and sparse (`<= 64`) draft distributions, returning only
//!   `[k_drafts + 3]` `U32` scalars (`[accepted, committed_len, committed...]`).
//! * [`verify_tree_f32`] — exact SpecInfer recursive rejection sampling tree walk on-device,
//!   returning only `[3 + 2 * rows]` `U32` scalars (`[accepted, plen, clen, path..., committed...]`).

#[cfg(feature = "cuda")]
use candle_core::Shape;
use candle_core::{DType, Device, Tensor};

use crate::nvrtc::{cuda_grid_fits, KernelSource};

/// Runtime-compiled CUDA kernel source for on-device masked/penalized sampling and speculative
/// verification.
pub const SPECULATIVE_VERIFY_KERNELS_SRC: KernelSource = KernelSource {
    name: "candle_quant_kernels_speculative_verify_v1",
    src: include_str!("speculative_verify_kernels.cu"),
    cc_floor: (7, 0),
};

/// Sentinel `row_mask_idx` / `q_*_idx` value meaning "no mask / absent entry".
pub const SPEC_NO_INDEX: u32 = u32::MAX;

/// Maximum tree rows supported by [`verify_tree_f32`] (matches `s_path[64]` / `s_comm[64]`).
pub const SPEC_MAX_TREE_ROWS: usize = 64;

/// Maximum vocabulary width supported by fixed-point mass accumulation in `spec_shape_and_sample_f32`.
pub const SPEC_MAX_VOCAB: usize = 1 << 23;

/// Threads per block used by `spec_prepare_masked_f32` / `spec_apply_pres_penalty_f32`.
#[cfg(feature = "cuda")]
const PREPARE_THREADS: usize = 256;

/// Threads per block used by `spec_shape_and_sample_f32`, `spec_verify_linear_f32`, and
/// `spec_verify_tree_f32`.
#[cfg(feature = "cuda")]
const REDUCE_THREADS: u32 = 1024;

fn msg(text: String) -> candle_core::Error {
    candle_core::Error::Msg(text)
}

fn check_same_device(anchor: &Device, others: &[(&str, &Tensor)]) -> candle_core::Result<()> {
    for (name, tensor) in others {
        if !tensor.device().same_device(anchor) {
            return Err(msg(format!(
                "speculative_verify_kernels: `{name}` is on {:?}, expected {:?}",
                tensor.device(),
                anchor
            )));
        }
    }
    Ok(())
}

fn validate_masks(
    masks: Option<&Tensor>,
    row_mask_idx: Option<&Tensor>,
    rows: usize,
    vocab: usize,
    anchor: &Device,
) -> candle_core::Result<(usize, usize)> {
    let min_words = vocab.div_ceil(32);
    let (mask_rows, mask_words) = match masks {
        Some(m) => {
            if m.dtype() != DType::U32 {
                return Err(msg(format!(
                    "speculative_verify_kernels: masks must be U32, got {:?}",
                    m.dtype()
                )));
            }
            check_same_device(anchor, &[("masks", m)])?;
            let (mr, mw) = match m.dims() {
                [mw] => (1usize, *mw),
                [mr, mw] => (*mr, *mw),
                other => {
                    return Err(msg(format!(
                        "speculative_verify_kernels: masks must be [words] or [n_masks, words], got {other:?}"
                    )));
                }
            };
            if mr == 0 || mw < min_words {
                return Err(msg(format!(
                    "speculative_verify_kernels: masks shape [{mr}, {mw}] too small for vocab={vocab} (need {min_words} words)"
                )));
            }
            (mr, mw)
        }
        None => (0, 0),
    };
    if let Some(rmi) = row_mask_idx {
        if rmi.dtype() != DType::U32 || rmi.dims() != [rows] {
            return Err(msg(format!(
                "speculative_verify_kernels: row_mask_idx must be [{rows}] U32, got {:?} {:?}",
                rmi.dtype(),
                rmi.dims()
            )));
        }
        check_same_device(anchor, &[("row_mask_idx", rmi)])?;
    } else if masks.is_some() && mask_rows < rows {
        return Err(msg(format!(
            "speculative_verify_kernels: implicit row mask indexing requires masks rows >= {rows}, got {mask_rows}"
        )));
    }
    Ok((mask_rows, mask_words))
}

// ---------------------------------------------------------------------------------------------
// Pure launch plans
// ---------------------------------------------------------------------------------------------

/// Validated launch plan for [`prepare_masked_penalized_f32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskPreparePlan {
    pub rows: usize,
    pub vocab: usize,
    pub mask_rows: usize,
    pub mask_words: usize,
    pub pres_words: usize,
    pub has_rep: bool,
    pub has_pres: bool,
}

/// Validate operands for [`prepare_masked_penalized_f32`].
#[allow(clippy::too_many_arguments)]
pub fn check_mask_prepare(
    in_logits: &Tensor,
    masks: Option<&Tensor>,
    row_mask_idx: Option<&Tensor>,
    pres_bitset: Option<&Tensor>,
    extra_pres_ids: Option<&Tensor>,
    extra_pres_offsets: Option<&Tensor>,
    pres_penalty: f32,
    rep_ids: Option<&Tensor>,
    rep_offsets: Option<&Tensor>,
    rep_penalty: f32,
) -> candle_core::Result<MaskPreparePlan> {
    let (rows, vocab) = in_logits.dims2()?;
    if rows == 0 || vocab == 0 || vocab > SPEC_MAX_VOCAB {
        return Err(msg(format!(
            "prepare_masked_penalized_f32: invalid logits shape [{rows}, {vocab}]"
        )));
    }
    if in_logits.dtype() != DType::F32 {
        return Err(msg(format!(
            "prepare_masked_penalized_f32: expected F32 logits, got {:?}",
            in_logits.dtype()
        )));
    }
    let anchor = in_logits.device();
    let (mask_rows, mask_words) = validate_masks(masks, row_mask_idx, rows, vocab, anchor)?;

    let pres_words = match pres_bitset {
        Some(pb) => {
            if pb.dtype() != DType::U32 || pb.rank() != 1 {
                return Err(msg(format!(
                    "prepare_masked_penalized_f32: pres_bitset must be 1D U32, got {:?} {:?}",
                    pb.dtype(),
                    pb.dims()
                )));
            }
            check_same_device(anchor, &[("pres_bitset", pb)])?;
            pb.elem_count()
        }
        None => 0,
    };

    if let (Some(ids), Some(offs)) = (extra_pres_ids, extra_pres_offsets) {
        if ids.dtype() != DType::U32
            || ids.rank() != 1
            || offs.dtype() != DType::U32
            || offs.dims() != [rows + 1]
        {
            return Err(msg(
                "prepare_masked_penalized_f32: invalid extra_pres_{ids,offsets} shape/dtype".into(),
            ));
        }
        check_same_device(
            anchor,
            &[("extra_pres_ids", ids), ("extra_pres_offsets", offs)],
        )?;
    } else if extra_pres_ids.is_some() || extra_pres_offsets.is_some() {
        return Err(msg(
            "prepare_masked_penalized_f32: extra_pres_ids and extra_pres_offsets must both be provided or both None".into(),
        ));
    }

    let has_rep = match (rep_ids, rep_offsets) {
        (Some(ids), Some(offs)) => {
            if ids.dtype() != DType::U32
                || ids.rank() != 1
                || offs.dtype() != DType::U32
                || offs.dims() != [rows + 1]
            {
                return Err(msg(
                    "prepare_masked_penalized_f32: invalid rep_{ids,offsets} shape/dtype".into(),
                ));
            }
            check_same_device(anchor, &[("rep_ids", ids), ("rep_offsets", offs)])?;
            rep_penalty != 1.0 && ids.elem_count() > 0
        }
        (None, None) => false,
        _ => {
            return Err(msg(
                "prepare_masked_penalized_f32: rep_ids and rep_offsets must both be provided or both None".into(),
            ));
        }
    };

    let has_pres = pres_penalty != 0.0 && (pres_words > 0 || extra_pres_offsets.is_some());

    let prepare_blocks_x = vocab.div_ceil(256).max(1);
    if i32::try_from(rows).is_err()
        || i32::try_from(vocab).is_err()
        || i32::try_from(mask_words).is_err()
        || i32::try_from(pres_words).is_err()
        || !cuda_grid_fits([prepare_blocks_x, rows, 1])
        || !cuda_grid_fits([rows, 1, 1])
    {
        return Err(msg(format!(
            "prepare_masked_penalized_f32: geometry [{rows}, {vocab}] exceeds CUDA launch limits"
        )));
    }
    Ok(MaskPreparePlan {
        rows,
        vocab,
        mask_rows,
        mask_words,
        pres_words,
        has_rep,
        has_pres,
    })
}

/// Validated launch plan for [`shape_and_sample_f32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeSamplePlan {
    pub rows: usize,
    pub vocab: usize,
    pub mask_rows: usize,
    pub mask_words: usize,
    pub want_probs: bool,
    pub want_ids: bool,
}

/// Validate operands for [`shape_and_sample_f32`].
pub fn check_shape_and_sample(
    logits: &Tensor,
    masks: Option<&Tensor>,
    row_mask_idx: Option<&Tensor>,
    want_probs: bool,
    want_ids: bool,
) -> candle_core::Result<ShapeSamplePlan> {
    let (rows, vocab) = logits.dims2()?;
    if rows == 0 || vocab == 0 || vocab > SPEC_MAX_VOCAB {
        return Err(msg(format!(
            "shape_and_sample_f32: invalid logits shape [{rows}, {vocab}] (max vocab {SPEC_MAX_VOCAB})"
        )));
    }
    if logits.dtype() != DType::F32 {
        return Err(msg(format!(
            "shape_and_sample_f32: expected F32 logits, got {:?}",
            logits.dtype()
        )));
    }
    if !want_probs && !want_ids {
        return Err(msg(
            "shape_and_sample_f32: at least one of want_probs or want_ids must be true".into(),
        ));
    }
    let anchor = logits.device();
    let (mask_rows, mask_words) = validate_masks(masks, row_mask_idx, rows, vocab, anchor)?;
    if i32::try_from(rows).is_err()
        || i32::try_from(vocab).is_err()
        || i32::try_from(mask_words).is_err()
        || !cuda_grid_fits([rows, 1, 1])
    {
        return Err(msg(format!(
            "shape_and_sample_f32: shape [{rows}, {vocab}] exceeds CUDA launch limits"
        )));
    }
    Ok(ShapeSamplePlan {
        rows,
        vocab,
        mask_rows,
        mask_words,
        want_probs,
        want_ids,
    })
}

/// Validated launch plan for [`verify_linear_f32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyLinearPlan {
    pub k_drafts: usize,
    pub vocab: usize,
    pub q_sparse_stride: usize,
    pub num_stops: usize,
    pub use_u_buf: bool,
}

/// Validate operands for [`verify_linear_f32`].
#[allow(clippy::too_many_arguments)]
pub fn check_verify_linear(
    p_probs: &Tensor,
    draft_ids: &Tensor,
    q_mode: Option<&Tensor>,
    q_dense: Option<&Tensor>,
    q_sparse_ids: Option<&Tensor>,
    q_sparse_probs: Option<&Tensor>,
    stop_ids: Option<&Tensor>,
    u_override: Option<&Tensor>,
) -> candle_core::Result<VerifyLinearPlan> {
    let (rows, vocab) = p_probs.dims2()?;
    if rows < 2 || vocab == 0 {
        return Err(msg(format!(
            "verify_linear_f32: p_probs must be [k_drafts + 1 >= 2, vocab >= 1], got [{rows}, {vocab}]"
        )));
    }
    if p_probs.dtype() != DType::F32 || !p_probs.is_contiguous() {
        return Err(msg(format!(
            "verify_linear_f32: p_probs must be contiguous F32, got {:?} contiguous={}",
            p_probs.dtype(),
            p_probs.is_contiguous()
        )));
    }
    let k_drafts = rows - 1;
    if draft_ids.dtype() != DType::U32 || draft_ids.dims() != [k_drafts] {
        return Err(msg(format!(
            "verify_linear_f32: draft_ids must be [{k_drafts}] U32, got {:?} {:?}",
            draft_ids.dtype(),
            draft_ids.dims()
        )));
    }
    let anchor = p_probs.device();
    check_same_device(anchor, &[("draft_ids", draft_ids)])?;

    if let Some(m) = q_mode {
        if m.dtype() != DType::U32 || m.dims() != [k_drafts] {
            return Err(msg(format!(
                "verify_linear_f32: q_mode must be [{k_drafts}] U32, got {:?} {:?}",
                m.dtype(),
                m.dims()
            )));
        }
        check_same_device(anchor, &[("q_mode", m)])?;
    }
    if let Some(qd) = q_dense {
        if qd.dtype() != DType::F32 || qd.dims() != [k_drafts, vocab] {
            return Err(msg(format!(
                "verify_linear_f32: q_dense must be [{k_drafts}, {vocab}] F32, got {:?} {:?}",
                qd.dtype(),
                qd.dims()
            )));
        }
        check_same_device(anchor, &[("q_dense", qd)])?;
    }
    let q_sparse_stride = match (q_sparse_ids, q_sparse_probs) {
        (Some(qi), Some(qp)) => {
            if qi.dtype() != DType::U32 || qp.dtype() != DType::F32 || qi.dims() != qp.dims() {
                return Err(msg(
                    "verify_linear_f32: q_sparse_ids (U32) and q_sparse_probs (F32) shapes must match".into(),
                ));
            }
            let (sr, stride) = qi.dims2()?;
            if sr != k_drafts || stride == 0 {
                return Err(msg(format!(
                    "verify_linear_f32: q_sparse shape [{sr}, {stride}] must be [{k_drafts}, stride>=1]"
                )));
            }
            check_same_device(anchor, &[("q_sparse_ids", qi), ("q_sparse_probs", qp)])?;
            stride
        }
        (None, None) => 0,
        _ => {
            return Err(msg(
                "verify_linear_f32: q_sparse_ids and q_sparse_probs must both be provided or both None".into(),
            ));
        }
    };
    let num_stops = match stop_ids {
        Some(s) => {
            if s.dtype() != DType::U32 || s.rank() != 1 {
                return Err(msg("verify_linear_f32: stop_ids must be 1D U32".into()));
            }
            check_same_device(anchor, &[("stop_ids", s)])?;
            s.elem_count()
        }
        None => 0,
    };
    let use_u_buf = match u_override {
        Some(u) => {
            let need = 2 * k_drafts + 1;
            if u.dtype() != DType::F32 || u.dims() != [need] {
                return Err(msg(format!(
                    "verify_linear_f32: u_override must be [{need}] F32, got {:?} {:?}",
                    u.dtype(),
                    u.dims()
                )));
            }
            check_same_device(anchor, &[("u_override", u)])?;
            true
        }
        None => false,
    };
    if i32::try_from(k_drafts).is_err()
        || i32::try_from(vocab).is_err()
        || i32::try_from(q_sparse_stride).is_err()
        || i32::try_from(num_stops).is_err()
    {
        return Err(msg(
            "verify_linear_f32: dimensions overflow launch limits".into()
        ));
    }
    Ok(VerifyLinearPlan {
        k_drafts,
        vocab,
        q_sparse_stride,
        num_stops,
        use_u_buf,
    })
}

/// Validated launch plan for [`verify_tree_f32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyTreePlan {
    pub rows: usize,
    pub vocab: usize,
    pub q_sparse_stride: usize,
    pub num_stops: usize,
    pub use_u_buf: bool,
}

/// Validate operands for [`verify_tree_f32`].
#[allow(clippy::too_many_arguments)]
pub fn check_verify_tree(
    p_probs: &Tensor,
    child_counts: &Tensor,
    child_offsets: &Tensor,
    children_flat: &Tensor,
    node_tokens: &Tensor,
    q_mode: Option<&Tensor>,
    q_dense_idx: Option<&Tensor>,
    q_dense: Option<&Tensor>,
    q_sparse_idx: Option<&Tensor>,
    q_sparse_ids: Option<&Tensor>,
    q_sparse_probs: Option<&Tensor>,
    stop_ids: Option<&Tensor>,
    u_override: Option<&Tensor>,
) -> candle_core::Result<VerifyTreePlan> {
    let (rows, vocab) = p_probs.dims2()?;
    if rows == 0 || rows > SPEC_MAX_TREE_ROWS || vocab == 0 {
        return Err(msg(format!(
            "verify_tree_f32: p_probs must be [1..={SPEC_MAX_TREE_ROWS}, vocab>=1], got [{rows}, {vocab}]"
        )));
    }
    if p_probs.dtype() != DType::F32 || !p_probs.is_contiguous() {
        return Err(msg(format!(
            "verify_tree_f32: p_probs must be contiguous F32, got {:?} contiguous={}",
            p_probs.dtype(),
            p_probs.is_contiguous()
        )));
    }
    let anchor = p_probs.device();
    for (name, t, len) in [
        ("child_counts", child_counts, rows),
        ("child_offsets", child_offsets, rows),
        ("node_tokens", node_tokens, rows),
    ] {
        if t.dtype() != DType::U32 || t.dims() != [len] {
            return Err(msg(format!(
                "verify_tree_f32: `{name}` must be [{len}] U32, got {:?} {:?}",
                t.dtype(),
                t.dims()
            )));
        }
        check_same_device(anchor, &[(name, t)])?;
    }
    if children_flat.dtype() != DType::U32 || children_flat.rank() != 1 {
        return Err(msg("verify_tree_f32: children_flat must be 1D U32".into()));
    }
    check_same_device(anchor, &[("children_flat", children_flat)])?;

    for (name, opt) in [
        ("q_mode", q_mode),
        ("q_dense_idx", q_dense_idx),
        ("q_sparse_idx", q_sparse_idx),
    ] {
        if let Some(t) = opt {
            if t.dtype() != DType::U32 || t.dims() != [rows] {
                return Err(msg(format!(
                    "verify_tree_f32: `{name}` must be [{rows}] U32, got {:?} {:?}",
                    t.dtype(),
                    t.dims()
                )));
            }
            check_same_device(anchor, &[(name, t)])?;
        }
    }
    if let Some(qd) = q_dense {
        if qd.dtype() != DType::F32 || qd.rank() != 2 || qd.dim(1)? != vocab {
            return Err(msg(format!(
                "verify_tree_f32: q_dense must be [_, {vocab}] F32, got {:?} {:?}",
                qd.dtype(),
                qd.dims()
            )));
        }
        check_same_device(anchor, &[("q_dense", qd)])?;
    }
    let q_sparse_stride = match (q_sparse_ids, q_sparse_probs) {
        (Some(qi), Some(qp)) => {
            if qi.dtype() != DType::U32 || qp.dtype() != DType::F32 || qi.dims() != qp.dims() {
                return Err(msg(
                    "verify_tree_f32: q_sparse_ids (U32) and q_sparse_probs (F32) shapes must match".into(),
                ));
            }
            let (sr, stride) = qi.dims2()?;
            if sr == 0 || stride == 0 {
                return Err(msg(
                    "verify_tree_f32: q_sparse tensors must be non-empty".into()
                ));
            }
            check_same_device(anchor, &[("q_sparse_ids", qi), ("q_sparse_probs", qp)])?;
            stride
        }
        (None, None) => 0,
        _ => {
            return Err(msg(
                "verify_tree_f32: q_sparse_ids and q_sparse_probs must both be provided or both None".into(),
            ));
        }
    };
    let num_stops = match stop_ids {
        Some(s) => {
            if s.dtype() != DType::U32 || s.rank() != 1 {
                return Err(msg("verify_tree_f32: stop_ids must be 1D U32".into()));
            }
            check_same_device(anchor, &[("stop_ids", s)])?;
            s.elem_count()
        }
        None => 0,
    };
    let use_u_buf = match u_override {
        Some(u) => {
            if u.dtype() != DType::F32 || u.dims() != [rows] {
                return Err(msg(format!(
                    "verify_tree_f32: u_override must be [{rows}] F32, got {:?} {:?}",
                    u.dtype(),
                    u.dims()
                )));
            }
            check_same_device(anchor, &[("u_override", u)])?;
            true
        }
        None => false,
    };
    Ok(VerifyTreePlan {
        rows,
        vocab,
        q_sparse_stride,
        num_stops,
        use_u_buf,
    })
}

// ---------------------------------------------------------------------------------------------
// Dispatchers
// ---------------------------------------------------------------------------------------------

/// Whether [`SPECULATIVE_VERIFY_KERNELS_SRC`] compiles and loads on `device`.
pub fn available(device: &Device) -> Result<(), String> {
    match device {
        Device::Cpu => Ok(()),
        #[cfg(feature = "cuda")]
        Device::Cuda(dev) => SPECULATIVE_VERIFY_KERNELS_SRC
            .compiled(dev)
            .map(|_| ())
            .map_err(|e| e.to_string()),
        other => Err(format!(
            "speculative_verify_kernels: no kernel for {other:?}"
        )),
    }
}

/// Apply packed `u32` constraint bitmasks, CTRL repetition penalty, and presence penalty to
/// `in_logits: [rows, vocab]` F32, returning a newly allocated `[rows, vocab]` F32 tensor on the
/// same CUDA device.
#[allow(clippy::too_many_arguments)]
pub fn prepare_masked_penalized_f32(
    in_logits: &Tensor,
    masks: Option<&Tensor>,
    row_mask_idx: Option<&Tensor>,
    pres_bitset: Option<&Tensor>,
    extra_pres_ids: Option<&Tensor>,
    extra_pres_offsets: Option<&Tensor>,
    pres_penalty: f32,
    rep_ids: Option<&Tensor>,
    rep_offsets: Option<&Tensor>,
    rep_penalty: f32,
) -> candle_core::Result<Tensor> {
    let plan = check_mask_prepare(
        in_logits,
        masks,
        row_mask_idx,
        pres_bitset,
        extra_pres_ids,
        extra_pres_offsets,
        pres_penalty,
        rep_ids,
        rep_offsets,
        rep_penalty,
    )?;
    match in_logits.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda_impl::prepare_masked_penalized_f32(
            in_logits,
            masks,
            row_mask_idx,
            pres_bitset,
            extra_pres_ids,
            extra_pres_offsets,
            pres_penalty,
            rep_ids,
            rep_offsets,
            rep_penalty,
            plan,
        ),
        other => Err(msg(format!(
            "prepare_masked_penalized_f32: expected CUDA device, got {other:?} (plan={plan:?})"
        ))),
    }
}

/// Shape `[rows, vocab]` F32 logits on CUDA with packed `u32` constraint masks, `inv_t`, `top_k`,
/// and `top_p`, optionally outputting normalized target probabilities `[rows, vocab]` F32 and/or
/// sampled token IDs `[rows]` U32.
#[allow(clippy::too_many_arguments)]
pub fn shape_and_sample_f32(
    logits: &Tensor,
    masks: Option<&Tensor>,
    row_mask_idx: Option<&Tensor>,
    inv_t: f32,
    top_k: u32,
    top_p: f32,
    rng_state: u64,
    u_override: f32,
    want_probs: bool,
    want_ids: bool,
) -> candle_core::Result<(Option<Tensor>, Option<Tensor>)> {
    let plan = check_shape_and_sample(logits, masks, row_mask_idx, want_probs, want_ids)?;
    match logits.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda_impl::shape_and_sample_f32(
            logits,
            masks,
            row_mask_idx,
            inv_t,
            top_k,
            top_p,
            rng_state,
            u_override,
            plan,
        ),
        other => {
            let _ = (inv_t, top_k, top_p, rng_state, u_override);
            Err(msg(format!(
                "shape_and_sample_f32: expected CUDA device, got {other:?} (plan={plan:?})"
            )))
        }
    }
}

/// Run exact Leviathan/Chen linear speculative verification in place over `p_probs: [k+1, vocab]`
/// F32 on CUDA, returning a `[k+3]` U32 tensor `[accepted, committed_len, committed...]`.
#[allow(clippy::too_many_arguments)]
pub fn verify_linear_f32(
    p_probs: &Tensor,
    draft_ids: &Tensor,
    q_mode: Option<&Tensor>,
    q_dense: Option<&Tensor>,
    q_sparse_ids: Option<&Tensor>,
    q_sparse_probs: Option<&Tensor>,
    stop_ids: Option<&Tensor>,
    rng_state: u64,
    u_override: Option<&Tensor>,
) -> candle_core::Result<Tensor> {
    let plan = check_verify_linear(
        p_probs,
        draft_ids,
        q_mode,
        q_dense,
        q_sparse_ids,
        q_sparse_probs,
        stop_ids,
        u_override,
    )?;
    match p_probs.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda_impl::verify_linear_f32(
            p_probs,
            draft_ids,
            q_mode,
            q_dense,
            q_sparse_ids,
            q_sparse_probs,
            stop_ids,
            rng_state,
            u_override,
            plan,
        ),
        other => {
            let _ = rng_state;
            Err(msg(format!(
                "verify_linear_f32: expected CUDA device, got {other:?} (plan={plan:?})"
            )))
        }
    }
}

/// Run exact SpecInfer recursive rejection-sampling tree verification in place over `p_probs` on
/// CUDA, returning `[3 + 2 * rows]` U32 `[accepted, plen, clen, path..., committed...]`.
#[allow(clippy::too_many_arguments)]
pub fn verify_tree_f32(
    p_probs: &Tensor,
    child_counts: &Tensor,
    child_offsets: &Tensor,
    children_flat: &Tensor,
    node_tokens: &Tensor,
    q_mode: Option<&Tensor>,
    q_dense_idx: Option<&Tensor>,
    q_dense: Option<&Tensor>,
    q_sparse_idx: Option<&Tensor>,
    q_sparse_ids: Option<&Tensor>,
    q_sparse_probs: Option<&Tensor>,
    stop_ids: Option<&Tensor>,
    rng_state: u64,
    u_override: Option<&Tensor>,
) -> candle_core::Result<Tensor> {
    let plan = check_verify_tree(
        p_probs,
        child_counts,
        child_offsets,
        children_flat,
        node_tokens,
        q_mode,
        q_dense_idx,
        q_dense,
        q_sparse_idx,
        q_sparse_ids,
        q_sparse_probs,
        stop_ids,
        u_override,
    )?;
    match p_probs.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda_impl::verify_tree_f32(
            p_probs,
            child_counts,
            child_offsets,
            children_flat,
            node_tokens,
            q_mode,
            q_dense_idx,
            q_dense,
            q_sparse_idx,
            q_sparse_ids,
            q_sparse_probs,
            stop_ids,
            rng_state,
            u_override,
            plan,
        ),
        other => {
            let _ = rng_state;
            Err(msg(format!(
                "verify_tree_f32: expected CUDA device, got {other:?} (plan={plan:?})"
            )))
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use candle_core::backend::BackendDevice;
    use candle_core::cuda_backend::cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
    use candle_core::op::BackpropOp;
    use candle_core::{CudaStorage, Storage};

    fn drv(e: impl std::fmt::Debug) -> candle_core::Error {
        candle_core::Error::Cuda(format!("speculative_verify kernel: {e:?}").into())
    }

    fn function(
        dev: &candle_core::CudaDevice,
        name: &str,
    ) -> candle_core::Result<candle_core::cuda_backend::cudarc::driver::CudaFunction> {
        let module = SPECULATIVE_VERIFY_KERNELS_SRC
            .compiled(dev)
            .map_err(|e| msg(e.to_string()))?;
        module.function(name).map_err(|e| msg(e.to_string()))
    }

    fn cuda_storage(storage: &Storage) -> candle_core::Result<&CudaStorage> {
        match storage {
            Storage::Cuda(c) => Ok(c),
            _ => Err(msg(
                "speculative_verify_kernels: expected a CUDA tensor".into()
            )),
        }
    }

    macro_rules! opt_slice_arg {
        ($b:expr, $dev:expr, $opt:expr, $ty:ty, $guard:ident, $slice:ident, $null:ident) => {
            let $guard;
            let $slice;
            let $null = 0u64;
            match $opt.filter(|t| t.elem_count() > 0) {
                Some(t) => {
                    let (g, l) = t.storage_and_layout();
                    $guard = g;
                    let c = cuda_storage(&$guard)?;
                    if !c.device.same_device($dev) {
                        return Err(msg(
                            "speculative_verify_kernels: operands on different devices".into(),
                        ));
                    }
                    $slice = c.as_cuda_slice::<$ty>()?.slice(l.start_offset()..);
                    $b.arg(&$slice);
                }
                None => {
                    $b.arg(&$null);
                }
            }
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_masked_penalized_f32(
        in_logits: &Tensor,
        masks: Option<&Tensor>,
        row_mask_idx: Option<&Tensor>,
        pres_bitset: Option<&Tensor>,
        extra_pres_ids: Option<&Tensor>,
        extra_pres_offsets: Option<&Tensor>,
        pres_penalty: f32,
        rep_ids: Option<&Tensor>,
        rep_offsets: Option<&Tensor>,
        rep_penalty: f32,
        plan: MaskPreparePlan,
    ) -> candle_core::Result<Tensor> {
        let in_logits = in_logits.contiguous()?;
        let masks_c = masks.map(Tensor::contiguous).transpose()?;
        let rmi_c = row_mask_idx.map(Tensor::contiguous).transpose()?;
        let pb_c = pres_bitset.map(Tensor::contiguous).transpose()?;
        let epi_c = extra_pres_ids.map(Tensor::contiguous).transpose()?;
        let epo_c = extra_pres_offsets.map(Tensor::contiguous).transpose()?;
        let ri_c = rep_ids.map(Tensor::contiguous).transpose()?;
        let ro_c = rep_offsets.map(Tensor::contiguous).transpose()?;

        let (is, il) = in_logits.storage_and_layout();
        let ic = cuda_storage(&is)?;
        let dev = ic.device.clone();
        let in_slice = ic.as_cuda_slice::<f32>()?.slice(il.start_offset()..);

        let total = plan.rows * plan.vocab;
        // SAFETY: `spec_prepare_masked_f32` writes all `[rows, vocab]` entries.
        let mut out = unsafe { dev.alloc::<f32>(total) }?;
        let stream = dev.cuda_stream();

        let (rows_u32, vocab_u32, mask_words_u32, pres_words_u32) = (
            plan.rows as u32,
            plan.vocab as u32,
            plan.mask_words as u32,
            plan.pres_words as u32,
        );
        let grid_x = plan.vocab.div_ceil(PREPARE_THREADS).max(1) as u32;
        let prep_cfg = LaunchConfig {
            grid_dim: (grid_x, rows_u32, 1),
            block_dim: (PREPARE_THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let apply_pres_inline = u32::from(plan.has_pres && !plan.has_rep);
        {
            let f = function(&dev, "spec_prepare_masked_f32")?;
            let mut b = stream.launch_builder(&f);
            b.arg(&in_slice).arg(&rows_u32).arg(&vocab_u32);
            opt_slice_arg!(b, &dev, masks_c.as_ref(), u32, gm, sm, nm);
            b.arg(&mask_words_u32);
            opt_slice_arg!(b, &dev, rmi_c.as_ref(), u32, grm, srm, nrm);
            opt_slice_arg!(b, &dev, pb_c.as_ref(), u32, gp, sp, np);
            b.arg(&pres_words_u32);
            opt_slice_arg!(b, &dev, epi_c.as_ref(), u32, gepi, sepi, nepi);
            opt_slice_arg!(b, &dev, epo_c.as_ref(), u32, gepo, sepo, nepo);
            b.arg(&pres_penalty).arg(&apply_pres_inline).arg(&mut out);
            // SAFETY: arguments match `spec_prepare_masked_f32` in `speculative_verify_kernels.cu`.
            unsafe { b.launch(prep_cfg) }.map_err(drv)?;
        }

        if plan.has_rep {
            let f = function(&dev, "spec_apply_rep_penalty_f32")?;
            let rep_cfg = LaunchConfig {
                grid_dim: (rows_u32, 1, 1),
                block_dim: (PREPARE_THREADS as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut b = stream.launch_builder(&f);
            b.arg(&mut out).arg(&rows_u32).arg(&vocab_u32);
            opt_slice_arg!(b, &dev, ri_c.as_ref(), u32, gri, sri, nri);
            opt_slice_arg!(b, &dev, ro_c.as_ref(), u32, gro, sro, nro);
            b.arg(&rep_penalty);
            // SAFETY: arguments match `spec_apply_rep_penalty_f32` in `speculative_verify_kernels.cu`.
            unsafe { b.launch(rep_cfg) }.map_err(drv)?;

            if plan.has_pres {
                let fp = function(&dev, "spec_apply_pres_penalty_f32")?;
                let mut bp = stream.launch_builder(&fp);
                bp.arg(&mut out).arg(&rows_u32).arg(&vocab_u32);
                opt_slice_arg!(bp, &dev, pb_c.as_ref(), u32, gpb, spb, npb);
                bp.arg(&pres_words_u32);
                opt_slice_arg!(bp, &dev, epi_c.as_ref(), u32, gepi2, sepi2, nepi2);
                opt_slice_arg!(bp, &dev, epo_c.as_ref(), u32, gepo2, sepo2, nepo2);
                bp.arg(&pres_penalty);
                // SAFETY: arguments match `spec_apply_pres_penalty_f32`.
                unsafe { bp.launch(prep_cfg) }.map_err(drv)?;
            }
        }

        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev)),
            Shape::from((plan.rows, plan.vocab)),
            BackpropOp::none(),
            false,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn shape_and_sample_f32(
        logits: &Tensor,
        masks: Option<&Tensor>,
        row_mask_idx: Option<&Tensor>,
        inv_t: f32,
        top_k: u32,
        top_p: f32,
        rng_state: u64,
        u_override: f32,
        plan: ShapeSamplePlan,
    ) -> candle_core::Result<(Option<Tensor>, Option<Tensor>)> {
        let logits = logits.contiguous()?;
        let masks_c = masks.map(Tensor::contiguous).transpose()?;
        let rmi_c = row_mask_idx.map(Tensor::contiguous).transpose()?;

        let (ls, ll) = logits.storage_and_layout();
        let lc = cuda_storage(&ls)?;
        let dev = lc.device.clone();
        let l_slice = lc.as_cuda_slice::<f32>()?.slice(ll.start_offset()..);
        let stream = dev.cuda_stream();

        let mut probs_slice = if plan.want_probs {
            // SAFETY: kernel writes every `[rows, vocab]` entry when `probs_out` is non-null.
            Some(unsafe { dev.alloc::<f32>(plan.rows * plan.vocab) }?)
        } else {
            None
        };
        let mut ids_slice = if plan.want_ids {
            // SAFETY: kernel thread 0 of each row writes `ids_out[row]`.
            Some(unsafe { dev.alloc::<u32>(plan.rows) }?)
        } else {
            None
        };

        let f = function(&dev, "spec_shape_and_sample_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (plan.rows as u32, 1, 1),
            block_dim: (REDUCE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let (vocab_u32, mask_words_u32) = (plan.vocab as u32, plan.mask_words as u32);
        let null_p = 0u64;
        let null_i = 0u64;
        {
            let mut b = stream.launch_builder(&f);
            b.arg(&l_slice).arg(&vocab_u32);
            opt_slice_arg!(b, &dev, masks_c.as_ref(), u32, gm, sm, nm);
            b.arg(&mask_words_u32);
            opt_slice_arg!(b, &dev, rmi_c.as_ref(), u32, grm, srm, nrm);
            b.arg(&inv_t)
                .arg(&top_k)
                .arg(&top_p)
                .arg(&rng_state)
                .arg(&u_override);
            match probs_slice.as_mut() {
                Some(p) => {
                    b.arg(p);
                }
                None => {
                    b.arg(&null_p);
                }
            }
            match ids_slice.as_mut() {
                Some(id) => {
                    b.arg(id);
                }
                None => {
                    b.arg(&null_i);
                }
            }
            // SAFETY: arguments match `spec_shape_and_sample_f32` in `speculative_verify_kernels.cu`.
            unsafe { b.launch(cfg) }.map_err(drv)?;
        }

        let probs_t = probs_slice.map(|p| {
            Tensor::from_storage(
                Storage::Cuda(CudaStorage::wrap_cuda_slice(p, dev.clone())),
                Shape::from((plan.rows, plan.vocab)),
                BackpropOp::none(),
                false,
            )
        });
        let ids_t = ids_slice.map(|id| {
            Tensor::from_storage(
                Storage::Cuda(CudaStorage::wrap_cuda_slice(id, dev)),
                Shape::from(plan.rows),
                BackpropOp::none(),
                false,
            )
        });
        Ok((probs_t, ids_t))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_linear_f32(
        p_probs: &Tensor,
        draft_ids: &Tensor,
        q_mode: Option<&Tensor>,
        q_dense: Option<&Tensor>,
        q_sparse_ids: Option<&Tensor>,
        q_sparse_probs: Option<&Tensor>,
        stop_ids: Option<&Tensor>,
        rng_state: u64,
        u_override: Option<&Tensor>,
        plan: VerifyLinearPlan,
    ) -> candle_core::Result<Tensor> {
        let draft_c = draft_ids.contiguous()?;
        let qm_c = q_mode.map(Tensor::contiguous).transpose()?;
        let qd_c = q_dense.map(Tensor::contiguous).transpose()?;
        let qsi_c = q_sparse_ids.map(Tensor::contiguous).transpose()?;
        let qsp_c = q_sparse_probs.map(Tensor::contiguous).transpose()?;
        let st_c = stop_ids.map(Tensor::contiguous).transpose()?;
        let u_c = u_override.map(Tensor::contiguous).transpose()?;

        let dev = p_probs.device().as_cuda_device()?.clone();
        let out_len = plan.k_drafts + 3;
        // SAFETY: `spec_verify_linear_f32` writes `out[0..2]` and `out[2..2 + out_len]`.
        let mut out = unsafe { dev.alloc::<u32>(out_len) }?;
        let stream = dev.cuda_stream();
        let f = function(&dev, "spec_verify_linear_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (REDUCE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let (k_u32, vocab_u32, stride_u32, stops_u32, use_u_u32) = (
            plan.k_drafts as u32,
            plan.vocab as u32,
            plan.q_sparse_stride as u32,
            plan.num_stops as u32,
            u32::from(plan.use_u_buf),
        );
        {
            let (ps, pl) = p_probs.storage_and_layout();
            let Storage::Cuda(pc) = &*ps else {
                return Err(msg("verify_linear_f32: p_probs must be on CUDA".into()));
            };
            let p_ptr: u64 = {
                let s = pc.as_cuda_slice::<f32>()?;
                s.device_ptr(&stream).0 + (pl.start_offset() * 4) as u64
            };
            let (ds, dl) = draft_c.storage_and_layout();
            let d_slice = cuda_storage(&ds)?
                .as_cuda_slice::<u32>()?
                .slice(dl.start_offset()..);

            let mut b = stream.launch_builder(&f);
            b.arg(&p_ptr).arg(&k_u32).arg(&vocab_u32).arg(&d_slice);
            opt_slice_arg!(b, &dev, qm_c.as_ref(), u32, gqm, sqm, nqm);
            opt_slice_arg!(b, &dev, qd_c.as_ref(), f32, gqd, sqd, nqd);
            opt_slice_arg!(b, &dev, qsi_c.as_ref(), u32, gqsi, sqsi, nqsi);
            opt_slice_arg!(b, &dev, qsp_c.as_ref(), f32, gqsp, sqsp, nqsp);
            b.arg(&stride_u32);
            opt_slice_arg!(b, &dev, st_c.as_ref(), u32, gst, sst, nst);
            b.arg(&stops_u32).arg(&rng_state);
            opt_slice_arg!(b, &dev, u_c.as_ref(), f32, gu, su, nu);
            b.arg(&use_u_u32).arg(&mut out);
            // SAFETY: arguments match `spec_verify_linear_f32` in `speculative_verify_kernels.cu`.
            unsafe { b.launch(cfg) }.map_err(drv)?;
        }
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev)),
            Shape::from(out_len),
            BackpropOp::none(),
            false,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_tree_f32(
        p_probs: &Tensor,
        child_counts: &Tensor,
        child_offsets: &Tensor,
        children_flat: &Tensor,
        node_tokens: &Tensor,
        q_mode: Option<&Tensor>,
        q_dense_idx: Option<&Tensor>,
        q_dense: Option<&Tensor>,
        q_sparse_idx: Option<&Tensor>,
        q_sparse_ids: Option<&Tensor>,
        q_sparse_probs: Option<&Tensor>,
        stop_ids: Option<&Tensor>,
        rng_state: u64,
        u_override: Option<&Tensor>,
        plan: VerifyTreePlan,
    ) -> candle_core::Result<Tensor> {
        let cc_c = child_counts.contiguous()?;
        let co_c = child_offsets.contiguous()?;
        let cf_c = children_flat.contiguous()?;
        let nt_c = node_tokens.contiguous()?;
        let qm_c = q_mode.map(Tensor::contiguous).transpose()?;
        let qdi_c = q_dense_idx.map(Tensor::contiguous).transpose()?;
        let qd_c = q_dense.map(Tensor::contiguous).transpose()?;
        let qsi_idx_c = q_sparse_idx.map(Tensor::contiguous).transpose()?;
        let qsi_c = q_sparse_ids.map(Tensor::contiguous).transpose()?;
        let qsp_c = q_sparse_probs.map(Tensor::contiguous).transpose()?;
        let st_c = stop_ids.map(Tensor::contiguous).transpose()?;
        let u_c = u_override.map(Tensor::contiguous).transpose()?;

        let dev = p_probs.device().as_cuda_device()?.clone();
        // SAFETY: `res_scratch` is overwritten per rejection inside the block before reads.
        let mut res_scratch = unsafe { dev.alloc::<f32>(plan.vocab) }?;
        let out_len = 3 + 2 * plan.rows;
        // SAFETY: `spec_verify_tree_f32` writes `out[0..3]`, `out[3..3+plen]`, `out[3+rows..3+rows+clen]`.
        let mut out = unsafe { dev.alloc::<u32>(out_len) }?;
        let stream = dev.cuda_stream();
        let f = function(&dev, "spec_verify_tree_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (REDUCE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let (rows_u32, vocab_u32, stride_u32, stops_u32, use_u_u32) = (
            plan.rows as u32,
            plan.vocab as u32,
            plan.q_sparse_stride as u32,
            plan.num_stops as u32,
            u32::from(plan.use_u_buf),
        );
        {
            let (ps, pl) = p_probs.storage_and_layout();
            let Storage::Cuda(pc) = &*ps else {
                return Err(msg("verify_tree_f32: p_probs must be on CUDA".into()));
            };
            let p_ptr: u64 = {
                let s = pc.as_cuda_slice::<f32>()?;
                s.device_ptr(&stream).0 + (pl.start_offset() * 4) as u64
            };

            let (ccs, ccl) = cc_c.storage_and_layout();
            let cc_slice = cuda_storage(&ccs)?
                .as_cuda_slice::<u32>()?
                .slice(ccl.start_offset()..);
            let (cos, col) = co_c.storage_and_layout();
            let co_slice = cuda_storage(&cos)?
                .as_cuda_slice::<u32>()?
                .slice(col.start_offset()..);
            let (nts, ntl) = nt_c.storage_and_layout();
            let nt_slice = cuda_storage(&nts)?
                .as_cuda_slice::<u32>()?
                .slice(ntl.start_offset()..);

            let mut b = stream.launch_builder(&f);
            b.arg(&p_ptr)
                .arg(&mut res_scratch)
                .arg(&rows_u32)
                .arg(&vocab_u32)
                .arg(&cc_slice)
                .arg(&co_slice);
            opt_slice_arg!(b, &dev, Some(&cf_c), u32, gcf, scf, ncf);
            b.arg(&nt_slice);
            opt_slice_arg!(b, &dev, qm_c.as_ref(), u32, gqm, sqm, nqm);
            opt_slice_arg!(b, &dev, qdi_c.as_ref(), u32, gqdi, sqdi, nqdi);
            opt_slice_arg!(b, &dev, qd_c.as_ref(), f32, gqd, sqd, nqd);
            opt_slice_arg!(b, &dev, qsi_idx_c.as_ref(), u32, gqsidx, sqsidx, nqsidx);
            opt_slice_arg!(b, &dev, qsi_c.as_ref(), u32, gqsi, sqsi, nqsi);
            opt_slice_arg!(b, &dev, qsp_c.as_ref(), f32, gqsp, sqsp, nqsp);
            b.arg(&stride_u32);
            opt_slice_arg!(b, &dev, st_c.as_ref(), u32, gst, sst, nst);
            b.arg(&stops_u32).arg(&rng_state);
            opt_slice_arg!(b, &dev, u_c.as_ref(), f32, gu, su, nu);
            b.arg(&use_u_u32).arg(&mut out);
            // SAFETY: arguments match `spec_verify_tree_f32` in `speculative_verify_kernels.cu`.
            unsafe { b.launch(cfg) }.map_err(drv)?;
        }
        drop(res_scratch);
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev)),
            Shape::from(out_len),
            BackpropOp::none(),
            false,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_source_is_registered_and_plans_validate() {
        assert!(crate::NVRTC_SOURCES.contains(&SPECULATIVE_VERIFY_KERNELS_SRC));

        let logits = Tensor::zeros((3, 128), DType::F32, &Device::Cpu).unwrap();
        let masks = Tensor::zeros((3, 4), DType::U32, &Device::Cpu).unwrap();
        let rmi = Tensor::from_vec(vec![0u32, 1, SPEC_NO_INDEX], 3, &Device::Cpu).unwrap();
        let pres = Tensor::zeros(4, DType::U32, &Device::Cpu).unwrap();
        let rep_ids = Tensor::from_vec(vec![1u32, 5, 9], 3, &Device::Cpu).unwrap();
        let rep_offs = Tensor::from_vec(vec![0u32, 1, 2, 3], 4, &Device::Cpu).unwrap();

        let p = check_mask_prepare(
            &logits,
            Some(&masks),
            Some(&rmi),
            Some(&pres),
            None,
            None,
            0.5,
            Some(&rep_ids),
            Some(&rep_offs),
            1.2,
        )
        .unwrap();
        assert_eq!(p.rows, 3);
        assert_eq!(p.vocab, 128);
        assert_eq!(p.mask_words, 4);
        assert!(p.has_rep);
        assert!(p.has_pres);

        // Broadcast single mask across multiple rows requires row_mask_idx.
        let one_mask = Tensor::zeros(4, DType::U32, &Device::Cpu).unwrap();
        assert!(check_mask_prepare(
            &logits,
            Some(&one_mask),
            None,
            None,
            None,
            None,
            0.0,
            None,
            None,
            1.0
        )
        .is_err());
        assert!(check_mask_prepare(
            &logits,
            Some(&one_mask),
            Some(&rmi),
            None,
            None,
            None,
            0.0,
            None,
            None,
            1.0
        )
        .is_ok());

        // Short mask width is rejected.
        let short_mask = Tensor::zeros((3, 3), DType::U32, &Device::Cpu).unwrap();
        assert!(check_shape_and_sample(&logits, Some(&short_mask), None, true, true).is_err());
        assert!(check_shape_and_sample(&logits, Some(&masks), Some(&rmi), false, false).is_err());

        // Vocab above SPEC_MAX_VOCAB is rejected.
        let huge = Tensor::zeros((1, SPEC_MAX_VOCAB + 1), DType::F32, &Device::Cpu).unwrap();
        assert!(check_shape_and_sample(&huge, None, None, false, true).is_err());

        // Linear verify plan checks.
        let p_probs = Tensor::zeros((4, 16), DType::F32, &Device::Cpu).unwrap();
        let draft_ids = Tensor::zeros(3, DType::U32, &Device::Cpu).unwrap();
        let vp =
            check_verify_linear(&p_probs, &draft_ids, None, None, None, None, None, None).unwrap();
        assert_eq!(vp.k_drafts, 3);
        assert_eq!(vp.vocab, 16);
        let bad_u = Tensor::zeros(6, DType::F32, &Device::Cpu).unwrap();
        assert!(check_verify_linear(
            &p_probs,
            &draft_ids,
            None,
            None,
            None,
            None,
            None,
            Some(&bad_u)
        )
        .is_err());
        let good_u = Tensor::zeros(7, DType::F32, &Device::Cpu).unwrap();
        assert!(
            check_verify_linear(
                &p_probs,
                &draft_ids,
                None,
                None,
                None,
                None,
                None,
                Some(&good_u)
            )
            .unwrap()
            .use_u_buf
        );

        // Tree verify plan checks.
        let tree_probs = Tensor::zeros((5, 16), DType::F32, &Device::Cpu).unwrap();
        let u5 = Tensor::zeros(5, DType::U32, &Device::Cpu).unwrap();
        let cf = Tensor::zeros(4, DType::U32, &Device::Cpu).unwrap();
        assert!(check_verify_tree(
            &tree_probs,
            &u5,
            &u5,
            &cf,
            &u5,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .is_ok());
        let too_many_rows =
            Tensor::zeros((SPEC_MAX_TREE_ROWS + 1, 16), DType::F32, &Device::Cpu).unwrap();
        let ut = Tensor::zeros(SPEC_MAX_TREE_ROWS + 1, DType::U32, &Device::Cpu).unwrap();
        assert!(check_verify_tree(
            &too_many_rows,
            &ut,
            &ut,
            &cf,
            &ut,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .is_err());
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
    fn cuda_speculative_verify_kernels_compile_without_local_memory() {
        let Some(dev) = cuda_dev() else { return };
        let Device::Cuda(cdev) = &dev else { return };
        let cap = device_compute_cap(cdev).unwrap();
        let arch = nvrtc_arch_for(cap);
        let opts = CompileOptions {
            arch,
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(SPECULATIVE_VERIFY_KERNELS_SRC.src, opts).unwrap();
        let ptx_src = ptx.to_src();
        let entries = ptx_entry_points(&ptx_src);
        for expected in [
            "spec_prepare_masked_f32",
            "spec_apply_rep_penalty_f32",
            "spec_apply_pres_penalty_f32",
            "spec_shape_and_sample_f32",
            "spec_verify_linear_f32",
            "spec_verify_tree_f32",
        ] {
            assert!(
                entries.iter().any(|e| e == expected),
                "missing kernel `{expected}` in {entries:?}"
            );
        }
        assert!(
            !ptx_src.contains(".local "),
            "unexpected per-thread local memory in speculative_verify_kernels PTX"
        );
        available(&dev).unwrap();
    }

    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_speculative_verify_kernels_execute_mask_penalties_and_verify() {
        let Some(dev) = cuda_dev() else { return };
        // Verify end-to-end mask + repetition + presence + sampling + linear/tree verify on CUDA.
        let logits = Tensor::from_vec(
            vec![
                1.0f32, 3.0, 2.0, -1.0, // row 0
                2.0f32, 1.0, 4.0, 0.5, // row 1
                0.0f32, 0.0, 5.0, 1.0, // row 2
            ],
            (3, 4),
            &dev,
        )
        .unwrap();
        // Mask allows {1,2} on row 0 (0b0110), {0,2} on row 1 (0b0101), {2,3} on row 2 (0b1100).
        let masks = Tensor::from_vec(vec![0b0110u32, 0b0101, 0b1100], (3, 1), &dev).unwrap();
        let pres = Tensor::from_vec(vec![1u32 << 2], 1, &dev).unwrap();
        let prepared = prepare_masked_penalized_f32(
            &logits,
            Some(&masks),
            None,
            Some(&pres),
            None,
            None,
            1.5,
            None,
            None,
            1.0,
        )
        .unwrap();
        let (probs_opt, ids_opt) = shape_and_sample_f32(
            &prepared,
            Some(&masks),
            None,
            2.0,
            2,
            0.95,
            7,
            -1.0,
            true,
            true,
        )
        .unwrap();
        let probs = probs_opt.unwrap();
        let ids = ids_opt.unwrap().to_vec1::<u32>().unwrap();
        assert_eq!(ids.len(), 3);
        let drafts = Tensor::from_vec(vec![1u32, 2u32], 2, &dev).unwrap();
        let out = verify_linear_f32(&probs, &drafts, None, None, None, None, None, 11, None)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert!(out[0] <= 2);
        assert!((out[1] as usize) >= 1 && (out[1] as usize) <= 3);
    }
}
