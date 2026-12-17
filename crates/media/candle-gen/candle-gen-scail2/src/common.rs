//! Shared tensor helpers (linear loaders, f32-island norms, scaled-dot-product attention) used by the
//! CLIP visual tower ([`crate::clip`]) and the DiT ([`crate::model`]). These mirror the conventions in
//! `candle-gen-wan`'s transformer (which keeps them `pub(crate)`): norms + softmax upcast to f32.

use candle_gen::candle_core::{DType, Result, Tensor, D};
use candle_gen::candle_nn::ops::softmax_last_dim;
use candle_gen::candle_nn::{Linear, VarBuilder};
use candle_gen::quant::QLinear;

/// A biased `[out, in]` Linear (`nn.Linear`) loaded by dotted name under `vb`.
pub(crate) fn linear(in_c: usize, out_c: usize, vb: VarBuilder) -> Result<Linear> {
    Ok(Linear::new(
        vb.get((out_c, in_c), "weight")?,
        Some(vb.get(out_c, "bias")?),
    ))
}

/// A SCAIL2 block projection.  Hosted Q4/Q8 tiers replace only this surface with MLX-affine
/// `{weight, scales, biases}` triples; all other SCAIL2 linears stay dense.  `QLinear` reads the
/// triple directly on CPU and installs the resident GGML form, never materializing a dense base.
pub(crate) fn packed_linear(
    in_c: usize,
    out_c: usize,
    vb: &VarBuilder,
    base: &str,
) -> Result<QLinear> {
    QLinear::linear_detect(in_c, out_c, vb, base, true)
}

/// A `Conv3d`/`Conv2d` patch embed with `kernel == stride` read as a `[out, in·∏kernel]` dense Linear
/// (the non-overlapping conv is a patchify + linear; the patchify feature order matches the conv
/// weight flatten order). `kernel` = the spatial kernel dims (e.g. `[1, 2, 2]` or `[14, 14]`).
pub(crate) fn conv_as_linear(
    out_c: usize,
    in_c: usize,
    kernel: &[usize],
    weight_name: &str,
    bias_name: Option<&str>,
    vb: &VarBuilder,
) -> Result<Linear> {
    let kernel_numel: usize = kernel.iter().product();
    let infeat = in_c * kernel_numel;
    // The raw conv weight is `[out, in, k...]`; flatten the kernel dims into `in`.
    let mut shape = vec![out_c, in_c];
    shape.extend_from_slice(kernel);
    let w = vb.get(shape, weight_name)?.reshape((out_c, infeat))?;
    let b = match bias_name {
        Some(n) => Some(vb.get(out_c, n)?),
        None => None,
    };
    Ok(Linear::new(w, b))
}

/// LayerNorm over the last dim with affine weight+bias, computed in f32 (returns f32).
pub(crate) fn ln_affine(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let mean = xf.mean_keepdim(D::Minus1)?;
    let xc = xf.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let n = xc.broadcast_div(&(var + eps)?.sqrt()?)?;
    n.broadcast_mul(&w.to_dtype(DType::F32)?)?
        .broadcast_add(&b.to_dtype(DType::F32)?)
}

/// Non-affine LayerNorm (`WanLayerNorm(elementwise_affine=False)`) over the last dim, in f32. The
/// inference sites run it inside the shared fused AdaLN (`model::scail_adaln`, SW-6129); this copy
/// is the tests' oracle of that chain.
#[cfg(test)]
pub(crate) fn ln_no_affine(x: &Tensor, eps: f64) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let mean = xf.mean_keepdim(D::Minus1)?;
    let xc = xf.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    xc.broadcast_div(&(var + eps)?.sqrt()?)
}

/// RMSNorm over the last dim (qk-norm) with affine weight, computed in f32, cast back to `x`'s dtype.
pub(crate) fn rms(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let dt = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
    let normed = xf.broadcast_div(&(var + eps)?.sqrt()?)?;
    normed
        .broadcast_mul(&weight.to_dtype(DType::F32)?)?
        .to_dtype(dt)
}

thread_local! {
    /// SW-7440: explicit per-request scores-element chunk budget for BoundedAttention (see
    /// [`with_scail2_attn_scores_budget`]).
    static SCAIL2_ATTN_SCORES_BUDGET: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// SW-7440: run `f` with an explicit scores-element attention chunk budget on this thread,
/// restoring the previous budget on exit and unwind. `None` uses [`candle_gen::ATTN_SCORES_BUDGET`].
pub fn with_scail2_attn_scores_budget<T>(budget: Option<usize>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCAIL2_ATTN_SCORES_BUDGET.set(self.0);
        }
    }
    let _restore = Restore(SCAIL2_ATTN_SCORES_BUDGET.replace(budget));
    f()
}

/// The scores-element attention chunk budget of this thread ([`with_scail2_attn_scores_budget`]).
pub(crate) fn attn_scores_budget() -> usize {
    SCAIL2_ATTN_SCORES_BUDGET
        .get()
        .filter(|&b| b > 0)
        .unwrap_or(candle_gen::ATTN_SCORES_BUDGET)
}

/// Scaled-dot-product attention. `q,k,v`: `[B, H, S*, d]`; softmax upcast to f32.
///
/// i32-overflow guard (sc-9116): the packed video-DiT scores `[B, H, S, S]` (S = target+ref+pose+mask
/// tokens) exceed `i32::MAX` at 1024²+ / longer clips (e.g. a 64×64 latent → ~25k tokens → `~40·25k² ≈
/// 2.5e10`), silently corrupting the tail rows on the candle CUDA kernels. The shared budgeted helper
/// chunks over the query rows (byte-identical for the common sizes); the softmax closure preserves the
/// exact f32-upcast `softmax_last_dim`.
pub(crate) fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor> {
    let dt = q.dtype();
    let budget = attn_scores_budget();
    candle_gen::sdpa_budgeted_bhsd(
        q,
        k,
        v,
        scale,
        None,
        |s| softmax_last_dim(&s.to_dtype(DType::F32)?)?.to_dtype(dt),
        budget,
    )
}

/// Patchify `[C, T, H, W]` with patch `(pt, ph, pw)` → tokens `[L, C·pt·ph·pw]` (feature order
/// `(c, pt, ph, pw)`, token order `(t, h, w)`), plus the patch grid `(tg, hg, wg)`. The non-overlapping
/// `Conv3d` patch-embed (read as a `[dim, C·∏patch]` Linear) consumes these tokens directly, with the
/// feature flatten matching the conv weight flatten `(in, kt, kh, kw)`.
pub(crate) fn patchify(
    x: &Tensor,
    patch: (usize, usize, usize),
) -> Result<(Tensor, (usize, usize, usize))> {
    candle_gen::patchify::patchify_3d(x, patch, candle_gen::patchify::PatchOrder::ChannelFirst)
}

/// Inverse of [`patchify`]: tokens `[L, out·pt·ph·pw]` for grid `(tg, hg, wg)` → `[out, tg·pt, hg·ph,
/// wg·pw]`.
pub(crate) fn unpatchify(
    tok: &Tensor,
    grid: (usize, usize, usize),
    out: usize,
    patch: (usize, usize, usize),
) -> Result<Tensor> {
    candle_gen::patchify::unpatchify_3d(
        tok,
        grid,
        out,
        patch,
        candle_gen::patchify::PatchOrder::ChannelLast,
    )
}
