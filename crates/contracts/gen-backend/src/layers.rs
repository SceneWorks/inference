//! Level-2 Layer Kit II operations contract (`LayerBackend`).
//!
//! Sits on top of [`TensorBackend`] per SGA DEC-1(c): shared model graphs delegate norms, AdaLN
//! modulation, QKV splitting, attention (`AttentionOp`), MLPs, convolutions, 2-D patchify, and RoPE
//! through `LayerBackend` so each backend executes its exact hardware-specific kernels (e.g.
//! Candle CUDA BF16 fused AdaLN vs MLX eager modulation, FlashAttention-2 / budgeted SDPA vs
//! MLX `AttentionOp`) while preserving bit-identical per-backend numerics.

use gen_core::attention_budget::AttentionPlan;
use gen_core::layer_kit::{
    ActivationKind, ConvLayout, NormDtype, PatchOrder, RopeDtype, RopeStyle, RotationAxes,
};
use gen_core::nag::AttnNag;

use crate::tensor::TensorBackend;

/// Level-2 Layer Kit II backend trait (`SW-7023`, SGA DEC-1c).
///
/// Supports both Pilot A (`supra2`) and Pilot B (`flux3` generation + LoRA training under
/// `OpMode::Composable`). Family-specific ops extend `LayerBackend` cleanly as subtraits.
pub trait LayerBackend: TensorBackend {
    /// Backend linear projection layer handle (dense, quantized, or adapter-wrapped).
    type Linear: Clone;

    /// Apply projection `layer` to `x`.
    fn apply_linear(
        &self,
        layer: &Self::Linear,
        x: &Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;

    /// LayerNorm over the last axis with optional `weight`, `bias`, and explicit precision policy.
    fn layer_norm(
        &self,
        x: &Self::Tensor,
        weight: Option<&Self::Tensor>,
        bias: Option<&Self::Tensor>,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Affine-free LayerNorm (`weight = None, bias = None`) over the last axis.
    fn layer_norm_no_affine(
        &self,
        x: &Self::Tensor,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Self::Tensor, Self::Error> {
        self.layer_norm(x, None, None, eps, norm_dtype)
    }

    /// RMSNorm over the last axis with optional `weight` and explicit precision policy.
    fn rms_norm(
        &self,
        x: &Self::Tensor,
        weight: Option<&Self::Tensor>,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Self::Tensor, Self::Error>;

    /// AdaLN modulation projection: `chunk(linear(silu(emb)), chunks, last_axis)`.
    fn modulation_project(
        &self,
        proj: &Self::Linear,
        emb: &Self::Tensor,
        chunks: usize,
    ) -> Result<Vec<Self::Tensor>, Self::Error> {
        let activated = self.silu(emb)?;
        let projected = self.apply_linear(proj, &activated)?;
        let last = self.rank(&projected)?.saturating_sub(1);
        self.chunk(&projected, chunks, last)
    }

    /// Combined affine-free LayerNorm + AdaLN modulation: `norm(x) * (1 + scale[:, None]) + shift[:, None]`.
    ///
    /// `shift` and `scale` are `[B, D]` rows. Backends route to their exact fused/native path
    /// (e.g. Candle `AdaLnChain::layer(eps).native()`, MLX `modulate_eager` over
    /// `layer_norm_no_affine`).
    fn adaln_layer_no_affine(
        &self,
        x: &Self::Tensor,
        shift: &Self::Tensor,
        scale: &Self::Tensor,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Combined affine-free RMSNorm + AdaLN modulation: `rms_norm(x) * (1 + scale) + shift`.
    fn adaln_rms_no_affine(
        &self,
        x: &Self::Tensor,
        shift: &Self::Tensor,
        scale: &Self::Tensor,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Standalone adaLN affine `x * (1 + scale) + shift` (`scale` / `shift` pre-broadcast).
    fn modulate_affine(
        &self,
        x: &Self::Tensor,
        shift: &Self::Tensor,
        scale: &Self::Tensor,
        one_matches_scale: bool,
    ) -> Result<Self::Tensor, Self::Error>;

    /// AdaLN-Zero gated residual: `residual + gate[:, None] * y` for `[B, D]` `gate`.
    fn gated_residual(
        &self,
        residual: &Self::Tensor,
        gate: &Self::Tensor,
        y: &Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Split `[B, N, H*D]` projections into head-major `[B, H, N, D]`.
    fn split_heads(&self, x: &Self::Tensor, heads: usize) -> Result<Self::Tensor, Self::Error>;

    /// Merge head-major `[B, H, N, D]` attention outputs back to `[B, N, H*D]`.
    fn merge_heads(&self, x: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// Split fused QKV `[B, N, 3*H*D]` into `[q, k, v]` in `[B, H, N, D]` layout.
    fn split_qkv(&self, qkv: &Self::Tensor, heads: usize)
        -> Result<[Self::Tensor; 3], Self::Error>;

    /// Split fused KV `[B, M, 2*H*D]` into `[k, v]` in `[B, H, M, D]` layout.
    fn split_kv(&self, kv: &Self::Tensor, heads: usize) -> Result<[Self::Tensor; 2], Self::Error>;

    /// Scaled dot-product attention over `[B, H, Sq, D]` / `[B, H, Sk, D]` tensors, strictly
    /// routing through the backend's `AttentionOp`.
    ///
    /// When `scale` is `None`, the backend applies `1.0 / sqrt(D)` in its native precision.
    fn sdpa_bhsd(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        scale: Option<f64>,
        additive_mask: Option<&Self::Tensor>,
    ) -> Result<Self::Tensor, Self::Error>;

    /// [`Self::sdpa_bhsd`] over packed positive and negative conditioning, guided as `nag` declares
    /// (see [`gen_core::nag`]). The result has the rows of `q` in their packed order.
    ///
    /// `plan` carries the family's attention budget and cancel flag. `additive_mask` covers the
    /// packed rows and describes padding only. A backend without an override refuses the call.
    #[allow(clippy::too_many_arguments)]
    fn sdpa_bhsd_nag(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        scale: Option<f64>,
        additive_mask: Option<&Self::Tensor>,
        nag: AttnNag<'_>,
        plan: AttentionPlan<'_>,
    ) -> Result<Self::Tensor, Self::Error> {
        let _ = (q, k, v, scale, additive_mask, nag, plan);
        Err(gen_core::Error::Unsupported("NAG is unsupported on this layer backend".into()).into())
    }

    /// Two-layer dense MLP `down(act(up(x)))`.
    fn feed_forward(
        &self,
        up: &Self::Linear,
        down: &Self::Linear,
        x: &Self::Tensor,
        act: ActivationKind,
    ) -> Result<Self::Tensor, Self::Error> {
        let h = self.apply_linear(up, x)?;
        let h = self.activate(&h, act)?;
        self.apply_linear(down, &h)
    }

    /// Patchify NCHW `[B, C, H, W]` into `[B, (H/p)*(W/p), C*p*p]` with explicit [`PatchOrder`].
    fn patchify_2d(
        &self,
        x: &Self::Tensor,
        patch_size: usize,
        order: PatchOrder,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Unpatchify `[B, h_patches*w_patches, C*p*p]` back into NCHW `[B, C, h_patches*p, w_patches*p]`.
    fn unpatchify_2d(
        &self,
        tokens: &Self::Tensor,
        h_patches: usize,
        w_patches: usize,
        patch_size: usize,
        channels: usize,
        order: PatchOrder,
    ) -> Result<Self::Tensor, Self::Error>;

    /// 2-D convolution with explicit input layout boundary (`ConvLayout::Nhwc` or `ConvLayout::Nchw`).
    fn conv2d(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        bias: Option<&Self::Tensor>,
        stride: usize,
        padding: usize,
        layout: ConvLayout,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Apply rotary position embeddings parameterized by [`RopeStyle`], [`RotationAxes`],
    /// optional leading rotary dimension count, and [`RopeDtype`].
    #[allow(clippy::too_many_arguments)]
    fn apply_rope(
        &self,
        x: &Self::Tensor,
        cos: &Self::Tensor,
        sin: &Self::Tensor,
        style: RopeStyle,
        axes: RotationAxes,
        rot_dims: Option<usize>,
        dtype: RopeDtype,
    ) -> Result<Self::Tensor, Self::Error>;
}
