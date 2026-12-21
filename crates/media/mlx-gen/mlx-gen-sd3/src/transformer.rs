//! Stable Diffusion 3.5 **MMDiT** forward pass — the SD3.5 **E3** (Large, sc-7862) +
//! **M2** (Medium MMDiT-X dual-attention, sc-7868) slices.
//!
//! This is the genuinely novel core of the native SD3.5 port: the `SD3Transformer2DModel` forward.
//! It is a faithful mirror of diffusers `SD3Transformer2DModel` / `JointTransformerBlock`, built by
//! REUSING the joint-attention double-stream pattern from `mlx-gen-flux2`'s `DoubleBlock` /
//! `DoubleAttention` (per-head q/k RMSNorm via the `process_qkv` placement, joint concat → SDPA →
//! split) with the SD3.5 deltas (spike sc-7850, real-weight confirmed):
//!
//!   * **NO RoPE.** SD3.5 positions image tokens with a LEARNED 2D positional embedding added at
//!     patchify (`pos_embed.pos_embed [1, 192*192, 2432]`, cropped/centered to the actual patch grid
//!     exactly as diffusers `PatchEmbed.cropped_pos_embed`). FLUX.2's axial RoPE is dropped entirely.
//!   * **38 all-double-stream (joint) blocks.** FLUX.2's hybrid 8-double + 24-single topology is
//!     replaced by 38 joint blocks; the single-stream path does not exist here.
//!   * **Per-block adaLN modulation** from the `(timestep + pooled-text)` embedding. Each block's
//!     `norm1` (image, AdaLayerNormZero, 6×hidden) and `norm1_context` (text) produce
//!     `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)`. The **LAST** block is
//!     `context_pre_only`: its text stream uses AdaLayerNormContinuous (`norm1_context` 2×hidden, no
//!     `attn.to_add_out`, no `ff_context`), matching E1's converter.
//!   * **qk-RMSNorm on BOTH streams** (`norm_q`/`norm_k` image, `norm_added_q`/`norm_added_k` text),
//!     each `[head_dim]`, eps [`crate::config::RMS_EPS`].
//!   * **GELU-approx FFN** (diffusers `FeedForward(activation_fn="gelu-approximate")`), NOT SwiGLU.
//!   * Output: `norm_out` (AdaLayerNormContinuous from the time/text embed) + `proj_out` →
//!     unpatchify → `[B, 16, H/8, W/8]` noise prediction.
//!
//! ## SD3.5-Medium MMDiT-X (M2, sc-7868)
//!
//! Medium is an **MMDiT-X** (24 blocks, hidden 1536). Its FIRST 13 blocks
//! (`dual_attention_layers = [0..=12]`, real-weight confirmed sc-7850/M1) carry a SECOND,
//! image-stream-only self-attention `attn2` ALONGSIDE the joint attention, plus an EXTENDED 9-chunk
//! `norm1` AdaLN (diffusers `SD35AdaLayerNormZeroX`). The remaining 11 blocks (13..23) are plain
//! joint blocks; block 23 is `context_pre_only` exactly as in Large.
//!
//! The genuinely novel forward delta is the dual-attention block, a faithful mirror of diffusers
//! `JointTransformerBlock.forward(use_dual_attention=True)`:
//!   * `norm1` = `SD35AdaLayerNormZeroX`: `silu(emb) → linear[9·hidden]` chunked in EXACTLY the order
//!     `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, shift_msa2, scale_msa2,
//!     gate_msa2)`. The msa chunks modulate the joint-attention image normed tokens; the msa2 chunks
//!     modulate a SEPARATE normed copy of the image tokens fed to `attn2`.
//!   * `attn2` = plain image-stream self-attention (`to_q`/`to_k`/`to_v`/`to_out.0` + `norm_q`/`norm_k`
//!     qk-RMSNorm; NO joint concat, NO text projections) — reuses the same `process_qkv`/`attention`
//!     ops as the joint attention.
//!   * Residual combination (diffusers order): `hidden = hidden + gate_msa·attn_joint_img`, THEN
//!     `hidden = hidden + gate_msa2·attn2_out`, THEN the MLP modulates the doubly-updated `hidden`
//!     with `(shift_mlp, scale_mlp)` and gates with `gate_mlp`. The text stream is the plain joint
//!     update (AdaLN-zero `norm1_context`), unchanged from E3.
//!
//! [`Sd3Transformer`] is now arch-driven: `Sd3Arch::large()` builds the all-plain Large/Turbo MMDiT
//! and `Sd3Arch::medium()` builds the MMDiT-X (dual blocks gated by `arch.is_dual_attention_block`).
//!
//! Tensor keys are the diffusers `SD3Transformer2DModel` names exactly (E1's converter is a 1:1
//! identity rename, [`crate::convert`]), so a converted/quantized checkpoint loads unchanged.
//!
//! All Linears are bias-carrying [`AdaptableLinear`]s so the offline-quantized Q4/Q8 transformer
//! ([`crate::convert::quantize_sd3_dir`]) loads via [`AdaptableLinear::from_quantized_parts`] and a
//! future LoRA/LoKr (epic T-stories) composes over the dense base for free. Activations run f32
//! (the mlx-gen DiT convention; the 16-bit Metal GEMM bug + the quality target), so the quantized
//! forward feeds `quantized_matmul` f32 inputs.

use mlx_rs::error::{Exception, Result as MlxResult};
use mlx_rs::fast::layer_norm;
use mlx_rs::ops::split;
use mlx_rs::transforms::checkpoint;
use mlx_rs::{Array, Dtype};

use mlx_gen::adapters::LinearFacts;
use mlx_gen::adapters::{prefixed_paths, AdaptableHost, AdaptableLinear, Adapter};
use mlx_gen::attention::{AttentionOp, AttnInputs, AttnMask, AttnPolicy, AttnScale};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan};
use mlx_gen::gen_core::NagConfig;
use mlx_gen::mlp::{ActivationKind, FeedForward as SharedFeedForward};
use mlx_gen::nn::{conv2d, modulate, silu, timestep_sincos};
use mlx_gen::patchify::{unpatchify_2d, PatchOrder};
use mlx_gen::qkv::{
    self, AttnPrepSpec, FusedQkvProjection, QkNormSpec, QkvHeads, QkvPart, QkvSource, RotationAxes,
    StreamOrder,
};
use mlx_gen::train::lora::LoraParams;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};

use crate::config::{Sd3Arch, RMS_EPS};

/// Group-wise affine quantization group size (the mlx-gen / mflux default; matches the offline
/// packer [`crate::convert::quantize_sd3_dir`]).
const QUANT_GROUP_SIZE: i32 = 64;

/// diffusers `SD3Transformer2DModel` LayerNorm epsilon (the elementwise-affine-free norms inside the
/// joint blocks and the AdaLN-continuous output norm).
const LN_EPS: f32 = 1e-6;
/// Sinusoidal timestep embedding: diffusers `get_timestep_embedding(..., downscale_freq_shift=0)`.
const TIME_MAX_PERIOD: f64 = 10_000.0;
const TIME_DOWNSCALE_FREQ_SHIFT: f64 = 0.0;

// ----------------------------------------------------------------------------------------------
// Linear loading (dense or pre-quantized), bias-carrying.
// ----------------------------------------------------------------------------------------------

/// Load a bias-carrying [`AdaptableLinear`] at `{prefix}` from `w`. Delegates to
/// [`mlx_gen::quant::lin`], which **auto-detects** dense vs pre-quantized: if `{prefix}.scales` is
/// present it builds the pre-quantized base (consume-side of
/// [`crate::convert::quantize_sd3_transformer`], bit-width inferred from the packed shapes at
/// [`QUANT_GROUP_SIZE`]); otherwise the dense base. Every SD3.5 transformer Linear carries a bias
/// (diffusers `nn.Linear` default), so `bias = true`.
fn lin(w: &Weights, prefix: &str) -> Result<AdaptableLinear> {
    mlx_gen::quant::lin(w, prefix, true, QUANT_GROUP_SIZE)
}

// ----------------------------------------------------------------------------------------------
// Per-head q/k RMSNorm reshape, mirroring flux2's `process_qkv`.
// ----------------------------------------------------------------------------------------------

/// `[B,S,H·D] → [B,H,S,D]` with per-head q/k RMSNorm. Identical placement to
/// `mlx_gen_flux2::transformer::process_qkv` (QK-norm AFTER the per-head reshape, BEFORE attention),
/// but with no RoPE applied to the result.
#[allow(clippy::too_many_arguments)]
fn process_qkv(
    x: &Array,
    qkv_proj: &FusedQkvProjection,
    norm_q: &Array,
    norm_k: &Array,
    heads: i32,
    head_dim: i32,
) -> Result<QkvHeads> {
    // SC-18319 — the shared prologue. SD3's knob selection is the sparsest in the tree: separate
    // q/k/v (knob 9), per-head q/k RMSNorm over `head_dim` (knob 1), **no RoPE at all** (knob 7 —
    // SD3 is position-embedded at the patch embedder, not in attention), head-major axes, and an
    // `[img, txt]` join (knob 11) at the call site.
    let spec = AttnPrepSpec::new(heads, head_dim)
        .with_qk_norm(QkNormSpec::per_head(norm_q, norm_k, RMS_EPS))
        .with_rotation_axes(RotationAxes::HeadMajor);
    // SC-18319 P4 — the three projections arrive through `FusedQkvProjection`, so this is ONE matmul
    // when the pack is engaged and three concatenated forwards when it is not. Both hand `prepare` the
    // same `[B, S, 3 * H * D]` tensor, split at the offsets a `Separate` source would have carried, so
    // the arithmetic is identical either way: a matmul's output rows are independent, and the packed
    // weight is exactly the row-wise concatenation of the three bases.
    qkv::prepare(QkvSource::Packed(&qkv_proj.forward_packed(x)?), &spec)
}

/// SDPA over `[B,H,S,D] → [B,S,H·D]` (no mask; full bidirectional attention over the joint sequence).
/// When `sdpa_checkpoint` (training only), the fused SDPA runs inside an `mlx::checkpoint` segment so
/// its backward recomputes attention rather than retaining the `[H,S,S]` probability matrix (the
/// dominant seq² transient). Numerically identical; off in every inference path.
///
/// With `nag` (SW-7519) the rows are `[image, positive text, negative text]` and the shared op guides
/// the image rows (inference only).
fn attention(
    q: &Array,
    k: &Array,
    v: &Array,
    head_dim: i32,
    sdpa_checkpoint: bool,
    plan: mlx_gen::attention::AttentionPlan<'_>,
    nag: Option<AttnNag<'_>>,
) -> Result<Array> {
    let b = q.shape()[0];
    // q is `[B,H,S,D]` here (post `process_qkv` transpose), so axis 1 is the head count, not the
    // sequence dim. `num_heads * head_dim` reconstitutes the model dim in the final reshape below.
    let num_heads = q.shape()[1];
    let scale = (head_dim as f32).powf(-0.5);
    let o = if let Some(nag) = nag {
        mlx_gen::nag::attend(
            AttnInputs::new(q, k, v).with_nag(nag),
            AttnPolicy::dense()
                .with_plan(plan)
                .with_scale(AttnScale::Explicit(scale)),
        )?
    } else if sdpa_checkpoint {
        AttentionOp::attend_checkpointed(q, k, v, scale, AttnMask::None, true)?
    } else {
        mlx_gen::attention::sdpa_budgeted_bhsd(q, k, v, scale, None, plan)?
    };
    Ok(o.transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[b, -1, num_heads * head_dim])?)
}

// ----------------------------------------------------------------------------------------------
// Normalized Attention Guidance (SW-7519).
// ----------------------------------------------------------------------------------------------

/// NAG for one SD3.5 forward: the text stream carries the positive context rows followed by the
/// negative context rows; the pooled CLIP conditioning (AdaLN) stays the positive prompt's. Twin of
/// `candle_gen_sd3::transformer::Sd3Nag`.
#[derive(Clone, Copy)]
pub(crate) struct Sd3Nag<'a> {
    pub(crate) config: &'a NagConfig,
    /// Rows of the positive context at the head of the text stream.
    pub(crate) positive_rows: i32,
}

/// The packed joint rows of a NAG forward in this port's native `[image ; text]` order: image (the
/// only guided rows), positive context, negative context last. SD3.5 has no RoPE, so neither branch
/// needs a position shift.
pub(crate) fn nag_layout(image: i32, positive: i32, negative: i32) -> Result<NagLayout> {
    let rows = |n: i32| usize::try_from(n).map_err(|_| Error::Msg("sd3: negative NAG rows".into()));
    Ok(NagLayout::joint([
        NagSpan::target(rows(image)?),
        NagSpan::positive(rows(positive)?),
        NagSpan::negative(rows(negative)?),
    ])?)
}

// ----------------------------------------------------------------------------------------------
// Joint (double-stream) attention.
// ----------------------------------------------------------------------------------------------

#[derive(Clone)]
struct JointAttention {
    // image stream: `to_q`/`to_k`/`to_v` behind one adapter/quant-aware packed matrix (SC-18319 P4).
    // The three read the SAME activation (`img`), which is what makes them fusable at all; the text
    // triple below is a second, independent projection precisely because it reads `txt`.
    img_qkv: FusedQkvProjection,
    to_out: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    // text stream
    txt_qkv: FusedQkvProjection,
    /// `None` on the final `context_pre_only` block (the text attention output is discarded).
    to_add_out: Option<AdaptableLinear>,
    norm_added_q: Array,
    norm_added_k: Array,
    heads: i32,
    head_dim: i32,
    /// SDPA-segment gradient checkpointing (T2 sc-7883, training only). Off in inference.
    sdpa_checkpoint: bool,
}

impl JointAttention {
    fn from_weights(
        w: &Weights,
        prefix: &str,
        heads: i32,
        head_dim: i32,
        context_pre_only: bool,
    ) -> Result<Self> {
        let g = |n: &str| w.require(&format!("{prefix}.{n}.weight")).cloned();
        let l = |n: &str| lin(w, &format!("{prefix}.{n}"));
        Ok(Self {
            img_qkv: FusedQkvProjection::new(l("to_q")?, l("to_k")?, l("to_v")?),
            to_out: l("to_out.0")?,
            norm_q: g("norm_q")?,
            norm_k: g("norm_k")?,
            txt_qkv: FusedQkvProjection::new(l("add_q_proj")?, l("add_k_proj")?, l("add_v_proj")?),
            to_add_out: if context_pre_only {
                None
            } else {
                Some(l("to_add_out")?)
            },
            norm_added_q: g("norm_added_q")?,
            norm_added_k: g("norm_added_k")?,
            heads,
            head_dim,
            sdpa_checkpoint: false,
        })
    }

    /// Cast the projection weights to the training compute `dtype` in place (T2). The qk-RMSNorm
    /// weights stay f32 (norms reduce in f32). Inference never calls this.
    fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        // `FusedQkvProjection::cast_weights` unfuses, casts each base and re-packs: the packed matrix
        // is built from the bases, so it is not a view of them.
        self.img_qkv.cast_weights(dtype)?;
        self.txt_qkv.cast_weights(dtype)?;
        self.to_out.cast_weights(dtype)?;
        if let Some(o) = self.to_add_out.as_mut() {
            o.cast_weights(dtype)?;
        }
        Ok(())
    }

    fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.sdpa_checkpoint = on;
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.img_qkv.quantize(bits, None)?;
        self.txt_qkv.quantize(bits, None)?;
        self.to_out.quantize(bits, None)?;
        if let Some(o) = self.to_add_out.as_mut() {
            o.quantize(bits, None)?;
        }
        Ok(())
    }

    /// Joint attention over `[img ; txt]` (diffusers concatenates the text AFTER the image along the
    /// sequence). Returns `(img_attn_out, Option<txt_attn_out>)`; the text output is `None` on the
    /// final `context_pre_only` block.
    fn forward(
        &self,
        img: &Array,
        txt: &Array,
        plan: mlx_gen::attention::AttentionPlan<'_>,
        nag: Option<AttnNag<'_>>,
    ) -> Result<(Array, Option<Array>)> {
        let image = process_qkv(
            img,
            &self.img_qkv,
            &self.norm_q,
            &self.norm_k,
            self.heads,
            self.head_dim,
        )?;
        let text = process_qkv(
            txt,
            &self.txt_qkv,
            &self.norm_added_q,
            &self.norm_added_k,
            self.heads,
            self.head_dim,
        )?;
        // [img, txt] order along the sequence (axis 2 in BHSD) — diffusers `cat([sample, context])`.
        // With NAG the text rows are `[positive ; negative]`, so the same join already puts the
        // negative context last.
        let joint = StreamOrder::ImageFirst.join(&image, &text)?;
        let o = attention(
            &joint.q,
            &joint.k,
            &joint.v,
            self.head_dim,
            self.sdpa_checkpoint,
            plan,
            nag,
        )?;

        // The joint output is `[img ; txt]` concatenated along the sequence (axis 1). The two halves
        // are contiguous, so a single `split_axis` at the image/text boundary reproduces exactly the
        // sub-tensors the previous `0..img_seq` / `img_seq..` index-gathers produced — bit-identical,
        // but without materializing the arange index arrays or running a gather (F-137, the F-111 twin).
        let img_seq = img.shape()[1];
        let parts = o.split_axis(&[img_seq], 1)?;
        let img_out = self.to_out.forward(&parts[0])?;
        let txt_out = match &self.to_add_out {
            Some(to_add_out) => Some(to_add_out.forward(&parts[1])?),
            None => None,
        };
        Ok((img_out, txt_out))
    }
}

/// LoRA target routing for the joint (double-stream) attention: the image stream
/// (`to_q`/`to_k`/`to_v`/`to_out.0`) and the text stream (`add_q_proj`/`add_k_proj`/`add_v_proj`/
/// `to_add_out`). The final `context_pre_only` block has no `to_add_out` — that suffix returns `None`
/// cleanly there (and is omitted from the enumerated paths). Diffusers SD3 LoRA naming.
impl AdaptableHost for JointAttention {
    /// The MUTATION half: resolving a q/k/v path goes through [`FusedQkvProjection::part_mut`], which
    /// unfuses first, so an adapter installed through the returned handle can never be stranded
    /// behind a stale packed matrix.
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["to_q"] => self.img_qkv.part_mut(QkvPart::Q).ok(),
            ["to_k"] => self.img_qkv.part_mut(QkvPart::K).ok(),
            ["to_v"] => self.img_qkv.part_mut(QkvPart::V).ok(),
            ["to_out", "0"] => Some(&mut self.to_out),
            ["add_q_proj"] => self.txt_qkv.part_mut(QkvPart::Q).ok(),
            ["add_k_proj"] => self.txt_qkv.part_mut(QkvPart::K).ok(),
            ["add_v_proj"] => self.txt_qkv.part_mut(QkvPart::V).ok(),
            ["to_add_out"] => self.to_add_out.as_mut(),
            _ => None,
        }
    }

    /// The PROBE half (SC-18319): the six fused paths answer from
    /// [`FusedQkvProjection::part_facts`], which reads the packed representation instead of
    /// dismantling it. Everything else falls through to the `adaptable_mut` delegation, which is
    /// what the trait default does and is correct for a plain [`AdaptableLinear`].
    fn adaptable_facts(&mut self, path: &[&str]) -> Option<LinearFacts> {
        match path {
            ["to_q"] => Some(self.img_qkv.part_facts(QkvPart::Q)),
            ["to_k"] => Some(self.img_qkv.part_facts(QkvPart::K)),
            ["to_v"] => Some(self.img_qkv.part_facts(QkvPart::V)),
            ["add_q_proj"] => Some(self.txt_qkv.part_facts(QkvPart::Q)),
            ["add_k_proj"] => Some(self.txt_qkv.part_facts(QkvPart::K)),
            ["add_v_proj"] => Some(self.txt_qkv.part_facts(QkvPart::V)),
            _ => self.adaptable_mut(path).map(|l| LinearFacts::of(l)),
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out: Vec<String> = [
            "to_q",
            "to_k",
            "to_v",
            "to_out.0",
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        // `to_add_out` is absent on the `context_pre_only` final block — only enumerate it when present.
        if self.to_add_out.is_some() {
            out.push("to_add_out".to_string());
        }
        out
    }
}

// ----------------------------------------------------------------------------------------------
// MMDiT-X second attention (`attn2`) — image-stream-only self-attention.
// ----------------------------------------------------------------------------------------------

/// The MMDiT-X dual-attention `attn2`: a plain image-stream self-attention (NO joint concat, NO text
/// projections). Mirrors diffusers `Attention(cross_attention_dim=None, qk_norm="rms_norm", eps=1e-6)`
/// — `to_q`/`to_k`/`to_v`/`to_out.0` + per-head `norm_q`/`norm_k` RMSNorm, reusing the same
/// [`process_qkv`]/[`attention`] ops as the joint attention's image side (no RoPE).
#[derive(Clone)]
struct SelfAttention {
    /// One packed image-stream q/k/v (SC-18319 P4). A true self-attention, so all three read `x`.
    qkv: FusedQkvProjection,
    to_out: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    heads: i32,
    head_dim: i32,
    /// SDPA-segment gradient checkpointing (T2, training only). Off in inference.
    sdpa_checkpoint: bool,
}

impl SelfAttention {
    fn from_weights(w: &Weights, prefix: &str, heads: i32, head_dim: i32) -> Result<Self> {
        let g = |n: &str| w.require(&format!("{prefix}.{n}.weight")).cloned();
        let l = |n: &str| lin(w, &format!("{prefix}.{n}"));
        Ok(Self {
            qkv: FusedQkvProjection::new(l("to_q")?, l("to_k")?, l("to_v")?),
            to_out: l("to_out.0")?,
            norm_q: g("norm_q")?,
            norm_k: g("norm_k")?,
            heads,
            head_dim,
            sdpa_checkpoint: false,
        })
    }

    fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.qkv.cast_weights(dtype)?;
        self.to_out.cast_weights(dtype)?;
        Ok(())
    }

    fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.sdpa_checkpoint = on;
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.qkv.quantize(bits, None)?;
        self.to_out.quantize(bits, None)?;
        Ok(())
    }

    /// Image-stream self-attention over `x [B,S,H·D]` → `[B,S,H·D]`.
    fn forward(&self, x: &Array, plan: mlx_gen::attention::AttentionPlan<'_>) -> Result<Array> {
        let h = process_qkv(
            x,
            &self.qkv,
            &self.norm_q,
            &self.norm_k,
            self.heads,
            self.head_dim,
        )?;
        // MMDiT-X `attn2` is image-only self-attention: never guided (no text rows).
        let o = attention(
            &h.q,
            &h.k,
            &h.v,
            self.head_dim,
            self.sdpa_checkpoint,
            plan,
            None,
        )?;
        self.to_out.forward(&o)
    }
}

/// LoRA target routing for the MMDiT-X second attention (`attn2`): image-stream-only self-attention
/// (`to_q`/`to_k`/`to_v`/`to_out.0`). Enables Medium dual-attention training (T4 sc-7885 validates it;
/// enumerated here so T4 is a validation story, not a re-architecture).
impl AdaptableHost for SelfAttention {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["to_q"] => self.qkv.part_mut(QkvPart::Q).ok(),
            ["to_k"] => self.qkv.part_mut(QkvPart::K).ok(),
            ["to_v"] => self.qkv.part_mut(QkvPart::V).ok(),
            ["to_out", "0"] => Some(&mut self.to_out),
            _ => None,
        }
    }

    /// The PROBE half (SC-18319). See [`JointAttention::adaptable_facts`].
    fn adaptable_facts(&mut self, path: &[&str]) -> Option<LinearFacts> {
        match path {
            ["to_q"] => Some(self.qkv.part_facts(QkvPart::Q)),
            ["to_k"] => Some(self.qkv.part_facts(QkvPart::K)),
            ["to_v"] => Some(self.qkv.part_facts(QkvPart::V)),
            _ => self.adaptable_mut(path).map(|l| LinearFacts::of(l)),
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["to_q", "to_k", "to_v", "to_out.0"]
            .into_iter()
            .map(String::from)
            .collect()
    }
}

// ----------------------------------------------------------------------------------------------
// FeedForward (GELU-approx).
// ----------------------------------------------------------------------------------------------

#[derive(Clone)]
struct FeedForward(SharedFeedForward);

impl FeedForward {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self(SharedFeedForward::new(
            lin(w, &format!("{prefix}.net.0.proj"))?,
            lin(w, &format!("{prefix}.net.2"))?,
            ActivationKind::GeluTanh,
        )))
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.0.quantize(bits, None)
    }

    fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.0.cast_weights(dtype)
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        self.0.forward(x)
    }
}

impl AdaptableHost for FeedForward {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["net", "0", "proj"] => Some(self.0.linear1_mut()),
            ["net", "2"] => Some(self.0.linear2_mut()),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        vec!["net.0.proj".to_string(), "net.2".to_string()]
    }
}

// ----------------------------------------------------------------------------------------------
// adaLN modulation producers.
// ----------------------------------------------------------------------------------------------

/// AdaLayerNormZero: `silu(emb) → linear → [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
/// gate_mlp]`, each `[B, hidden]`. Mirrors diffusers `AdaLayerNormZero` (which packs the 6 chunks in
/// exactly this order). Used by `norm1` (image) and the non-final blocks' `norm1_context`.
#[derive(Clone)]
struct AdaLnZero {
    linear: AdaptableLinear,
}

/// The 6 AdaLayerNormZero modulation tensors, each `[B, 1, hidden]` (ready to broadcast over `[B, S,
/// hidden]`): `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)`.
type ZeroMod = (Array, Array, Array, Array, Array, Array);

impl AdaLnZero {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            linear: lin(w, &format!("{prefix}.linear"))?,
        })
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.linear.quantize(bits, None)
    }

    fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.linear.cast_weights(dtype)
    }

    fn forward(&self, emb: &Array) -> Result<ZeroMod> {
        let e = self.linear.forward(&silu(emb)?)?; // [B, 6·hidden]
        let parts = split(&e, 6, -1)?;
        let u = |a: &Array| -> Result<Array> { Ok(a.expand_dims(1)?) }; // [B, hidden] -> [B, 1, hidden]
        Ok((
            u(&parts[0])?,
            u(&parts[1])?,
            u(&parts[2])?,
            u(&parts[3])?,
            u(&parts[4])?,
            u(&parts[5])?,
        ))
    }
}

/// `SD35AdaLayerNormZeroX` (MMDiT-X dual-attention `norm1`): `silu(emb) → linear[9·hidden]` chunked
/// into the diffusers order `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp,
/// shift_msa2, scale_msa2, gate_msa2)`. The first 6 are the AdaLN-zero modulation for the joint
/// attention + MLP (identical role to [`AdaLnZero`]); the last 3 are shift/scale/gate for the second
/// (`attn2`) attention branch. Real-weight confirmed: dual blocks' `norm1.linear` is `[9·hidden, hidden]`.
#[derive(Clone)]
struct AdaLnZeroX {
    linear: AdaptableLinear,
}

/// The 9 `SD35AdaLayerNormZeroX` modulation tensors, each `[B, 1, hidden]`:
/// `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, shift_msa2, scale_msa2, gate_msa2)`.
type ZeroXMod = (
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
);

impl AdaLnZeroX {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            linear: lin(w, &format!("{prefix}.linear"))?,
        })
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.linear.quantize(bits, None)
    }

    fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.linear.cast_weights(dtype)
    }

    fn forward(&self, emb: &Array) -> Result<ZeroXMod> {
        let e = self.linear.forward(&silu(emb)?)?; // [B, 9·hidden]
        let parts = split(&e, 9, -1)?;
        let u = |a: &Array| -> Result<Array> { Ok(a.expand_dims(1)?) }; // [B, hidden] -> [B, 1, hidden]
        Ok((
            u(&parts[0])?,
            u(&parts[1])?,
            u(&parts[2])?,
            u(&parts[3])?,
            u(&parts[4])?,
            u(&parts[5])?,
            u(&parts[6])?,
            u(&parts[7])?,
            u(&parts[8])?,
        ))
    }
}

/// AdaLayerNormContinuous: `silu(emb) → linear → [scale, shift]`, each `[B, hidden]`. Used by the
/// final block's `norm1_context` (`context_pre_only`) and the model-level `norm_out`.
///
/// NOTE the diffusers chunk order: `AdaLayerNormContinuous` does `scale, shift =
/// emb.chunk(2, dim=1)` — i.e. the FIRST chunk is `scale`, the SECOND is `shift` (the opposite of
/// `AdaLayerNormZero`, which is shift-first). The net norm it applies is `norm(x)·(1+scale) +
/// shift`. See the sibling crate `mlx-gen-flux2/src/transformer.rs::norm_out` for the same module.
#[derive(Clone)]
struct AdaLnContinuous {
    linear: AdaptableLinear,
}

impl AdaLnContinuous {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            linear: lin(w, &format!("{prefix}.linear"))?,
        })
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.linear.quantize(bits, None)
    }

    fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.linear.cast_weights(dtype)
    }

    /// Returns `(shift, scale)`, each `[B, 1, hidden]`.
    ///
    /// diffusers chunks the projection as `scale, shift = emb.chunk(2)`, so `parts[0]` is the
    /// **scale** and `parts[1]` is the **shift**. We return them in `(shift, scale)` order so the
    /// downstream `modulated_layer_norm(x, shift, scale)` applies `(1+scale)·norm(x) + shift`,
    /// matching diffusers `AdaLayerNormContinuous`.
    fn forward(&self, emb: &Array) -> Result<(Array, Array)> {
        let e = self.linear.forward(&silu(emb)?)?; // [B, 2·hidden]
        let parts = split(&e, 2, -1)?;
        let scale = parts[0].expand_dims(1)?;
        let shift = parts[1].expand_dims(1)?;
        Ok((shift, scale))
    }
}

/// `(1 + scale)·layernorm(x) + shift` over the affine-free LayerNorm (diffusers'
/// `nn.LayerNorm(elementwise_affine=False)`). f32 `1` (strong) — `one_matches_scale = false`.
fn modulated_layer_norm(x: &Array, shift: &Array, scale: &Array) -> Result<Array> {
    let n = layer_norm(x, None, None, LN_EPS)?;
    modulate(&n, scale, shift, false)
}

/// Gated residual `x + gate·y` (diffusers `x = x + gate.unsqueeze(1) * y`).
fn gated(x: &Array, gate: &Array, y: &Array) -> Result<Array> {
    mlx_gen::nn::gated(x, gate, y)
}

// ----------------------------------------------------------------------------------------------
// Joint transformer block.
// ----------------------------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct JointBlock {
    /// Plain block: AdaLN-zero (6 chunks). MMDiT-X dual block: `SD35AdaLayerNormZeroX` (9 chunks).
    norm1: ImageNorm,
    /// Non-final: AdaLN-zero (6 chunks). Final (`context_pre_only`): AdaLN-continuous (2 chunks).
    norm1_context: ContextNorm,
    attn: JointAttention,
    /// MMDiT-X second (image-stream-only) self-attention — present only on dual-attention blocks.
    attn2: Option<SelfAttention>,
    ff: FeedForward,
    /// Absent on the final `context_pre_only` block.
    ff_context: Option<FeedForward>,
}

/// The image-stream `norm1`: AdaLN-zero (plain joint block) or the extended `SD35AdaLayerNormZeroX`
/// (MMDiT-X dual-attention block, paired with `attn2`).
#[derive(Clone)]
enum ImageNorm {
    Zero(AdaLnZero),
    ZeroX(AdaLnZeroX),
}

#[derive(Clone)]
enum ContextNorm {
    Zero(AdaLnZero),
    Continuous(AdaLnContinuous),
}

impl JointBlock {
    pub(crate) fn from_weights(
        w: &Weights,
        idx: usize,
        is_last: bool,
        is_dual: bool,
        heads: i32,
        head_dim: i32,
    ) -> Result<Self> {
        let p = format!("transformer_blocks.{idx}");
        // Image-stream norm1: extended 9-chunk SD35AdaLayerNormZeroX on dual-attention blocks,
        // plain 6-chunk AdaLN-zero otherwise.
        let norm1 = if is_dual {
            ImageNorm::ZeroX(AdaLnZeroX::from_weights(w, &format!("{p}.norm1"))?)
        } else {
            ImageNorm::Zero(AdaLnZero::from_weights(w, &format!("{p}.norm1"))?)
        };
        let norm1_context = if is_last {
            ContextNorm::Continuous(AdaLnContinuous::from_weights(
                w,
                &format!("{p}.norm1_context"),
            )?)
        } else {
            ContextNorm::Zero(AdaLnZero::from_weights(w, &format!("{p}.norm1_context"))?)
        };
        Ok(Self {
            norm1,
            norm1_context,
            attn: JointAttention::from_weights(w, &format!("{p}.attn"), heads, head_dim, is_last)?,
            attn2: if is_dual {
                Some(SelfAttention::from_weights(
                    w,
                    &format!("{p}.attn2"),
                    heads,
                    head_dim,
                )?)
            } else {
                None
            },
            ff: FeedForward::from_weights(w, &format!("{p}.ff"))?,
            ff_context: if is_last {
                None
            } else {
                Some(FeedForward::from_weights(w, &format!("{p}.ff_context"))?)
            },
        })
    }

    pub(crate) fn quantize(&mut self, bits: i32) -> Result<()> {
        match &mut self.norm1 {
            ImageNorm::Zero(z) => z.quantize(bits)?,
            ImageNorm::ZeroX(z) => z.quantize(bits)?,
        }
        match &mut self.norm1_context {
            ContextNorm::Zero(z) => z.quantize(bits)?,
            ContextNorm::Continuous(c) => c.quantize(bits)?,
        }
        self.attn.quantize(bits)?;
        if let Some(a2) = self.attn2.as_mut() {
            a2.quantize(bits)?;
        }
        self.ff.quantize(bits)?;
        if let Some(ff) = self.ff_context.as_mut() {
            ff.quantize(bits)?;
        }
        Ok(())
    }

    /// Cast every Linear in the block to the training compute `dtype` (T2). The qk-RMSNorm weights
    /// stay f32 (handled inside the attention cast). Inference never calls this.
    fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        match &mut self.norm1 {
            ImageNorm::Zero(z) => z.cast_weights(dtype)?,
            ImageNorm::ZeroX(z) => z.cast_weights(dtype)?,
        }
        match &mut self.norm1_context {
            ContextNorm::Zero(z) => z.cast_weights(dtype)?,
            ContextNorm::Continuous(c) => c.cast_weights(dtype)?,
        }
        self.attn.cast_weights(dtype)?;
        if let Some(a2) = self.attn2.as_mut() {
            a2.cast_weights(dtype)?;
        }
        self.ff.cast_weights(dtype)?;
        if let Some(ff) = self.ff_context.as_mut() {
            ff.cast_weights(dtype)?;
        }
        Ok(())
    }

    /// Toggle SDPA-segment gradient checkpointing on both attentions (T2, training only).
    fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.attn.set_sdpa_checkpoint(on);
        if let Some(a2) = self.attn2.as_mut() {
            a2.set_sdpa_checkpoint(on);
        }
    }

    /// `(hidden_states, encoder_hidden_states, temb)` → updated `(hidden_states,
    /// encoder_hidden_states)`. On the final block `encoder_hidden_states` is returned unchanged
    /// (`context_pre_only`: the text stream is read-only after attention). Faithful mirror of
    /// diffusers `JointTransformerBlock.forward`.
    pub(crate) fn forward(
        &self,
        img: &Array,
        txt: &Array,
        temb: &Array,
        plan: mlx_gen::attention::AttentionPlan<'_>,
    ) -> Result<(Array, Array)> {
        self.forward_guided(img, txt, temb, plan, None)
    }

    /// [`Self::forward`] with optional NAG (SW-7519); `txt` then holds both contexts' rows.
    pub(crate) fn forward_guided(
        &self,
        img: &Array,
        txt: &Array,
        temb: &Array,
        plan: mlx_gen::attention::AttentionPlan<'_>,
        nag: Option<AttnNag<'_>>,
    ) -> Result<(Array, Array)> {
        // Image-stream norm1: plain AdaLN-zero (6 chunks) OR SD35AdaLayerNormZeroX (9 chunks). In the
        // dual case the extra (norm_img2, gate_msa2) drive the second `attn2` self-attention branch.
        let (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, dual_mod) =
            match &self.norm1 {
                ImageNorm::Zero(zero) => {
                    let (s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp) = zero.forward(temb)?;
                    (s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp, None)
                }
                ImageNorm::ZeroX(zerox) => {
                    let (s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp, s_msa2, sc_msa2, g_msa2) =
                        zerox.forward(temb)?;
                    // norm_img2 = norm(img)·(1+scale_msa2) + shift_msa2 (diffusers SD35AdaLayerNormZeroX).
                    let norm_img2 = modulated_layer_norm(img, &s_msa2, &sc_msa2)?;
                    (
                        s_msa,
                        sc_msa,
                        g_msa,
                        s_mlp,
                        sc_mlp,
                        g_mlp,
                        Some((norm_img2, g_msa2)),
                    )
                }
            };
        let norm_img = modulated_layer_norm(img, &shift_msa, &scale_msa)?;

        // A dual-attention block must carry `attn2` (and vice versa) — guard the wiring invariant.
        if dual_mod.is_some() != self.attn2.is_some() {
            return Err(Error::Msg(
                "sd3 MMDiT-X block: norm1 (9-chunk) and attn2 presence must agree".into(),
            ));
        }

        // Applies the joint-attn image residual, then (if dual) the attn2 residual, then the MLP —
        // matching diffusers `JointTransformerBlock.forward` residual ORDER exactly.
        let finish_image = |img_attn: &Array| -> Result<Array> {
            let mut img = gated(img, &gate_msa, img_attn)?;
            if let (Some((norm_img2, gate_msa2)), Some(attn2)) = (&dual_mod, &self.attn2) {
                let attn2_out = attn2.forward(norm_img2, plan)?;
                img = gated(&img, gate_msa2, &attn2_out)?;
            }
            let norm_img_mlp = modulated_layer_norm(&img, &shift_mlp, &scale_mlp)?;
            let img_ff = self.ff.forward(&norm_img_mlp)?;
            gated(&img, &gate_mlp, &img_ff)
        };

        match &self.norm1_context {
            // ---- non-final block: full joint update of both streams --------------------------
            ContextNorm::Zero(zero) => {
                let (c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp) =
                    zero.forward(temb)?;
                let norm_txt = modulated_layer_norm(txt, &c_shift_msa, &c_scale_msa)?;

                let (img_attn, txt_attn) = self.attn.forward(&norm_img, &norm_txt, plan, nag)?;
                let txt_attn = txt_attn.ok_or_else(|| {
                    Error::Msg("sd3 non-final block: missing text attention output".into())
                })?;

                let img = finish_image(&img_attn)?;

                let mut txt = gated(txt, &c_gate_msa, &txt_attn)?;
                let norm_txt2 = modulated_layer_norm(&txt, &c_shift_mlp, &c_scale_mlp)?;
                let ff_context = self
                    .ff_context
                    .as_ref()
                    .ok_or_else(|| Error::Msg("sd3 non-final block: missing ff_context".into()))?;
                let txt_ff = ff_context.forward(&norm_txt2)?;
                txt = gated(&txt, &c_gate_mlp, &txt_ff)?;

                Ok((img, txt))
            }
            // ---- final block (context_pre_only): only the image stream is updated --------------
            ContextNorm::Continuous(cont) => {
                let (c_shift, c_scale) = cont.forward(temb)?;
                let norm_txt = modulated_layer_norm(txt, &c_shift, &c_scale)?;

                let (img_attn, _txt_attn) = self.attn.forward(&norm_img, &norm_txt, plan, nag)?;

                let img = finish_image(&img_attn)?;

                // Text stream is read-only after this block — return it untouched.
                Ok((img, txt.clone()))
            }
        }
    }
}

/// LoRA target routing inside one joint block: `attn` (the joint double-stream attention), `attn2`
/// (the MMDiT-X second image-stream attention, dual blocks only), `ff` / `ff_context` (the GELU FFNs).
/// The adaLN modulation linears are reachable but excluded from enumeration (not the default LoRA
/// surface; the trainer's suffix-match would not select them anyway).
impl AdaptableHost for JointBlock {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["attn", rest @ ..] => self.attn.adaptable_mut(rest),
            ["attn2", rest @ ..] => self.attn2.as_mut()?.adaptable_mut(rest),
            ["ff", rest @ ..] => self.ff.adaptable_mut(rest),
            ["ff_context", rest @ ..] => self.ff_context.as_mut()?.adaptable_mut(rest),
            _ => None,
        }
    }

    /// SC-18319: an intermediate hop on the way to a fused leaf MUST forward the probe. The trait's
    /// default would delegate to `adaptable_mut` here and unfuse the attention below it.
    fn adaptable_facts(&mut self, path: &[&str]) -> Option<LinearFacts> {
        match path {
            ["attn", rest @ ..] => self.attn.adaptable_facts(rest),
            ["attn2", rest @ ..] => self.attn2.as_mut()?.adaptable_facts(rest),
            ["ff", rest @ ..] => self.ff.adaptable_facts(rest),
            ["ff_context", rest @ ..] => self.ff_context.as_mut()?.adaptable_facts(rest),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = prefixed_paths("attn", &self.attn);
        if let Some(a2) = &self.attn2 {
            out.extend(prefixed_paths("attn2", a2));
        }
        out.extend(prefixed_paths("ff", &self.ff));
        if let Some(ff) = &self.ff_context {
            out.extend(prefixed_paths("ff_context", ff));
        }
        out
    }
}

// ----------------------------------------------------------------------------------------------
// Patch embed (learned 2D pos_embed, NO RoPE).
// ----------------------------------------------------------------------------------------------

struct PatchEmbed {
    /// NHWC `[hidden, patch, patch, in_channels]` patchify conv.
    proj_w: Array,
    proj_b: Array,
    /// The learned positional table, reshaped to `[1, max, max, hidden]` for cropping.
    pos_embed: Array,
    patch: i32,
    pos_embed_max_size: i32,
    hidden: i32,
}

impl PatchEmbed {
    fn from_weights(w: &Weights, arch: &Sd3Arch) -> Result<Self> {
        let hidden = arch.hidden() as i32;
        let patch = arch.patch_size as i32;
        let in_ch = arch.in_channels as i32;
        let max = arch.pos_embed_max_size as i32;
        // diffusers conv weight is NCHW `[hidden, in, patch, patch]`; mlx conv2d wants NHWC
        // `[out, kH, kW, in]`.
        let proj_w = w
            .require("pos_embed.proj.weight")?
            .transpose_axes(&[0, 2, 3, 1])?;
        let proj_b = w.require("pos_embed.proj.bias")?.clone();
        // `[1, max*max, hidden]` → `[1, max, max, hidden]` for the centered crop.
        let pos_embed = w
            .require("pos_embed.pos_embed")?
            .reshape(&[1, max, max, hidden])?;
        let _ = in_ch; // shape is asserted by the converter/validator, not re-checked here.
        Ok(Self {
            proj_w,
            proj_b,
            pos_embed,
            patch,
            pos_embed_max_size: max,
            hidden,
        })
    }

    /// Crop the learned positional table to a `(ph, pw)` patch grid, centered, exactly as diffusers
    /// `PatchEmbed.cropped_pos_embed`: `top = (max - ph)//2`, `left = (max - pw)//2`, slice
    /// `[top:top+ph, left:left+pw]`, flatten to `[1, ph*pw, hidden]`.
    fn cropped_pos_embed(&self, ph: i32, pw: i32) -> Result<Array> {
        if ph > self.pos_embed_max_size || pw > self.pos_embed_max_size {
            return Err(Error::Msg(format!(
                "sd3 pos_embed: patch grid {ph}x{pw} exceeds pos_embed_max_size {}",
                self.pos_embed_max_size
            )));
        }
        let top = (self.pos_embed_max_size - ph) / 2;
        let left = (self.pos_embed_max_size - pw) / 2;
        let rows = Array::from_slice(&(top..top + ph).collect::<Vec<i32>>(), &[ph]);
        let cols = Array::from_slice(&(left..left + pw).collect::<Vec<i32>>(), &[pw]);
        let cropped = self
            .pos_embed
            .take_axis(&rows, 1)? // [1, ph, max, hidden]
            .take_axis(&cols, 2)?; // [1, ph, pw, hidden]
        Ok(cropped.reshape(&[1, ph * pw, self.hidden])?)
    }

    /// Cast the patchify conv weight/bias to the training compute `dtype` (T2). The learned
    /// `pos_embed` table stays f32 (it is added on-the-fly cast to the token dtype in `forward`).
    /// Inference never calls this.
    fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        if self.proj_w.dtype() != dtype {
            self.proj_w = self.proj_w.as_dtype(dtype)?;
        }
        if self.proj_b.dtype() != dtype {
            self.proj_b = self.proj_b.as_dtype(dtype)?;
        }
        Ok(())
    }

    /// `latent [B, in_ch, H, W]` (compute dtype) → `(tokens [B, ph*pw, hidden], ph, pw)`.
    fn forward(&self, latent: &Array) -> Result<(Array, i32, i32)> {
        let sh = latent.shape();
        let (h, ww) = (sh[2], sh[3]);
        let (ph, pw) = (h / self.patch, ww / self.patch);
        // NCHW → NHWC for the conv. The conv weight/bias and the latent must share a dtype (set by
        // `cast_weights` in training; f32 in inference) — cast the latent to the conv weight's dtype.
        let x = latent
            .transpose_axes(&[0, 2, 3, 1])?
            .as_dtype(self.proj_w.dtype())?;
        // conv2d, stride = patch, padding 0 → `[B, ph, pw, hidden]`.
        let conv = conv2d(&x, &self.proj_w, Some(&self.proj_b), self.patch, 0)?;
        let b = conv.shape()[0];
        let tokens = conv.reshape(&[b, ph * pw, self.hidden])?; // flatten(2).transpose -> NHWC flatten is row-major (h,w)
        let pos = self.cropped_pos_embed(ph, pw)?.as_dtype(tokens.dtype())?;
        Ok((mlx_rs::ops::add(&tokens, &pos)?, ph, pw))
    }
}

// ----------------------------------------------------------------------------------------------
// Combined timestep + pooled-text embedder.
// ----------------------------------------------------------------------------------------------

struct TimeTextEmbed {
    ts_l1: AdaptableLinear,
    ts_l2: AdaptableLinear,
    txt_l1: AdaptableLinear,
    txt_l2: AdaptableLinear,
    time_proj_dim: usize,
}

impl TimeTextEmbed {
    fn from_weights(w: &Weights, arch: &Sd3Arch) -> Result<Self> {
        Ok(Self {
            ts_l1: lin(w, "time_text_embed.timestep_embedder.linear_1")?,
            ts_l2: lin(w, "time_text_embed.timestep_embedder.linear_2")?,
            txt_l1: lin(w, "time_text_embed.text_embedder.linear_1")?,
            txt_l2: lin(w, "time_text_embed.text_embedder.linear_2")?,
            time_proj_dim: arch.time_proj_dim,
        })
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        for p in [
            &mut self.ts_l1,
            &mut self.ts_l2,
            &mut self.txt_l1,
            &mut self.txt_l2,
        ] {
            p.quantize(bits, None)?;
        }
        Ok(())
    }

    /// Cast the four embedder Linears to the training compute `dtype` (T2). Inference never calls this.
    fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        for p in [
            &mut self.ts_l1,
            &mut self.ts_l2,
            &mut self.txt_l1,
            &mut self.txt_l2,
        ] {
            p.cast_weights(dtype)?;
        }
        Ok(())
    }

    /// `(timestep [B], pooled [B, pooled_dim])` → `temb [B, hidden]`.
    fn forward(&self, timestep: &Array, pooled: &Array) -> Result<Array> {
        // The embedder Linears run at their loaded dtype (f32 inference / bf16 training). Follow the
        // timestep-embedder weight dtype so the sinusoidal proj and the pooled vector match it (f32
        // when quantized or dense-f32 — the inference default).
        let dt = self.ts_l1.weight_dtype().unwrap_or(Dtype::Float32);
        // Sinusoidal timestep proj (diffusers `Timesteps(256, flip_sin_to_cos=True, shift=0)`).
        let t_proj = timestep_sincos(
            timestep,
            self.time_proj_dim,
            TIME_MAX_PERIOD,
            TIME_DOWNSCALE_FREQ_SHIFT,
        )?
        .as_dtype(dt)?;
        // timestep_embedder: linear_1 → SiLU → linear_2.
        let t = self.ts_l2.forward(&silu(&self.ts_l1.forward(&t_proj)?)?)?;
        // text_embedder (PixArtAlphaTextProjection): linear_1 → SiLU → linear_2.
        let pooled = pooled.as_dtype(dt)?;
        let p = self
            .txt_l2
            .forward(&silu(&self.txt_l1.forward(&pooled)?)?)?;
        Ok(mlx_rs::ops::add(&t, &p)?)
    }
}

// ----------------------------------------------------------------------------------------------
// The MMDiT-Large transformer.
// ----------------------------------------------------------------------------------------------

/// SD3.5 `SD3Transformer2DModel` — arch-driven across variants: `Sd3Arch::large()` builds the
/// all-plain Large / Large-Turbo MMDiT (38 joint blocks, no `attn2`), and `Sd3Arch::medium()` builds
/// the MMDiT-X (24 blocks; the leading `dual_attention_layers` blocks carry `attn2` + the 9-chunk
/// `norm1`). Block topology is selected per-index by [`Sd3Arch::is_dual_attention_block`].
pub struct Sd3Transformer {
    arch: Sd3Arch,
    patch_embed: PatchEmbed,
    time_text_embed: TimeTextEmbed,
    context_embedder: AdaptableLinear,
    blocks: Vec<JointBlock>,
    block_stream: Option<crate::residency::Sd3BlockStream>,
    /// Whether the snapshot loaded pre-quantized Q4/Q8 weights (`SW-7436`); retained across
    /// [`Self::release_resident_blocks`] so `is_quantized()` stays truthful during 1-block streaming.
    prequantized: bool,
    /// Runtime Q4/Q8 bit-width applied in-memory to a dense snapshot (`SW-7436`), replayed by
    /// [`Self::load_train_block`] on streamed dense blocks before `cast_weights`.
    pub(crate) runtime_quant_bits: Option<i32>,
    norm_out: AdaLnContinuous,
    proj_out: AdaptableLinear,
}

impl Sd3Transformer {
    /// Load from a weight map (diffusers `SD3Transformer2DModel` keys, the identity-converted MLX
    /// set). Every Linear is loaded via `lin`, which auto-detects a pre-quantized packed snapshot
    /// (`{key}.scales` present → [`AdaptableLinear::from_quantized_parts`]) vs a dense bf16 one.
    pub fn from_weights(w: &Weights, arch: &Sd3Arch) -> Result<Self> {
        let heads = arch.num_heads as i32;
        let head_dim = arch.head_dim as i32;
        let mut blocks = Vec::with_capacity(arch.num_layers);
        for i in 0..arch.num_layers {
            let is_last = i + 1 == arch.num_layers;
            let is_dual = arch.is_dual_attention_block(i);
            blocks.push(JointBlock::from_weights(
                w, i, is_last, is_dual, heads, head_dim,
            )?);
        }
        let context_embedder = lin(w, "context_embedder")?;
        let proj_out = lin(w, "proj_out")?;
        let prequantized = context_embedder.is_quantized()
            || proj_out.is_quantized()
            || blocks.first().is_some_and(|b| b.attn.to_out.is_quantized());
        Ok(Self {
            arch: *arch,
            patch_embed: PatchEmbed::from_weights(w, arch)?,
            time_text_embed: TimeTextEmbed::from_weights(w, arch)?,
            context_embedder,
            blocks,
            block_stream: None,
            prequantized,
            runtime_quant_bits: None,
            norm_out: AdaLnContinuous::from_weights(w, "norm_out")?,
            proj_out,
        })
    }

    /// Convenience: load directly from a `transformer/` dir (dense or pre-quantized). Packed-vs-dense
    /// is auto-detected per Linear from the on-disk tensor set (no `quantization` manifest needed).
    pub fn from_dir(transformer_dir: &std::path::Path, arch: &Sd3Arch) -> Result<Self> {
        let w = Weights::from_dir(transformer_dir)?;
        let transformer = Self::from_weights(&w, arch)?;
        // Materialize at load (sc-24245; see `crate::loader::load_transformer_with`).
        w.materialize_accessed()?;
        Ok(transformer)
    }

    /// Quantize every Linear in the transformer to Q4/Q8 in place (group_size 64) — the consume-side
    /// equivalent of loading an already-packed checkpoint. The four per-block qk-RMSNorms and the
    /// learned `pos_embed` table stay dense (matching [`crate::convert::quantize_sd3_transformer`]).
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        let was_quantized = self.is_quantized();
        self.time_text_embed.quantize(bits)?;
        self.context_embedder.quantize(bits, None)?;
        for b in &mut self.blocks {
            b.quantize(bits)?;
        }
        self.norm_out.quantize(bits)?;
        self.proj_out.quantize(bits, None)?;
        if !was_quantized {
            self.runtime_quant_bits = Some(bits);
        }
        Ok(())
    }

    pub fn arch(&self) -> &Sd3Arch {
        &self.arch
    }

    /// The transformer's loaded base-weight dtype, probed from the dense `context_embedder` weight:
    /// `bf16` for an SD3.5-large checkpoint on disk (and after [`cast_weights`](Self::cast_weights)
    /// to bf16 in training), `f32` for an f32 load, `f32` for any quantized base (the packed weight
    /// has no logical activation dtype). The trainer uses it to detect whether a
    /// [`cast_weights`](Self::cast_weights) is needed to reach its train dtype; it is NOT the
    /// inference activation dtype. Inference always runs f32 activations regardless of this — see
    /// [`forward`](Self::forward).
    pub fn compute_dtype(&self) -> Dtype {
        self.context_embedder
            .weight_dtype()
            .unwrap_or(Dtype::Float32)
    }

    /// Whether the transformer carries a packed Q4/Q8 quantized base (`SW-7436`).
    pub fn is_quantized(&self) -> bool {
        self.prequantized
            || self.runtime_quant_bits.is_some()
            || self.context_embedder.is_quantized()
            || self.proj_out.is_quantized()
            || self
                .blocks
                .first()
                .is_some_and(|b| b.attn.to_out.is_quantized())
    }

    /// The number of joint `transformer_blocks` — the trainer's gradient-checkpoint bookkeeping
    /// indexes per block.
    pub fn num_blocks(&self) -> usize {
        self.block_stream.as_ref().map_or(
            self.arch.num_layers,
            crate::residency::Sd3BlockStream::blocks,
        )
    }

    /// Per-block and trunk byte estimates derived from the SD3 architecture tensor table (`SW-7433`).
    pub(crate) fn residency_weight_bytes(&self, dtype: Dtype) -> (u64, Vec<u64>) {
        let elem_bytes = match dtype {
            Dtype::Bfloat16 | Dtype::Float16 => 2u64,
            _ => 4u64,
        };
        let mut trunk = 0u64;
        let mut blocks = vec![0u64; self.arch.num_layers];
        for entry in crate::convert::expected_transformer_tensors(&self.arch) {
            let elems: u64 = entry.shape.iter().map(|&d| d as u64).product();
            let bytes = elems.saturating_mul(elem_bytes);
            if let Some(rest) = entry.key.strip_prefix("transformer_blocks.") {
                if let Some((idx_str, _)) = rest.split_once('.') {
                    if let Ok(idx) = idx_str.parse::<usize>() {
                        if idx < blocks.len() {
                            blocks[idx] = blocks[idx].saturating_add(bytes);
                            continue;
                        }
                    }
                }
            }
            trunk = trunk.saturating_add(bytes);
        }
        (trunk, blocks)
    }

    /// Plan resident vs 1-block-window streamed training residency (`SW-7433`).
    pub(crate) fn block_residency_plan(
        &self,
        cfg: &mlx_gen::TrainingConfig,
        dtype: Dtype,
        non_block_step_bytes: u64,
        budget_bytes: Option<u64>,
    ) -> Result<gen_core_train::block_residency::TrainerBlockResidencyPlan> {
        let (trunk, blocks) = self.residency_weight_bytes(dtype);
        mlx_gen::train::block_swap::plan_block_residency(
            cfg,
            trunk,
            blocks,
            non_block_step_bytes,
            budget_bytes,
        )
    }

    /// Release resident joint blocks for 1-block-window streamed training (`SW-7433`).
    pub(crate) fn release_resident_blocks(&mut self) -> usize {
        let count = self.blocks.len();
        self.blocks.clear();
        mlx_rs::memory::clear_cache();
        count
    }

    /// Load a single joint block from lazy disk weights (or clone resident block `index`).
    pub(crate) fn load_train_block(
        &self,
        source: Option<&mlx_gen::train::block_swap::LazyBlockWeights>,
        index: usize,
        dtype: Dtype,
    ) -> Result<JointBlock> {
        if let Some(src) = source {
            let view = src.open_view()?;
            let is_last = index + 1 == self.arch.num_layers;
            let is_dual = self.arch.is_dual_attention_block(index);
            let mut blk = JointBlock::from_weights(
                &view,
                index,
                is_last,
                is_dual,
                self.arch.num_heads as i32,
                self.arch.head_dim as i32,
            )?;
            if let Some(bits) = self.runtime_quant_bits {
                blk.quantize(bits)?;
            }
            blk.cast_weights(dtype)?;
            Ok(blk)
        } else {
            self.blocks.get(index).cloned().ok_or_else(|| {
                Error::Msg(format!(
                    "sd3: block {index} unavailable after resident blocks were released"
                ))
            })
        }
    }

    /// Compute pre-block trunk activations `(img0, txt0, temb, ph, pw)` for 1-block streaming (`SW-7433`).
    pub(crate) fn train_pre_blocks(
        &self,
        latent: &Array,
        context: &Array,
        pooled: &Array,
        timestep: &Array,
        dt: Dtype,
    ) -> Result<(Array, Array, Array, i32, i32)> {
        let latent = latent.as_dtype(dt)?;
        let context = context.as_dtype(dt)?;
        let (img0, ph, pw) = self.patch_embed.forward(&latent)?;
        let temb = self.time_text_embed.forward(timestep, pooled)?;
        let txt0 = self.context_embedder.forward(&context)?;
        Ok((img0, txt0, temb, ph, pw))
    }

    /// Compute post-block trunk velocity output in f32 (`SW-7433`), installing any tail-trunk
    /// (`norm_out.*`, `proj_out`) LoRA factors on a lightweight cloned head so `self` stays shared.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn train_post_blocks_with_params(
        &self,
        img: &Array,
        temb: &Array,
        ph: i32,
        pw: i32,
        adapter: &mlx_gen::train::lora::TrainAdapter,
        tail_params: &LoraParams,
        alpha: f32,
        lora_dtype: Option<Dtype>,
    ) -> Result<Array> {
        let mut norm_out = self.norm_out.clone();
        let mut proj_out = self.proj_out.clone();
        if !tail_params.is_empty() {
            struct TailHost<'a> {
                norm_out: &'a mut AdaLnContinuous,
                proj_out: &'a mut AdaptableLinear,
            }
            impl AdaptableHost for TailHost<'_> {
                fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
                    match path {
                        ["norm_out", "linear"] => Some(&mut self.norm_out.linear),
                        ["proj_out"] => Some(self.proj_out),
                        _ => None,
                    }
                }
                fn adaptable_paths(&self) -> Vec<String> {
                    vec!["norm_out.linear".into(), "proj_out".into()]
                }
            }
            let mut host = TailHost {
                norm_out: &mut norm_out,
                proj_out: &mut proj_out,
            };
            if let mlx_gen::train::lora::TrainAdapter::Lora { targets } = adapter {
                for target_spec in targets {
                    if target_spec.path == "norm_out.linear" || target_spec.path == "proj_out" {
                        mlx_gen::train::lora::install_training_lora_as(
                            &mut host,
                            tail_params,
                            std::slice::from_ref(target_spec),
                            alpha,
                            lora_dtype,
                        )?;
                    }
                }
            }
        }
        let (shift, scale) = norm_out.forward(temb)?;
        let img = modulated_layer_norm(img, &shift, &scale)?;
        let img = proj_out.forward(&img)?;
        Ok(self.unpatchify(&img, ph, pw)?.as_dtype(Dtype::Float32)?)
    }

    /// Run one streamed joint block with block-local LoRA factors installed (`SW-7433`).
    pub(crate) fn forward_train_block(
        index: usize,
        block: &mut JointBlock,
        state: &[Array],
        locals: &[String],
        block_params: &LoraParams,
        alpha: f32,
    ) -> Result<Vec<Array>> {
        let hdt = state[0].dtype();
        for local in locals {
            let ak = format!("transformer_blocks.{index}.{local}.lora_a");
            let bk = format!("transformer_blocks.{index}.{local}.lora_b");
            let a = block_params
                .get(ak.as_str())
                .ok_or_else(|| Error::Msg(format!("LoRA param missing: {ak}")))?
                .t()
                .as_dtype(hdt)?;
            let rank = a.shape()[1] as f32;
            let bb = block_params
                .get(bk.as_str())
                .ok_or_else(|| Error::Msg(format!("LoRA param missing: {bk}")))?
                .t()
                .multiply(Array::from_slice(&[alpha / rank], &[1]))?
                .as_dtype(hdt)?;
            let segs: Vec<&str> = local.split('.').collect();
            block
                .adaptable_mut(&segs)
                .ok_or_else(|| Error::Msg(format!("streamed LoRA target not found: {local}")))?
                .set_training_adapters(vec![Adapter::Lora {
                    a,
                    b: bb,
                    scale: 1.0,
                }]);
        }
        let (img_o, txt_o) = block.forward(
            &state[0],
            &state[1],
            &state[2],
            mlx_gen::attention::AttentionPlan::UNBOUNDED,
        )?;
        Ok(vec![img_o, txt_o, state[2].clone()])
    }

    pub(crate) fn with_block_stream(
        mut self,
        inventory: crate::artifact_inventory::Sd3ArtifactInventory,
        arch: Sd3Arch,
        quantize: Option<mlx_gen::Quant>,
    ) -> Self {
        self.block_stream = Some(crate::residency::Sd3BlockStream::new(
            inventory, arch, quantize,
        ));
        self
    }

    pub(crate) fn finalize_block_stream(&mut self) -> Result<()> {
        let Some(stream) = &self.block_stream else {
            return Ok(());
        };
        crate::residency::evict_resident_blocks(&mut self.blocks, stream.blocks())
    }

    /// Cast the whole MMDiT to the training compute `dtype` in place (T2 sc-7883). Covers every
    /// adaptable Linear (patch-embed conv, time/text embedders, context embedder, all block attn/FFN +
    /// adaLN linears, output norm, proj_out). The per-head qk-RMSNorm weights and the learned
    /// `pos_embed` table stay f32 (norms reduce in f32; pos_embed is added cast-on-the-fly). Destructive
    /// for a narrowing cast (f32→bf16) — reload for f32. Inference never calls this.
    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.patch_embed.cast_weights(dtype)?;
        self.time_text_embed.cast_weights(dtype)?;
        self.context_embedder.cast_weights(dtype)?;
        for b in &mut self.blocks {
            b.cast_weights(dtype)?;
        }
        self.norm_out.cast_weights(dtype)?;
        self.proj_out.cast_weights(dtype)?;
        Ok(())
    }

    /// Toggle SDPA-segment gradient checkpointing on every block's attention(s) (T2, training only).
    /// Numerically identical to the retained backward; the trainer turns it OFF when whole-block
    /// checkpointing is on (the block recompute already covers attention). Inference never calls it.
    pub fn set_sdpa_checkpoint(&mut self, on: bool) {
        for b in &mut self.blocks {
            b.set_sdpa_checkpoint(on);
        }
    }

    /// MMDiT forward (noise prediction). Inputs:
    ///   * `latent`   `[B, in_channels, H, W]` (the 16-ch noisy latent),
    ///   * `context`  `[B, ctx_seq, joint_attention_dim]` (= `[B, 333, 4096]` from E2),
    ///   * `pooled`   `[B, pooled_projection_dim]` (= `[B, 2048]` from E2),
    ///   * `timestep` `[B]` (the continuous flow-match timestep, **σ·1000** diffusers scale).
    ///
    /// Returns `[B, out_channels, H, W]` (the predicted velocity/noise latent), always cast back to
    /// **f32** so the caller's sampler / loss math is dtype-stable.
    ///
    /// INFERENCE entry point: the body runs **f32 activations unconditionally**, independent of the
    /// loaded base-weight dtype. SD3.5-large dense weights are bf16 on disk (and quant keeps a packed
    /// base), but casting the activations to f32 promotes every base matmul to f32, so dense AND
    /// quantized inference are f32-exact — exactly the path every E5/E6/M3 real-weight smoke validated.
    /// The activation dtype must NOT follow the base weight dtype here. The bf16 training path goes
    /// through [`forward_with`](Self::forward_with) /
    /// [`forward_with_blocks_checkpointed`](Self::forward_with_blocks_checkpointed), which drive the
    /// compute dtype explicitly.
    pub fn forward(
        &self,
        latent: &Array,
        context: &Array,
        pooled: &Array,
        timestep: &Array,
    ) -> Result<Array> {
        // f32-exact inference: do NOT follow the base weight dtype (see method docs). The training
        // seam is the only caller that runs the body in bf16, via `forward_with`.
        self.forward_inference(
            latent,
            context,
            pooled,
            timestep,
            mlx_gen::attention::AttentionPlan::UNBOUNDED,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_inference(
        &self,
        latent: &Array,
        context: &Array,
        pooled: &Array,
        timestep: &Array,
        plan: mlx_gen::attention::AttentionPlan<'_>,
        window: Option<(usize, &mlx_gen::CancelFlag)>,
    ) -> Result<Array> {
        self.forward_guided(latent, context, pooled, timestep, plan, window, None)
    }

    /// [`Self::forward_inference`] with optional NAG (SW-7519). With `nag`, `context` holds the
    /// positive context rows followed by the negative ones and `pooled` is the positive prompt's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_guided(
        &self,
        latent: &Array,
        context: &Array,
        pooled: &Array,
        timestep: &Array,
        plan: mlx_gen::attention::AttentionPlan<'_>,
        window: Option<(usize, &mlx_gen::CancelFlag)>,
        nag: Option<Sd3Nag<'_>>,
    ) -> Result<Array> {
        self.forward_body(
            latent,
            context,
            pooled,
            timestep,
            Dtype::Float32,
            plan,
            window,
            nag,
        )
    }

    /// MMDiT forward at an explicitly-chosen compute `dtype` — the shared body behind
    /// [`forward`](Self::forward) (which always passes `f32`) and the training non-checkpointed path
    /// (which passes the bf16 train dtype). Driving the dtype as a parameter — rather than probing the
    /// base weight via [`compute_dtype`](Self::compute_dtype) — keeps inference f32-exact regardless of
    /// the on-disk weight dtype while letting bf16 training run the heavy matmuls in bf16 (mirrors how
    /// Krea / z-image separate inference vs training compute dtype). Returns the velocity cast back to
    /// f32. See [`forward`](Self::forward) for the input/output shapes.
    pub fn forward_with(
        &self,
        latent: &Array,
        context: &Array,
        pooled: &Array,
        timestep: &Array,
        dt: Dtype,
    ) -> Result<Array> {
        self.forward_body(
            latent,
            context,
            pooled,
            timestep,
            dt,
            mlx_gen::attention::AttentionPlan::UNBOUNDED,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_body(
        &self,
        latent: &Array,
        context: &Array,
        pooled: &Array,
        timestep: &Array,
        dt: Dtype,
        plan: mlx_gen::attention::AttentionPlan<'_>,
        window: Option<(usize, &mlx_gen::CancelFlag)>,
        nag: Option<Sd3Nag<'_>>,
    ) -> Result<Array> {
        let latent = latent.as_dtype(dt)?;
        let context = context.as_dtype(dt)?;

        // 1. patchify + learned pos_embed (NO RoPE).
        let (mut img, ph, pw) = self.patch_embed.forward(&latent)?;
        // 2. time + pooled-text embed → temb [B, hidden].
        let temb = self.time_text_embed.forward(timestep, pooled)?;
        // 3. project the joint context to hidden width.
        let txt = self.context_embedder.forward(&context)?;
        let layout = nag
            .map(|nag| {
                nag_layout(
                    img.shape()[1],
                    nag.positive_rows,
                    txt.shape()[1] - nag.positive_rows,
                )
            })
            .transpose()?;
        let nag = nag.zip(layout.as_ref()).map(|(nag, layout)| AttnNag {
            layout,
            config: nag.config,
        });

        // 4. joint blocks (Large: 38 plain; Medium MMDiT-X: 13 dual-attention + 11 plain).
        if let Some((window_size, cancel)) = window {
            if window_size != 1 {
                return Err(Error::Unsupported(format!(
                    "sd3: only a one-block transformer window is implemented (got {window_size})"
                )));
            }
            let stream = self.block_stream.as_ref().ok_or_else(|| {
                Error::Unsupported(
                    "sd3: transformer streaming requested for an unverified resident artifact"
                        .to_owned(),
                )
            })?;
            let stack = mlx_gen::block_stack::MlxBlockStack::new(
                mlx_gen::block_stack::BlockStackLayout::single_group(
                    "sd3_mmdit",
                    mlx_gen::block_stack::BlockGroupLayout::new(
                        "transformer_blocks",
                        "transformer_blocks.",
                        mlx_gen::block_stack::BlockGroupKind::DoubleStream,
                        stream.blocks(),
                    )
                    .with_streamable(true)
                    .with_default_window_size(Some(1)),
                ),
            )?;
            let config = mlx_gen::block_stack::BlockStackConfig::windowed(window_size);
            let mut hooks = mlx_gen::step_cache::StepCachePairFirstBlockHooks::new(
                mlx_gen::block_stack::NoopBlockHooks,
            );
            let ((next_img, _), _diag) = stack.run_streamed(
                0,
                &config,
                cancel,
                (img, txt),
                &mut hooks,
                || stream.open(),
                |view, index| stream.materialize(view, index),
                |(i, t)| {
                    MlxExecPolicy::new().materialize_all([i, t])?;
                    stream.verify_materialized_window()
                },
                |block, (i, t), _kv, _ctx| block.forward_guided(&i, &t, &temb, plan, nag),
            )?;
            #[cfg(feature = "model-inference-proof")]
            println!(
                "SD3_WINDOW_DIAGNOSTICS blocks={} materialized={} evictions={}",
                _diag.blocks_executed, _diag.blocks_materialized, _diag.evictions
            );
            img = next_img;
        } else {
            let Some((first_block, rest_blocks)) = self.blocks.split_first() else {
                return Err(Error::Unsupported(
                    "sd3: resident transformer blocks were evicted; select the advertised one-block window"
                        .to_owned(),
                ));
            };
            img = mlx_gen::step_cache::run_pair_primary(
                self.blocks.len(),
                img,
                txt,
                |cur_img, cur_txt| first_block.forward_guided(&cur_img, &cur_txt, &temb, plan, nag),
                |mut cur_img, mut cur_txt| {
                    for block in rest_blocks {
                        let (i, t) = block.forward_guided(&cur_img, &cur_txt, &temb, plan, nag)?;
                        cur_img = i;
                        cur_txt = t;
                    }
                    Ok(cur_img)
                },
            )?;
        }

        // 5. AdaLN-continuous output norm + proj_out.
        let (shift, scale) = self.norm_out.forward(&temb)?;
        let img = modulated_layer_norm(&img, &shift, &scale)?;
        let img = self.proj_out.forward(&img)?; // [B, ph*pw, patch*patch*out_ch]

        // 6. unpatchify → [B, out_ch, H, W], in f32 (sampler / loss math is dtype-stable).
        Ok(self.unpatchify(&img, ph, pw)?.as_dtype(Dtype::Float32)?)
    }

    /// Training velocity prediction with **per-joint-block gradient checkpointing** (T2 sc-7883). The
    /// embed/fuse preamble + the output head run normally; each of the `num_blocks` joint blocks runs
    /// inside an `mlx::checkpoint` segment whose explicit inputs are the `(img, txt)` hidden states plus
    /// that block's trainable LoRA factors — so the backward recomputes the block instead of retaining
    /// its activations (bounding the first-step working set for the 8.1B Large), while gradients still
    /// flow to the LoRA params. `block_local_targets[i]` lists the adapter-routable LOCAL paths (e.g.
    /// `"attn.to_q"`) trained on block `i`, in the order their factors are threaded as checkpoint
    /// inputs. Blocks with no trained targets still run checkpointed (hidden-only). Training-only:
    /// `dt` is the explicitly-chosen compute dtype (the bf16 train dtype, or f32) — driven as a
    /// parameter for the same reason as [`forward_with`](Self::forward_with), never probed from the
    /// base weight. Numerically identical to [`forward_with`](Self::forward_with) at the same `dt`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_blocks_checkpointed(
        &self,
        latent: &Array,
        context: &Array,
        pooled: &Array,
        timestep: &Array,
        params: &LoraParams,
        block_local_targets: &[Vec<String>],
        alpha: f32,
        dt: Dtype,
    ) -> Result<Array> {
        let latent = latent.as_dtype(dt)?;
        let context = context.as_dtype(dt)?;

        let (img0, ph, pw) = self.patch_embed.forward(&latent)?;
        let temb = self.time_text_embed.forward(timestep, pooled)?;
        let txt0 = self.context_embedder.forward(&context)?;

        let mut img = img0;
        let mut txt = txt0;
        for (i, block) in self.blocks.iter().enumerate() {
            // Cheap clone (Arrays are refcounted): the closure must OWN its state because the backward
            // recompute runs after this frame is gone. `set_adapters` inside the closure replaces
            // whatever the clone carried with the explicit-input LoRA, so any caller-installed block
            // adapters are moot here.
            let mut b = block.clone();
            let locals = block_local_targets.get(i).cloned().unwrap_or_default();
            let temb_c = temb.clone();

            // Threaded inputs: [img, txt, a_0, b_0, a_1, b_1, …] (raw `[r,in]`/`[out,r]` factors).
            let mut inputs: Vec<Array> = Vec::with_capacity(2 + 2 * locals.len());
            inputs.push(img.clone());
            inputs.push(txt.clone());
            for local in &locals {
                let ak = format!("transformer_blocks.{i}.{local}.lora_a");
                let bk = format!("transformer_blocks.{i}.{local}.lora_b");
                inputs.push(
                    params
                        .get(ak.as_str())
                        .ok_or_else(|| Error::Msg(format!("LoRA param missing: {ak}")))?
                        .clone(),
                );
                inputs.push(
                    params
                        .get(bk.as_str())
                        .ok_or_else(|| Error::Msg(format!("LoRA param missing: {bk}")))?
                        .clone(),
                );
            }

            let alpha_c = alpha;
            let mut seg = checkpoint(move |inp: &[Array]| -> MlxResult<Vec<Array>> {
                // Reinstall the explicit-input factors with the SAME `(transpose, alpha/rank fold,
                // scale = 1)` `install_training_lora` applies, so the checkpointed block forward is
                // numerically identical to the installed-adapter path and grads route to `inp`.
                // Dtype-following on the hidden state (bf16 training): the f32 factors join the hidden
                // stream so the adapted Linear stays bf16; no-op in f32. Grads flow back through astype.
                let hdt = inp[0].dtype();
                for (k, local) in locals.iter().enumerate() {
                    let a = inp[2 + 2 * k].t().as_dtype(hdt)?; // [r,in] -> [in,r]
                    let rank = a.shape()[1] as f32;
                    let bb = inp[3 + 2 * k]
                        .t() // [out,r] -> [r,out]
                        .multiply(Array::from_slice(&[alpha_c / rank], &[1]))?
                        .as_dtype(hdt)?;
                    let segs: Vec<&str> = local.split('.').collect();
                    b.adaptable_mut(&segs)
                        .ok_or_else(|| {
                            Exception::custom(format!("checkpoint LoRA target not found: {local}"))
                        })?
                        .set_training_adapters(vec![Adapter::Lora {
                            a,
                            b: bb,
                            scale: 1.0,
                        }]);
                }
                let (img_o, txt_o) = b
                    .forward(
                        &inp[0],
                        &inp[1],
                        &temb_c,
                        mlx_gen::attention::AttentionPlan::UNBOUNDED,
                    )
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Ok(vec![img_o, txt_o])
            });
            let mut out = seg(&inputs)?.into_iter();
            img = out
                .next()
                .ok_or_else(|| Error::Msg("sd3: checkpoint block produced no img output".into()))?;
            txt = out
                .next()
                .ok_or_else(|| Error::Msg("sd3: checkpoint block produced no txt output".into()))?;
        }

        let (shift, scale) = self.norm_out.forward(&temb)?;
        let img = modulated_layer_norm(&img, &shift, &scale)?;
        let img = self.proj_out.forward(&img)?;
        Ok(self.unpatchify(&img, ph, pw)?.as_dtype(Dtype::Float32)?)
    }

    /// `[B, ph*pw, patch*patch*out_ch]` → `[B, out_ch, ph*patch, pw*patch]`. Mirrors diffusers
    /// `SD3Transformer2DModel`'s unpatchify (`reshape → einsum nhwpqc→nchpwq → reshape`).
    fn unpatchify(&self, x: &Array, ph: i32, pw: i32) -> Result<Array> {
        unpatchify_2d(
            x,
            ph as usize,
            pw as usize,
            self.arch.patch_size,
            self.arch.out_channels,
            PatchOrder::ChannelLast,
        )
    }
}

/// LoRA/LoKr target routing for the SD3.5 MMDiT (T2 sc-7883 trainer / inference apply): the per-block
/// `attn` (joint double-stream), `attn2` (MMDiT-X second self-attention, Medium dual blocks), and the
/// GELU FFNs (`ff` / `ff_context`) of the `transformer_blocks`, plus the global projections
/// (`context_embedder`, `proj_out`). Adapter files address modules by their diffusers (trained-file)
/// path; this routes those paths to the module tree. The default training surface is the per-block
/// attention (`to_q`/`to_k`/`to_v`/`to_out.0` image + `add_q_proj`/`add_k_proj`/`add_v_proj`/
/// `to_add_out` text); FFN is opt-in. The text encoders are NOT adaptable here.
impl AdaptableHost for Sd3Transformer {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["transformer_blocks", n, rest @ ..] => self
                .blocks
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            ["context_embedder"] => Some(&mut self.context_embedder),
            ["proj_out"] => Some(&mut self.proj_out),
            _ => None,
        }
    }

    /// SC-18319: forward the probe down to the blocks. See the `JointBlock` twin.
    fn adaptable_facts(&mut self, path: &[&str]) -> Option<LinearFacts> {
        match path {
            ["transformer_blocks", n, rest @ ..] => self
                .blocks
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_facts(rest),
            _ => self.adaptable_mut(path).map(|l| LinearFacts::of(l)),
        }
    }

    /// Enumerate the per-block adapter targets (joint `attn` + dual-block `attn2` + the FFNs). The
    /// global projections stay reachable via [`adaptable_mut`](Self::adaptable_mut) but are excluded
    /// here — they are not part of the default training surface, and the suffix-match the trainer
    /// applies (`to_q`/…) would not select them anyway.
    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (i, b) in self.blocks.iter().enumerate() {
            out.extend(prefixed_paths(&format!("transformer_blocks.{i}"), b));
        }
        out
    }
}

// ----------------------------------------------------------------------------------------------
// Unit tests.
// ----------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::{add, multiply};
    use mlx_rs::transforms::eval;

    /// Build an [`AdaLnContinuous`] whose projection is a pure bias: a zero weight matrix `[2H, E]`
    /// plus a bias `[2H]` equal to `concat(scale_vals, shift_vals)`. With a zero weight the projection
    /// output is exactly the bias regardless of `emb` (and of the inner `silu`), so `forward` must
    /// return that bias chunked in the diffusers `scale, shift = chunk(2)` order — which lets us pin
    /// the (shift, scale) labelling with asymmetric known values.
    fn ada_ln_continuous_pure_bias(
        hidden: i32,
        scale_vals: &[f32],
        shift_vals: &[f32],
    ) -> AdaLnContinuous {
        assert_eq!(scale_vals.len() as i32, hidden);
        assert_eq!(shift_vals.len() as i32, hidden);
        let mut w = Weights::empty();
        // dense Linear: `{prefix}.weight` is [out, in] = [2*hidden, emb_dim], `{prefix}.bias` [2*hidden].
        let emb_dim = hidden; // arbitrary; weight is zero so the value is irrelevant.
        w.insert(
            "norm.linear.weight",
            Array::zeros::<f32>(&[2 * hidden, emb_dim]).unwrap(),
        );
        let mut bias = Vec::with_capacity(2 * hidden as usize);
        bias.extend_from_slice(scale_vals); // diffusers FIRST chunk = scale
        bias.extend_from_slice(shift_vals); // diffusers SECOND chunk = shift
        w.insert("norm.linear.bias", Array::from_slice(&bias, &[2 * hidden]));
        AdaLnContinuous::from_weights(&w, "norm").unwrap()
    }

    /// Guards the diffusers `AdaLayerNormContinuous` chunk order: the FIRST projection chunk is
    /// `scale`, the SECOND is `shift` (the opposite of `AdaLayerNormZero`). A regression that swaps
    /// them — e.g. returning `(parts[0], parts[1])` as `(shift, scale)` — produces the wrong applied
    /// norm and corrupts every channel before `proj_out`, so this asserts BOTH the returned tuple
    /// AND the net application `norm(x)·(1+scale) + shift`.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn ada_ln_continuous_chunk_order_is_scale_then_shift() {
        let hidden = 4;
        // Deliberately asymmetric so a scale/shift swap can never coincidentally pass.
        let scale_vals = [0.5f32, -1.0, 2.0, 0.0];
        let shift_vals = [10.0f32, -20.0, 30.0, -40.0];
        let ada = ada_ln_continuous_pure_bias(hidden, &scale_vals, &shift_vals);

        let emb = Array::from_slice(&[0.3f32, -0.7, 1.1, 0.0], &[1, hidden]);
        let (shift, scale) = ada.forward(&emb).unwrap();
        eval([&shift, &scale]).unwrap();

        // Tuple is (shift, scale): shift == second chunk, scale == first chunk.
        let shift_v: Vec<f32> = shift.as_slice::<f32>().to_vec();
        let scale_v: Vec<f32> = scale.as_slice::<f32>().to_vec();
        for i in 0..hidden as usize {
            assert!(
                (shift_v[i] - shift_vals[i]).abs() < 1e-4,
                "shift[{i}] = {} expected {}",
                shift_v[i],
                shift_vals[i]
            );
            assert!(
                (scale_v[i] - scale_vals[i]).abs() < 1e-4,
                "scale[{i}] = {} expected {}",
                scale_v[i],
                scale_vals[i]
            );
        }

        // Net application must match diffusers: norm(x)·(1 + scale) + shift.
        let x = Array::from_slice(&[1.0f32, 2.0, -3.0, 4.0], &[1, 1, hidden]);
        let got = modulated_layer_norm(&x, &shift, &scale).unwrap();
        let normed = layer_norm(&x, None, None, LN_EPS).unwrap();
        let one = Array::from_slice(&[1.0f32], &[1]);
        let one_plus_scale = add(&scale, &one).unwrap();
        let scaled = multiply(&normed, &one_plus_scale).unwrap();
        let expected = add(&scaled, &shift).unwrap();
        eval([&got, &expected]).unwrap();
        let got_v: Vec<f32> = got.as_slice::<f32>().to_vec();
        let exp_v: Vec<f32> = expected.as_slice::<f32>().to_vec();
        for i in 0..got_v.len() {
            assert!(
                (got_v[i] - exp_v[i]).abs() < 1e-4,
                "modulated[{i}] = {} expected {}",
                got_v[i],
                exp_v[i]
            );
        }

        // Sanity: the SWAPPED application (the bug) would NOT match — proves the test discriminates.
        let one_plus_shift = add(&shift, &one).unwrap();
        let swap_scaled = multiply(&normed, &one_plus_shift).unwrap();
        let swapped = add(&swap_scaled, &scale).unwrap();
        eval([&swapped]).unwrap();
        let swap_v: Vec<f32> = swapped.as_slice::<f32>().to_vec();
        let mut differs = false;
        for i in 0..got_v.len() {
            if (got_v[i] - swap_v[i]).abs() > 1e-3 {
                differs = true;
            }
        }
        assert!(
            differs,
            "test cannot distinguish correct from swapped scale/shift"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED transformer::tests::ada_ln_continuous_chunk_order_is_scale_then_shift");
    }

    /// Build an [`AdaLnZeroX`] whose 9·hidden projection is a pure bias (zero weight) so `forward`
    /// returns exactly the bias, chunked in the diffusers `SD35AdaLayerNormZeroX` order. Lets us pin
    /// the chunk LABELLING (which 1536-slice is which of shift_msa…gate_msa2) with known values.
    fn ada_ln_zero_x_pure_bias(hidden: i32, chunk_vals: &[[f32; 1]; 9]) -> AdaLnZeroX {
        let mut w = Weights::empty();
        let emb_dim = hidden;
        w.insert(
            "norm.linear.weight",
            Array::zeros::<f32>(&[9 * hidden, emb_dim]).unwrap(),
        );
        // Each of the 9 chunks is a constant vector of length `hidden`.
        let mut bias = Vec::with_capacity(9 * hidden as usize);
        for c in chunk_vals {
            for _ in 0..hidden {
                bias.push(c[0]);
            }
        }
        w.insert("norm.linear.bias", Array::from_slice(&bias, &[9 * hidden]));
        AdaLnZeroX::from_weights(&w, "norm").unwrap()
    }

    /// Guards the diffusers `SD35AdaLayerNormZeroX` 9-chunk ORDER:
    /// `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, shift_msa2, scale_msa2,
    /// gate_msa2)`. Getting this order wrong — e.g. swapping the msa2 triple with the mlp triple —
    /// would silently mis-modulate the `attn2` branch (the #1 M2 parity risk). Each chunk gets a
    /// distinct constant so any permutation is caught.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn ada_ln_zero_x_chunk_order_matches_diffusers() {
        let hidden = 3;
        // 9 distinct constants, one per chunk, in diffusers order.
        let vals = [
            [1.0f32], // shift_msa
            [2.0],    // scale_msa
            [3.0],    // gate_msa
            [4.0],    // shift_mlp
            [5.0],    // scale_mlp
            [6.0],    // gate_mlp
            [7.0],    // shift_msa2
            [8.0],    // scale_msa2
            [9.0],    // gate_msa2
        ];
        let ada = ada_ln_zero_x_pure_bias(hidden, &vals);
        let emb = Array::from_slice(&[0.1f32, -0.2, 0.3], &[1, hidden]);
        let (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            shift_msa2,
            scale_msa2,
            gate_msa2,
        ) = ada.forward(&emb).unwrap();
        let outs = [
            &shift_msa,
            &scale_msa,
            &gate_msa,
            &shift_mlp,
            &scale_mlp,
            &gate_mlp,
            &shift_msa2,
            &scale_msa2,
            &gate_msa2,
        ];
        eval(outs.iter().copied()).unwrap();
        for (i, o) in outs.iter().enumerate() {
            // each is [1, 1, hidden] all equal to vals[i].
            assert_eq!(o.shape(), &[1, 1, hidden]);
            let v: Vec<f32> = o.as_slice::<f32>().to_vec();
            for x in v {
                assert!(
                    (x - vals[i][0]).abs() < 1e-4,
                    "chunk {i} = {x} expected {} (9-chunk order regression)",
                    vals[i][0]
                );
            }
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED transformer::tests::ada_ln_zero_x_chunk_order_matches_diffusers");
    }

    fn tiny_sd3_quant_arch() -> Sd3Arch {
        Sd3Arch {
            num_layers: 2,
            num_heads: 1,
            head_dim: 64,
            patch_size: 2,
            in_channels: 16,
            out_channels: 16,
            joint_attention_dim: 64,
            pooled_projection_dim: 64,
            caption_projection_dim: 64,
            pos_embed_max_size: 4,
            time_proj_dim: 64,
            dual_attention_layers: 0,
        }
    }

    fn write_tiny_sd3_dir(dir: &std::path::Path, arch: &Sd3Arch, prequant_bf16: bool) {
        std::fs::create_dir_all(dir).unwrap();
        let dt = if prequant_bf16 {
            Dtype::Bfloat16
        } else {
            Dtype::Float32
        };
        let mut named: Vec<(String, Array)> = Vec::new();
        for entry in crate::convert::expected_transformer_tensors(arch) {
            let shape: Vec<i32> = entry.shape.iter().map(|&d| d as i32).collect();
            let arr = Array::zeros::<f32>(&shape).unwrap().as_dtype(dt).unwrap();
            let should_quant = prequant_bf16
                && entry.key.ends_with(".weight")
                && shape.len() == 2
                && shape[1] % 64 == 0
                && entry.key.starts_with("transformer_blocks.");
            if should_quant {
                let prefix = entry.key.trim_end_matches(".weight");
                let (wq, scales, biases) = mlx_rs::ops::quantize(&arr, Some(64), Some(4)).unwrap();
                named.push((format!("{prefix}.weight"), wq));
                named.push((format!("{prefix}.scales"), scales));
                named.push((format!("{prefix}.biases"), biases));
            } else {
                named.push((entry.key, arr));
            }
        }
        let refs: Vec<(&str, &Array)> = named.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Array::save_safetensors(refs, None, dir.join("model.safetensors")).unwrap();
    }

    /// SW-7436: pre-quantized BF16-scale SD3 snapshot trained with `train_dtype = "f32"` under
    /// 1-block-window streaming must cast streamed quantized blocks to F32 unconditionally.
    #[test]
    fn prequantized_bf16_scale_f32_streaming_casts_streamed_block_to_f32() {
        let arch = tiny_sd3_quant_arch();
        let tmp = tempfile::tempdir().unwrap();
        write_tiny_sd3_dir(tmp.path(), &arch, true);

        let mut dit = Sd3Transformer::from_dir(tmp.path(), &arch).unwrap();
        assert!(dit.is_quantized());
        assert_eq!(dit.runtime_quant_bits, None);

        dit.cast_weights(Dtype::Float32).unwrap();
        assert_eq!(dit.release_resident_blocks(), arch.num_layers);
        assert!(
            dit.is_quantized(),
            "pre-quantized SD3 must remain quantized after release_resident_blocks"
        );

        let src = mlx_gen::train::block_swap::LazyBlockWeights::from_dir(tmp.path()).unwrap();
        let blk = dit.load_train_block(Some(&src), 0, Dtype::Float32).unwrap();
        assert!(blk.attn.to_out.is_quantized());
        assert_eq!(blk.attn.to_out.compute_dtype(), Some(Dtype::Float32));
    }

    /// SW-7436: runtime `quantize(4)` on a dense SD3 directory records `runtime_quant_bits =
    /// Some(4)` and quantizes streamed blocks loaded from that dense directory.
    #[test]
    fn runtime_quantize_dense_dir_quantizes_streamed_block() {
        let arch = tiny_sd3_quant_arch();
        let tmp = tempfile::tempdir().unwrap();
        write_tiny_sd3_dir(tmp.path(), &arch, false);

        let mut dit = Sd3Transformer::from_dir(tmp.path(), &arch).unwrap();
        assert!(!dit.is_quantized());
        dit.quantize(4).unwrap();
        assert_eq!(dit.runtime_quant_bits, Some(4));
        assert!(dit.is_quantized());

        dit.cast_weights(Dtype::Float32).unwrap();
        assert_eq!(dit.release_resident_blocks(), arch.num_layers);
        assert!(dit.is_quantized());

        let src = mlx_gen::train::block_swap::LazyBlockWeights::from_dir(tmp.path()).unwrap();
        let blk = dit.load_train_block(Some(&src), 0, Dtype::Float32).unwrap();
        assert!(
            blk.attn.to_out.is_quantized(),
            "streamed dense SD3 block must be quantized when runtime_quant_bits = Some(4)"
        );
        assert_eq!(blk.attn.to_out.compute_dtype(), Some(Dtype::Float32));
    }
}

/// Normalized Attention Guidance (SW-7519): SD3.5 declares its packed rows and calls the shared op.
/// Twin of `candle_gen_sd3::transformer::nag_tests`.
#[cfg(test)]
mod nag_tests {
    use super::*;
    use mlx_gen::testing::max_abs_diff;
    use mlx_rs::ops::concatenate_axis;

    fn config(phi: f32) -> NagConfig {
        NagConfig {
            negative_prompt: "blur".into(),
            phi,
            tau: 2.5,
            alpha: 0.25,
        }
    }

    #[test]
    fn nag_layout_keeps_the_native_image_first_order() {
        let layout = nag_layout(9, 4, 4).unwrap();
        assert_eq!(
            layout,
            NagLayout::joint([
                NagSpan::target(9),
                NagSpan::positive(4),
                NagSpan::negative(4),
            ])
            .unwrap()
        );
        assert_eq!(layout.target_rows(), 9);
        assert!(nag_layout(9, 4, 0).is_err());
    }

    fn draw(shape: &[i32], seed: u64, scale: f32) -> Array {
        let key = mlx_rs::random::key(seed).unwrap();
        let x = mlx_rs::random::normal::<f32>(shape, None, None, Some(&key)).unwrap();
        mlx_rs::ops::multiply(&x, Array::from_slice(&[scale], &[1])).unwrap()
    }

    fn tiny(dual_attention_layers: usize) -> (Sd3Arch, Sd3Transformer) {
        let arch = Sd3Arch {
            num_layers: 3,
            num_heads: 2,
            head_dim: 8,
            patch_size: 2,
            in_channels: 16,
            out_channels: 16,
            joint_attention_dim: 24,
            pooled_projection_dim: 32,
            caption_projection_dim: 16,
            pos_embed_max_size: 8,
            time_proj_dim: 16,
            dual_attention_layers,
        };
        let mut w = Weights::empty();
        for (i, entry) in crate::convert::expected_transformer_tensors(&arch)
            .into_iter()
            .enumerate()
        {
            let shape: Vec<i32> = entry.shape.iter().map(|&d| d as i32).collect();
            w.insert(entry.key, draw(&shape, 100 + i as u64, 0.2));
        }
        let model = Sd3Transformer::from_weights(&w, &arch).unwrap();
        (arch, model)
    }

    /// The learned proof on Large- and Medium-shaped (MMDiT-X, image-only `attn2`) stacks: NAG off is
    /// the ordinary forward bit for bit; identical captions reproduce it; a real negative caption
    /// moves only the image rows of a joint block, each caption reading exactly what it reads alone.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_only_image_rows_of_tiny_sd3_mmdits() {
        for dual in [0usize, 1] {
            let (arch, model) = tiny(dual);
            let ctx = 5i32;
            let width = arch.joint_attention_dim as i32;
            let latent = draw(&[1, 16, 6, 6], 1, 0.5);
            let pos = draw(&[1, ctx, width], 2, 0.5);
            let neg = draw(&[1, ctx, width], 3, 0.5);
            let pooled = draw(&[1, arch.pooled_projection_dim as i32], 4, 0.5);
            let t = Array::from_slice(&[500f32], &[1]);
            let plan = mlx_gen::attention::AttentionPlan::UNBOUNDED;
            let on = config(4.0);
            let guide = Some(Sd3Nag {
                config: &on,
                positive_rows: ctx,
            });

            let ordinary = model
                .forward_inference(&latent, &pos, &pooled, &t, plan, None)
                .unwrap();
            let off = model
                .forward_guided(&latent, &pos, &pooled, &t, plan, None, None)
                .unwrap();
            assert_eq!(max_abs_diff(&off, &ordinary), 0.0, "NAG off (dual={dual})");

            let same = model
                .forward_guided(
                    &latent,
                    &concatenate_axis(&[&pos, &pos], 1).unwrap(),
                    &pooled,
                    &t,
                    plan,
                    None,
                    guide,
                )
                .unwrap();
            let d = max_abs_diff(&same, &ordinary);
            assert!(d < 1e-4, "identical captions (dual={dual}): {d}");

            let guided = model
                .forward_guided(
                    &latent,
                    &concatenate_axis(&[&pos, &neg], 1).unwrap(),
                    &pooled,
                    &t,
                    plan,
                    None,
                    guide,
                )
                .unwrap();
            assert!(
                max_abs_diff(&guided, &ordinary) > 1e-4,
                "NAG moves the image"
            );

            // Block level: only image rows are guided; each caption reads its own branch.
            let temb = model.time_text_embed.forward(&t, &pooled).unwrap();
            let (img, _, _) = model.patch_embed.forward(&latent).unwrap();
            let hidden = arch.hidden() as i32;
            let p_txt = draw(&[1, 3, hidden], 5, 0.5);
            let n_txt = draw(&[1, 2, hidden], 6, 0.5);
            let layout = nag_layout(img.shape()[1], 3, 2).unwrap();
            let nag = AttnNag {
                layout: &layout,
                config: &on,
            };
            let block = &model.blocks[0];
            let (g_img, g_txt) = block
                .forward_guided(
                    &img,
                    &concatenate_axis(&[&p_txt, &n_txt], 1).unwrap(),
                    &temb,
                    plan,
                    Some(nag),
                )
                .unwrap();
            let (p_img, p_out) = block.forward(&img, &p_txt, &temb, plan).unwrap();
            let (_, n_out) = block.forward(&img, &n_txt, &temb, plan).unwrap();
            let parts = g_txt.split_axis(&[3], 1).unwrap();
            assert!(max_abs_diff(&parts[0], &p_out) < 1e-4);
            assert!(max_abs_diff(&parts[1], &n_out) < 1e-4);
            assert!(max_abs_diff(&g_img, &p_img) > 1e-4, "image rows are guided");
        }

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::nag_tests::nag_guides_only_image_rows_of_tiny_sd3_mmdits");
    }
}
