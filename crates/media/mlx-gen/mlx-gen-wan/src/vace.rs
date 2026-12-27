//! Wan-VACE transformer — native MLX port of diffusers `WanVACETransformer3DModel`
//! (`models/transformers/transformer_wan_vace.py`) (epic 3040 / sc-3388, S1).
//!
//! **VACE is purely additive on the base Wan DiT.** The base `WanTransformer3DModel` block math is
//! unchanged (self-attn with qk-RMSNorm + 3-axis RoPE, text cross-attn, adaLN-6vec modulation,
//! gated-GELU FFN, modulated head — all already validated in [`crate::transformer`]); VACE adds
//! (a) one `vace_patch_embedding` (a 96-ch patchify→linear), (b) `len(vace_layers)`
//! `WanVaceBlock`s that produce per-layer "hints" from the control latent, and (c) hint injection
//! `hidden_states += proj_out(control)·scale` at each main layer in `vace_layers`.
//!
//! ## Why a self-contained module (not a reuse of `WanTransformer`)
//! The VACE checkpoint ships in **diffusers layout** (the SceneWorks worker loads it via
//! `WanVACEPipeline.from_pretrained`), so this module reads **diffusers tensor names** directly
//! (`blocks.{i}.attn1/attn2.{to_q,to_k,to_v,to_out.0}`, `scale_shift_table`, `ffn.net.0.proj`/`net.2`,
//! `norm2`, `vace_blocks.{j}.proj_in/proj_out`, `patch_embedding`/`vace_patch_embedding` Conv3d) —
//! no native conversion. It is also **dtype-generic**: the structural golden (sc-3433) is a pure-f32
//! diffusers model, so the parity path runs everything in f32; the production bf16 checkpoint runs
//! the same forward with `compute_dtype = Bfloat16` (matmuls in bf16, the residual / modulation /
//! norms / embeddings in f32 — the base Wan regime, matching diffusers' `_keep_in_fp32_modules` +
//! `_skip_layerwise_casting_patterns`). The block forward duplicates the (small) base-block sequence
//! rather than threading a dtype through the validated bf16-only [`crate::transformer`].
//!
//! **Numerics (must match diffusers):** non-affine `FP32LayerNorm` on the f32 residual (`norm1`/
//! `norm3` → `ln`); affine `FP32LayerNorm` for the cross-attn input (`norm2`); `qk_norm =
//! "rms_norm_across_heads"` (RMSNorm over the full `dim` before the head split); `eps` from config;
//! gelu-tanh FFN ([`crate::text_encoder::gelu_tanh`], NOT `gelu_approximate` — the mlx-rs f64-const
//! note); the sinusoidal time embedding is `flip_sin_to_cos` ([cos|sin]) with `10000^(-j/half)`.

use mlx_gen::adapters::AdaptableLinear;
use mlx_gen::array::scalar;
use mlx_gen::attention::{AttentionBudget, AttentionOp, AttentionPlan, AttnMask, AttnPolicy};
use mlx_gen::block_residency::BlockPlan;
use mlx_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockStackConfig, BlockStackLayout, MlxBlockStack,
};
use mlx_gen::conditioning::{
    rebuild_vace_control_grid, BackendRefBundle, BoundaryRebuildSupport, BoundaryTransitionPlan,
    ConditioningModuleKind, ConditioningModuleSpec, GridAlignedEntry, PhaseGeometry,
    VaceControlGridLayout, VaceHintInjector,
};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::nn::silu;
use mlx_gen::timestep::{timestep_sincos_with_spec, SinusoidSpec};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, GenerationRequest, Result, WeightsSource};
use mlx_rs::fast::{layer_norm, rms_norm};
use mlx_rs::ops::{add, concatenate_axis, gt, multiply, split, subtract};
use mlx_rs::{Array, Dtype};

use crate::config::WanVaceConfig;
use crate::patchify::{patchify, unpatchify};
use crate::rope::{rope_apply, RopeTable};
use crate::scheduler::{compute_sigmas, integer_timesteps, SolverKind, WanNativeDriver};
use crate::text_encoder::gelu_tanh;
use crate::vae::WanVae;

fn cast(x: &Array, dt: Dtype) -> Result<Array> {
    Ok(x.as_dtype(dt)?)
}

fn f32c(x: &Array) -> Result<Array> {
    Ok(x.as_dtype(Dtype::Float32)?)
}

/// Non-affine `FP32LayerNorm` (`elementwise_affine=False`) on an f32 stream.
fn ln(x: &Array, eps: f32) -> Result<Array> {
    Ok(layer_norm(x, None, None, eps)?)
}

/// Load a biased diffusers `nn.Linear` (`{prefix}.weight` `[out, in]` + `{prefix}.bias`). `dtype`
/// is the precision it is held in: f32 for the `_keep_in_fp32_modules` /
/// `_skip_layerwise_casting_patterns` set (patch/condition embedders, the output proj), else the
/// model's `compute_dtype` for the attn/FFN/VACE projections, which matmul against a
/// `compute_dtype`-cast activation. Casting at load (as diffusers' `torch_dtype` does) rather than
/// holding the stored dtype matters for a mixed checkpoint: Wan2.1-VACE-1.3B stores its main blocks
/// F32 beside BF16 VACE blocks, which ran its main-block GEMMs in F32 at twice the weight memory.
fn load_linear(w: &Weights, prefix: &str, dtype: Dtype) -> Result<AdaptableLinear> {
    if let Some(native) = mlx_gen::quant::native_lin(w, prefix, true)? {
        return Ok(native);
    }
    let weight = load_as(w, &format!("{prefix}.weight"), dtype)?;
    let bias = load_as(w, &format!("{prefix}.bias"), dtype)?;
    Ok(AdaptableLinear::dense(weight, Some(bias)))
}

/// Whether [`WanVaceTransformer::from_weights`] holds diffusers tensor `name` in f32 — the reference's
/// `_keep_in_fp32_modules` / layerwise-casting-skip set: the patch/condition embedders, the output
/// projection, and every modulation table and affine `norm2` — rather than at the compute dtype. The
/// load-time resident pricing uses this to price each tensor at the width the loader holds it in.
pub(crate) fn vace_tensor_kept_f32(name: &str) -> bool {
    let top = name.split('.').next().unwrap_or_default();
    matches!(
        top,
        "patch_embedding"
            | "vace_patch_embedding"
            | "condition_embedder"
            | "proj_out"
            | "scale_shift_table"
    ) || name.ends_with(".scale_shift_table")
        || name.contains(".norm2.")
}

/// One stored tensor held at `dtype`. A cast is evaluated here, so the held parameter does not keep
/// its stored-dtype source alive through a lazy graph (the cast's whole point is the smaller copy).
fn load_as(w: &Weights, key: &str, dtype: Dtype) -> Result<Array> {
    let stored = w.require(key)?;
    if stored.dtype() == dtype {
        return Ok(stored.clone());
    }
    let cast = stored.as_dtype(dtype)?;
    MlxExecPolicy::new().materialize(&cast)?;
    Ok(cast)
}

/// Flatten a diffusers Conv3d patch-embedding weight `[dim, in, pt, ph, pw]` → an equivalent Linear
/// `[dim, in·pt·ph·pw]` (kept f32), mirroring the base Wan converter's `patch_embedding` handling.
/// The flatten order `(in, pt, ph, pw)` matches [`patchify`]'s `(C, pt, ph, pw)` token packing.
fn load_patch_embedding(w: &Weights, prefix: &str) -> Result<AdaptableLinear> {
    if let Some(native) = mlx_gen::quant::native_lin(w, prefix, true)? {
        return Ok(native);
    }
    let weight = w.require(&format!("{prefix}.weight"))?;
    let s = weight.shape();
    let cols: i32 = s[1..].iter().product();
    let weight = f32c(&weight.reshape(&[s[0], cols])?)?;
    let bias = f32c(w.require(&format!("{prefix}.bias"))?)?;
    Ok(AdaptableLinear::dense(weight, Some(bias)))
}

/// SC-20686 operation names for MLX Wan-VACE's recomputed text cross-attention K/V (Metal lane).
pub(crate) const SC20686_VACE_TEXT_KV_CREATE: &str = "WanVace::attn2(recomputed-text-kv)";
pub(crate) const SC20686_VACE_TEXT_KV_READ: &str = "WanVace::attn2(sdpa)";

/// A Wan attention module (`attn1` self-attn or `attn2` cross-attn): `to_q/to_k/to_v/to_out.0` +
/// qk-RMSNorm `norm_q/norm_k`. Matmuls run in `compute_dtype`; the residual the caller maintains is
/// f32.
struct Attn {
    q: AdaptableLinear,
    k: AdaptableLinear,
    v: AdaptableLinear,
    o: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    eps: f32,
    attn_budget: AttentionBudget,
}

impl Attn {
    fn load(w: &Weights, prefix: &str, cfg: &WanVaceConfig, dtype: Dtype) -> Result<Self> {
        let head_dim = cfg.head_dim();
        Ok(Self {
            q: load_linear(w, &format!("{prefix}.to_q"), dtype)?,
            k: load_linear(w, &format!("{prefix}.to_k"), dtype)?,
            v: load_linear(w, &format!("{prefix}.to_v"), dtype)?,
            o: load_linear(w, &format!("{prefix}.to_out.0"), dtype)?,
            // The qk-RMSNorm weights are cast with the projections (they are not in the
            // reference's `_keep_in_fp32_modules`).
            norm_q: load_as(w, &format!("{prefix}.norm_q.weight"), dtype)?,
            norm_k: load_as(w, &format!("{prefix}.norm_k.weight"), dtype)?,
            num_heads: cfg.base.num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            eps: cfg.base.eps as f32,
            attn_budget: AttentionBudget::UNBOUNDED,
        })
    }

    fn set_attention_budget(&mut self, budget: AttentionBudget) {
        self.attn_budget = budget;
    }

    /// Self-attention with 3-axis RoPE. `x_mod`: `[1, L, dim]` (f32, already modulated). `cos`/`sin`:
    /// `[L, 1, half_d]` in `dt`. Returns `[1, L, dim]` in `dt`.
    fn self_attn(&self, x_mod: &Array, cos: &Array, sin: &Array, dt: Dtype) -> Result<Array> {
        let (n, d) = (self.num_heads as i32, self.head_dim as i32);
        let b = x_mod.shape()[0];
        let s = x_mod.shape()[1];
        let xw = cast(x_mod, dt)?;
        // qk-RMSNorm over the full dim (before the head split), then RoPE in f32, cast back to dt.
        // No `q`/`k` shadowing and no `xw` past here: a bounded budget evaluates inside the attention
        // call, and full-sequence inputs still bound would stay resident through it.
        let heads = |proj: &AdaptableLinear, norm: &Array| -> Result<Array> {
            let y = rms_norm(&proj.forward(&xw)?, norm, self.eps)?;
            let y = rope_apply(&f32c(&y.reshape(&[b, s, n, d])?)?, cos, sin)?;
            Ok(cast(&y, dt)?.transpose_axes(&[0, 2, 1, 3])?)
        };
        let q = heads(&self.q, &self.norm_q)?;
        let k = heads(&self.k, &self.norm_k)?;
        let v = self
            .v
            .forward(&xw)?
            .reshape(&[b, s, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        drop(xw);
        let out = AttentionOp::attend_bhsd(
            &q,
            &k,
            &v,
            self.scale,
            AttnMask::None,
            AttnPolicy::dense().with_plan(AttentionPlan::budgeted(self.attn_budget)),
        )?;
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, s, n * d])?;
        self.o.forward(&out)
    }

    /// Cross-attention over the text context (no RoPE). `x`: `[1, L, dim]` (f32). `context`:
    /// `[1, L_ctx, dim]` (f32, projected). Returns `[1, L, dim]` in `dt`.
    fn cross_attn(&self, x: &Array, context: &Array, dt: Dtype) -> Result<Array> {
        let (n, d) = (self.num_heads as i32, self.head_dim as i32);
        let b = x.shape()[0];
        let s = x.shape()[1];
        let q = rms_norm(&self.q.forward(&cast(x, dt)?)?, &self.norm_q, self.eps)?
            .reshape(&[b, s, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let ctx = cast(context, dt)?;
        let k = rms_norm(&self.k.forward(&ctx)?, &self.norm_k, self.eps)?
            .reshape(&[b, -1, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v
            .forward(&ctx)?
            .reshape(&[b, -1, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        // SC-20686 Metal lane: MLX Wan-VACE recomputes this text K/V on every call (every block,
        // every CFG branch, every denoise step) — there is no persistent cross-K/V cache to promote.
        // Campaign mode records that recomputed transient; ordinary renders skip this entirely.
        let sc20686 = if mlx_gen::sc20686::active() {
            let dense = mlx_gen::sc20686::record_recomputed_kv(
                &k,
                &v,
                k.shape()[2] as u64,
                SC20686_VACE_TEXT_KV_CREATE,
            )?;
            mlx_gen::sc20686::begin_read(
                dense.map(mlx_gen::sc20686::ReadTarget::Recomputed),
                &[&q, &k, &v],
            )?
        } else {
            None
        };
        let out = AttentionOp::attend_bhsd(
            &q,
            &k,
            &v,
            self.scale,
            AttnMask::None,
            AttnPolicy::dense().with_plan(AttentionPlan::budgeted(self.attn_budget)),
        )?;
        mlx_gen::sc20686::finish_read(sc20686, &out, SC20686_VACE_TEXT_KV_READ, true)?;
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, s, n * d])?;
        self.o.forward(&out)
    }

    /// [`Self::cross_attn`] under NAG (SW-7522): the keys and values are the positive context's rows
    /// followed by the negative prompt's, and the shared [`mlx_gen::nag::attend`] op guides the
    /// declared target rows.
    fn cross_attn_nag(
        &self,
        x: &Array,
        context: &Array,
        nag: &VaceCrossNag,
        dt: Dtype,
    ) -> Result<Array> {
        let (n, d) = (self.num_heads as i32, self.head_dim as i32);
        let b = x.shape()[0];
        let s = x.shape()[1];
        let q = rms_norm(&self.q.forward(&cast(x, dt)?)?, &self.norm_q, self.eps)?
            .reshape(&[b, s, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let rows_axis = context.ndim() as i32 - 2;
        let ctx = cast(&concatenate_axis(&[context, &nag.negative], rows_axis)?, dt)?;
        let k = rms_norm(&self.k.forward(&ctx)?, &self.norm_k, self.eps)?
            .reshape(&[b, -1, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v
            .forward(&ctx)?
            .reshape(&[b, -1, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let out = mlx_gen::nag::attend(
            mlx_gen::attention::AttnInputs::new(&q, &k, &v).with_nag(
                mlx_gen::gen_core::nag::AttnNag {
                    layout: &nag.layout,
                    config: &nag.config,
                },
            ),
            AttnPolicy::dense()
                .with_plan(AttentionPlan::budgeted(self.attn_budget))
                .with_scale(mlx_gen::gen_core::attention::AttnScale::Explicit(
                    self.scale,
                )),
        )?;
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, s, n * d])?;
        self.o.forward(&out)
    }

    /// Quantize the four projections (`to_q/to_k/to_v/to_out.0`) to Q4/Q8 in place — the
    /// `_quantize_predicate` attn surface (sc-3440). qk-RMSNorm weights stay dense.
    fn quantize(&mut self, bits: i32, group: Option<i32>) -> Result<()> {
        self.q.quantize(bits, group)?;
        self.k.quantize(bits, group)?;
        self.v.quantize(bits, group)?;
        self.o.quantize(bits, group)?;
        Ok(())
    }

    /// Collect the four projections' quantized packs (the sc-5360 eval-to-free pass).
    fn push_quant_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        for linear in [&self.q, &self.k, &self.v, &self.o] {
            push_linear_quant_arrays(linear, out);
        }
    }
}

/// A quantized linear's packs (`wq`/`scales`/`biases` and any bias); a dense linear contributes
/// nothing.
fn push_linear_quant_arrays<'a>(linear: &'a AdaptableLinear, out: &mut Vec<&'a Array>) {
    if let Some((wq, scales, biases, bias, _, _)) = linear.quantized_params() {
        out.extend([wq, scales, biases]);
        out.extend(bias);
    }
}

/// The shared Wan block body (self-attn + cross-attn + gated-GELU FFN) used by **both** the main
/// blocks and the VACE blocks — diffusers `WanTransformerBlock.forward` / the inner half of
/// `WanVACETransformerBlock.forward`. Carries its own `scale_shift_table` (the adaLN-6vec modulation
/// table). The residual stream stays f32 throughout (matmul activations are cast to `dt` inside
/// [`Attn`]).
struct CoreBlock {
    /// `scale_shift_table` reshaped to `[1, 1, 6, dim]` (f32) — adds the time modulation `e0`.
    mod_table: Array,
    self_attn: Attn,
    cross_attn: Attn,
    norm2_w: Array, // affine cross-attn norm (FP32LayerNorm)
    norm2_b: Array,
    ffn_fc1: AdaptableLinear, // ffn.net.0.proj
    ffn_fc2: AdaptableLinear, // ffn.net.2
    eps: f32,
}

impl CoreBlock {
    fn load(w: &Weights, prefix: &str, cfg: &WanVaceConfig, dtype: Dtype) -> Result<Self> {
        let dim = cfg.base.dim as i32;
        Ok(Self {
            mod_table: f32c(
                &w.require(&format!("{prefix}.scale_shift_table"))?
                    .reshape(&[1, 1, 6, dim])?,
            )?,
            self_attn: Attn::load(w, &format!("{prefix}.attn1"), cfg, dtype)?,
            cross_attn: Attn::load(w, &format!("{prefix}.attn2"), cfg, dtype)?,
            norm2_w: f32c(w.require(&format!("{prefix}.norm2.weight"))?)?,
            norm2_b: f32c(w.require(&format!("{prefix}.norm2.bias"))?)?,
            ffn_fc1: load_linear(w, &format!("{prefix}.ffn.net.0.proj"), dtype)?,
            ffn_fc2: load_linear(w, &format!("{prefix}.ffn.net.2"), dtype)?,
            eps: cfg.base.eps as f32,
        })
    }

    fn set_attention_budget(&mut self, budget: AttentionBudget) {
        self.self_attn.set_attention_budget(budget);
        self.cross_attn.set_attention_budget(budget);
    }

    /// Quantize this block's `_quantize_predicate` surface — self/cross attn `to_q/k/v/to_out.0` +
    /// `ffn.net.0.proj`/`net.2` — to Q4/Q8 in place (sc-3440). The modulation table + norms stay dense.
    fn quantize(&mut self, bits: i32, group: Option<i32>) -> Result<()> {
        self.self_attn.quantize(bits, group)?;
        self.cross_attn.quantize(bits, group)?;
        self.ffn_fc1.quantize(bits, group)?;
        self.ffn_fc2.quantize(bits, group)?;
        Ok(())
    }

    /// Collect this block's quantized packs (the sc-5360 eval-to-free pass).
    fn push_quant_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        self.self_attn.push_quant_arrays(out);
        self.cross_attn.push_quant_arrays(out);
        push_linear_quant_arrays(&self.ffn_fc1, out);
        push_linear_quant_arrays(&self.ffn_fc2, out);
    }

    /// `x`: `[1, L, dim]` (f32). `e0`: `[1, 1, 6, dim]` (f32, the time modulation). `context`:
    /// `[1, L_ctx, dim]` (f32). Returns the updated `[1, L, dim]` (f32).
    fn forward(
        &self,
        x: &Array,
        e0: &Array,
        context: &Array,
        rope: (&Array, &Array),
        dt: Dtype,
    ) -> Result<Array> {
        self.forward_nag(x, e0, context, None, rope, dt)
    }

    /// [`Self::forward`] with the request's NAG on the text cross-attention (SW-7522). `None` is
    /// exactly [`Self::forward`].
    fn forward_nag(
        &self,
        x: &Array,
        e0: &Array,
        context: &Array,
        nag: Option<&VaceCrossNag>,
        rope: (&Array, &Array),
        dt: Dtype,
    ) -> Result<Array> {
        let dim = self.self_attn.num_heads as i32 * self.self_attn.head_dim as i32;
        // adaLN-6vec: (scale_shift_table + e0) → split into shift/scale/gate (self) + c_* (FFN).
        let m = add(&self.mod_table, e0)?; // [1,1,6,dim]
        let p = split(&m, 6, 2)?;
        let g = |i: usize| -> Result<Array> { Ok(p[i].reshape(&[1, 1, dim])?) };
        let (shift, scale_, gate) = (g(0)?, g(1)?, g(2)?);
        let (c_shift, c_scale, c_gate) = (g(3)?, g(4)?, g(5)?);

        // Self-attention.
        // adaLN affines below: the shared eager `nn::modulate_eager` (strong-f32 `1`, SW-6140), the
        // same three-op chain as the inline copies they replaced.
        let x_mod = mlx_gen::nn::modulate_eager(&ln(x, self.eps)?, &scale_, &shift, false)?;
        let y = self.self_attn.self_attn(&x_mod, rope.0, rope.1, dt)?;
        let x = add(x, &multiply(&y, &gate)?)?;

        // Cross-attention (affine FP32LayerNorm, no modulation).
        let x_cross = layer_norm(&x, Some(&self.norm2_w), Some(&self.norm2_b), self.eps)?;
        let cross = match nag {
            None => self.cross_attn.cross_attn(&x_cross, context, dt)?,
            Some(nag) => self.cross_attn.cross_attn_nag(&x_cross, context, nag, dt)?,
        };
        let x = add(&x, &cross)?;

        // Gated-GELU FFN.
        let x_mod = mlx_gen::nn::modulate_eager(&ln(&x, self.eps)?, &c_scale, &c_shift, false)?;
        let y = self
            .ffn_fc2
            .forward(&gelu_tanh(&self.ffn_fc1.forward(&cast(&x_mod, dt)?)?)?)?;
        Ok(add(&x, &multiply(&y, &c_gate)?)?)
    }
}

/// A VACE block: a [`CoreBlock`] over the **control** stream, plus `proj_in` (block 0 only — injects
/// the main noisy-latent tokens into the control stream once) and `proj_out` (every block — emits the
/// per-layer hint). Diffusers `WanVACETransformerBlock`.
struct VaceBlock {
    proj_in: Option<AdaptableLinear>,
    core: CoreBlock,
    proj_out: AdaptableLinear,
}

impl VaceBlock {
    fn load(
        w: &Weights,
        prefix: &str,
        has_proj_in: bool,
        cfg: &WanVaceConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let proj_in = if has_proj_in {
            Some(load_linear(w, &format!("{prefix}.proj_in"), dtype)?)
        } else {
            None
        };
        Ok(Self {
            proj_in,
            core: CoreBlock::load(w, prefix, cfg, dtype)?,
            proj_out: load_linear(w, &format!("{prefix}.proj_out"), dtype)?,
        })
    }

    fn set_attention_budget(&mut self, budget: AttentionBudget) {
        self.core.set_attention_budget(budget);
    }

    /// Quantize the inner [`CoreBlock`]'s attn/ffn surface (sc-3440). `proj_in`/`proj_out` stay dense
    /// (they sit outside the `_quantize_predicate`, like the main transformer's `proj_out` head).
    fn quantize(&mut self, bits: i32, group: Option<i32>) -> Result<()> {
        self.core.quantize(bits, group)
    }

    /// `control`: `[1, L, dim]` (f32, the running control stream). `hidden`: `[1, L, dim]` (f32, the
    /// patch-embedded main latent — used only by block 0's `proj_in`). Returns `(hint, control)` both
    /// f32: `hint = proj_out(control)` (added to the main stream at the matching vace layer), and the
    /// updated control stream threaded to the next vace block.
    fn forward(
        &self,
        control: &Array,
        hidden: &Array,
        e0: &Array,
        context: &Array,
        rope: (&Array, &Array),
        dt: Dtype,
    ) -> Result<(Array, Array)> {
        let control = match &self.proj_in {
            Some(proj_in) => add(&proj_in.forward(&cast(control, dt)?)?, hidden)?,
            None => control.clone(),
        };
        let control = self.core.forward(&control, e0, context, rope, dt)?;
        let hint = self.proj_out.forward(&cast(&control, dt)?)?;
        Ok((f32c(&hint)?, control))
    }
}

/// Deferred block-stream descriptor for [`WanVaceTransformer`]'s main block stack (`SW-7440`).
/// Re-opens the lazy safetensors view per window and materializes `window` main blocks at a time
/// via [`MlxBlockStack::run_streamed`].
#[derive(Clone)]
pub struct WanVaceBlockStream {
    source: WeightsSource,
    cfg: WanVaceConfig,
    compute_dtype: Dtype,
    quant_bits: Option<i32>,
    attn_budget: AttentionBudget,
}

impl WanVaceBlockStream {
    pub fn new(source: WeightsSource, cfg: WanVaceConfig, compute_dtype: Dtype) -> Self {
        Self {
            source,
            cfg,
            compute_dtype,
            quant_bits: None,
            attn_budget: AttentionBudget::UNBOUNDED,
        }
    }

    pub fn set_quant_bits(&mut self, bits: i32) {
        self.quant_bits = Some(bits);
    }

    pub fn set_attention_budget(&mut self, budget: AttentionBudget) {
        self.attn_budget = budget;
    }

    fn open(&self) -> Result<Weights> {
        match &self.source {
            WeightsSource::Dir(dir) => Weights::from_dir(dir),
            WeightsSource::File(file) => Weights::from_file(file),
        }
    }

    fn materialize(&self, view: &mut Weights, index: usize) -> Result<CoreBlock> {
        let mut block = CoreBlock::load(
            view,
            &format!("blocks.{index}"),
            &self.cfg,
            self.compute_dtype,
        )?;
        view.remove_accessed();
        if let Some(bits) = self.quant_bits {
            block.quantize(bits, None)?;
            let mut arrays: Vec<&Array> = Vec::new();
            block.push_quant_arrays(&mut arrays);
            if !arrays.is_empty() {
                MlxExecPolicy::new().materialize_all(arrays)?;
            }
        }
        block.set_attention_budget(self.attn_budget);
        Ok(block)
    }
}

/// The Wan-VACE DiT — the base Wan transformer plus the VACE control path. Loaded from a
/// diffusers-layout VACE checkpoint; runs in `compute_dtype` (f32 for the structural golden, bf16 for
/// production).
pub struct WanVaceTransformer {
    patch_embedding: AdaptableLinear, // Conv3d(in,dim) flattened → [dim, in·∏patch]
    vace_patch_embedding: AdaptableLinear, // Conv3d(96,dim) flattened → [dim, 96·∏patch]
    time_embedding_0: AdaptableLinear, // condition_embedder.time_embedder.linear_1
    time_embedding_1: AdaptableLinear, // condition_embedder.time_embedder.linear_2
    time_projection: AdaptableLinear, // condition_embedder.time_proj
    text_embedding_0: AdaptableLinear, // condition_embedder.text_embedder.linear_1
    text_embedding_1: AdaptableLinear, // condition_embedder.text_embedder.linear_2
    blocks: Vec<CoreBlock>,
    blocks_deferred: bool,
    attached_stream: Option<(WanVaceBlockStream, usize, CancelFlag)>,
    attn_budget: AttentionBudget,
    vace_blocks: Vec<VaceBlock>,
    head_modulation: Array, // scale_shift_table [1, 2, dim] (f32)
    head: AdaptableLinear,  // proj_out [out·∏patch, dim]
    rope: RopeTable,
    cfg: WanVaceConfig,
    compute_dtype: Dtype,
}

/// Per-generate constants hoisted out of the VACE denoise loop (F-023). The RoPE cos/sin table (keyed
/// on the latent grid) and the patch-embedded 96-ch control latent are identical at every step, so
/// `denoise_vace` builds this once and reuses it for every step *and* both CFG branches — eliminating
/// the per-step RoPE rebuild + control re-patchify the old per-call `forward_vace` did. Mirrors the
/// base Wan [`crate::pipeline::StepCache`] (which also caches the projected text contexts; those are
/// hoisted here as separate `text_embed` results since they differ per CFG branch).
struct VaceStepCache {
    cos_t: Array,
    sin_t: Array,
    /// `vace_patch_embedding(control)` zero-padded to the main token length `l` — `[1, l, dim]`.
    control_emb: Array,
    /// Main-latent token count and grid (constant across steps for a fixed latent shape).
    l: i32,
    grid: (usize, usize, usize),
}

/// Validate the per-vace-layer `control_hidden_states_scale` slice: exactly one scale per
/// `vace_layers` hint. Shared by `forward_vace_cached` and `forward_vace_capture` (both index
/// `scales[j]` per layer) so a short slice errors instead of panicking, and the two can't drift apart
/// (F-024).
fn check_vace_scales_len(scales_len: usize, vace_layers_len: usize) -> Result<()> {
    if scales_len != vace_layers_len {
        return Err(mlx_gen::Error::Msg(format!(
            "wan-vace: control_hidden_states_scale len {scales_len} != vace_layers len {vace_layers_len}"
        )));
    }
    Ok(())
}

impl WanVaceTransformer {
    /// Load from a diffusers-layout VACE transformer weight map. `compute_dtype` selects the matmul
    /// precision (f32 for the structural golden; bf16 for the production checkpoint).
    pub fn from_weights(w: &Weights, cfg: &WanVaceConfig, compute_dtype: Dtype) -> Result<Self> {
        let dim = cfg.base.dim as i32;
        let mut blocks = Vec::with_capacity(cfg.base.num_layers);
        for i in 0..cfg.base.num_layers {
            blocks.push(CoreBlock::load(
                w,
                &format!("blocks.{i}"),
                cfg,
                compute_dtype,
            )?);
        }
        let mut vace_blocks = Vec::with_capacity(cfg.vace_layers.len());
        for j in 0..cfg.vace_layers.len() {
            vace_blocks.push(VaceBlock::load(
                w,
                &format!("vace_blocks.{j}"),
                j == 0,
                cfg,
                compute_dtype,
            )?);
        }
        let dit = Self {
            patch_embedding: load_patch_embedding(w, "patch_embedding")?,
            vace_patch_embedding: load_patch_embedding(w, "vace_patch_embedding")?,
            time_embedding_0: load_linear(
                w,
                "condition_embedder.time_embedder.linear_1",
                Dtype::Float32,
            )?,
            time_embedding_1: load_linear(
                w,
                "condition_embedder.time_embedder.linear_2",
                Dtype::Float32,
            )?,
            time_projection: load_linear(w, "condition_embedder.time_proj", Dtype::Float32)?,
            text_embedding_0: load_linear(
                w,
                "condition_embedder.text_embedder.linear_1",
                Dtype::Float32,
            )?,
            text_embedding_1: load_linear(
                w,
                "condition_embedder.text_embedder.linear_2",
                Dtype::Float32,
            )?,
            blocks,
            blocks_deferred: false,
            attached_stream: None,
            attn_budget: AttentionBudget::UNBOUNDED,
            vace_blocks,
            head_modulation: f32c(&w.require("scale_shift_table")?.reshape(&[1, 2, dim])?)?,
            head: load_linear(w, "proj_out", Dtype::Float32)?,
            rope: RopeTable::new(cfg.head_dim()),
            cfg: cfg.clone(),
            compute_dtype,
        };
        // Materialize at load, before any `quantize`: left lazy, the first forward's command buffers
        // wait on the safetensors reads — past the GPU watchdog on a cold page cache (sc-24245; see
        // `mlx_gen_qwen_image::loader::load_transformer_with`).
        w.materialize_accessed()?;
        Ok(dit)
    }

    /// Build embeddings, VACE control blocks, and head while deferring the main `blocks.*` stack
    /// for windowed streaming via [`MlxBlockStack::run_streamed`] (`SW-7440`).
    pub fn from_weights_deferred(
        w: &Weights,
        cfg: &WanVaceConfig,
        compute_dtype: Dtype,
    ) -> Result<Self> {
        let dim = cfg.base.dim as i32;
        let mut vace_blocks = Vec::with_capacity(cfg.vace_layers.len());
        for j in 0..cfg.vace_layers.len() {
            vace_blocks.push(VaceBlock::load(
                w,
                &format!("vace_blocks.{j}"),
                j == 0,
                cfg,
                compute_dtype,
            )?);
        }
        let dit = Self {
            patch_embedding: load_patch_embedding(w, "patch_embedding")?,
            vace_patch_embedding: load_patch_embedding(w, "vace_patch_embedding")?,
            time_embedding_0: load_linear(
                w,
                "condition_embedder.time_embedder.linear_1",
                Dtype::Float32,
            )?,
            time_embedding_1: load_linear(
                w,
                "condition_embedder.time_embedder.linear_2",
                Dtype::Float32,
            )?,
            time_projection: load_linear(w, "condition_embedder.time_proj", Dtype::Float32)?,
            text_embedding_0: load_linear(
                w,
                "condition_embedder.text_embedder.linear_1",
                Dtype::Float32,
            )?,
            text_embedding_1: load_linear(
                w,
                "condition_embedder.text_embedder.linear_2",
                Dtype::Float32,
            )?,
            blocks: Vec::new(),
            blocks_deferred: true,
            attached_stream: None,
            attn_budget: AttentionBudget::UNBOUNDED,
            vace_blocks,
            head_modulation: f32c(&w.require("scale_shift_table")?.reshape(&[1, 2, dim])?)?,
            head: load_linear(w, "proj_out", Dtype::Float32)?,
            rope: RopeTable::new(cfg.head_dim()),
            cfg: cfg.clone(),
            compute_dtype,
        };
        w.materialize_accessed()?;
        Ok(dit)
    }

    /// Apply ladder rung 3's attention budget to every main/VACE block and any attached block stream.
    pub fn set_attention_budget(&mut self, budget: AttentionBudget) {
        self.attn_budget = budget;
        for block in &mut self.blocks {
            block.set_attention_budget(budget);
        }
        for vb in &mut self.vace_blocks {
            vb.set_attention_budget(budget);
        }
        if let Some((stream, _, _)) = &mut self.attached_stream {
            stream.set_attention_budget(budget);
        }
    }

    /// Attach a [`WanVaceBlockStream`] and window cadence for deferred main-block streaming.
    pub fn attach_block_stream(
        &mut self,
        mut stream: WanVaceBlockStream,
        window: usize,
        cancel: CancelFlag,
    ) -> Result<()> {
        let plan = BlockPlan::new(self.cfg.base.num_layers, window)?;
        stream.set_attention_budget(self.attn_budget);
        self.attached_stream = Some((stream, plan.window(), cancel));
        Ok(())
    }

    /// Quantize the DiT's `_quantize_predicate` surface to Q4/Q8 in place (sc-3440): every base block
    /// and every vace block's attn (`to_q/k/v/to_out.0`) + FFN (`net.0.proj`/`net.2`). The patch +
    /// vace-patch embedders, the condition/time/text embedders, the qk/layer norms, the vace
    /// `proj_in`/`proj_out`, and the `proj_out` head stay **dense** — mirrors the base Wan quant
    /// surface (sc-2682). Runs on the already-built dense bf16 transformer (post `from_weights`, or
    /// post LoRA/LoKr merge — the fork order: merge a dense adapter, then quantize).
    pub fn quantize(&mut self, bits: i32, group: Option<i32>) -> Result<()> {
        if let Some((stream, _, _)) = &mut self.attached_stream {
            stream.set_quant_bits(bits);
        }
        for block in &mut self.blocks {
            block.quantize(bits, group)?;
        }
        for vb in &mut self.vace_blocks {
            vb.quantize(bits, group)?;
        }
        // sc-5360 / SC-20686: force-materialize the quantized packs now, as the base Wan
        // transformer does, so the dense bf16 sources free at load instead of at the first denoise
        // step. Left lazy (D run 37023146895), VACE-Fun's first step evaluated both experts' worth of
        // packing beside the dense expert and its freed bf16 pooled: 45 GiB at 512x512x17.
        let mut arrays: Vec<&Array> = Vec::new();
        for block in &self.blocks {
            block.push_quant_arrays(&mut arrays);
        }
        for vb in &self.vace_blocks {
            vb.core.push_quant_arrays(&mut arrays);
        }
        if !arrays.is_empty() {
            MlxExecPolicy::new().materialize_all(arrays)?;
        }
        Ok(())
    }

    /// Every quantized pack this transformer retains (tests: the load-time quantization is
    /// materialized, not left lazy).
    #[cfg(test)]
    fn quantized_packs(&self) -> Vec<&Array> {
        let mut arrays: Vec<&Array> = Vec::new();
        for block in &self.blocks {
            block.push_quant_arrays(&mut arrays);
        }
        for vb in &self.vace_blocks {
            vb.core.push_quant_arrays(&mut arrays);
        }
        arrays
    }

    /// Declarative [`BlockStackLayout`] for this Wan-VACE transformer (`SW-7007` / `SW-7008`).
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        let count = if self.blocks_deferred {
            self.cfg.base.num_layers
        } else {
            self.blocks.len()
        };
        BlockStackLayout::single_group(
            "wan_vace",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::CrossAttention, count)
                .with_streamable(true),
        )
    }

    /// Patchify grid `(f, h, w)` for a latent `[C, F, H, W]`.
    fn patch_grid(&self, latent: &Array) -> (usize, usize, usize) {
        let sh = latent.shape();
        let (pt, ph, pw) = self.cfg.base.patch_size;
        (
            sh[1] as usize / pt,
            sh[2] as usize / ph,
            sh[3] as usize / pw,
        )
    }

    /// Sinusoidal time embedding: `e` `[1, dim]` (the head modulation) and `e0` `[1, 1, 6, dim]` (the
    /// block modulation). `flip_sin_to_cos` ([cos|sin]); the `time_embedder` + `time_proj` are
    /// `_keep_in_fp32` so this is always f32. Mirrors diffusers `condition_embedder`'s time path.
    fn time_embed(&self, t: f32) -> Result<(Array, Array)> {
        let dim = self.cfg.base.dim as i32;
        let pos = Array::from_slice(&[t], &[1]);
        let sin_emb = timestep_sincos_with_spec(
            &pos,
            self.cfg.base.freq_dim,
            &SinusoidSpec::host_f64_freqs(),
        )?; // [1, freq_dim]
        let e = self
            .time_embedding_1
            .forward(&silu(&self.time_embedding_0.forward(&sin_emb)?)?)?; // [1, dim]
        let e0 = self
            .time_projection
            .forward(&silu(&e)?)?
            .reshape(&[1, 1, 6, dim])?;
        Ok((e, e0))
    }

    /// Project the raw text context `[1, L_ctx, text_dim]` → `[1, L_ctx, dim]` (f32) via the
    /// `text_embedder` (`PixArtAlphaTextProjection`, `gelu_tanh`). `_keep_in_fp32` → f32.
    fn text_embed(&self, context: &Array) -> Result<Array> {
        let h = gelu_tanh(&self.text_embedding_0.forward(context)?)?;
        self.text_embedding_1.forward(&h)
    }

    /// Output head: modulated non-affine norm + the `proj_out` projection. `e`: `[1, dim]`.
    fn apply_head(&self, x: &Array, e: &Array) -> Result<Array> {
        let dim = self.cfg.base.dim as i32;
        let m = add(&self.head_modulation, &e.reshape(&[1, 1, dim])?)?; // [1,2,dim]
        let p = split(&m, 2, 1)?;
        let shift = p[0].reshape(&[1, 1, dim])?;
        let scale_ = p[1].reshape(&[1, 1, dim])?;
        let x_mod =
            mlx_gen::nn::modulate_eager(&ln(x, self.cfg.base.eps as f32)?, &scale_, &shift, false)?;
        self.head.forward(&x_mod)
    }

    /// Full Wan-VACE forward. `latent`: `[in, F, H, W]` (f32, the noisy latent). `control`:
    /// `[96, F_c, H, W]` (f32, the VACE control latent = video(32) + mask(64)). `t`: integer-valued
    /// timestep. `context`: `[1, L_ctx, text_dim]` (f32, the raw text embedding). `scales`: the
    /// per-vace-layer hint scales (`control_hidden_states_scale`, one per `vace_layers` entry).
    /// Returns the denoised `[out, F, H, W]` (f32).
    pub fn forward_vace(
        &self,
        latent: &Array,
        control: &Array,
        t: f32,
        context: &Array,
        scales: &[f32],
    ) -> Result<Array> {
        // Single-shot path: build the per-generate cache + project the context once, then run the
        // step body. `denoise_vace` instead builds these once and reuses them across every step/branch
        // (F-023); this wrapper keeps the public API (and the parity gates) bit-identical.
        let cache = self.build_vace_cache(latent, control)?;
        let context_emb = self.text_embed(context)?;
        self.forward_vace_cached(latent, t, &cache, &context_emb, scales, None)
    }

    /// SC-20686 Metal lane: bind the live recomputed-text-K/V geometry (every main + VACE block
    /// projects the full context per forward) and open the first denoise-step window. Each CFG
    /// branch projects its own unpadded context (`[L, dim]`), so the bound `skv` is the longest
    /// branch's token count. No-op unless a campaign is armed.
    fn sc20686_bind(&self, cache: &VaceStepCache, contexts: &[&Array]) {
        if !mlx_gen::sc20686::active() {
            return;
        }
        let main_layers = if self.blocks_deferred {
            self.cfg.base.num_layers
        } else {
            self.blocks.len()
        };
        mlx_gen::sc20686::bind_geometry(
            mlx_gen::sc20686::KvGeometry {
                layers: (main_layers + self.vace_blocks.len()) as u32,
                heads: self.cfg.base.num_heads as u32,
                head_dimension: self.cfg.head_dim() as u32,
                sq: cache.l as u64,
                skv: contexts
                    .iter()
                    .map(|context| context.shape()[context.ndim() - 2] as u64)
                    .max()
                    .unwrap_or(0),
            },
            Some(self.compute_dtype),
            "none",
            "none",
        );
        mlx_gen::sc20686::mark_denoise();
    }

    /// Build the step-invariant [`VaceStepCache`] for a fixed latent shape + control latent. The grid
    /// is taken from `sample_latent` (every denoise step shares it). Done once per generate (F-023).
    fn build_vace_cache(&self, sample_latent: &Array, control: &Array) -> Result<VaceStepCache> {
        let dt = self.compute_dtype;
        let dim = self.cfg.base.dim as i32;
        let patch = self.cfg.base.patch_size;

        // RoPE over the main latent grid (cast to compute_dtype, mirroring the base Wan regime).
        let grid = self.patch_grid(sample_latent);
        let (cos_t, sin_t) = self.rope.precompute_cos_sin(grid)?;
        let (cos_t, sin_t) = (cast(&cos_t, dt)?, cast(&sin_t, dt)?);
        let l = (grid.0 * grid.1 * grid.2) as i32;

        // Patch-embed the control latent via vace_patch_embedding, then zero-pad tokens to L.
        let (ctokens, cgrid) = patchify(control, patch)?;
        let l_c = (cgrid.0 * cgrid.1 * cgrid.2) as i32;
        let control_emb = self
            .vace_patch_embedding
            .forward(&ctokens)?
            .reshape(&[1, l_c, dim])?;
        let control_emb = if l_c < l {
            let pad = Array::zeros::<f32>(&[1, l - l_c, dim])?;
            concatenate_axis(&[&control_emb, &pad], 1)?
        } else if l_c > l {
            // A control clip larger than the noisy latent (mismatched control vs generation
            // resolution) would shape-error at the downstream `[1, L, dim]` ops. Its tokens are not
            // spatially aligned with the latent grid, so truncating would silently corrupt the
            // conditioning — surface a clear error instead (F-044).
            return Err(Error::Msg(format!(
                "wan vace: control token count {l_c} exceeds latent token count {l}; the control \
                 clip resolution must match the generation resolution"
            )));
        } else {
            control_emb
        };

        Ok(VaceStepCache {
            cos_t,
            sin_t,
            control_emb,
            l,
            grid,
        })
    }

    /// The step-varying body of [`forward_vace`]: patch-embed the noisy `latent`, time-embed `t`, run
    /// the VACE hint stack + main blocks against the cached RoPE / control embed / projected
    /// `context_emb`, and unpatchify. Identical math to the old single-shot `forward_vace` — only the
    /// step-invariant work (RoPE, control patchify, `text_embed`) is hoisted into `cache`/`context_emb`.
    ///
    /// `nag` (SW-7522) guides the main blocks' text cross-attention only; the VACE hint blocks read
    /// the positive prompt unguided.
    fn forward_vace_cached(
        &self,
        latent: &Array,
        t: f32,
        cache: &VaceStepCache,
        context_emb: &Array,
        scales: &[f32],
        nag: Option<&VaceCrossNag>,
    ) -> Result<Array> {
        check_vace_scales_len(scales.len(), self.cfg.vace_layers.len())?;
        let dt = self.compute_dtype;
        let dim = self.cfg.base.dim as i32;
        let patch = self.cfg.base.patch_size;
        let (l, grid) = (cache.l, cache.grid);

        // Patch-embed the noisy latent → [1, L, dim] (f32 residual).
        let (tokens, _) = patchify(latent, patch)?;
        let x_tokens = self
            .patch_embedding
            .forward(&tokens)?
            .reshape(&[1, l, dim])?;

        // Condition embeddings (time is step-varying; the text context is cached).
        let (e, e0) = self.time_embed(t)?;

        // VACE hint prep: thread the control stream through every vace block; collect hints.
        let rope = (&cache.cos_t, &cache.sin_t);
        let mut control_hs = cache.control_emb.clone();
        let mut hints: Vec<Array> = Vec::with_capacity(self.vace_blocks.len());
        for vb in &self.vace_blocks {
            let (hint, new_control) =
                vb.forward(&control_hs, &x_tokens, &e0, context_emb, rope, dt)?;
            hints.push(hint);
            control_hs = new_control;
        }

        // Main blocks driven by shared MlxBlockStack + VaceHintInjector (`SW-7007` / `SW-7008` / `SW-7440`).
        let vace_hook =
            VaceHintInjector::new(self.cfg.vace_layers.clone(), hints, scales.to_vec())?;
        let mut step_cache_hook = mlx_gen::step_cache::StepCacheSingleBlockHooks::new(vace_hook);
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let x = if self.blocks_deferred {
            let (stream, window, cancel) = self.attached_stream.as_ref().ok_or_else(|| {
                Error::Msg(
                    "wan-vace: deferred transformer requires an attached block stream".into(),
                )
            })?;
            let config = BlockStackConfig::windowed(*window);
            let (x, _) = stack.run_streamed(
                0,
                &config,
                cancel,
                x_tokens,
                &mut step_cache_hook,
                || stream.open(),
                |view, index| stream.materialize(view, index),
                |state: &Array| {
                    MlxExecPolicy::new().materialize(state)?;
                    Ok(())
                },
                |block, state, _kv, _ctx| {
                    block.forward_nag(&state, &e0, context_emb, nag, rope, dt)
                },
            )?;
            x
        } else {
            let cancel = CancelFlag::default();
            let (x, _) = stack.run_resident(
                0,
                &self.blocks,
                &BlockStackConfig::resident_default(),
                &cancel,
                x_tokens,
                &mut step_cache_hook,
                |block, state, _kv, _ctx| {
                    block.forward_nag(&state, &e0, context_emb, nag, rope, dt)
                },
            )?;
            x
        };

        // Output norm, projection & unpatchify.
        let x = self.apply_head(&x, &e)?; // [1, L, out·∏patch]
        let op = x.shape()[2];
        let xb = x.reshape(&[l, op])?;
        unpatchify(&xb, grid, self.cfg.base.out_dim, patch)
    }

    /// Per-stage capture for parity bisection (sc-3388 S1) — mirrors [`forward_vace`](
    /// Self::forward_vace) but returns the named intermediates in diffusers-comparable layout:
    /// `(x_tokens, control_emb, temb, timestep_proj, text_emb, vace0_hint, vace0_control, block0_out,
    /// output)`. `timestep_proj` is flattened to `[1, 6·dim]` and `output` is `[1, out, F, H, W]` to
    /// match the `tools/dump_wanvace_bisect.py` hook captures.
    #[doc(hidden)]
    pub fn forward_vace_capture(
        &self,
        latent: &Array,
        control: &Array,
        t: f32,
        context: &Array,
        scales: &[f32],
    ) -> Result<Vec<(&'static str, Array)>> {
        // Same length guard as `forward_vace_cached` (F-024): this capture copy also indexes
        // `scales[j]` per vace layer, so a short slice must error, not panic. Shared helper keeps the
        // two in lockstep.
        check_vace_scales_len(scales.len(), self.cfg.vace_layers.len())?;
        let dt = self.compute_dtype;
        let dim = self.cfg.base.dim as i32;
        let patch = self.cfg.base.patch_size;
        let grid = self.patch_grid(latent);
        let (cos_t, sin_t) = self.rope.precompute_cos_sin(grid)?;
        let (cos_t, sin_t) = (cast(&cos_t, dt)?, cast(&sin_t, dt)?);

        let (tokens, _) = patchify(latent, patch)?;
        let l = (grid.0 * grid.1 * grid.2) as i32;
        let x_tokens = self
            .patch_embedding
            .forward(&tokens)?
            .reshape(&[1, l, dim])?;

        let (ctokens, cgrid) = patchify(control, patch)?;
        let l_c = (cgrid.0 * cgrid.1 * cgrid.2) as i32;
        let control_emb = self
            .vace_patch_embedding
            .forward(&ctokens)?
            .reshape(&[1, l_c, dim])?;

        let (e, e0) = self.time_embed(t)?;
        let context_emb = self.text_embed(context)?;

        let control_padded = if l_c < l {
            let pad = Array::zeros::<f32>(&[1, l - l_c, dim])?;
            concatenate_axis(&[&control_emb, &pad], 1)?
        } else {
            control_emb.clone()
        };

        let rope = (&cos_t, &sin_t);
        let mut control_hs = control_padded;
        let mut hints: Vec<(Array, f32)> = Vec::with_capacity(self.vace_blocks.len());
        let mut vace0_hint = control_emb.clone();
        let mut vace0_control = control_emb.clone();
        for (j, vb) in self.vace_blocks.iter().enumerate() {
            let (hint, new_control) =
                vb.forward(&control_hs, &x_tokens, &e0, &context_emb, rope, dt)?;
            if j == 0 {
                vace0_hint = hint.clone();
                vace0_control = new_control.clone();
            }
            hints.push((hint, scales[j]));
            control_hs = new_control;
        }
        hints.reverse();

        let mut x = x_tokens.clone();
        let mut block0_out = x_tokens.clone();
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x, &e0, &context_emb, rope, dt)?;
            if i == 0 {
                block0_out = x.clone();
            }
            if self.cfg.vace_layers.contains(&i) {
                let (hint, scale) = hints.pop().expect("one hint per vace layer");
                x = add(&x, &multiply(&hint, scalar(scale))?)?;
            }
        }

        let xh = self.apply_head(&x, &e)?;
        let op = xh.shape()[2];
        let unp = unpatchify(&xh.reshape(&[l, op])?, grid, self.cfg.base.out_dim, patch)?;
        let us = unp.shape();
        let output = unp.reshape(&[1, us[0], us[1], us[2], us[3]])?;

        Ok(vec![
            ("x_tokens", x_tokens),
            ("control_emb", control_emb),
            ("temb", e),
            ("timestep_proj", e0.reshape(&[1, 6 * dim])?),
            ("text_emb", context_emb),
            ("vace0_hint", vace0_hint),
            ("vace0_control", vace0_control),
            ("block0_out", block0_out),
            ("output", output),
        ])
    }
}

// ============================================================================================
// S2 (sc-3435) — VACE conditioning construction (the host / VAE side).
//
// Builds the 96-ch `control_hidden_states = cat([video_latents(32), mask_latents(64)], channels)`
// the [`WanVaceTransformer::forward_vace`] consumes. Mirrors diffusers `WanVACEPipeline`'s
// `prepare_video_latents` + `prepare_masks` + the `__call__` concat, in the crate's no-batch
// `[C, F, H, W]` convention. The VAE-encode + `(x−mean)·std` normalization is the already-validated
// [`WanVae::encode`] (it returns the mode/argmax latent normalized — exactly diffusers'
// `retrieve_latents(sample_mode="argmax")` + normalize); the genuinely new pieces here are the
// mask 8×8-unfold + nearest-exact temporal resample, the inactive/reactive masking, and the
// reference-frame prepend — all byte-validated as pure host ops in `tests/wanvace_cond_parity.rs`.
// ============================================================================================

/// Shared conditioning module specification for Wan-VACE (`COMP-5` / `SW-7008`).
/// Keeps `proof_qualified: false` (fail-closed `DEC-13`); Wan-VACE is a video route without
/// runtime `low_res_start` qualification.
pub fn wan_vace_module_spec() -> ConditioningModuleSpec {
    ConditioningModuleSpec::vace("wan_vace", BoundaryRebuildSupport::Supported)
}

/// Grid-aligned 96-ch Wan-VACE control latent paired with its channel and reference-frame layout.
#[derive(Clone, Debug)]
pub struct VaceControlPayload {
    pub control: Array,
    pub layout: VaceControlGridLayout,
}

/// Package a grid-aligned 96-ch VACE control latent into a shared [`BackendRefBundle`] at
/// `geometry`, enabling layout-aware spatio-temporal boundary rebuilds (`SW-7008`).
pub fn build_vace_ref_bundle(
    control: Array,
    geometry: PhaseGeometry,
    num_ref: usize,
) -> Result<BackendRefBundle<VaceControlPayload, ()>> {
    geometry
        .validate()
        .map_err(|e| Error::from(mlx_gen::gen_core::Error::from(e)))?;
    let layout = VaceControlGridLayout::wan_96ch(num_ref);
    let sh = control.shape();
    if sh.len() != 4 {
        return Err(Error::Msg(format!(
            "build_vace_ref_bundle: expected 4-D [96, F, H, W], got {sh:?}"
        )));
    }
    layout.validate_tensor(sh[0] as usize, sh[1] as usize)?;
    let mut bundle = BackendRefBundle::new();
    bundle.inner_mut().push_grid_aligned(GridAlignedEntry::new(
        "wan_vace_control",
        ConditioningModuleKind::Vace,
        geometry,
        BoundaryRebuildSupport::Supported,
        VaceControlPayload { control, layout },
    ));
    Ok(bundle)
}

/// Transition a Wan-VACE [`BackendRefBundle`] across a phase geometry boundary, rebuilding the
/// 96-ch control latent with reference-frame preservation and pixel-unshuffled binary mask resize.
pub fn transition_vace_ref_bundle(
    bundle: BackendRefBundle<VaceControlPayload, ()>,
    from: PhaseGeometry,
    to: PhaseGeometry,
) -> Result<(
    BackendRefBundle<VaceControlPayload, ()>,
    BoundaryTransitionPlan,
)> {
    bundle.execute_boundary_transition(from, to, |entry, target| {
        let control = rebuild_vace_control_grid(
            &entry.data.control,
            target.latent_frames() as usize,
            target.latent_height() as usize,
            target.latent_width() as usize,
            entry.data.layout,
        )?;
        Ok(VaceControlPayload {
            control,
            layout: entry.data.layout,
        })
    })
}

/// Binarize a soft control mask: `where(mask > 0.5, 1.0, 0.0)` (diffusers `prepare_video_latents`).
pub fn binarize_mask(mask: &Array) -> Result<Array> {
    Ok(gt(mask, scalar(0.5))?.as_dtype(Dtype::Float32)?)
}

/// Nearest-exact temporal resample along the frame axis (axis 1) of a `[C, F, H, W]` tensor →
/// `[C, out_t, H, W]`. torch `mode="nearest-exact"`: `src = floor((i + 0.5)·F / out_t)`, clamped to
/// `[0, F−1]`. Spatial dims are unchanged (the VACE mask interp resamples time only).
fn nearest_exact_temporal(x: &Array, out_t: usize) -> Result<Array> {
    let f = x.shape()[1] as usize;
    let idx: Vec<i32> = (0..out_t)
        .map(|i| {
            let s = (((i as f64) + 0.5) * (f as f64) / (out_t as f64)).floor() as i64;
            s.clamp(0, f as i64 - 1) as i32
        })
        .collect();
    let idx = Array::from_slice(&idx, &[out_t as i32]);
    Ok(x.take_axis(&idx, 1)?)
}

/// `prepare_masks`: a soft control mask `[C, F, H, W]` (`C≥1`; channel 0 is used) → the 64-ch mask
/// latent `[64, new_t (+ num_ref), new_h, new_w]`, where `64 = vae_s²`, `new_t = ⌈F / vae_t⌉`,
/// `new_h = H/(vae_s·patch)·patch`. The mask is unfolded `view(F, new_h, vae_s, new_w, vae_s)
/// .permute(2,4,0,1,3).flatten(0,1)` → `[vae_s², F, new_h, new_w]`, nearest-exact resampled in time
/// to `new_t`, then `num_ref` zero frames are prepended along the frame axis. Pure host op (diffusers
/// `WanVACEPipeline.prepare_masks`, single batch).
pub fn prepare_masks(
    mask: &Array,
    vae_t: usize,
    vae_s: usize,
    patch: usize,
    num_ref: usize,
) -> Result<Array> {
    let sh = mask.shape();
    let (f, h, w) = (sh[1], sh[2], sh[3]);
    let new_t = (f as usize).div_ceil(vae_t);
    let new_h = (h as usize / (vae_s * patch) * patch) as i32;
    let new_w = (w as usize / (vae_s * patch) * patch) as i32;
    let vs = vae_s as i32;

    // Channel 0 → [F, H, W].
    let ch0 = mask
        .take_axis(Array::from_slice(&[0i32], &[1]), 0)?
        .reshape(&[f, h, w])?;
    // [F, new_h, vae_s, new_w, vae_s] → permute(2,4,0,1,3) → [vae_s, vae_s, F, new_h, new_w]
    // → flatten(0,1) → [vae_s², F, new_h, new_w].
    let m = ch0
        .reshape(&[f, new_h, vs, new_w, vs])?
        .transpose_axes(&[2, 4, 0, 1, 3])?
        .reshape(&[vs * vs, f, new_h, new_w])?;
    let m = nearest_exact_temporal(&m, new_t)?;
    if num_ref > 0 {
        let pad = Array::zeros::<f32>(&[vs * vs, num_ref as i32, new_h, new_w])?;
        Ok(concatenate_axis(&[&pad, &m], 1)?)
    } else {
        Ok(m)
    }
}

/// Encode one frame-batch `[C, F, H, W]` through the Wan z16 VAE → the normalized latent
/// `[z, F_lat, h, w]` (drops the batch the VAE adds). [`WanVae::encode`] already applies the
/// mode/argmax + `(x−mean)·std` normalization.
fn encode_clip(vae: &WanVae, clip: &Array) -> Result<Array> {
    let sh = clip.shape(); // [C, F, H, W]
    let z = vae.encode(&clip.reshape(&[1, sh[0], sh[1], sh[2], sh[3]])?)?; // [1, z, F_lat, h, w]
    let zs = z.shape();
    Ok(z.reshape(&[zs[1], zs[2], zs[3], zs[4]])?)
}

/// `prepare_video_latents`: the control video `[3, F, H, W]` (+ optional binarized mask + reference
/// images) → the 32-ch (or 16-ch, no mask) video-latent `[32, F_lat (+ num_ref), h, w]`. With a mask:
/// `inactive = video·(1−mask)`, `reactive = video·mask`, each VAE-encoded + normalized, concatenated
/// along channels. Each reference image `[3, H, W]` is encoded to one latent frame, `cat([ref,
/// zeros])` to 32 ch, and prepended along the frame axis. Mirrors diffusers
/// `WanVACEPipeline.prepare_video_latents` (single batch). Checkpoint-gated (needs the z16 VAE).
pub fn prepare_video_latents(
    vae: &WanVae,
    video: &Array,
    mask: Option<&Array>,
    references: &[Array],
) -> Result<Array> {
    let mut latents = match mask {
        None => encode_clip(vae, video)?, // 16 ch
        Some(m) => {
            let m = binarize_mask(m)?;
            let inactive = encode_clip(vae, &multiply(video, &subtract(scalar(1.0), &m)?)?)?;
            let reactive = encode_clip(vae, &multiply(video, &m)?)?;
            concatenate_axis(&[&inactive, &reactive], 0)? // 32 ch
        }
    };
    // Reference images: encode → [z,1,h,w] → cat([ref, zeros]) → 2z ch → prepend along frames.
    for reference in references {
        let rsh = reference.shape(); // [3, H, W]
        let ref_clip = reference.reshape(&[rsh[0], 1, rsh[1], rsh[2]])?; // [3,1,H,W]
        let ref_lat = encode_clip(vae, &ref_clip)?; // [z,1,h,w]
        let zeros = Array::zeros::<f32>(ref_lat.shape())?;
        let ref_lat = concatenate_axis(&[&ref_lat, &zeros], 0)?; // [2z,1,h,w]
        latents = concatenate_axis(&[&ref_lat, &latents], 1)?; // prepend along frames
    }
    Ok(latents)
}

/// Assemble the 96-ch `control_hidden_states = cat([video_latents(32), mask_latents(64)], channels)`
/// (diffusers `__call__`'s `conditioning_latents = cat([conditioning_latents, mask], dim=1)`).
pub fn build_vace_control(video_latents: &Array, mask_latents: &Array) -> Result<Array> {
    Ok(concatenate_axis(&[video_latents, mask_latents], 0)?)
}

/// The per-vace-layer `control_hidden_states_scale` a request resolves to, with
/// `ControlClip.masking_strength` folded in (sc-20261).
///
/// VACE exposes exactly ONE conditioning scale for the whole hint stack (diffusers
/// `conditioning_scale`), so the requested masking strength weights the mask/video control by
/// multiplying that scale rather than thresholding a soft mask away inside
/// [`prepare_video_latents`]. `masking_strength = 1.0` (the contract default) leaves the scale
/// byte-identical to `req.control_scale`, so a default request renders exactly as before.
///
/// **Byte-for-byte the candle lane's `weighted_control_scale`** (`candle-gen-wan/src/vace.rs`),
/// where the mechanism originated on the dual-expert VACE-Fun route. MLX has no separate
/// `model_vace_fun.rs` — `WanVace` and `WanVaceFun` share `crate::model_vace::vace_prep` (private,
/// so a plain code span rather than an intra-doc link) — so wiring it there honors the field on
/// BOTH MLX VACE routes at once.
pub fn weighted_control_scale(control_scale: Option<f32>, masking_strength: f32) -> f32 {
    control_scale.unwrap_or(1.0) * masking_strength
}

/// The full per-vace-layer scale vector a request resolves to — the value `vace_prep` hands the
/// VACE transformer as `scales` (sc-20261).
///
/// This is the whole resolution, request in / vector out, so the honor wiring is testable without
/// weights: [`weighted_control_scale`] alone is arithmetic that a call site can bypass, while this
/// is the exact expression the render binds `scales` to. A missing `ControlClip` resolves to the
/// contract default strength `1.0` (the identity), so a non-clip route is unchanged.
pub fn vace_control_scales(req: &GenerationRequest, vace_layers: usize) -> Vec<f32> {
    let masking_strength = req.control_clip().map_or(1.0, |c| c.masking_strength);
    vec![weighted_control_scale(req.control_scale, masking_strength); vace_layers]
}

/// VACE CFG denoise loop (sc-3436, SW-6968) — routes through [`WanNativeDriver`] +
/// [`mlx_gen::gen_core::guidance::cfg`] (`PIPE-7`, `PIPE-8`), running
/// `WanVaceTransformer::forward_vace_cached` with the constant 96-ch `control` + per-vace-layer
/// `scales`, classifier-free-guided against the (optional) unconditional context. The control latent
/// is constant across steps (built once by the caller from [`prepare_video_latents`] +
/// [`prepare_masks`] + [`build_vace_control`]).
///
/// `init_noise`: `[out_dim, T, h, w]` (f32). `ctx_cond` / `ctx_uncond`: raw text embeddings
/// `[1, L, text_dim]` (the transformer projects them via its `text_embedder`). CFG:
/// `pred = uncond + guidance·(cond − uncond)` (diffusers `WanVACEPipeline`). Returns the denoised
/// `[out_dim, T, h, w]`.
#[allow(clippy::too_many_arguments)]
pub fn denoise_vace(
    transformer: &WanVaceTransformer,
    control: &Array,
    scales: &[f32],
    kind: SolverKind,
    num_train_timesteps: usize,
    steps: usize,
    shift: f32,
    guidance: f32,
    ctx_cond: &Array,
    ctx_uncond: Option<&Array>,
    init_noise: &Array,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<Array> {
    denoise_vace_nag(
        transformer,
        control,
        scales,
        kind,
        num_train_timesteps,
        steps,
        shift,
        guidance,
        ctx_cond,
        ctx_uncond,
        init_noise,
        cancel,
        on_step,
        None,
    )
}

/// The request's NAG for a VACE denoise (SW-7522), resolved from the route capability. `negative`
/// is the raw (zero-padded) UMT5 context of the NAG negative prompt; each VACE transformer projects
/// it through its own text embedder. The first `reference_frames` latent frames carry the reference
/// images and stay unguided; the VACE hint blocks run unguided. NAG runs with CFG off.
#[derive(Clone, Copy)]
pub struct VaceNag<'a> {
    pub negative: &'a Array,
    pub config: &'a mlx_gen::gen_core::NagConfig,
    pub reference_frames: usize,
}

/// One VACE transformer's NAG binding: its projection of the negative prompt plus the declared rows.
struct VaceCrossNag {
    negative: Array,
    layout: mlx_gen::gen_core::nag::NagLayout,
    config: mlx_gen::gen_core::NagConfig,
}

impl VaceCrossNag {
    fn new(
        transformer: &WanVaceTransformer,
        nag: VaceNag<'_>,
        context_emb: &Array,
        grid: (usize, usize, usize),
    ) -> Result<Self> {
        let negative = transformer.text_embed(nag.negative)?;
        let rows = |a: &Array| a.shape()[a.ndim() - 2] as usize;
        let temporal_patch = transformer.cfg.base.patch_size.0.max(1);
        let queries =
            gen_core_family::wan_nag::video_query_spans(grid.0, grid.1 * grid.2, |frame| {
                frame * temporal_patch < nag.reference_frames
            });
        let layout =
            gen_core_family::wan_nag::cross_layout(&queries, rows(context_emb), rows(&negative))?;
        Ok(Self {
            negative,
            layout,
            config: nag.config.clone(),
        })
    }
}

/// [`denoise_vace`] with the request's NAG (SW-7522); `nag: None` is exactly [`denoise_vace`].
#[allow(clippy::too_many_arguments)]
pub fn denoise_vace_nag(
    transformer: &WanVaceTransformer,
    control: &Array,
    scales: &[f32],
    kind: SolverKind,
    num_train_timesteps: usize,
    steps: usize,
    shift: f32,
    guidance: f32,
    ctx_cond: &Array,
    ctx_uncond: Option<&Array>,
    init_noise: &Array,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    nag: Option<VaceNag<'_>>,
) -> Result<Array> {
    let sigmas = compute_sigmas(steps, shift, num_train_timesteps);
    mlx_gen::video_execution::sampling(
        "wan_vace",
        &format!("{kind:?}"),
        "flow_velocity",
        serde_json::json!({"guidance_bits":guidance.to_bits(),"control_scale_bits":scales.iter().map(|v|v.to_bits()).collect::<Vec<_>>()}),
    );
    mlx_gen::video_execution::schedule("wan_vace", &sigmas);

    let mut latents = init_noise.clone();
    let mut driver_state = mlx_gen::driver::DriverRunState::new();
    denoise_vace_slice(
        kind,
        num_train_timesteps,
        steps,
        shift,
        transformer,
        control,
        scales,
        guidance,
        ctx_cond,
        ctx_uncond,
        &mut latents,
        0..steps,
        0,
        cancel,
        &mut driver_state,
        on_step,
        nag,
    )?;
    Ok(latents)
}

/// Dual-expert (Wan2.2-A14B) VACE-Fun denoise loop — the VACE sibling of
/// [`crate::pipeline::denoise_moe`]. Each step picks the **high-noise** expert while the integer
/// timestep is `≥ boundary_timestep` (`boundary · num_train_timesteps`, e.g. `0.875·1000 = 875`) and
/// the **low-noise** expert below it, switching the transformer, its per-expert VACE step cache (the
/// patch-embedded control latent + RoPE — each expert carries its **own** `vace_patch_embedding`, so
/// `control_emb` differs per expert), its per-expert projected text contexts (each expert has its own
/// `text_embedder`), and its per-expert guidance together while carrying solver history across the
/// crossing in one request-owned [`mlx_gen::driver::DriverRunState`] (`PIPE-3`, `PIPE-7`).
#[allow(clippy::too_many_arguments)]
pub fn denoise_vace_moe(
    low: &WanVaceTransformer,
    high: &WanVaceTransformer,
    control: &Array,
    scales: &[f32],
    kind: SolverKind,
    num_train_timesteps: usize,
    steps: usize,
    shift: f32,
    boundary_timestep: f32,
    guidance_low: f32,
    guidance_high: f32,
    ctx_cond: &Array,
    ctx_uncond: Option<&Array>,
    init_noise: &Array,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<Array> {
    denoise_vace_moe_nag(
        low,
        high,
        control,
        scales,
        kind,
        num_train_timesteps,
        steps,
        shift,
        boundary_timestep,
        guidance_low,
        guidance_high,
        ctx_cond,
        ctx_uncond,
        init_noise,
        cancel,
        on_step,
        None,
    )
}

/// [`denoise_vace_moe`] with the request's NAG (SW-7522): each expert binds its own projection of
/// the negative prompt for the steps it runs. `nag: None` is exactly [`denoise_vace_moe`].
#[allow(clippy::too_many_arguments)]
pub fn denoise_vace_moe_nag(
    low: &WanVaceTransformer,
    high: &WanVaceTransformer,
    control: &Array,
    scales: &[f32],
    kind: SolverKind,
    num_train_timesteps: usize,
    steps: usize,
    shift: f32,
    boundary_timestep: f32,
    guidance_low: f32,
    guidance_high: f32,
    ctx_cond: &Array,
    ctx_uncond: Option<&Array>,
    init_noise: &Array,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    nag: Option<VaceNag<'_>>,
) -> Result<Array> {
    let sigmas = compute_sigmas(steps, shift, num_train_timesteps);
    let timesteps = integer_timesteps(&sigmas, num_train_timesteps);
    mlx_gen::video_execution::sampling(
        "wan_vace",
        &format!("{kind:?}"),
        "flow_velocity",
        serde_json::json!({"low_guidance_bits":guidance_low.to_bits(),"high_guidance_bits":guidance_high.to_bits(),"boundary_bits":boundary_timestep.to_bits(),"control_scale_bits":scales.iter().map(|v|v.to_bits()).collect::<Vec<_>>()}),
    );
    mlx_gen::video_execution::schedule("wan_vace", &sigmas);

    let k = crate::pipeline::crossing_index(&timesteps, boundary_timestep);
    let mut latents = init_noise.clone();
    let mut driver_state = mlx_gen::driver::DriverRunState::new();
    denoise_vace_slice(
        kind,
        num_train_timesteps,
        steps,
        shift,
        high,
        control,
        scales,
        guidance_high,
        ctx_cond,
        ctx_uncond,
        &mut latents,
        0..k,
        0,
        cancel,
        &mut driver_state,
        on_step,
        nag,
    )?;
    denoise_vace_slice(
        kind,
        num_train_timesteps,
        steps,
        shift,
        low,
        control,
        scales,
        guidance_low,
        ctx_cond,
        ctx_uncond,
        &mut latents,
        k..steps,
        1,
        cancel,
        &mut driver_state,
        on_step,
        nag,
    )?;
    Ok(latents)
}

/// Run one VACE expert over an absolute timestep range through [`WanNativeDriver`] while carrying
/// multistep solver history in the request-owned [`mlx_gen::driver::DriverRunState`] (`PIPE-3`,
/// `PIPE-7`, `PIPE-8`). The VACE cache and projected contexts are built inside this call, so a
/// staged caller can drop them with the expert before loading the next expert.
#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_vace_slice(
    kind: SolverKind,
    num_train_timesteps: usize,
    total_steps: usize,
    shift: f32,
    transformer: &WanVaceTransformer,
    control: &Array,
    scales: &[f32],
    guidance: f32,
    ctx_cond: &Array,
    ctx_uncond: Option<&Array>,
    latents: &mut Array,
    range: std::ops::Range<usize>,
    phase: usize,
    cancel: &CancelFlag,
    driver_state: &mut mlx_gen::driver::DriverRunState,
    on_step: &mut dyn FnMut(usize),
    nag: Option<VaceNag<'_>>,
) -> Result<()> {
    if range.is_empty() {
        return Ok(());
    }
    if nag.is_some() && ctx_uncond.is_some() {
        return Err(Error::Unsupported(
            "wan vace: NAG runs with CFG off; it carries its own negative prompt".into(),
        ));
    }
    // Hoist the step-invariant work out of the loop (F-023): the RoPE table + patch-embedded control
    // latent (shared by every step AND both CFG branches) and the projected text contexts (constant
    // per branch).
    mlx_gen::sc20686::mark_phase("prepare-cache");
    let cache = transformer.build_vace_cache(latents, control)?;
    let ctx_cond_emb = transformer.text_embed(ctx_cond)?;
    let ctx_uncond_emb = ctx_uncond.map(|u| transformer.text_embed(u)).transpose()?;
    // NAG (SW-7522): this transformer's own projection of the negative prompt, bound to the main
    // blocks for this slice.
    let cross_nag = nag
        .map(|nag| VaceCrossNag::new(transformer, nag, &ctx_cond_emb, cache.grid))
        .transpose()?;
    MlxExecPolicy::new().materialize_all(
        [
            &cache.cos_t,
            &cache.sin_t,
            &cache.control_emb,
            &ctx_cond_emb,
        ]
        .into_iter()
        .chain(ctx_uncond_emb.as_ref())
        .chain(cross_nag.as_ref().map(|nag| &nag.negative)),
    )?;
    transformer.sc20686_bind(
        &cache,
        &[
            &ctx_cond_emb,
            ctx_uncond_emb.as_ref().unwrap_or(&ctx_cond_emb),
        ],
    );

    // F-073 (documented divergence from the base loop): CFG here runs cond/uncond as two
    // sequential B=1 forwards to preserve VACE bf16 parity.
    mlx_gen::step_cache::reset_cache();
    let driver = WanNativeDriver::new(
        "wan_native_vace",
        kind,
        num_train_timesteps,
        total_steps,
        shift,
        |x: &Array, step: usize, t: f32| {
            mlx_gen::step_cache::begin_step(step, total_steps);
            let cond = transformer.forward_vace_cached(
                x,
                t,
                &cache,
                &ctx_cond_emb,
                scales,
                cross_nag.as_ref(),
            )?;
            match &ctx_uncond_emb {
                Some(uncond_emb) => {
                    let uncond =
                        transformer.forward_vace_cached(x, t, &cache, uncond_emb, scales, None)?;
                    Ok(mlx_gen::gen_core::guidance::cfg(
                        &mlx_gen::MlxLatentOps,
                        &cond,
                        &uncond,
                        guidance,
                    )?)
                }
                None => Ok(cond),
            }
        },
    );
    let (transition, history) = if range.start == 0 {
        (
            mlx_gen::driver::SliceTransition::Start,
            mlx_gen::driver::DriverHistoryPolicy::Reset,
        )
    } else {
        (
            mlx_gen::driver::SliceTransition::Continue,
            mlx_gen::driver::DriverHistoryPolicy::Carry,
        )
    };
    let mut on_progress = |progress: mlx_gen::Progress| {
        if let mlx_gen::Progress::Step { current, .. } = progress {
            on_step(current as usize);
        }
    };
    let mut hooks = mlx_gen::driver::StepHooks::new(&mut on_progress);
    let out = mlx_gen::driver::run_mlx_driver_slices(
        &driver,
        [mlx_gen::driver::SliceSpec {
            pass: 0,
            phase,
            span: range,
            transition,
            history,
            geometry: None,
            request_boundary_estimate: false,
        }],
        mlx_gen::gen_core::BoundaryState::XSigma(latents.clone()),
        total_steps,
        0,
        cancel,
        None,
        driver_state,
        &mut hooks,
        |_, out, _| Ok(out),
    )?;
    *latents = match out {
        mlx_gen::gen_core::BoundaryState::XSigma(x)
        | mlx_gen::gen_core::BoundaryState::CleanEstimate { latent: x, .. }
        | mlx_gen::gen_core::BoundaryState::RouteSpecific { state: x, .. } => x,
    };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::testing::max_abs_diff_f32;

    fn tiny_vace_fixture() -> (Weights, WanVaceConfig) {
        let mut weights = Weights::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/wanvace_transformer_golden.safetensors"
        ))
        .unwrap();
        let aliases: Vec<_> = weights
            .keys()
            .filter_map(|key| {
                key.strip_prefix("model.")
                    .map(|name| (key.to_string(), name.to_string()))
            })
            .collect();
        for (from, to) in aliases {
            weights.alias(&from, &to);
        }
        weights.cast_all(Dtype::Float32).unwrap();
        let config = WanVaceConfig::from_config_json(&serde_json::json!({
            "model_type": "t2v",
            "model_version": "2.1",
            "dim": 64,
            "num_heads": 4,
            "num_layers": 4,
            "ffn_dim": 128,
            "freq_dim": 64,
            "text_dim": 32,
            "in_dim": 16,
            "out_dim": 16,
            "eps": 1e-6,
            "dual_model": true,
            "vace_layers": [0, 2],
            "vace_in_channels": 96
        }));
        (weights, config)
    }

    fn tiny_inputs(weights: &Weights) -> (Array, Array, Array) {
        let latent = weights
            .require("in.hidden_states")
            .unwrap()
            .reshape(&[16, 4, 8, 8])
            .unwrap();
        let control = weights
            .require("in.control_hidden_states")
            .unwrap()
            .reshape(&[96, 4, 8, 8])
            .unwrap();
        // The trimmed `[L, text_dim]` T5 embedding the product's encoder returns.
        let raw = weights
            .require("in.encoder_hidden_states")
            .unwrap()
            .reshape(&[-1, 32])
            .unwrap();
        (latent, control, raw)
    }

    const QUANT_CHILD: &str = "WAN_VACE_QUANT_MATERIALIZE_CHILD";

    /// D run 37023146895 (VACE-Fun 512x512x17 measured 45 GiB): a load-time quantize materializes
    /// every pack and frees the dense sources then, instead of leaving them for the first denoise
    /// step. Evaluating the packs afterwards allocates nothing. MLX's counters are process-wide, so
    /// it runs alone in a child process. Sized: the tiny golden fixture (dim 64), < 64 MiB.
    #[test]
    fn load_time_quantize_materializes_every_pack() {
        if std::env::var_os(QUANT_CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "vace::tests::load_time_quantize_materializes_every_pack",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env(QUANT_CHILD, "1")
                .output()
                .expect("spawn the isolated quantize child");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "isolated quantize child failed:\n{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        let (weights, config) = tiny_vace_fixture();
        let mut dit = WanVaceTransformer::from_weights(&weights, &config, Dtype::Bfloat16).unwrap();
        drop(weights);
        dit.quantize(4, None).unwrap();
        let packs = dit.quantized_packs();
        assert!(!packs.is_empty(), "the fixture quantizes some projection");
        let before = mlx_rs::memory::get_active_memory();
        mlx_rs::transforms::eval(packs).unwrap();
        assert_eq!(
            mlx_rs::memory::get_active_memory(),
            before,
            "a quantize left packs to evaluate at the first forward"
        );
    }

    /// SC-20686: the VACE text context is built exactly as the reference builds it — diffusers
    /// `WanVACEPipeline._get_t5_prompt_embeds` trims each prompt's T5 output to its token count and
    /// zero-pads it to `max_sequence_length` (512), and the transformer attends over all 512 with no
    /// mask. The product's padded context drives the forward bit-identically to that reference, and
    /// the pre-fix unpadded context does not.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn vace_text_context_is_the_reference_zero_padded_context() {
        let (weights, config) = tiny_vace_fixture();
        let dit = WanVaceTransformer::from_weights(&weights, &config, Dtype::Float32).unwrap();
        let (latent, control, raw) = tiny_inputs(&weights);
        let prompt = mlx_rs::ops::indexing::IndexOp::index(&raw, ..5);
        assert_eq!(config.base.text_len, 512);
        let reference =
            concatenate_axis(&[&prompt, &Array::zeros::<f32>(&[512 - 5, 32]).unwrap()], 0)
                .unwrap()
                .reshape(&[1, 512, 32])
                .unwrap();
        let ours = crate::model_vace::vace_text_context(&prompt, &config.base).unwrap();
        assert_eq!(ours.shape(), &[512, 32]);
        let scales = [1.0, 0.5];
        let forward = |context: &Array| {
            dit.forward_vace(&latent, &control, 500.0, context, &scales)
                .unwrap()
        };
        let expected = forward(&reference);
        assert_eq!(
            max_abs_diff_f32(&forward(&ours.reshape(&[1, 512, 32]).unwrap()), &expected),
            0.0
        );
        let unpadded = forward(&prompt.reshape(&[1, 5, 32]).unwrap());
        assert!(
            max_abs_diff_f32(&unpadded, &expected) > 1e-4,
            "zero padding must reach the cross-attention (projected pads are not zeros)"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vace::tests::vace_text_context_is_the_reference_zero_padded_context");
    }

    /// SC-20686: Wan2.1-VACE-1.3B ships its main blocks F32 beside BF16 VACE blocks. The attn/FFN/VACE
    /// projections and qk-RMSNorm weights load at the model's compute dtype (diffusers casts every
    /// module outside `_keep_in_fp32_modules` with `torch_dtype`), while the reference's f32 set —
    /// embedders, modulation tables, the affine `norm2`, the output projection — stays f32. A bf16
    /// forward then tracks the all-f32 reference within bf16 tolerance.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn mixed_checkpoint_projections_load_at_the_compute_dtype() {
        let (f32_weights, config) = tiny_vace_fixture();
        let mut mixed = tiny_vace_fixture().0;
        mixed
            .cast_matching(Dtype::Bfloat16, |key| key.starts_with("vace_blocks."))
            .unwrap();
        let dit = WanVaceTransformer::from_weights(&mixed, &config, Dtype::Bfloat16).unwrap();
        for block in dit
            .blocks
            .iter()
            .chain(dit.vace_blocks.iter().map(|vb| &vb.core))
        {
            for attn in [&block.self_attn, &block.cross_attn] {
                for linear in [&attn.q, &attn.k, &attn.v, &attn.o] {
                    assert_eq!(linear.weight_dtype(), Some(Dtype::Bfloat16));
                }
                assert_eq!(attn.norm_q.dtype(), Dtype::Bfloat16);
                assert_eq!(attn.norm_k.dtype(), Dtype::Bfloat16);
            }
            assert_eq!(block.ffn_fc1.weight_dtype(), Some(Dtype::Bfloat16));
            assert_eq!(block.ffn_fc2.weight_dtype(), Some(Dtype::Bfloat16));
            assert_eq!(block.mod_table.dtype(), Dtype::Float32);
            assert_eq!(block.norm2_w.dtype(), Dtype::Float32);
        }
        assert_eq!(dit.text_embedding_0.weight_dtype(), Some(Dtype::Float32));
        assert_eq!(dit.head.weight_dtype(), Some(Dtype::Float32));
        assert_eq!(dit.head_modulation.dtype(), Dtype::Float32);

        let reference =
            WanVaceTransformer::from_weights(&f32_weights, &config, Dtype::Float32).unwrap();
        let (latent, control, raw) = tiny_inputs(&f32_weights);
        let context = crate::model_vace::vace_text_context(&raw, &config.base)
            .unwrap()
            .reshape(&[1, 512, 32])
            .unwrap();
        let scales = [1.0, 0.5];
        let ours = dit
            .forward_vace(&latent, &control, 500.0, &context, &scales)
            .unwrap();
        let expected = reference
            .forward_vace(&latent, &control, 500.0, &context, &scales)
            .unwrap();
        let scale = mlx_rs::ops::abs(&expected)
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        let error = max_abs_diff_f32(&ours, &expected);
        assert!(
            error <= 0.05 * scale.max(1.0),
            "bf16 forward drifted: {error} (scale {scale})"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vace::tests::mixed_checkpoint_projections_load_at_the_compute_dtype");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn vace_range_split_matches_per_step_resident_selection() {
        let (weights, config) = tiny_vace_fixture();
        let low = WanVaceTransformer::from_weights(&weights, &config, Dtype::Float32).unwrap();
        let high = WanVaceTransformer::from_weights(&weights, &config, Dtype::Float32).unwrap();
        let init_noise = weights
            .require("in.hidden_states")
            .unwrap()
            .reshape(&[16, 4, 8, 8])
            .unwrap();
        let control = weights
            .require("in.control_hidden_states")
            .unwrap()
            .reshape(&[96, 4, 8, 8])
            .unwrap();
        let context = weights.require("in.encoder_hidden_states").unwrap();
        let scales = [1.0, 0.5];
        let cancel = CancelFlag::new();
        let steps = 4;
        let boundary = 500.0;

        // Production range-split path (also used by the staged one-resident caller).
        let ranged = denoise_vace_moe(
            &low,
            &high,
            &control,
            &scales,
            SolverKind::UniPC,
            1000,
            steps,
            1.0,
            boundary,
            2.0,
            3.0,
            context,
            None,
            &init_noise,
            &cancel,
            &mut |_| {},
        )
        .unwrap();

        // Pre-swap resident oracle: build both expert caches first and select expert/cache/guidance
        // independently at every step, matching the original `denoise_vace_moe` implementation.
        let mut sched = crate::scheduler::make_scheduler(SolverKind::UniPC, 1000);
        sched.set_timesteps(steps, 1.0);
        let timesteps = sched.timesteps().to_vec();
        let low_cache = low.build_vace_cache(&init_noise, &control).unwrap();
        let high_cache = high.build_vace_cache(&init_noise, &control).unwrap();
        let low_context = low.text_embed(context).unwrap();
        let high_context = high.text_embed(context).unwrap();
        let mut resident = init_noise.clone();
        for &t in &timesteps {
            let (transformer, cache, embedded, guidance) = if t >= boundary {
                (&high, &high_cache, &high_context, 3.0)
            } else {
                (&low, &low_cache, &low_context, 2.0)
            };
            let prediction = transformer
                .forward_vace_cached(&resident, t, cache, embedded, &scales, None)
                .unwrap();
            // CFG is disabled in both paths, so guidance is deliberately unused by the resident
            // oracle; assert the routing value to keep both per-expert choices visible in the test.
            assert!(guidance == 2.0 || guidance == 3.0);
            resident = sched.step(&prediction, &resident).unwrap();
            mlx_rs::transforms::eval([&resident]).unwrap();
        }

        assert_eq!(
            ranged.as_slice::<f32>(),
            resident.as_slice::<f32>(),
            "range split changed VACE denoise numerics"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vace::tests::vace_range_split_matches_per_step_resident_selection");
    }

    /// SW-7522 VACE NAG, weight-free on the committed tiny VACE fixture (f32 compute). One main-block
    /// text cross-attention follows the two-branch oracle on the generated rows while the rows of
    /// the reference-image frame keep the positive result. Through the whole forward only the main
    /// blocks read the negative prompt: an unbound forward is the ordinary one bit for bit, and a
    /// negative equal to the positive caption reproduces the unguided forward (the VACE hint blocks
    /// take no NAG binding, so the control stream stays unguided). The denoise resolves NAG through
    /// the route capability and moves the render, the VACE-Fun range split keeps NAG on across the
    /// expert switch, NAG alongside a CFG uncond is refused, and phi 0 or alpha 0 is bit-identical
    /// to no NAG.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn vace_nag_guides_the_base_stack_and_leaves_control_and_references_unguided() {
        use mlx_gen::gen_core::nag::NagBranch;
        use mlx_gen::gen_core::NagConfig;
        use mlx_rs::ops::indexing::IndexOp;
        let (weights, config) = tiny_vace_fixture();
        let dit = WanVaceTransformer::from_weights(&weights, &config, Dtype::Float32).unwrap();
        let (latent, control, raw) = tiny_inputs(&weights);
        let normal = |shape: &[i32], seed: u64| {
            let key = mlx_rs::random::key(seed).unwrap();
            mlx_rs::random::normal::<f32>(shape, None, None, Some(&key)).unwrap()
        };
        let raw_negative = normal(&[5, 32], 31);
        let request = |phi: f32, alpha: f32| GenerationRequest {
            prompt: "a fox crossing a snowy field".into(),
            guidance: Some(1.0),
            features: mlx_gen::gen_core::FeatureParams {
                nag: Some(NagConfig {
                    negative_prompt: "blurry, distorted".into(),
                    phi,
                    tau: 20.0,
                    alpha,
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let descriptor = crate::model_vace::descriptor_vace();
        let nag_config = descriptor
            .capabilities
            .resolve_nag(&request(0.5, 1.0))
            .unwrap()
            .cloned()
            .expect("NAG resolves with CFG off");
        let cache = dit.build_vace_cache(&latent, &control).unwrap();
        assert_eq!(cache.grid, (4, 4, 4));
        let context = dit.text_embed(&raw).unwrap();
        // The first latent frame carries a reference image.
        let nag = VaceNag {
            negative: &raw_negative,
            config: &nag_config,
            reference_frames: 1,
        };
        let cross = VaceCrossNag::new(&dit, nag, &context, cache.grid).unwrap();
        assert_eq!(cross.layout.query_ranges(NagBranch::Negative), vec![16..64]);

        // One main-block text cross-attention.
        let attn = &dit.blocks[0].cross_attn;
        let hidden = normal(&[1, 64, 64], 32);
        let dt = Dtype::Float32;
        let positive_only = attn.cross_attn(&hidden, &context, dt).unwrap();
        let negative_only = attn.cross_attn(&hidden, &cross.negative, dt).unwrap();
        let guided = attn.cross_attn_nag(&hidden, &context, &cross, dt).unwrap();
        let oracle = subtract(
            multiply(&positive_only, scalar(1.5)).unwrap(),
            multiply(&negative_only, scalar(0.5)).unwrap(),
        )
        .unwrap();
        let rows = |x: &Array, start: i32, len: i32| x.index((.., start..start + len, ..));
        let gap = max_abs_diff_f32(&rows(&positive_only, 16, 48), &rows(&negative_only, 16, 48));
        assert!(gap > 0.0, "the two captions differ");
        assert!(
            max_abs_diff_f32(&rows(&guided, 16, 48), &rows(&oracle, 16, 48)) < 1e-3 * gap,
            "generated rows follow the two-branch oracle"
        );
        assert!(
            max_abs_diff_f32(&rows(&guided, 16, 48), &rows(&positive_only, 16, 48)) > 0.25 * gap,
            "NAG moves the generated rows"
        );
        assert!(
            max_abs_diff_f32(&rows(&guided, 0, 16), &rows(&positive_only, 0, 16)) < 1e-4 * gap,
            "the reference-image rows keep the positive result"
        );

        // The whole forward.
        let scales = [1.0, 0.5];
        let t = 700.0;
        let unguided = dit
            .forward_vace_cached(&latent, t, &cache, &context, &scales, None)
            .unwrap();
        let ordinary = dit
            .forward_vace(&latent, &control, t, &raw, &scales)
            .unwrap();
        assert_eq!(max_abs_diff_f32(&unguided, &ordinary), 0.0);
        let forward = dit
            .forward_vace_cached(&latent, t, &cache, &context, &scales, Some(&cross))
            .unwrap();
        let effect = max_abs_diff_f32(&forward, &unguided);
        assert!(effect > 0.0, "NAG moves the VACE forward");
        let echo = VaceCrossNag::new(
            &dit,
            VaceNag {
                negative: &raw,
                ..nag
            },
            &context,
            cache.grid,
        )
        .unwrap();
        let echoed = dit
            .forward_vace_cached(&latent, t, &cache, &context, &scales, Some(&echo))
            .unwrap();
        assert!(
            max_abs_diff_f32(&echoed, &unguided) < 0.01 * effect,
            "only the main-block text cross-attention reads the negative prompt"
        );

        // The denoise loops.
        let cancel = CancelFlag::new();
        let run = |nag: Option<VaceNag<'_>>, uncond: Option<&Array>| {
            denoise_vace_nag(
                &dit,
                &control,
                &scales,
                SolverKind::Euler,
                1000,
                3,
                5.0,
                1.0,
                &raw,
                uncond,
                &latent,
                &cancel,
                &mut |_| {},
                nag,
            )
        };
        let plain = denoise_vace(
            &dit,
            &control,
            &scales,
            SolverKind::Euler,
            1000,
            3,
            5.0,
            1.0,
            &raw,
            None,
            &latent,
            &cancel,
            &mut |_| {},
        )
        .unwrap();
        let guided_render = run(Some(nag), None).unwrap();
        assert!(max_abs_diff_f32(&guided_render, &plain) > 0.0);
        let all_target_render = run(
            Some(VaceNag {
                reference_frames: 0,
                ..nag
            }),
            None,
        )
        .unwrap();
        assert!(
            max_abs_diff_f32(&all_target_render, &guided_render) > 0.0,
            "the production denoise leaves the reference-image rows unguided"
        );
        assert!(
            run(Some(nag), Some(&raw)).is_err(),
            "NAG alongside a CFG uncond is refused"
        );
        let fun = denoise_vace_moe_nag(
            &dit,
            &dit,
            &control,
            &scales,
            SolverKind::Euler,
            1000,
            3,
            5.0,
            800.0,
            1.0,
            1.0,
            &raw,
            None,
            &latent,
            &cancel,
            &mut |_| {},
            Some(nag),
        )
        .unwrap();
        assert_eq!(
            max_abs_diff_f32(&fun, &guided_render),
            0.0,
            "the VACE-Fun range split keeps NAG on across the expert switch"
        );
        for (phi, alpha) in [(0.0, 1.0), (0.5, 0.0)] {
            assert!(descriptor
                .capabilities
                .resolve_nag(&request(phi, alpha))
                .unwrap()
                .is_none());
            assert_eq!(
                max_abs_diff_f32(&run(None, None).unwrap(), &plain),
                0.0,
                "NAG off is bit-identical"
            );
        }

        crate::model_inference_device::record_model_inference_device();
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vace::tests::vace_nag_guides_the_base_stack_and_leaves_control_and_references_unguided");
    }

    #[test]
    fn vace_scales_len_check_rejects_mismatch() {
        // F-024: both forward paths index `scales[j]` per vace layer, so the slice length must match
        // the layer count exactly — a short (or long) slice errors rather than panicking.
        assert!(check_vace_scales_len(8, 8).is_ok());
        let err = check_vace_scales_len(3, 8).unwrap_err().to_string();
        assert!(err.contains("len 3 != vace_layers len 8"), "got: {err}");
        assert!(check_vace_scales_len(9, 8).is_err());
    }

    #[test]
    fn wan_vace_conditioning_ref_bundle_rebuilds_grid_aligned_control_at_boundary() {
        let spec = wan_vace_module_spec();
        assert_eq!(
            spec.geometry_class(),
            mlx_gen::conditioning::ConditioningGeometryClass::GridAligned
        );
        let low = PhaseGeometry::video(64, 64, 5, 8, 4, 2);
        let full = PhaseGeometry::video(128, 128, 9, 8, 4, 2);
        let num_ref = 1usize;

        // Build a sharp step-edge pixel mask (left half 0, right half 1) through real `prepare_masks`.
        let mut raw_mask = vec![0.0f32; 5 * 64 * 64];
        for f in 0..5 {
            for y in 0..64 {
                for x in 32..64 {
                    raw_mask[(f * 64 + y) * 64 + x] = 1.0;
                }
            }
        }
        let mask_in = Array::from_slice(&raw_mask, &[1, 5, 64, 64]);
        let mask_lat = prepare_masks(&mask_in, 4, 8, 2, num_ref).unwrap(); // [64, 1+2=3, 8, 8]
        assert_eq!(mask_lat.shape(), &[64, 3, 8, 8]);

        // Distinct video channels: ref frame = 50.0, video frames = 1.0.
        let mut video_data = vec![1.0f32; 32 * 3 * 8 * 8];
        for c in 0..32 {
            for y in 0..8 {
                for x in 0..8 {
                    video_data[((c * 3) * 8 + y) * 8 + x] = 50.0;
                }
            }
        }
        let video_lat = Array::from_slice(&video_data, &[32, 3, 8, 8]);
        let ctrl = build_vace_control(&video_lat, &mask_lat).unwrap();
        assert_eq!(ctrl.shape(), &[96, 3, 8, 8]);

        let bundle = build_vace_ref_bundle(ctrl, low, num_ref).unwrap();
        let (rebuilt, plan) = transition_vace_ref_bundle(bundle, low, full).unwrap();
        assert_eq!(plan.rebuilds_required(), 1);
        let out = &rebuilt.inner().grid_aligned()[0].data.control;
        // Output total frames = num_ref(1) + full.latent_frames()(3) = 4.
        assert_eq!(out.shape(), &[96, 4, 16, 16]);

        let ref_v = mlx_gen::array::contiguous(
            &mlx_gen::array::slice_range(
                &mlx_gen::array::slice_range(out, 0, 0, 32).unwrap(),
                1,
                0,
                1,
            )
            .unwrap(),
        )
        .unwrap();
        let vid_v = mlx_gen::array::contiguous(
            &mlx_gen::array::slice_range(
                &mlx_gen::array::slice_range(out, 0, 0, 32).unwrap(),
                1,
                1,
                4,
            )
            .unwrap(),
        )
        .unwrap();
        let mask_out =
            mlx_gen::array::contiguous(&mlx_gen::array::slice_range(out, 0, 32, 96).unwrap())
                .unwrap();
        let mask_pix = mlx_gen::array::contiguous(
            &mask_out
                .reshape(&[8, 8, 4, 16, 16])
                .unwrap()
                .transpose_axes(&[2, 3, 0, 4, 1])
                .unwrap()
                .reshape(&[4, 128, 128])
                .unwrap(),
        )
        .unwrap();
        mlx_gen::exec_policy::materialize_all([&ref_v, &vid_v, &mask_out, &mask_pix]).unwrap();
        assert!(ref_v
            .as_slice::<f32>()
            .iter()
            .all(|&v| (v - 50.0).abs() < 1e-4));
        assert!(vid_v
            .as_slice::<f32>()
            .iter()
            .all(|&v| (v - 1.0).abs() < 1e-4));
        assert!(mask_out
            .as_slice::<f32>()
            .iter()
            .all(|&v| v == 0.0 || v == 1.0));
        let pix = mask_pix.as_slice::<f32>();
        for f in 0..4 {
            for y in 0..128 {
                for x in 0..128 {
                    let expected = if f == 0 || x < 64 { 0.0 } else { 1.0 };
                    assert_eq!(pix[(f * 128 + y) * 128 + x], expected);
                }
            }
        }
    }
}
