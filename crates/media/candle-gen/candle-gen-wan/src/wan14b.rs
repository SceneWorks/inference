//! The Wan2.2 **A14B dual-expert MoE** video providers (sc-5174) — the candle (Windows/CUDA) siblings
//! of `mlx-gen-wan`'s `wan2_2_t2v_14b` / `wan2_2_i2v_14b`. Both register as `backend = "candle"`,
//! [`Modality::Video`].
//!
//! Wan2.2's "MoE" is **two complete `WanTransformer3DModel` checkpoints**, not token routing: a
//! **high-noise** expert (`transformer/`) and a **low-noise** expert (`transformer_2/`). A single
//! flow-match scheduler drives the denoise; each step picks the high expert while the integer timestep
//! is `≥ boundary·1000` (T2V `0.875`, I2V `0.900`) and the low expert below it, switching the
//! transformer, its (per-expert) text context, and its guidance scale together (T2V 3.0/4.0, I2V
//! 3.5/3.5). The experts share the dimension-parametric [`WanTransformer`] (loaded with
//! [`TransformerConfig::t2v_14b`]/[`i2v_14b`](TransformerConfig::i2v_14b)) and the [`crate::vae16`] z16
//! VAE — *not* the 5B's z48 VAE (the 14B emits 16-channel latents).
//!
//! **T2V** (`wan2_2_t2v_14b`): pure text→video. **I2V** (`wan2_2_i2v_14b`): channel-concat conditioning
//! — the reference image's first-frame z16 latent + a temporal mask form a 20-channel `y` appended to
//! the 16-channel noise latent (in_dim 36) every forward (the image enters via the channels, not noise).
//!
//! **Dtypes:** the experts, UMT5 (sc-12778), and the z16 VAE (sc-12818) all run **bf16** — the experts
//! and VAE with their norms/modulation (and the VAE's channel-L2 + attention softmax) upcast to f32,
//! mirroring the 5B. The VAE decode **streams one latent frame at a time** (sc-5176) to bound the
//! decode-stage peak — the heavier-than-5B fix the story (sc-5174) requires — and the bf16 VAE halves
//! that stage's otherwise-fixed ~30 GiB floor so the 1280×720/81f A14B decode fits a 24 GiB card.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::runtime::{
    select_expert_adapters, CancelFlag, ExpertAdapterOrder, LoadPhase,
};
use candle_gen::gen_core::{
    self, AdapterSpec, Conditioning, ConditioningKind, GenerationOutput, GenerationRequest,
    Generator, Image, LoadSpec, Modality, ModelDescriptor, MoeExpert, OffloadPolicy, Progress,
    Quant, WeightsSource,
};
use candle_gen::{check_cancel as product_check_cancel, CandleError, Result as CResult};
use gen_core_tokenizer::TextTokenizer;

use crate::config::{
    TextEncoderConfig, TransformerConfig, Vae16Config, DEFAULT_FPS_14B, DEFAULT_FRAMES_14B,
    DEFAULT_STEPS_14B, I2V_14B_BOUNDARY, I2V_14B_FLOW_SHIFT, I2V_14B_GUIDANCE_HIGH,
    I2V_14B_GUIDANCE_LOW, MAX_AREA_14B, MODEL_ID_I2V_14B, MODEL_ID_T2V_14B, NEGATIVE_FALLBACK,
    NUM_TRAIN_TIMESTEPS, SIZE_MULTIPLE_14B, T2V_14B_BOUNDARY, T2V_14B_FLOW_SHIFT,
    T2V_14B_GUIDANCE_HIGH, T2V_14B_GUIDANCE_LOW,
};
use crate::pipeline::{create_noise, frames_to_images};
use crate::rope::WanRope;
use crate::scheduler::{FlowScheduler, Sampler, WanNativeDriver};
use crate::text_encoder::Umt5Encoder;
use crate::transformer::WanTransformer;

fn check_cancel(cancel: &CancelFlag) -> CResult<()> {
    product_check_cancel(cancel).inspect_err(|_| {
        crate::sc20686_observer::observe_cancelled();
    })
}

/// Concrete z16 VAE assigned to both A14B routes.
pub type ProviderVae = crate::vae16::WanVae16;

/// Resolve either A14B route's load-bearing VAE geometry.
pub fn vae_tiling(provider_id: &str) -> Option<candle_gen::gen_core::tiling::VaeTiling> {
    matches!(provider_id, MODEL_ID_T2V_14B | MODEL_ID_I2V_14B).then_some(ProviderVae::VAE_TILING)
}

/// Runtime latent geometry for either A14B route, derived from the assigned VAE.
pub(crate) fn latent_dims(frames: u32, width: u32, height: u32) -> (usize, usize, usize) {
    let temporal_scale = ProviderVae::VAE_TILING.temporal_scale as u32;
    let spatial_scale = ProviderVae::VAE_TILING.spatial_scale as u32;
    let t_lat = (frames - 1) / temporal_scale + 1;
    let h_lat = height / spatial_scale;
    let w_lat = width / spatial_scale;
    (t_lat as usize, h_lat as usize, w_lat as usize)
}

/// The experts run bf16 (the diffusers fp32 weights load as bf16, the 5B regime); UMT5 runs bf16
/// (sc-12778 — halving the f32 encoder resident + its ENCODE-stage transient; the DiT `embed_text`
/// already casts the context to bf16, so this removes the old f32→bf16 boundary. The A14B is
/// decode-bound so the peak win is smaller than the 5B's, but the resident encoder still halves).
///
/// The z16 VAE runs **bf16** (sc-12818): rigorously measured (driver `CU_MEMPOOL_ATTR_USED_MEM_HIGH`,
/// the accurate concurrent-live peak), the sequential A14B decode's TRUE peak was a **fixed ~30.1 GiB
/// floor, independent of the VAE spatial-tile budget** (weights + the un-tileable f32 decode
/// activations, not something tiling can shrink). Running the z16 VAE bf16 ~halves that floor → it fits
/// a 24 GiB card. bf16 keeps f32's 8-bit exponent (no fp16 overflow risk), and the L2/softmax
/// reductions stay f32-reduced in [`ProviderVae`], so decode parity holds (GPU-checked ≥35 dB PSNR vs f32).
const DIT_DTYPE: DType = DType::BF16;
const ENC_DTYPE: DType = DType::BF16;
const VAE_DTYPE: DType = DType::BF16;
const Z_DIM: usize = 16;

/// Which A14B model this generator serves — selects in_dim (16 vs 36), the MoE knobs, and whether the
/// VAE carries an encoder (I2V conditioning).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Variant {
    T2v,
    I2v,
}

impl Variant {
    fn id(self) -> &'static str {
        match self {
            Variant::T2v => MODEL_ID_T2V_14B,
            Variant::I2v => MODEL_ID_I2V_14B,
        }
    }

    fn dit_cfg(self) -> TransformerConfig {
        match self {
            Variant::T2v => TransformerConfig::t2v_14b(),
            Variant::I2v => TransformerConfig::i2v_14b(),
        }
    }

    /// `(boundary, default flow-shift, guidance_low, guidance_high)`.
    fn moe_knobs(self) -> (f64, f64, f32, f32) {
        match self {
            Variant::T2v => (
                T2V_14B_BOUNDARY,
                T2V_14B_FLOW_SHIFT,
                T2V_14B_GUIDANCE_LOW,
                T2V_14B_GUIDANCE_HIGH,
            ),
            Variant::I2v => (
                I2V_14B_BOUNDARY,
                I2V_14B_FLOW_SHIFT,
                I2V_14B_GUIDANCE_LOW,
                I2V_14B_GUIDANCE_HIGH,
            ),
        }
    }
}

/// True when classifier-free guidance is actually active: the negative/uncond branch only changes the
/// output at `guidance > 1.0`. At `guidance <= 1.0` the CFG combine `neg + g·(pos − neg)` reduces to
/// `pos` (exactly `pos` at 1.0), so the negative UMT5 encode + per-expert projection + per-step forward
/// are pure waste and are skipped (sc-8993). Kept as one predicate so the encode-time gate and the
/// per-step gate can never diverge.
fn cfg_active(guidance: f64) -> bool {
    guidance > 1.0
}

#[derive(Clone)]
struct Components {
    te: Arc<Umt5Encoder>,
    /// `transformer/` — the **high-noise** expert (timestep ≥ boundary).
    high: Arc<WanTransformer>,
    /// `transformer_2/` — the **low-noise** expert (timestep < boundary).
    low: Arc<WanTransformer>,
    vae: Arc<ProviderVae>,
    /// UMT5 tokenizer, loaded+parsed **once** at component load and reused across encodes (sc-8991 /
    /// F-011) instead of re-parsing `tokenizer.json` per prompt/branch.
    tok: Arc<gen_core_tokenizer::TextTokenizer>,
}

struct Pipeline {
    te_cfg: TextEncoderConfig,
    dit_cfg: TransformerConfig,
    vae_cfg: Vae16Config,
    variant: Variant,
    root: PathBuf,
    device: Device,
    /// Trained LoRA/LoKr adapters to merge into the experts at load (sc-5167). Each is routed to the
    /// high and/or low expert by its [`AdapterSpec::moe_expert`].
    adapters: Vec<AdapterSpec>,
    /// In-place ComfyUI expert files (epic 10451 Phase 2c, sc-10671). When set, the two experts are
    /// built from these files (scaled-fp8 dequant + key remap, see [`crate::comfyui`]) instead of the
    /// snapshot's `transformer/` + `transformer_2/`. The UMT5 TE + VAE are read in place too when the
    /// spec carries their files (sc-10909), else from `root`; the tiny tokenizer always comes from
    /// `root`. `None` on the registry path.
    comfyui: Option<std::sync::Arc<crate::comfyui::ComfyuiExperts>>,
}

impl Pipeline {
    fn load(root: &Path, device: &Device, variant: Variant, adapters: Vec<AdapterSpec>) -> Self {
        Self {
            te_cfg: TextEncoderConfig::umt5_xxl(),
            dit_cfg: variant.dit_cfg(),
            vae_cfg: Vae16Config::wan21(),
            variant,
            root: root.to_path_buf(),
            device: device.clone(),
            adapters,
            comfyui: None,
        }
    }

    /// Same as [`load`](Self::load) but with the two experts sourced from an in-place ComfyUI install
    /// (sc-10671). `root` is the resident Wan snapshot tier supplying the UMT5 TE / VAE / tokenizer;
    /// `comfyui` names the user's two ComfyUI expert files, read in place.
    fn load_comfyui(
        root: &Path,
        device: &Device,
        variant: Variant,
        comfyui: std::sync::Arc<crate::comfyui::ComfyuiExperts>,
    ) -> Self {
        Self {
            te_cfg: TextEncoderConfig::umt5_xxl(),
            dit_cfg: variant.dit_cfg(),
            vae_cfg: Vae16Config::wan21(),
            variant,
            root: root.to_path_buf(),
            device: device.clone(),
            adapters: Vec::new(),
            comfyui: Some(comfyui),
        }
    }

    /// Build one expert from an in-place ComfyUI file (sc-10671): load its native tensor map on CPU,
    /// remap keys + dequant the scaled-fp8 weights ([`crate::comfyui`]) into the diffusers schema, then
    /// build via `VarBuilder::from_tensors` (the in-memory path the packed/adapter loads already use).
    fn build_expert_comfyui(
        &self,
        file: &Path,
        block_window: Option<usize>,
        cancel: &CancelFlag,
    ) -> CResult<WanTransformer> {
        let vb = crate::comfyui::scaled_builder_cancelable(
            file,
            DIT_DTYPE,
            &self.device,
            crate::comfyui::remap_wan_key,
            cancel,
        )?;
        if let Some(window) = block_window {
            Ok(WanTransformer::new_deferred(
                &self.dit_cfg,
                vb,
                window,
                cancel.clone(),
            )?)
        } else {
            Ok(WanTransformer::new(&self.dit_cfg, vb)?)
        }
    }

    /// Build the UMT5 text encoder from an in-place ComfyUI file (sc-10909): load its native tensor map
    /// on CPU, dequant the companion scaled-fp8 weights ([`crate::comfyui::scaled_builder`], no
    /// key remap — the ComfyUI file already carries the HF `UMT5EncoderModel` keys), then build via
    /// `VarBuilder::from_tensors` at [`ENC_DTYPE`] (bf16, sc-12778 — matching the snapshot TE; the
    /// scaled-fp8 dequant computes in f32 then casts to the bf16 target, as the DiT experts already do).
    fn build_te_comfyui(&self, file: &Path) -> CResult<Umt5Encoder> {
        let vb = crate::comfyui::scaled_builder(file, ENC_DTYPE, &self.device, str::to_owned)?;
        Ok(Umt5Encoder::new(&self.te_cfg, vb)?)
    }

    /// Build the z16 VAE from an in-place ComfyUI file (sc-10909): load its native tensor map on CPU,
    /// remap the native WAN-VAE keys to the diffusers schema
    /// ([`candle_gen::comfyui_vae::wan_vae_var_builder`], values pass through as bf16), then build via
    /// `VarBuilder::from_tensors` at [`VAE_DTYPE`] (**bf16**, sc-12818 — the weights load bf16, the
    /// decode-floor win; `get` casts each tensor to that dtype). I2V builds the encoder too (the
    /// conditioning image's first-frame latent).
    fn build_vae_comfyui(&self, file: &Path) -> CResult<ProviderVae> {
        let vb = candle_gen::comfyui_vae::wan_vae_var_builder(file, VAE_DTYPE, &self.device)?;
        match self.variant {
            Variant::I2v => Ok(ProviderVae::new_with_encoder(&self.vae_cfg, vb)?),
            Variant::T2v => Ok(ProviderVae::new(&self.vae_cfg, vb)?),
        }
    }

    fn component_vb(&self, sub: &str, dtype: DType) -> CResult<VarBuilder<'static>> {
        // Shared Wan component loader (sc-9000 / F-020); the crafted snapshot description (which names
        // the expected A14B variant) stays local.
        let desc = match self.variant {
            Variant::T2v => "Wan2.2-T2V-A14B diffusers",
            Variant::I2v => "Wan2.2-I2V-A14B diffusers",
        };
        crate::text_encode::component_vb(&self.root, sub, dtype, &self.device, "wan-14b", desc)
    }

    /// Build one expert from its `sub` dir, applying any adapter whose [`AdapterSpec::moe_expert`]
    /// targets it (`Some(expert)` or `None` = shared). The adapter application differs by tier:
    ///
    /// - **Dense** tier: the delta is FOLDED into the dense weights before build
    ///   ([`crate::adapters::merge_adapters`], f32 math, `VarBuilder::from_tensors`) — the
    ///   merge-not-residual pattern the SDXL/Z-Image ports established, byte-identical to before.
    ///   `merge_adapters` hard-errors on its own zero-match (the report is otherwise discarded, F-051).
    /// - **Packed** q4/q8 tier (sc-10095): a packed tier has **no dense `W`** to fold into, so the
    ///   adapters attach as forward-time **additive** residuals on the packed `QLinear`
    ///   ([`crate::adapters::install_additive`], sc-10094) — the base weight stays q4/q8. Structured
    ///   LoKr is packed-safe; LoHa fails closed because it has no truthful additive representation.
    ///
    /// Returns the expert plus `Some(applied)` on the packed path (the count of attached residuals, for
    /// the caller's cross-expert zero-match guard) or `None` on the dense/no-adapter paths (which
    /// self-guard). With no adapter for this expert the fast mmap build is used unchanged.
    /// Cancellation-aware expert builder: polls `cancel` across component mapping, adapter
    /// fold/install, and transformer construction, synchronizing the device via
    /// [`candle_gen::gen_core::weight_plan::SlotSwapGuard`] if cancelled mid-load so partial
    /// tensors release cleanly (`WGT-5`, `PIPE-15`).
    fn build_expert_cancelable(
        &self,
        sub: &str,
        expert: MoeExpert,
        block_window: Option<usize>,
        cancel: &CancelFlag,
    ) -> CResult<(WanTransformer, Option<usize>)> {
        if block_window.is_some() && !self.adapters.is_empty() {
            return Err(CandleError::Unsupported(format!(
                "{}: bounded transformer residency does not support runtime adapters",
                self.variant.id()
            )));
        }
        let device = self.device.clone();
        let guard = candle_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(move || {
            let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(device),
            );
        });
        check_cancel(cancel)?;
        let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
        crate::weight_plan::compile_component_weight_plan(
            &crate::weight_plan::wan_14b_expert_load_plan(sub, self.dit_cfg.num_layers),
            sub,
            &WeightsSource::Dir(self.root.join(sub)),
            None,
            None,
            cancel,
            &mut hooks,
        )?;
        check_cancel(cancel)?;
        let vb = self.component_vb(sub, DIT_DTYPE)?;
        check_cancel(cancel)?;
        let specs: Vec<AdapterSpec> =
            select_expert_adapters(&self.adapters, expert, ExpertAdapterOrder::Request)
                .map(|(_, spec)| spec.clone())
                .collect();
        // Packed-tier marker: the sc-10025 seam packs every DiT Linear (incl. `proj_out`), so a
        // `proj_out.scales` sibling is present iff this is a pre-quantized q4/q8 tier.
        let packed =
            crate::adapters::requires_additive(&vb, &self.root.join(sub), "wan-14b", &specs)?;
        check_cancel(cancel)?;
        if packed {
            let mut dit = WanTransformer::new(&self.dit_cfg, vb)?;
            check_cancel(cancel)?;
            // Additive install on the packed base — no dense weight materialized (sc-10094/10095).
            let report = crate::adapters::install_additive(&mut dit, &self.adapters, expert)?;
            check_cancel(cancel)?;
            guard.commit();
            return Ok((dit, Some(report.applied)));
        }
        if specs.is_empty() {
            let dit = if let Some(window) = block_window {
                WanTransformer::new_deferred(&self.dit_cfg, vb, window, cancel.clone())?
            } else {
                WanTransformer::new(&self.dit_cfg, vb)?
            };
            check_cancel(cancel)?;
            guard.commit();
            return Ok((dit, None));
        }
        // Dense tier + adapters: fold the delta into the dense weights before building (the legacy
        // merge-not-residual fast path). `merge_adapters` hard-errors on its own zero-match.
        drop(vb);
        check_cancel(cancel)?;
        let mut map = crate::text_encode::load_component_map(&self.root, sub, "wan-14b")?;
        check_cancel(cancel)?;
        crate::adapters::merge_adapters(&mut map, &specs)?;
        check_cancel(cancel)?;
        let vb = VarBuilder::from_tensors(map, DIT_DTYPE, &self.device);
        let dit = WanTransformer::new(&self.dit_cfg, vb)?;
        check_cancel(cancel)?;
        guard.commit();
        Ok((dit, None))
    }

    /// Build the UMT5 text encoder (bf16, sc-12778) — the ~11 GB phase-A component (was ~21 GB f32).
    /// In-place ComfyUI mode (sc-10909) reads it from the user's tree (scaled-fp8 dequant); else the
    /// snapshot `text_encoder/`.
    /// A single home shared by the resident [`load_components`](Self::load_components) build and the
    /// sequential-offload [`render_sequential`](Self::render_sequential) stage (sc-12733).
    fn load_te(&self) -> CResult<Umt5Encoder> {
        match self.comfyui.as_ref().and_then(|c| c.te_file.as_deref()) {
            Some(te_file) => self.build_te_comfyui(te_file),
            None => Ok(Umt5Encoder::new(
                &self.te_cfg,
                self.component_vb("text_encoder", ENC_DTYPE)?,
            )?),
        }
    }

    /// Build one 14B expert (~8-9 GB bf16) from either the in-place ComfyUI file (sc-10671) or the
    /// snapshot subdir (`transformer/` = high, `transformer_2/` = low). Returns the transformer plus the
    /// packed-tier applied-residual count (`Some` iff packed, for the cross-expert zero-match guard;
    /// `None` on the dense/comfyui paths, which self-guard). Shared by the resident and staged paths so
    /// the two never diverge in how an expert is built (sc-12733).
    /// Cancellation-aware staged expert loader.
    fn load_expert_staged_cancelable(
        &self,
        expert: MoeExpert,
        block_window: Option<usize>,
        cancel: &CancelFlag,
    ) -> CResult<(WanTransformer, Option<usize>)> {
        check_cancel(cancel)?;
        match &self.comfyui {
            Some(experts) => {
                let device = self.device.clone();
                let guard =
                    candle_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(move || {
                        let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                            &candle_gen::exec_policy::CandleExecPolicy::new(device),
                        );
                    });
                let file = match expert {
                    MoeExpert::High => &experts.high_file,
                    MoeExpert::Low => &experts.low_file,
                };
                // The ComfyUI base lane folds no adapters, so `None` (zero-match guard inert).
                let dit = self.build_expert_comfyui(file, block_window, cancel)?;
                check_cancel(cancel)?;
                guard.commit();
                Ok((dit, None))
            }
            None => {
                let sub = match expert {
                    MoeExpert::High => "transformer",
                    MoeExpert::Low => "transformer_2",
                };
                self.build_expert_cancelable(sub, expert, block_window, cancel)
            }
        }
    }

    /// Build the z16 VAE (**bf16**, sc-12818 — the decode-floor win). In-place ComfyUI mode (sc-10909)
    /// reads it from the user's tree (native→diffusers key remap); else the snapshot `vae/`. I2V builds
    /// the encoder too (the conditioning image's first-frame latent). Shared by the resident and staged
    /// paths (sc-12733).
    fn load_vae(&self) -> CResult<ProviderVae> {
        match self.comfyui.as_ref().and_then(|c| c.vae_file.as_deref()) {
            Some(vae_file) => self.build_vae_comfyui(vae_file),
            None => {
                let vae_vb = self.component_vb("vae", VAE_DTYPE)?;
                match self.variant {
                    // I2V needs the VAE encoder (the conditioning image's first-frame latent).
                    Variant::I2v => Ok(ProviderVae::new_with_encoder(&self.vae_cfg, vae_vb)?),
                    Variant::T2v => Ok(ProviderVae::new(&self.vae_cfg, vae_vb)?),
                }
            }
        }
    }

    /// Packed-tier zero-match guard (sc-10095): on the additive path a non-empty adapter set that
    /// attached NO residual across **either** packed expert is a format/prefix misconfiguration (the
    /// dense fold path self-guards inside `merge_adapters`, so it reports `None` and is exempt). Both
    /// experts share a tier, so each count is `Some` iff packed; the guard fires only when both experts
    /// were built (both `Some`) and neither matched — the staged path (which builds one expert at a time)
    /// runs it once both experts have loaded.
    fn adapter_zero_match_guard(
        &self,
        high_applied: Option<usize>,
        low_applied: Option<usize>,
    ) -> CResult<()> {
        if self.adapters.is_empty() {
            return Ok(());
        }
        if let (Some(h), Some(l)) = (high_applied, low_applied) {
            if h + l == 0 {
                return Err(CandleError::Msg(format!(
                    "{}: {} LoRA adapter file(s) matched no projection on either packed expert — \
                     check the key format (expected PEFT `<path>.lora_A/B.weight` or kohya \
                     `lora_unet_<flat>` targeting the DiT attention/FFN Linears)",
                    self.variant.id(),
                    self.adapters.len()
                )));
            }
        }
        Ok(())
    }

    fn load_components(&self, cancel: &CancelFlag) -> CResult<Components> {
        let device = self.device.clone();
        let guard = candle_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(move || {
            let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(device),
            );
        });
        check_cancel(cancel)?;
        let te = self.load_te()?;
        check_cancel(cancel)?;
        // transformer/ = high-noise expert, transformer_2/ = low-noise expert (diffusers WanPipeline).
        let (high, high_applied) =
            self.load_expert_staged_cancelable(MoeExpert::High, None, cancel)?;
        check_cancel(cancel)?;
        let (low, low_applied) =
            self.load_expert_staged_cancelable(MoeExpert::Low, None, cancel)?;
        check_cancel(cancel)?;
        self.adapter_zero_match_guard(high_applied, low_applied)?;
        let vae = self.load_vae()?;
        check_cancel(cancel)?;
        let tok = crate::text_encode::build_umt5_tokenizer(&self.root, &self.te_cfg, "wan-14b")?;
        check_cancel(cancel)?;
        guard.commit();
        Ok(Components {
            te: Arc::new(te),
            high: Arc::new(high),
            low: Arc::new(low),
            vae: Arc::new(vae),
            tok: Arc::new(tok),
        })
    }

    /// Tokenize + UMT5-encode `prompt` → `[1, 512, 4096]` (bf16, sc-12778), zero-padded to `max_length`
    /// (the DiT cross-attends over the 512-padded context — the same rule as the 5B, sc-3697). Shared
    /// Wan text-encode routine (sc-9000 / F-020).
    fn encode(&self, comps: &Components, prompt: &str) -> CResult<Tensor> {
        self.encode_raw(&comps.tok, &comps.te, prompt)
    }

    /// The tokenizer+encoder core of [`encode`](Self::encode), taking the two text components directly
    /// so the sequential path can drive it with its staged (about-to-be-dropped) UMT5 encoder rather
    /// than the resident [`Components`] bundle (sc-12733). Produces the same raw `[1, 512, 4096]` f32
    /// context either way — the per-expert `embed_text` projection happens later, at the expert.
    fn encode_raw(&self, tok: &TextTokenizer, te: &Umt5Encoder, prompt: &str) -> CResult<Tensor> {
        crate::text_encode::umt5_encode_padded(
            tok,
            &self.te_cfg,
            te,
            prompt,
            &self.device,
            ENC_DTYPE,
            "wan-14b",
        )
    }

    /// Build the I2V channel-concat conditioning `y` `[1, 20, t_lat, h_lat, w_lat]` =
    /// `[mask(4), z_video(16)]`: a conditioning video (frame 0 = the preprocessed image, the rest zero)
    /// is z16-VAE-encoded, and a temporal mask (1.0 at latent frame 0, else 0.0) is prepended. Mirrors
    /// `generate_wan.py`'s `is_i2v_channel_concat` setup. Constant across denoise steps + both experts.
    fn build_i2v_y(
        &self,
        vae: &ProviderVae,
        image: &Image,
        frames: u32,
        width: u32,
        height: u32,
    ) -> CResult<Tensor> {
        // Conditioning video [1, 3, F, H, W]: frame 0 = image (in [-1,1]), rest zeros.
        let first = preprocess_i2v_image(image, width, height, &self.device)?; // [1,3,1,H,W]
        let video = if frames > 1 {
            let rest = Tensor::zeros(
                (1, 3, frames as usize - 1, height as usize, width as usize),
                DType::F32,
                &self.device,
            )?;
            Tensor::cat(&[&first, &rest], 2)?
        } else {
            first
        };
        let z_video = vae.encode(&video)?; // [1, 16, t_lat, h_lat, w_lat]

        // Mask dims follow the encoder's actual output, so they always match `z_video`.
        let (_, _, t_lat, h_lat, w_lat) = z_video.dims5()?;
        // 4-channel temporal mask: 1.0 at latent frame 0 (all channels/spatial), 0.0 elsewhere.
        let plane = h_lat * w_lat;
        let mut mask = vec![0f32; 4 * t_lat * plane];
        for c in 0..4 {
            let base = c * t_lat * plane; // temporal index 0 of channel c
            for v in mask.iter_mut().skip(base).take(plane) {
                *v = 1.0;
            }
        }
        let mask = Tensor::from_vec(mask, (1, 4, t_lat, h_lat, w_lat), &self.device)?;
        Ok(Tensor::cat(&[&mask, &z_video], 1)?) // [1, 20, t_lat, h_lat, w_lat]
    }

    /// Resolve the per-request knobs against the variant/config defaults — shared verbatim by the
    /// resident [`render`](Self::render) and the sequential [`render_sequential`](Self::render_sequential)
    /// so the two paths can never resolve steps/guidance/boundary differently (the residency change must
    /// be numerics-preserving, sc-12733).
    fn resolve_knobs(&self, req: &GenerationRequest) -> RenderKnobs {
        let steps = req
            .steps
            .map(|s| s as usize)
            .unwrap_or(DEFAULT_STEPS_14B as usize);
        let (boundary, default_shift, gl, gh) = self.variant.moe_knobs();
        let shift = req
            .scheduler_shift
            .map(|s| s as f64)
            .unwrap_or(default_shift);
        // A scalar request guidance overrides both experts; else the per-expert (low, high) defaults.
        let (g_low, g_high) = match req.guidance {
            Some(g) => (g as f64, g as f64),
            None => (gl as f64, gh as f64),
        };
        RenderKnobs {
            steps,
            frames: resolved_frames_14b(req),
            fps: req.fps.unwrap_or(DEFAULT_FPS_14B),
            seed: req.seed.unwrap_or_else(gen_core::default_seed),
            sampler: Sampler::parse(req.sampler.as_deref()),
            shift,
            boundary_ts: boundary * NUM_TRAIN_TIMESTEPS as f64,
            g_low,
            g_high,
        }
    }

    /// Latent geometry (z16 strides) + the shared-token-grid RoPE tables `(t_lat, h_lat, w_lat, cos,
    /// sin)`. Shared by both render paths (sc-12733).
    fn geometry(
        &self,
        req: &GenerationRequest,
        frames: u32,
    ) -> CResult<(usize, usize, usize, Tensor, Tensor)> {
        let (t_lat, h_lat, w_lat) = latent_dims(frames, req.width, req.height);
        let (pt, ph, pw) = self.dit_cfg.patch;
        let (ppf, pph, ppw) = (t_lat / pt, h_lat / ph, w_lat / pw);
        let (cos, sin) = WanRope::new(&self.dit_cfg).cos_sin(ppf, pph, ppw, &self.device)?;
        Ok((t_lat, h_lat, w_lat, cos, sin))
    }

    /// The shared UMT5 negative-context prompt when either expert has CFG active — `None` at
    /// guidance ≤ 1.0 (sc-8993, the encode-time gate mirrored from [`cfg_active`]).
    fn negative_prompt<'a>(
        &self,
        req: &'a GenerationRequest,
        knobs: &RenderKnobs,
    ) -> Option<&'a str> {
        if cfg_active(knobs.g_high) || cfg_active(knobs.g_low) {
            Some(req.negative_prompt.as_deref().unwrap_or(NEGATIVE_FALLBACK))
        } else {
            None
        }
    }

    /// Run the denoise steps `range` on a single expert through [`WanNativeDriver`], carrying the
    /// request-owned [`candle_gen::driver::DriverRunState`] solver history across compatible
    /// expert crossings (`PIPE-3`, `PIPE-7`, `PIPE-8`, `SW-6968`).
    ///
    /// Both the resident MoE loop and the staged expert-swap drive the identical typed driver
    /// slice over their respective step ranges: `range.start == 0` enters via `Start/Reset`, and
    /// `range.start > 0` continues via `Continue/Carry`. An empty `range` is a no-op.
    #[allow(clippy::too_many_arguments)]
    fn denoise_expert_slice(
        &self,
        expert: &WanTransformer,
        ctx_pos: &Tensor,
        ctx_neg: Option<&Tensor>,
        nag: Option<&(Tensor, gen_core::NagConfig)>,
        guidance: f64,
        y: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        knobs: &RenderKnobs,
        latents: &mut Tensor,
        range: std::ops::Range<usize>,
        phase: usize,
        driver_state: &mut candle_gen::driver::DriverRunState,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<()> {
        if range.is_empty() {
            return Ok(());
        }
        // Never carry cached block-0 / tail residuals across an MoE high→low expert swap.
        candle_gen::step_cache::reset_cache();
        candle_gen::execution::policy(
            "wan14b_expert_range",
            serde_json::json!({
                "start": range.start, "end": range.end, "guidance_bits": guidance.to_bits(), "image_conditioning": y.is_some()
            }),
        );
        crate::sc20686_observer::observe("generation-start", 0, 0, 0);
        // One cache per projected conditioning payload for this expert's request-scoped denoise range.
        // A staged high/low render builds it after loading each expert, so no K/V survives an expert drop.
        check_cancel(cancel)?;
        crate::sc20686_observer::bind_cross_kv_geometry(0, 0, 0, cos.dim(0)? as u64, 0, "");
        let pos_kv = expert.prepare_cross_kv(ctx_pos)?;
        if let Some((pos_bytes, pos_shape, pos_dtype)) = pos_kv.evidence() {
            crate::sc20686_observer::observe_tensor(
                "cross-kv-prepared",
                "prepare",
                pos_bytes,
                0,
                0,
                pos_shape,
                pos_dtype,
                "none",
                "applied",
            );
            crate::sc20686_observer::observe("cross-kv-reuse", pos_bytes, 0, 1);
        }
        let neg_kv = ctx_neg
            .map(|context| expert.prepare_cross_kv(context))
            .transpose()?;
        if let Some((bytes, shape, dtype)) = neg_kv.as_ref().and_then(|kv| kv.evidence()) {
            crate::sc20686_observer::observe_tensor(
                "cross-kv-prepared",
                "prepare-negative",
                bytes,
                0,
                0,
                shape,
                dtype,
                "none",
                "applied",
            );
        }
        // NAG (SW-7522) on this expert's text cross-attention, with this expert's own projection of
        // the negative prompt. The I2V image enters by channel concatenation, so every video token
        // is generated and guided.
        let pos_kv = match nag {
            Some((negative, config)) => {
                let binding = a14b_cross_nag(&self.dit_cfg, latents, ctx_pos, negative, config)?;
                expert.bind_cross_nag(pos_kv, &binding)?
            }
            None => pos_kv,
        };

        let driver = WanNativeDriver::new(
            "wan_candle_14b_moe",
            knobs.sampler,
            knobs.steps,
            knobs.shift,
            |latents: &Tensor, step: usize, t: f64| -> CResult<Tensor> {
                candle_gen::step_cache::begin_step(step, knobs.steps);
                // I2V: concat the conditioning `y` onto the noise latent (→ in_dim 36) before the forward.
                let x = match y {
                    Some(y) => Tensor::cat(&[latents, y], 1)?,
                    None => latents.clone(),
                };
                let v_pos = expert
                    .forward_prepared(&x, t, &pos_kv, cos, sin)
                    .map_err(|err| crate::map_forward_err(err, cancel))?;
                // Negative branch (and CFG combine) only when this expert's guidance enables it; `ctx_neg`
                // is `Some` iff that guidance > 1.0 (sc-8993).
                match &neg_kv {
                    Some(neg_kv) if cfg_active(guidance) => {
                        let v_neg = expert
                            .forward_prepared(&x, t, neg_kv, cos, sin)
                            .map_err(|err| crate::map_forward_err(err, cancel))?;
                        Ok(candle_gen::gen_core::guidance::cfg(
                            &candle_gen::CandleLatentOps,
                            &v_pos,
                            &v_neg,
                            guidance as f32,
                        )?)
                    }
                    _ => Ok(v_pos),
                }
            },
        );
        let (transition, history) = if range.start == 0 {
            (
                candle_gen::driver::SliceTransition::Start,
                candle_gen::driver::DriverHistoryPolicy::Reset,
            )
        } else {
            (
                candle_gen::driver::SliceTransition::Continue,
                candle_gen::driver::DriverHistoryPolicy::Carry,
            )
        };
        let mut hooks = candle_gen::driver::StepHooks::new(on_progress);
        let out = candle_gen::driver::run_candle_driver_slices(
            &driver,
            [candle_gen::driver::SliceSpec {
                pass: 0,
                phase,
                span: range,
                transition,
                history,
                geometry: None,
                request_boundary_estimate: false,
            }],
            candle_gen::gen_core::BoundaryState::XSigma(latents.clone()),
            knobs.steps,
            knobs.seed,
            cancel,
            None,
            driver_state,
            &mut hooks,
            |_, out, _| Ok(out),
        )
        .inspect_err(|err| {
            if matches!(err, CandleError::Canceled) {
                crate::sc20686_observer::observe_cancelled();
            }
        })?;
        *latents = match out {
            candle_gen::gen_core::BoundaryState::XSigma(t)
            | candle_gen::gen_core::BoundaryState::CleanEstimate { latent: t, .. }
            | candle_gen::gen_core::BoundaryState::RouteSpecific { state: t, .. } => t,
        };
        Ok(())
    }

    /// The resident MoE render (unchanged residency: `Components` holds UMT5, **both** experts and the
    /// VAE co-resident for the whole generation). Encodes once, projects both experts' contexts, then
    /// splits the denoise at the boundary-crossing index and drives each half through
    /// [`denoise_expert_slice`](Self::denoise_expert_slice).
    fn render(
        &self,
        req: &GenerationRequest,
        nag: Option<&gen_core::NagConfig>,
        comps: &Components,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        let knobs = self.resolve_knobs(req);

        // Text encode (pos always) once; project to each expert's context (per-expert text_embedder).
        // The negative branch is only used at guidance > 1.0, and the two experts can have distinct
        // guidance — so UMT5-encode + project the negative for an expert only when its own guidance
        // enables CFG. At guidance <= 1.0 the denoise loop never touches `*_neg`, so the 24-layer UMT5
        // forward over the negative and its projection are pure waste (sc-8993).
        let (_pos, _neg, high_pos, low_pos, high_neg, low_neg, high_nag, low_nag) =
            candle_gen::gen_core::with_prompt_encoding(
                on_progress,
                || -> std::result::Result<_, candle_gen::CandleError> {
                    let pos = self.encode(comps, &req.prompt)?;
                    let high_pos = comps.high.embed_text(&pos)?;
                    let low_pos = comps.low.embed_text(&pos)?;
                    // Shared UMT5 negative encode, computed once if either expert has CFG active.
                    let neg = match self.negative_prompt(req, &knobs) {
                        Some(neg_prompt) => Some(self.encode(comps, neg_prompt)?),
                        None => None,
                    };
                    let high_neg = match &neg {
                        Some(neg) if cfg_active(knobs.g_high) => Some(comps.high.embed_text(neg)?),
                        _ => None,
                    };
                    let low_neg = match &neg {
                        Some(neg) if cfg_active(knobs.g_low) => Some(comps.low.embed_text(neg)?),
                        _ => None,
                    };
                    // NAG: one UMT5 encode, projected by each expert's own text embedder.
                    let raw_nag = nag
                        .map(|config| self.encode(comps, &config.negative_prompt))
                        .transpose()?;
                    let high_nag = crate::embed_nag(&comps.high, raw_nag.as_ref(), nag)?;
                    let low_nag = crate::embed_nag(&comps.low, raw_nag.as_ref(), nag)?;
                    Ok((
                        pos, neg, high_pos, low_pos, high_neg, low_neg, high_nag, low_nag,
                    ))
                },
            )?;
        let (t_lat, h_lat, w_lat, cos, sin) = self.geometry(req, knobs.frames)?;

        // I2V: build the constant channel-concat conditioning `y` (needs the VAE encoder).
        let y = match self.variant {
            Variant::I2v => {
                let image = i2v_reference(req).ok_or_else(|| {
                    CandleError::Msg(format!(
                        "{}: image-to-video requires a Reference conditioning image",
                        self.variant.id()
                    ))
                })?;
                Some(self.build_i2v_y(&comps.vae, image, knobs.frames, req.width, req.height)?)
            }
            Variant::T2v => None,
        };

        let mut latents = create_noise(knobs.seed, Z_DIM, t_lat, h_lat, w_lat, &self.device)?;
        let sched = FlowScheduler::new(knobs.sampler, knobs.steps, knobs.shift);
        // MoE: high-noise expert at/above the boundary timestep, low-noise below. Flow-match timesteps
        // are monotonically decreasing, so the crossing is a single prefix/suffix split (sc-12733).
        let k = crossing_index(&sched, knobs.steps, knobs.boundary_ts);
        let mut driver_state = candle_gen::driver::DriverRunState::new();
        let attn_budget = crate::i2v_memory_strategy::selected_attention_budget(req)?;
        crate::transformer::with_dit_attn_scores_budget(attn_budget, || -> CResult<()> {
            self.denoise_expert_slice(
                &comps.high,
                &high_pos,
                high_neg.as_ref(),
                high_nag.as_ref(),
                knobs.g_high,
                y.as_ref(),
                &cos,
                &sin,
                &knobs,
                &mut latents,
                0..k,
                0,
                &mut driver_state,
                &req.cancel,
                on_progress,
            )?;
            self.denoise_expert_slice(
                &comps.low,
                &low_pos,
                low_neg.as_ref(),
                low_nag.as_ref(),
                knobs.g_low,
                y.as_ref(),
                &cos,
                &sin,
                &knobs,
                &mut latents,
                k..knobs.steps,
                1,
                &mut driver_state,
                &req.cancel,
                on_progress,
            )
        })?;

        on_progress(Progress::Decoding);
        // sc-12758: free-aware budgeted **spatial** tiling for the z16 decode. Falls back to plain
        // `decode` when a single high-res frame already fits (behavior-identical when the budget is
        // ample); tiles the 42 GB A14B decode spike down to fit a small card otherwise.
        let decode_cap = crate::i2v_memory_strategy::selected_decode_cap(req)?;
        let decoded = comps.vae.decode_budgeted_with_cancel_and_tile_cap(
            &latents,
            &req.cancel,
            decode_cap,
        )?;
        let images = frames_to_images(&decoded)?;
        Ok((images, knobs.fps))
    }

    /// The **sequential-offload** MoE render (sc-12733, epic 12732) — the staged twin of
    /// [`render`](Self::render) that keeps only one heavy component resident at a time, dropping the
    /// pre-decode (denoise) peak on a 24 GB card:
    ///
    /// 1. **TE off-GPU during denoise.** Load UMT5, encode the pos (+ neg when CFG) **raw** `[1,512,4096]`
    ///    context, then DROP the ~11 GB bf16 encoder (sc-12778, was ~21 GB f32) — only the small context
    ///    tensors survive.
    /// 2. **VAE staged (I2V).** Load the VAE (with encoder), build the channel-concat `y`, drop it before
    ///    denoise; the encoder is only needed to build `y`.
    /// 3. **Expert swap.** Hold only the **active** expert: load high, project its context, run steps
    ///    `0..k` (`t ≥ boundary`), DROP high; then load low, project, run `k..steps`. At most one swap
    ///    (one boundary crossing) — the two ~8-9 GB experts are **never co-resident**.
    /// 4. **VAE decode.** Reload the VAE and decode.
    ///
    /// Parity: the per-expert `embed_text` projection runs through **each expert's own** `text_embedder`
    /// (entangled), so the projection must happen after that expert loads — the raw UMT5 context stays
    /// resident across the swap. One [`FlowScheduler`] advances continuously across the swap, so the
    /// prefix/suffix split reproduces the resident per-step choice bit-for-bit. Each heavy component is a
    /// local bound to its own scope, so Rust's scope drop frees the inactive one before the next loads;
    /// a `device.synchronize()` at each boundary drains the async encode/denoise kernels before the freed
    /// pool is reused (the sc-12195 eviction race, applied here per-swap rather than once).
    fn render_sequential(
        &self,
        req: &GenerationRequest,
        nag: Option<&gen_core::NagConfig>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        let knobs = self.resolve_knobs(req);
        let cancel = &req.cancel;
        check_cancel(cancel)?;

        // The tiny tokenizer is cheap and stays resident across the whole render; the heavy UMT5 encoder
        // is dropped right after encoding.
        let tok = crate::text_encode::build_umt5_tokenizer(&self.root, &self.te_cfg, "wan-14b")?;

        // ── Stage 1: UMT5 text encode → raw pos/neg context → DROP the encoder (~11 GB bf16, sc-12778). ──
        let (pos, neg, raw_nag) = {
            on_progress(Progress::Loading(LoadPhase::TextEncoder));
            let te = self.load_te()?;
            let (pos, neg, raw_nag) = candle_gen::gen_core::with_prompt_encoding(
                on_progress,
                || -> std::result::Result<_, candle_gen::CandleError> {
                    let pos = self.encode_raw(&tok, &te, &req.prompt)?;
                    let neg = match self.negative_prompt(req, &knobs) {
                        Some(neg_prompt) => Some(self.encode_raw(&tok, &te, neg_prompt)?),
                        None => None,
                    };
                    let raw_nag = nag
                        .map(|config| self.encode_raw(&tok, &te, &config.negative_prompt))
                        .transpose()?;
                    Ok((pos, neg, raw_nag))
                },
            )?;
            // sc-12195: the encode kernels are async — drain before `te` frees at the brace below, or
            // the next heavy load reuses the freed allocator pool under in-flight kernels.
            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            )?;
            (pos, neg, raw_nag)
        };
        check_cancel(cancel)?;

        let (t_lat, h_lat, w_lat, cos, sin) = self.geometry(req, knobs.frames)?;

        // ── Stage 1b (I2V only): load the VAE (with encoder), build `y`, DROP the VAE before denoise. ──
        let y = match self.variant {
            Variant::I2v => {
                on_progress(Progress::Loading(LoadPhase::Renderer));
                let vae = self.load_vae()?;
                let image = i2v_reference(req).ok_or_else(|| {
                    CandleError::Msg(format!(
                        "{}: image-to-video requires a Reference conditioning image",
                        self.variant.id()
                    ))
                })?;
                let y = self.build_i2v_y(&vae, image, knobs.frames, req.width, req.height)?;
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )?; // drain the encode before the VAE frees at the brace.
                Some(y)
            }
            Variant::T2v => None,
        };
        check_cancel(cancel)?;

        let mut latents = create_noise(knobs.seed, Z_DIM, t_lat, h_lat, w_lat, &self.device)?;
        let sched = FlowScheduler::new(knobs.sampler, knobs.steps, knobs.shift);
        // The single high→low crossing: high runs `0..k` (`t ≥ boundary`), low runs `k..steps`.
        let k = crossing_index(&sched, knobs.steps, knobs.boundary_ts);

        // ── Stage 2: the expert swap — hold only the ACTIVE expert (the two are NEVER co-resident). ──
        // Load high, project + denoise `0..k`, DROP high; then load low, project + denoise `k..steps`.
        // Driven through [`staged_expert_swap`], carrying multistep solver history in request-owned
        // `DriverRunState` via `Carry` (`PIPE-3`, `PIPE-7`).
        let attn_budget = crate::i2v_memory_strategy::selected_attention_budget(req)?;
        let block_window = crate::i2v_memory_strategy::selected_transformer_window(req)?;
        let high_applied: std::cell::Cell<Option<usize>> = std::cell::Cell::new(None);
        let mut swap_state = SwapState {
            driver_state: candle_gen::driver::DriverRunState::new(),
            latents: &mut latents,
            // Reborrow so `on_progress` is usable again for Stage 3 after `swap_state` dies.
            on_progress: &mut *on_progress,
        };
        crate::transformer::with_dit_attn_scores_budget(attn_budget, || {
            staged_expert_swap_cancelable(
                k,
                knobs.steps,
                cancel,
                &mut swap_state,
                // load high
                |st| {
                    check_cancel(cancel)?;
                    (st.on_progress)(Progress::Loading(LoadPhase::Renderer));
                    let (mut high, applied) =
                        self.load_expert_staged_cancelable(MoeExpert::High, block_window, cancel)?;
                    // sc-12768: bound the async denoise pipeline (per-block stream drain) so it can't race
                    // the churned cudarc pool this staged path reuses — the full-res illegal-memory access.
                    high.set_bounded_offload(true);
                    high_applied.set(applied);
                    Ok(high)
                },
                // use high over `0..k`
                |high, st| {
                    check_cancel(cancel)?;
                    let high_pos = high.embed_text(&pos)?;
                    let high_neg = match &neg {
                        Some(neg) if cfg_active(knobs.g_high) => Some(high.embed_text(neg)?),
                        _ => None,
                    };
                    let high_nag = crate::embed_nag(high, raw_nag.as_ref(), nag)?;
                    self.denoise_expert_slice(
                        high,
                        &high_pos,
                        high_neg.as_ref(),
                        high_nag.as_ref(),
                        knobs.g_high,
                        y.as_ref(),
                        &cos,
                        &sin,
                        &knobs,
                        st.latents,
                        0..k,
                        0,
                        &mut st.driver_state,
                        cancel,
                        st.on_progress,
                    )
                },
                // load low
                |st| {
                    check_cancel(cancel)?;
                    (st.on_progress)(Progress::Loading(LoadPhase::Renderer));
                    let (mut low, low_applied) =
                        self.load_expert_staged_cancelable(MoeExpert::Low, block_window, cancel)?;
                    // sc-12768: same per-block stream drain as the high expert — this is the expert whose
                    // full-res forward faulted at the swap boundary without it.
                    low.set_bounded_offload(true);
                    // Both experts have now loaded (whenever both own steps) → the cross-expert guard is exact.
                    self.adapter_zero_match_guard(high_applied.get(), low_applied)?;
                    Ok(low)
                },
                // use low over `k..steps`
                |low, st| {
                    check_cancel(cancel)?;
                    let low_pos = low.embed_text(&pos)?;
                    let low_neg = match &neg {
                        Some(neg) if cfg_active(knobs.g_low) => Some(low.embed_text(neg)?),
                        _ => None,
                    };
                    let low_nag = crate::embed_nag(low, raw_nag.as_ref(), nag)?;
                    self.denoise_expert_slice(
                        low,
                        &low_pos,
                        low_neg.as_ref(),
                        low_nag.as_ref(),
                        knobs.g_low,
                        y.as_ref(),
                        &cos,
                        &sin,
                        &knobs,
                        st.latents,
                        k..knobs.steps,
                        1,
                        &mut st.driver_state,
                        cancel,
                        st.on_progress,
                    )
                },
                // sc-12195 boundary sync: drain kernels before the dropped expert's pool is reused.
                || {
                    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                        &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                    )
                },
            )
        })?;
        check_cancel(cancel)?;

        // ── Stage 3: reload the VAE and decode. ──
        on_progress(Progress::Loading(LoadPhase::Renderer));
        let vae = self.load_vae()?;
        on_progress(Progress::Decoding);
        // sc-12758: the experts + TE are offloaded by now, so the decode budgets against nearly the
        // whole card. Free-aware budgeted spatial tiling drives the 42 GB z16 decode spike down to fit
        // the free VRAM — the sole thing that kept the A14B off a 24 GB card (denoise is only ~11 GB).
        let decode_cap = crate::i2v_memory_strategy::selected_decode_cap(req)?;
        let decoded = vae.decode_budgeted_with_cancel_and_tile_cap(&latents, cancel, decode_cap)?;
        let images = frames_to_images(&decoded)?;
        Ok((images, knobs.fps))
    }
}

/// Resolved per-request render knobs (steps/guidance/boundary/…), produced by
/// [`Pipeline::resolve_knobs`] and consumed identically by the resident and sequential render paths so
/// the residency change stays numerics-preserving (sc-12733).
struct RenderKnobs {
    steps: usize,
    frames: u32,
    fps: u32,
    seed: u64,
    sampler: Sampler,
    shift: f64,
    /// Boundary timestep `boundary · num_train_timesteps` (T2V 875, I2V 900).
    boundary_ts: f64,
    g_low: f64,
    g_high: f64,
}

/// First step index whose flow-match timestep drops **below** `boundary_ts` — the single high→low MoE
/// crossing. Steps `0..k` run the high-noise expert (`t ≥ boundary_ts`), `k..steps` the low-noise
/// expert. Flow-match timesteps are monotonically decreasing, so this prefix/suffix split is exactly the
/// per-step `t ≥ boundary_ts` choice (returns `steps` if the boundary is never crossed → all high; `0`
/// if it is crossed at the first step → all low). Pure and GPU-free, so both render paths share it and a
/// unit test can pin the split against the per-step rule (sc-12733).
fn crossing_index(sched: &FlowScheduler, steps: usize, boundary_ts: f64) -> usize {
    (0..steps)
        .find(|&i| sched.timestep(i) < boundary_ts)
        .unwrap_or(steps)
}

/// The mutable denoise state threaded through [`staged_expert_swap`] (sc-12733, SW-6968): the
/// request-owned [`candle_gen::driver::DriverRunState`] carrying solver history across the swap,
/// the in-place latents, and the progress sink.
struct SwapState<'a> {
    driver_state: candle_gen::driver::DriverRunState,
    latents: &'a mut Tensor,
    on_progress: &'a mut dyn FnMut(Progress),
}

/// Drive the A14B high→low MoE expert swap so the two ~8-9 GB experts are **never co-resident**
/// (sc-12733, the Pillar-1 win): load the high expert, `use_high` it over steps `0..k`, DROP it, then
/// load the low expert and `use_low` it over `k..steps`. Each expert is a local bound to its own block,
/// so Rust's scope drop frees the inactive one **before** the next loads; an expert whose step range is
/// empty (`k == 0` all-low, or `k == steps` all-high) is skipped entirely — a single boundary crossing,
/// at most one swap. `sync` runs at each swap boundary to drain in-flight kernels before the dropped
/// expert's allocator pool is reused (the sc-12195 eviction race, applied per-swap).
///
/// Generic over the expert type `E` and the threaded state `St` so a CPU unit test can pin the
/// never-co-resident property with a lightweight liveness witness — no GPU, no real weights — exactly as
/// `candle_gen::residency`'s `run_sequential` is pinned. The load closures receive `&mut St` so they can
/// emit their [`Progress::Loading`] before the (heavy) load; the use closures receive `&mut St` to
/// advance the shared scheduler/latents.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn staged_expert_swap<E, St>(
    k: usize,
    steps: usize,
    state: &mut St,
    load_high: impl FnOnce(&mut St) -> CResult<E>,
    use_high: impl FnOnce(&E, &mut St) -> CResult<()>,
    load_low: impl FnOnce(&mut St) -> CResult<E>,
    use_low: impl FnOnce(&E, &mut St) -> CResult<()>,
    sync: impl FnMut() -> CResult<()>,
) -> CResult<()> {
    staged_expert_swap_cancelable(
        k,
        steps,
        &CancelFlag::new(),
        state,
        load_high,
        use_high,
        load_low,
        use_low,
        sync,
    )
}

/// Cancellation-aware counterpart of [`staged_expert_swap`] (`WGT-5`, `PIPE-15`).
///
/// Preserves the never-co-resident drop-high-before-load-low invariant and the sc-12195 / sc-12768
/// pre- and post-drop `sync` ordering while checking `cancel` before and after each expert load.
/// If cancellation or an error occurs mid-swap or mid-load, any acquired expert drops FIRST and
/// `sync()` drains the device pool before returning so the next request runs cleanly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn staged_expert_swap_cancelable<E, St>(
    k: usize,
    steps: usize,
    cancel: &CancelFlag,
    state: &mut St,
    load_high: impl FnOnce(&mut St) -> CResult<E>,
    use_high: impl FnOnce(&E, &mut St) -> CResult<()>,
    load_low: impl FnOnce(&mut St) -> CResult<E>,
    use_low: impl FnOnce(&E, &mut St) -> CResult<()>,
    mut sync: impl FnMut() -> CResult<()>,
) -> CResult<()> {
    check_cancel(cancel)?;
    if k > 0 {
        let high = match load_high(state) {
            Ok(expert) => expert,
            Err(err) => {
                let _ = sync();
                return Err(err);
            }
        };
        if cancel.is_cancelled() {
            let _ = sync();
            drop(high);
            let _ = sync();
            crate::sc20686_observer::observe_cancelled();
            return Err(CandleError::Canceled);
        }
        let use_res = use_high(&high, state);
        if let Err(err) = use_res {
            let _ = sync();
            drop(high);
            let _ = sync();
            return Err(err);
        }
        // Drain before `high` frees at the drop below and `low` reuses the pool.
        sync()?;
        drop(high); // `high` drops HERE — freed before `low` is ever loaded (the never-co-resident invariant).
    }
    if k < steps {
        // sc-12768: drain AGAIN now that `high` has dropped its weights back into candle's in-process
        // cudarc caching pool, BEFORE `low` loads and reuses those pages. The free→realloc across the
        // swap must be fully ordered — an un-drained reuse of the churned pool by the low expert's
        // full-res weights/activations faults with a CUDA illegal-memory access at the 720p A14B
        // geometry (`load_low`/`use_low` share this pool with the just-freed high expert).
        if k > 0 {
            sync()?;
        }
        check_cancel(cancel)?;
        let low = match load_low(state) {
            Ok(expert) => expert,
            Err(err) => {
                let _ = sync();
                return Err(err);
            }
        };
        if cancel.is_cancelled() {
            let _ = sync();
            drop(low);
            let _ = sync();
            crate::sc20686_observer::observe_cancelled();
            return Err(CandleError::Canceled);
        }
        let use_res = use_low(&low, state);
        if let Err(err) = use_res {
            let _ = sync();
            drop(low);
            let _ = sync();
            return Err(err);
        }
        sync()?;
        drop(low);
    }
    Ok(())
}

/// The single conditioning reference image for I2V (the first video frame), if present.
fn i2v_reference(req: &GenerationRequest) -> Option<&Image> {
    req.conditioning.iter().find_map(|c| match c {
        Conditioning::Reference { image, .. } => Some(image),
        _ => None,
    })
}

/// Preprocess an I2V conditioning [`Image`] to `[1, 3, 1, height, width]` f32 in `[-1, 1]`: a cover-fit
/// resize (`scale = max(W/iw, H/ih)`) + center-crop to the target, then `px/255·2 − 1`. Uses **bilinear**
/// resampling (the reference's PIL-exact LANCZOS, for bit-exact MLX parity, is a follow-up — sc-5174).
pub fn preprocess_i2v_image(
    image: &Image,
    width: u32,
    height: u32,
    device: &Device,
) -> CResult<Tensor> {
    let (iw, ih) = (image.width as usize, image.height as usize);
    let (tw, th) = (width as usize, height as usize);
    if image.pixels.len()
        != candle_gen::gen_core::imageops::checked_image_buffer_len(iw, ih, 3).unwrap_or(usize::MAX)
    {
        return Err(CandleError::Msg(format!(
            "wan-14b i2v image buffer {} != {iw}x{ih}x3",
            image.pixels.len()
        )));
    }
    // Cover-fit scale + integer resize dims (≥ target so the center-crop is fully covered).
    let scale = (tw as f64 / iw as f64).max(th as f64 / ih as f64);
    let nw = ((iw as f64 * scale).round() as usize).max(tw);
    let nh = ((ih as f64 * scale).round() as usize).max(th);
    let resized = bilinear_rgb(&image.pixels, iw, ih, nw, nh);
    // Center-crop to (th, tw), normalize → CHW [-1,1].
    let (x1, y1) = ((nw - tw) / 2, (nh - th) / 2);
    let plane = th * tw;
    let mut chw = vec![0f32; 3 * plane];
    for yy in 0..th {
        for xx in 0..tw {
            let src = ((y1 + yy) * nw + (x1 + xx)) * 3;
            for c in 0..3 {
                chw[c * plane + yy * tw + xx] = 2.0 * (resized[src + c] / 255.0) - 1.0;
            }
        }
    }
    Ok(Tensor::from_vec(chw, (1, 3, 1, th, tw), device)?)
}

/// Bilinear resize of an `iw×ih` RGB8 (HWC) buffer to `nw×nh`, returning HWC f32 pixel values in
/// `[0, 255]` (not normalized).
fn bilinear_rgb(px: &[u8], iw: usize, ih: usize, nw: usize, nh: usize) -> Vec<f32> {
    let mut out = vec![0f32; nw * nh * 3];
    let sx = iw as f64 / nw as f64;
    let sy = ih as f64 / nh as f64;
    for oy in 0..nh {
        // Pixel-center mapping (align_corners=False), clamped to the source extent.
        let fy = ((oy as f64 + 0.5) * sy - 0.5).clamp(0.0, (ih - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(ih - 1);
        let wy = fy - y0 as f64;
        for ox in 0..nw {
            let fx = ((ox as f64 + 0.5) * sx - 0.5).clamp(0.0, (iw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(iw - 1);
            let wx = fx - x0 as f64;
            for c in 0..3 {
                let p = |y: usize, x: usize| px[(y * iw + x) * 3 + c] as f64;
                let top = p(y0, x0) * (1.0 - wx) + p(y0, x1) * wx;
                let bot = p(y1, x0) * (1.0 - wx) + p(y1, x1) * wx;
                out[(oy * nw + ox) * 3 + c] = (top * (1.0 - wy) + bot * wy) as f32;
            }
        }
    }
    out
}

/// A loaded Wan2.2 A14B generator (T2V or I2V). Heavy components (UMT5, the two 14B experts, the z16
/// VAE) are loaded lazily on the first `generate` and cached.
pub struct Wan14bGenerator {
    descriptor: ModelDescriptor,
    variant: Variant,
    root: PathBuf,
    device: Device,
    adapters: Vec<AdapterSpec>,
    /// In-place ComfyUI experts (epic 10451 Phase 2c, sc-10671), set only by
    /// [`load_from_comfyui_experts`]. When present, the lazy component build sources both experts from
    /// these files, the UMT5 TE + VAE in place when their files are set (sc-10909) else from
    /// [`Self::root`], and the tiny tokenizer always from [`Self::root`]; `None` on the registry path.
    comfyui: Option<std::sync::Arc<crate::comfyui::ComfyuiExperts>>,
    /// Video component-residency policy (epic 12732, sc-12733), copied from `LoadSpec` at load.
    /// [`OffloadPolicy::Resident`] keeps the cached
    /// [`Components`] warm; [`OffloadPolicy::Sequential`] drives the staged
    /// [`Pipeline::render_sequential`] (TE-offload + expert-swap + VAE-staging), bounding the denoise
    /// peak on a 24 GB card. The resident [`components`](Self::components) cache stays untouched under
    /// `Sequential` — the staged path never populates it.
    offload: OffloadPolicy,
    i2v_memory: Option<crate::i2v_memory_strategy::PreparedWanI2vMemory>,
    lifecycle: Mutex<()>,
    components: Mutex<Option<Components>>,
    /// Engine options fixed at load ([`load_t2v_14b_with_options`]).
    engine: Wan14bEngineOptions,
}

/// Load-time engine options of a Wan2.2 A14B generator ([`load_t2v_14b_with_options`],
/// [`load_i2v_14b_with_options`]). The default is the historical engine.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Wan14bEngineOptions {
    /// SW-6137: `Some(config)` runs both experts' denoise **self-attention** through the opt-in
    /// Sol-Attn sparse block-routed kernel (CUDA sm_80+; lossy by design: 64-token blocks, the top
    /// `topk_ratio` of the key blocks exact per query block, the rest pooled) instead of
    /// FlashAttention. Calls the kernel cannot serve keep FlashAttention / the budgeted path, counted
    /// in `candle_gen::AttentionPathCounts::sol_refusals`. `None`, the default, is off (epic E2).
    ///
    /// SW-6132: the same kernel is also one shared, job-level opt-in for every model
    /// (`candle_gen::set_lossy_attention`, which a product worker sets per job); this engine option
    /// scopes it to the denoise self-attention and wins over the job switch for those calls.
    pub sol_attention: Option<candle_gen::SolConfig>,
}

/// SW-6137: the typed load-time refusal of a `sol_attention` option this engine cannot honour: an
/// invalid [`candle_gen::SolConfig`], or a DiT whose head dim is wider than the kernel's 128 (a
/// narrower one is zero-padded by the shared dispatch).
pub(crate) fn validate_engine_options(
    dit: &crate::config::TransformerConfig,
    options: &Wan14bEngineOptions,
) -> gen_core::Result<()> {
    let Some(sol) = options.sol_attention else {
        return Ok(());
    };
    sol.validate().map_err(|reason| {
        gen_core::Error::Unsupported(format!("wan sol_attention option: {reason}"))
    })?;
    // A narrower head is zero-padded to the kernel's width by the shared dispatch; a wider one
    // has no template.
    let need = candle_gen::fused_attention::SOL_HEAD_DIM;
    if dit.head_dim == 0 || dit.head_dim > need {
        return Err(gen_core::Error::Unsupported(format!(
            "wan sol_attention option: the Sol-Attn kernel takes head_dim up to {need}, this DiT \
             has {}",
            dit.head_dim
        )));
    }
    Ok(())
}

impl Wan14bGenerator {
    fn components(&self, pipe: &Pipeline, cancel: &CancelFlag) -> gen_core::Result<Components> {
        // `cached` recovers a poisoned lock (sc-9015) internally; `?` bridges the candle-side
        // `load_components` error into `gen_core::Error`. On cancellation mid-load, `cached`
        // leaves `self.components` as `None` so a subsequent request loads cleanly (`PIPE-15`).
        Ok(candle_gen::cached(&self.components, || {
            pipe.load_components(cancel)
        })?)
    }
}

/// The clip length an A14B request renders: its `frames`, or the route default when unset. The
/// render knobs, the generate path and the NAG workspace price all read this one value.
fn resolved_frames_14b(req: &GenerationRequest) -> u32 {
    req.frames.unwrap_or(DEFAULT_FRAMES_14B)
}

/// Extra live bytes an active NAG request adds to an A14B render (SW-7522), priced at the geometry
/// the render runs: the validated canvas (exact, on the [`SIZE_MULTIPLE_14B`] lattice) and the clip
/// [`resolved_frames_14b`] gives, so an omitted `frames` is priced at the route default rather than
/// refused. `Ok(None)` without active NAG; a request the route refuses returns the route's error.
fn a14b_nag_workspace_bytes(
    variant: Variant,
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<Option<u64>> {
    if descriptor.capabilities.resolve_nag(req)?.is_none() {
        return Ok(None);
    }
    validate_a14b_request(variant, descriptor, req)?;
    gen_core::nag_request_workspace_bytes(
        &descriptor.capabilities,
        req,
        gen_core::NagRequestShape::of(req).with_frames(resolved_frames_14b(req)),
    )
}

/// The A14B request contract of `variant`'s route, shared by [`Generator::validate`] and the NAG
/// workspace price.
fn validate_a14b_request(
    variant: Variant,
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    let id = variant.id();
    descriptor.capabilities.validate_request(id, req)?;
    descriptor.capabilities.resolve_nag(req)?;
    if req.prompt.trim().is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{id}: prompt must not be empty"
        )));
    }
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg(format!("{id}: steps must be >= 1")));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE_14B) || !req.height.is_multiple_of(SIZE_MULTIPLE_14B)
    {
        return Err(gen_core::Error::Msg(format!(
            "{id}: width/height must be multiples of {SIZE_MULTIPLE_14B} (got {}x{})",
            req.width, req.height
        )));
    }
    // The A14B MoE keeps two resident 14B experts; an over-area request is a far-over-envelope run
    // that fails opaquely (OOM). Reject past the documented cap with an actionable message (sc-9028).
    let area = req.width as usize * req.height as usize;
    if area > MAX_AREA_14B {
        return Err(gen_core::Error::Msg(format!(
            "{id}: width×height ({}×{} = {area} px) exceeds the max area {MAX_AREA_14B} px \
             (1280×720); reduce the resolution",
            req.width, req.height
        )));
    }
    if let Some(f) = req.frames {
        if f == 0 || f % 4 != 1 {
            return Err(gen_core::Error::Msg(format!(
                "{id}: frames must satisfy frames % 4 == 1 (got {f})"
            )));
        }
        if f as usize > crate::MAX_WAN_FRAMES {
            return Err(gen_core::Error::Msg(format!(
                "{id}: frames {f} exceeds the maximum {}",
                crate::MAX_WAN_FRAMES
            )));
        }
    }
    if variant == Variant::I2v && i2v_reference(req).is_none() {
        return Err(gen_core::Error::Msg(format!(
            "{id}: image-to-video requires a Reference conditioning image"
        )));
    }
    Ok(())
}

impl Generator for Wan14bGenerator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_a14b_request(self.variant, &self.descriptor, req)
    }

    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        a14b_nag_workspace_bytes(self.variant, &self.descriptor, req)
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let (out, step_cache) = candle_gen::step_cache::with_step_cache(req.step_cache, || {
            self.generate_inner(req, on_progress)
        });
        let mut report = gen_core::GenerationReport::from_output(out?);
        report.step_cache = step_cache;
        report.nag = crate::nag_execution_report(
            &self.descriptor,
            req,
            req.steps.unwrap_or(DEFAULT_STEPS_14B),
        )?;
        Ok(report)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        crate::capture_wan_execution(self, req, on_progress, self.adapters.len())
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        candle_gen::step_cache::with_step_cache(req.step_cache, || {
            self.generate_inner(req, on_progress)
        })
        .0
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.i2v_memory.as_ref().map(|prepared| &prepared.contract)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        self.i2v_memory.as_ref().map_or_else(
            || {
                if context.selection.strategy == gen_core::MemoryStrategy::Resident {
                    gen_core::MemorySafetyDecision::Accept
                } else {
                    gen_core::MemorySafetyDecision::Reject {
                        reason: format!("{} has no prepared I2V memory receipt", self.variant.id()),
                    }
                }
            },
            |prepared| crate::i2v_memory_strategy::safety_check(prepared, context),
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        match &self.i2v_memory {
            Some(prepared) => crate::i2v_memory_strategy::prepare_execution(
                prepared,
                self.device.clone(),
                context,
            ),
            None => Ok(None),
        }
    }
}

impl Wan14bGenerator {
    fn generate_inner(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.validate(req)?;
        if let Some(prepared) = &self.i2v_memory {
            crate::i2v_memory_strategy::validate_active_request(prepared, req)?;
        }
        let nag = self.descriptor.capabilities.resolve_nag(req)?;
        let frames = resolved_frames_14b(req);
        let (latent_frames, latent_height, latent_width) =
            latent_dims(frames, req.width, req.height);
        let reference_count = u32::try_from(
            req.conditioning
                .iter()
                .filter(|conditioning| matches!(conditioning, Conditioning::Reference { .. }))
                .count(),
        )
        .map_err(|_| gen_core::Error::Msg("too many reference images".into()))?;
        let _campaign = crate::sc20686_observer::activate_requested(
            &self.root,
            &req.cancel,
            self.variant.id(),
            1,
            frames,
            req.width,
            req.height,
            latent_frames as u32,
            latent_height as u32,
            latent_width as u32,
            &req.prompt,
            req.guidance,
            reference_count,
        )
        .map_err(|error| gen_core::Error::Msg(format!("campaign activation: {error}")))?;
        let pipe = match &self.comfyui {
            Some(experts) => {
                Pipeline::load_comfyui(&self.root, &self.device, self.variant, experts.clone())
            }
            None => Pipeline::load(
                &self.root,
                &self.device,
                self.variant,
                self.adapters.clone(),
            ),
        };
        // Sequential offload (sc-12733): stage load→use→drop each heavy component so the denoise peak is
        // one expert instead of TE + both experts + VAE co-resident. Resident (default): the cached
        // `Components` bundle, unchanged path. The staged path never populates the resident cache.
        let _lifecycle = candle_gen::lock_recover(&self.lifecycle);
        let staged =
            self.offload == OffloadPolicy::Sequential || crate::i2v_memory_strategy::staged(req);
        candle_gen::execution::policy(
            "wan/engine/sol_attention",
            format!("{:?}", self.engine.sol_attention).into(),
        );
        let (frames, fps) = crate::transformer::with_dit_sol_attention(
            self.engine.sol_attention,
            || -> gen_core::Result<_> {
                Ok(if staged {
                    let mut components = candle_gen::lock_recover(&self.components);
                    if components.is_some() {
                        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                        )
                        .map_err(gen_core::Error::from)?;
                        drop(components.take());
                    }
                    drop(components);
                    pipe.render_sequential(req, nag, on_progress)?
                } else {
                    let components = self.components(&pipe, &req.cancel)?;
                    pipe.render(req, nag, &components, on_progress)?
                })
            },
        )?;
        crate::sc20686_observer::observe("generation-end", 0, 0, 0);
        Ok(GenerationOutput::Video {
            frames,
            fps,
            audio: None,
        })
    }
}

/// The NAG binding of one A14B expert's text cross-attention over `latents [1, C, T, H, W]`: every
/// video token is generated (the I2V image is channel-concatenated), so every query row is guided.
pub(crate) fn a14b_cross_nag(
    dit_cfg: &TransformerConfig,
    latents: &Tensor,
    ctx_pos: &Tensor,
    negative: &Tensor,
    config: &gen_core::NagConfig,
) -> CResult<crate::transformer::WanCrossNag> {
    let (_, _, frames, h, w) = latents.dims5()?;
    let (pt, ph, pw) = dit_cfg.patch;
    let queries = crate::video_nag_queries((frames / pt, h / ph, w / pw), pt, &[]);
    Ok(crate::transformer::WanCrossNag::new(
        ctx_pos.dim(1)?,
        negative.clone(),
        &queries,
        config.clone(),
    )?)
}

/// Primary typed route declaration for Candle Wan2.2 A14B (`REG-1`, `AP5`).
fn route_for(variant: Variant) -> gen_core::RouteRecord {
    // NAG (SW-7522): the shared route declaration, CFG off on both experts. Each expert projects
    // the negative prompt itself and holds its own negative K/V only while it runs.
    let (dit_id, default_guidance, default_shift, bindings, memory_contract, nag) = match variant {
        Variant::T2v => (
            "wan2_2_t2v_14b_moe",
            T2V_14B_GUIDANCE_HIGH,
            T2V_14B_FLOW_SHIFT as f32,
            gen_core::RouteBindings::generator(descriptor_t2v_14b, load_t2v_14b),
            crate::i2v_memory_strategy::t2v_14b_memory_contract_spec(),
            gen_core_family::wan_nag::wan_a14b_t2v_nag_capability(),
        ),
        Variant::I2v => (
            "wan2_2_i2v_14b_moe",
            I2V_14B_GUIDANCE_HIGH,
            I2V_14B_FLOW_SHIFT as f32,
            gen_core::RouteBindings::generator(descriptor_i2v_14b, load_i2v_14b),
            crate::i2v_memory_strategy::i2v_14b_memory_contract_spec(),
            gen_core_family::wan_nag::wan_a14b_i2v_nag_capability(),
        ),
    };
    let bindings = bindings
        .with_snapshot_architecture(crate::i2v_memory_strategy::a14b_snapshot_architecture)
        .with_memory_load_validation(crate::i2v_memory_strategy::a14b_validate_load)
        .with_memory_runtime_facts(crate::i2v_memory_strategy::a14b_runtime_facts);

    gen_core::RouteRecord {
        route_id: variant.id(),
        family: "wan",
        backend: "candle",
        modality: Modality::Video,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("umt5_xxl", Some(512))],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: match variant {
                    Variant::T2v => vec![],
                    Variant::I2v => vec![ConditioningKind::Reference],
                },
                pass0_requirement: match variant {
                    Variant::T2v => gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                    Variant::I2v => gen_core::Pass0ConditioningRequirement::RequiresReference,
                },
                supports_negative_prompt: true,
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: vec!["uni_pc", "euler", "dpmpp_2m", "unipc", "dpmpp2m"],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new(dit_id)
                    .with_expert_switching()
                    .with_nag(nag),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("wan_z16_video_vae"),
                output_latent_space: Some(&candle_gen::gen_core::WAN_Z16_VIDEO_LATENT_SPACE),
                tiling_law: Some(&candle_gen::gen_core::WAN_VAE16_CAUSAL_TILING_LAW),
                ..Default::default()
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::FusedMerge,
            )
            .with_routing(
                gen_core::CanonicalAdapterRouting::new(
                    "wan-a14b-candle",
                    "transformer",
                    gen_core::adapter_routing::families::wan_diffusers_alias_table(),
                    true,
                )
                .with_expert_order(gen_core::ExpertAdapterOrder::SharedFirst),
            ),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["umt5_xxl"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["transformer", "transformer_2"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["wan_z16_video_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                plan: Some(crate::weight_plan::wan_14b_moe_weight_plan(match variant {
                    Variant::T2v => "wan2_2_t2v_14b_candle",
                    Variant::I2v => "wan2_2_i2v_14b_candle",
                })),
                ..Default::default()
            },
            memory_contract: Some(memory_contract),
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 16,
            max_size: 1280,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(DEFAULT_STEPS_14B),
            guidance: Some(default_guidance),
            sampler: Some("uni_pc"),
            shift: Some(default_shift),
            dimensions: Some((832, 480)),
            ..Default::default()
        },
        bindings,
    }
}

pub(crate) fn route_t2v_14b() -> gen_core::RouteRecord {
    route_for(Variant::T2v)
}

pub(crate) fn route_i2v_14b() -> gen_core::RouteRecord {
    route_for(Variant::I2v)
}

pub(crate) fn route_for_id(provider_id: &str) -> gen_core::Result<gen_core::RouteRecord> {
    match provider_id {
        MODEL_ID_T2V_14B => Ok(route_t2v_14b()),
        MODEL_ID_I2V_14B => Ok(route_i2v_14b()),
        crate::model_vace_fun::MODEL_ID_VACE_FUN => Ok(crate::model_vace_fun::route()),
        _ => Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: unknown Wan A14B route"
        ))),
    }
}

fn descriptor_for(variant: Variant) -> ModelDescriptor {
    route_for(variant).compute_descriptor()
}

/// Wan2.2 T2V-A14B dual-expert MoE text→video descriptor.
pub fn descriptor_t2v_14b() -> ModelDescriptor {
    descriptor_for(Variant::T2v)
}

/// Wan2.2 I2V-A14B dual-expert MoE channel-concat image→video descriptor.
pub fn descriptor_i2v_14b() -> ModelDescriptor {
    descriptor_for(Variant::I2v)
}

fn load_variant(spec: &LoadSpec, variant: Variant) -> gen_core::Result<Box<dyn Generator>> {
    Ok(Box::new(build_generator(spec, variant)?))
}

/// The concrete registry-path constructor behind [`load_variant`] — validates the spec surface and
/// resolves the residency policy, returning the concrete [`Wan14bGenerator`] so the offload-policy
/// wiring is unit-testable without a `dyn Generator` downcast (sc-12733).
fn build_generator(spec: &LoadSpec, variant: Variant) -> gen_core::Result<Wan14bGenerator> {
    let id = variant.id();
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(format!(
                "{id} expects a snapshot directory (text_encoder/ transformer/ transformer_2/ vae/ \
                 tokenizer/), not a single .safetensors file"
            )));
        }
    };
    // No `spec.quantize` reject (sc-10025): the A14B quant matrix is packed-tier, not on-the-fly — a
    // q4/q8 tier is pre-quantized (the packed-detect loaders read its `.scales`), a dense tier loads
    // dense, so `spec.quantize` is a no-op tier-select marker resolved worker-side (mirrors ltx sc-9417).
    // I2V's conditioning image arrives per-request (`Conditioning::Reference`), not via `spec.control`;
    // the diffusers control/VACE overlays are not wired here.
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id} does not support control / VACE / IP-adapter overlays"
        )));
    }
    let device = candle_gen::default_device()?;
    // Video retains the explicit load-time policy contract (sc-12733).
    let offload = spec.offload_policy;
    let i2v_memory =
        if spec.resolved_route.as_deref() == Some(id) && spec.prepared_file_pins().is_prepared() {
            Some(crate::i2v_memory_strategy::prepare(spec, id)?)
        } else {
            None
        };
    Ok(Wan14bGenerator {
        descriptor: descriptor_for(variant),
        variant,
        root,
        device,
        adapters: spec.adapters.clone(),
        comfyui: None,
        offload,
        i2v_memory,
        lifecycle: Mutex::new(()),
        components: Mutex::new(None),
        engine: Wan14bEngineOptions::default(),
    })
}

/// Construct a lazy candle Wan2.2 A14B generator that reads its **two DiT experts in place** from an
/// existing ComfyUI install (epic 10451 Phase 2c, sc-10671) — no copy, no re-download. `high_file` /
/// `low_file` are the user's ComfyUI high/low-noise expert files (native-Wan keys, companion scaled-fp8);
/// each is remapped + dequant'd to bf16 in memory (`crate::comfyui`) at component build.
///
/// `te_file` / `vae_file` optionally read the UMT5 text encoder + Wan VAE in place too (sc-10909): the
/// UMT5 (`umt5_xxl_fp8_e4m3fn_scaled`) is the same scaled-fp8 convention (dequant, no key remap), and
/// the VAE (`wan_2.1_vae.safetensors`) is native-WAN-VAE keys remapped to diffusers. When either is
/// `None` that component falls back to the `snapshot_dir` tier. `snapshot_dir` is a resident Wan2.2
/// A14B snapshot tier that always supplies at least the tiny UMT5 tokenizer (and the TE/VAE when their
/// files are absent). `variant` selects the T2V or I2V config (`patch_embedding` in-channels differ).
/// No adapters / control on this lane.
pub fn load_from_comfyui_experts(
    high_file: impl Into<PathBuf>,
    low_file: impl Into<PathBuf>,
    te_file: Option<PathBuf>,
    vae_file: Option<PathBuf>,
    snapshot_dir: impl Into<PathBuf>,
    i2v: bool,
) -> gen_core::Result<Box<dyn Generator>> {
    load_from_comfyui_experts_with_offload(
        high_file,
        low_file,
        te_file,
        vae_file,
        snapshot_dir,
        i2v,
        OffloadPolicy::Resident,
    )
}

/// Explicit-residency sibling of [`load_from_comfyui_experts`]. External loaders do not carry a
/// [`LoadSpec`], so callers whose admission numbers assume sequential expert swapping must pass that
/// policy at this production seam rather than setting an unused spec upstream.
pub fn load_from_comfyui_experts_with_offload(
    high_file: impl Into<PathBuf>,
    low_file: impl Into<PathBuf>,
    te_file: Option<PathBuf>,
    vae_file: Option<PathBuf>,
    snapshot_dir: impl Into<PathBuf>,
    i2v: bool,
    offload_policy: OffloadPolicy,
) -> gen_core::Result<Box<dyn Generator>> {
    load_from_comfyui_experts_with_options(
        high_file,
        low_file,
        te_file,
        vae_file,
        snapshot_dir,
        i2v,
        offload_policy,
        Wan14bEngineOptions::default(),
    )
}

/// [`load_from_comfyui_experts_with_offload`] with explicit [`Wan14bEngineOptions`] — the ComfyUI
/// in-place twin of [`load_t2v_14b_with_options`] / [`load_i2v_14b_with_options`], so the
/// `sol_attention` engine option (SW-6137) reaches this lane too. `Wan14bEngineOptions::default()`
/// is exactly [`load_from_comfyui_experts_with_offload`]; an option this engine cannot honour is
/// refused here with the same typed error.
#[allow(clippy::too_many_arguments)]
pub fn load_from_comfyui_experts_with_options(
    high_file: impl Into<PathBuf>,
    low_file: impl Into<PathBuf>,
    te_file: Option<PathBuf>,
    vae_file: Option<PathBuf>,
    snapshot_dir: impl Into<PathBuf>,
    i2v: bool,
    offload_policy: OffloadPolicy,
    options: Wan14bEngineOptions,
) -> gen_core::Result<Box<dyn Generator>> {
    let variant = if i2v { Variant::I2v } else { Variant::T2v };
    validate_engine_options(&variant.dit_cfg(), &options)?;
    let mut generator = build_comfyui_generator(
        high_file.into(),
        low_file.into(),
        te_file,
        vae_file,
        snapshot_dir.into(),
        i2v,
        offload_policy,
    )?;
    generator.engine = options;
    #[cfg(test)]
    COMFYUI_TEST_OFFLOAD.set(Some(generator.offload));
    #[cfg(test)]
    COMFYUI_TEST_ENGINE.set(Some(generator.engine));
    Ok(Box::new(generator))
}

#[cfg(test)]
thread_local! {
    /// Call-thread-correlated: concurrent loaders cannot overwrite this caller's observation.
    static COMFYUI_TEST_OFFLOAD: std::cell::Cell<Option<OffloadPolicy>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn last_public_comfyui_offload_for_test() -> Option<OffloadPolicy> {
    COMFYUI_TEST_OFFLOAD.get()
}

#[cfg(test)]
thread_local! {
    /// The engine options the last public ComfyUI load on this thread carried.
    static COMFYUI_TEST_ENGINE: std::cell::Cell<Option<Wan14bEngineOptions>> =
        const { std::cell::Cell::new(None) };
}

fn build_comfyui_generator(
    high_file: PathBuf,
    low_file: PathBuf,
    te_file: Option<PathBuf>,
    vae_file: Option<PathBuf>,
    snapshot_dir: PathBuf,
    i2v: bool,
    offload_policy: OffloadPolicy,
) -> gen_core::Result<Wan14bGenerator> {
    let variant = if i2v { Variant::I2v } else { Variant::T2v };
    let device = candle_gen::default_device()?;
    let offload = offload_policy;
    Ok(Wan14bGenerator {
        descriptor: descriptor_for(variant),
        variant,
        root: snapshot_dir,
        device,
        adapters: Vec::new(),
        comfyui: Some(std::sync::Arc::new(crate::comfyui::ComfyuiExperts {
            high_file,
            low_file,
            te_file,
            vae_file,
        })),
        offload,
        i2v_memory: None,
        lifecycle: Mutex::new(()),
        components: Mutex::new(None),
        engine: Wan14bEngineOptions::default(),
    })
}

/// Construct a lazy candle Wan2.2 T2V-A14B generator. `spec.weights` must be a [`WeightsSource::Dir`]
/// pointing at a `Wan-AI/Wan2.2-T2V-A14B-Diffusers` snapshot (`text_encoder/`, `transformer/`,
/// `transformer_2/`, `vae/`, `tokenizer/`).
pub fn load_t2v_14b(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_variant(spec, Variant::T2v)
}

/// Construct a lazy candle Wan2.2 I2V-A14B generator (channel-concat image→video). Same snapshot layout
/// as the T2V variant; the conditioning image arrives per-request as a `Conditioning::Reference`.
pub fn load_i2v_14b(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_variant(spec, Variant::I2v)
}

/// [`load_t2v_14b`] with explicit [`Wan14bEngineOptions`] — the opt-in surface for the Sol-Attn
/// sparse attention engine option (SW-6137). `Wan14bEngineOptions::default()` is exactly
/// [`load_t2v_14b`]. An option this engine cannot honour is refused here with a typed error.
pub fn load_t2v_14b_with_options(
    spec: &LoadSpec,
    options: Wan14bEngineOptions,
) -> gen_core::Result<Box<dyn Generator>> {
    load_variant_with_options(spec, Variant::T2v, options)
}

/// [`load_i2v_14b`] with explicit [`Wan14bEngineOptions`] (see [`load_t2v_14b_with_options`]).
pub fn load_i2v_14b_with_options(
    spec: &LoadSpec,
    options: Wan14bEngineOptions,
) -> gen_core::Result<Box<dyn Generator>> {
    load_variant_with_options(spec, Variant::I2v, options)
}

fn load_variant_with_options(
    spec: &LoadSpec,
    variant: Variant,
    options: Wan14bEngineOptions,
) -> gen_core::Result<Box<dyn Generator>> {
    validate_engine_options(&variant.dit_cfg(), &options)?;
    let mut generator = build_generator(spec, variant)?;
    generator.engine = options;
    Ok(Box::new(generator))
}

candle_gen::register_generators! {
    pub(crate) const T2V_14B_REGISTRATION = descriptor_t2v_14b => load_t2v_14b
}
candle_gen::register_generators! {
    pub(crate) const I2V_14B_REGISTRATION = descriptor_i2v_14b => load_i2v_14b
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SW-7522 (Codex finding 1): an active NAG request on T2V-A14B is priced at the geometry the
    /// render runs. An omitted `frames` prices the route's default clip exactly like the explicit
    /// default (the shared default law would refuse it), a request `duration` changes nothing,
    /// inactive NAG costs nothing, and an off-grid canvas the route refuses is never priced. Pure
    /// arithmetic: no weights load.
    #[test]
    fn a14b_nag_workspace_prices_the_rendered_clip() {
        let descriptor = descriptor_t2v_14b();
        let request = |frames: Option<u32>| GenerationRequest {
            prompt: "a cat walking across a sunny garden".into(),
            width: 832,
            height: 480,
            count: 1,
            frames,
            guidance: Some(1.0),
            steps: Some(4),
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry, distorted".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let price =
            |req: &GenerationRequest| a14b_nag_workspace_bytes(Variant::T2v, &descriptor, req);

        let omitted = price(&request(None)).expect("an omitted clip is priced");
        assert!(omitted.is_some_and(|bytes| bytes > 0));
        assert_eq!(omitted, price(&request(Some(DEFAULT_FRAMES_14B))).unwrap());
        let generator = crate::provider_registry()
            .unwrap()
            .load(
                MODEL_ID_T2V_14B,
                &LoadSpec::new(WeightsSource::Dir("/nonexistent".into())),
            )
            .unwrap();
        assert_eq!(
            generator
                .request_nag_workspace_bytes(&request(None))
                .unwrap(),
            omitted,
            "the generator's override prices through the route's own resolver"
        );
        assert!(
            gen_core::nag_request_workspace_bytes(
                &descriptor.capabilities,
                &request(None),
                gen_core::NagRequestShape::of(&request(None)),
            )
            .is_err(),
            "the shared default law refuses the omitted clip the override resolves"
        );
        assert!(price(&request(Some(5))).unwrap() < omitted);

        let mut timed = request(None);
        timed.duration = Some(1.0);
        assert_eq!(price(&timed).unwrap(), omitted);

        for off in crate::tests::inactive_nag_requests(&request(None)) {
            assert_eq!(price(&off).unwrap(), None);
        }

        let mut off_grid = request(None);
        (off_grid.width, off_grid.height) = (838, 486);
        assert!(
            !matches!(price(&off_grid), Ok(Some(_))),
            "a canvas the route refuses is never priced"
        );
    }

    /// SW-7522 A14B dual-expert NAG, weight-free: two tiny experts with their own weights run the
    /// high-noise range then the low-noise range of one schedule, the provider way (one slice per
    /// expert, solver history carried across the switch). The request resolves NAG through the route
    /// capability; each expert projects the negative prompt through its own text embedder and binds
    /// it for its own range. Guiding only one expert differs from guiding both, so NAG stays on
    /// across the switch for both experts, and phi 0 or alpha 0 is bit-identical to no NAG.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a14b_nag_follows_the_expert_switch_and_off_is_bit_identical() {
        let dev = Device::Cpu;
        let cfg = crate::transformer::tests::tiny_cfg();
        let expert = || {
            WanTransformer::new(
                &cfg,
                VarBuilder::from_tensors(
                    crate::transformer::tests::tiny_dit_tensors(&cfg, &dev),
                    DType::F32,
                    &dev,
                ),
            )
            .unwrap()
        };
        let (high, low) = (expert(), expert());
        let pipe = Pipeline {
            te_cfg: TextEncoderConfig::umt5_xxl(),
            dit_cfg: cfg,
            vae_cfg: Vae16Config::wan21(),
            variant: Variant::T2v,
            root: PathBuf::from("."),
            device: dev.clone(),
            adapters: Vec::new(),
            comfyui: None,
        };
        let descriptor = descriptor_t2v_14b();
        let request = GenerationRequest {
            prompt: "a cat walking across a sunny garden".into(),
            guidance: Some(1.0),
            steps: Some(4),
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry, distorted".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let config = descriptor.capabilities.resolve_nag(&request).unwrap();
        assert!(config.is_some());
        let raw_positive = Tensor::randn(0f32, 1f32, (1, 3, cfg.text_dim), &dev).unwrap();
        let raw_negative = Tensor::randn(0f32, 1f32, (1, 5, cfg.text_dim), &dev).unwrap();
        let (high_pos, low_pos) = (
            high.embed_text(&raw_positive).unwrap(),
            low.embed_text(&raw_positive).unwrap(),
        );
        let high_nag = crate::embed_nag(&high, Some(&raw_negative), config).unwrap();
        let low_nag = crate::embed_nag(&low, Some(&raw_negative), config).unwrap();
        assert!(
            candle_gen::testkit::tensor_max_abs_diff(
                &high_nag.as_ref().unwrap().0,
                &low_nag.as_ref().unwrap().0
            ) > 1e-4,
            "each expert projects the negative prompt itself"
        );

        let mut knobs = RenderKnobs {
            steps: 4,
            frames: 5,
            fps: 16,
            seed: 7,
            sampler: Sampler::parse(Some("euler")),
            shift: T2V_14B_FLOW_SHIFT,
            boundary_ts: 0.0,
            g_low: 1.0,
            g_high: 1.0,
        };
        let sched = FlowScheduler::new(knobs.sampler, knobs.steps, knobs.shift);
        knobs.boundary_ts = 0.5 * (sched.timestep(1) + sched.timestep(2));
        let k = crossing_index(&sched, knobs.steps, knobs.boundary_ts);
        assert_eq!(k, 2, "both experts own steps");
        let latents0 = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let (cos, sin) = WanRope::new(&cfg).cos_sin(2, 2, 2, &dev).unwrap();
        let cancel = CancelFlag::new();
        let run = |high_nag: Option<&(Tensor, gen_core::NagConfig)>,
                   low_nag: Option<&(Tensor, gen_core::NagConfig)>| {
            let mut latents = latents0.clone();
            let mut driver_state = candle_gen::driver::DriverRunState::new();
            for (expert, ctx_pos, nag, range, phase) in [
                (&high, &high_pos, high_nag, 0..k, 0),
                (&low, &low_pos, low_nag, k..knobs.steps, 1),
            ] {
                pipe.denoise_expert_slice(
                    expert,
                    ctx_pos,
                    None,
                    nag,
                    1.0,
                    None,
                    &cos,
                    &sin,
                    &knobs,
                    &mut latents,
                    range,
                    phase,
                    &mut driver_state,
                    &cancel,
                    &mut |_| {},
                )
                .unwrap();
            }
            latents
        };
        let diff = candle_gen::testkit::tensor_max_abs_diff;
        let plain = run(None, None);
        let proved = |latents: Tensor| -> std::result::Result<Tensor, CandleError> { Ok(latents) };
        let both = __model_proof_output!(proved(run(high_nag.as_ref(), low_nag.as_ref()))).unwrap();
        let high_only = run(high_nag.as_ref(), None);
        let low_only = run(None, low_nag.as_ref());
        assert!(diff(&both, &plain) > 1e-4, "NAG guides the render");
        assert!(diff(&high_only, &plain) > 1e-4, "the high expert is guided");
        assert!(diff(&low_only, &plain) > 1e-4, "the low expert is guided");
        assert!(
            diff(&both, &high_only) > 1e-5,
            "NAG stays on after the switch to the low expert"
        );
        assert!(diff(&both, &low_only) > 1e-5, "NAG is on before the switch");
        for off in [
            |config: &mut gen_core::NagConfig| config.phi = 0.0,
            |config: &mut gen_core::NagConfig| config.alpha = 0.0,
        ] {
            let mut off_request = request.clone();
            off(off_request.features.nag.as_mut().unwrap());
            let resolved = descriptor.capabilities.resolve_nag(&off_request).unwrap();
            assert!(resolved.is_none());
            let high_off = crate::embed_nag(&high, None, resolved).unwrap();
            let low_off = crate::embed_nag(&low, None, resolved).unwrap();
            assert_eq!(
                diff(&run(high_off.as_ref(), low_off.as_ref()), &plain),
                0.0,
                "NAG off is bit-identical across the switch"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED wan14b::tests::a14b_nag_follows_the_expert_switch_and_off_is_bit_identical");
    }

    /// SW-6137: the `sol_attention` option is off by default, carried by the options loaders, and
    /// refused with a typed error when this engine cannot honour it (invalid ratio / sinks, or a DiT
    /// whose head dim is wider than the kernel's 128; a narrower one is zero-padded).
    #[test]
    fn the_sol_attention_option_is_off_by_default_and_refused_when_unservable() {
        assert_eq!(Wan14bEngineOptions::default().sol_attention, None);
        let on = Wan14bEngineOptions {
            sol_attention: Some(candle_gen::SolConfig::top_k(0.25)),
        };
        for variant in [Variant::T2v, Variant::I2v] {
            let cfg = variant.dit_cfg();
            assert_eq!(cfg.head_dim, 128);
            validate_engine_options(&cfg, &on).unwrap();
            validate_engine_options(&cfg, &Wan14bEngineOptions::default()).unwrap();
            let bad_ratio = Wan14bEngineOptions {
                sol_attention: Some(candle_gen::SolConfig::top_k(1.5)),
            };
            assert!(matches!(
                validate_engine_options(&cfg, &bad_ratio),
                Err(gen_core::Error::Unsupported(m)) if m.contains("topk_ratio")
            ));
            // A narrower head is zero-padded to 128 by the shared dispatch; a wider one is refused.
            let mut narrow = cfg;
            narrow.head_dim = 64;
            validate_engine_options(&narrow, &on).unwrap();
            let mut wide = cfg;
            wide.head_dim = 256;
            assert!(matches!(
                validate_engine_options(&wide, &on),
                Err(gen_core::Error::Unsupported(m)) if m.contains("head_dim up to 128")
            ));
        }
        let temp = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(temp.path().to_path_buf()));
        let generator = build_generator(&spec, Variant::T2v).unwrap();
        assert_eq!(generator.engine, Wan14bEngineOptions::default());
        assert!(load_t2v_14b_with_options(
            &spec,
            Wan14bEngineOptions {
                sol_attention: Some(candle_gen::SolConfig::top_k(0.0)),
            }
        )
        .is_err());
        assert!(load_t2v_14b_with_options(&spec, on).is_ok());
    }

    #[test]
    fn both_a14b_public_loaders_publish_prepared_contracts_at_every_tier() {
        use gen_core::Quant;
        use gen_core_memory_wan::{fixture_snapshot_root, WanI2vBackend, WanI2vRoute};
        for (variant, route, repository, revision) in [
            (
                Variant::T2v,
                WanI2vRoute::T2v14b,
                "SceneWorks--wan2.2-t2v-a14b-candle",
                "da1909b66b360e1ea8cdeb3e39e40dca172cfa32",
            ),
            (
                Variant::I2v,
                WanI2vRoute::I2v14b,
                "SceneWorks--wan2.2-i2v-a14b-candle",
                "d01bf1ea995c01a5bc545cefb977a320c9cb9fd0",
            ),
        ] {
            for quant in [None, Some(Quant::Q4), Some(Quant::Q8)] {
                let temp = tempfile::tempdir().unwrap();
                let root = if let Some(quant) = quant {
                    temp.path()
                        .join(format!("models--{repository}"))
                        .join("snapshots")
                        .join(revision)
                        .join(if quant == Quant::Q4 { "q4" } else { "q8" })
                } else {
                    fixture_snapshot_root(temp.path(), WanI2vBackend::Candle, route)
                };
                std::fs::create_dir_all(root.join("tokenizer")).unwrap();
                std::fs::write(root.join("model_index.json"), "{}").unwrap();
                std::fs::write(root.join("tokenizer/tokenizer.json"), "{}").unwrap();
                for component in ["transformer", "transformer_2", "vae", "text_encoder"] {
                    let dir = root.join(component);
                    std::fs::create_dir_all(&dir).unwrap();
                    std::fs::write(dir.join("config.json"), "{}").unwrap();
                    let mut headers = serde_json::Map::new();
                    let mut offset = 0usize;
                    let mut add = |name: &str, dtype: &str, shape: Vec<usize>, width: usize| {
                        let end = offset + shape.iter().product::<usize>() * width;
                        headers.insert(name.to_owned(), serde_json::json!({"dtype":dtype,"shape":shape,"data_offsets":[offset,end]}));
                        offset = end;
                    };
                    if let Some(quant) = quant.filter(|_| component.starts_with("transformer")) {
                        add(
                            "proj.weight",
                            "U32",
                            vec![2, if quant == Quant::Q4 { 8 } else { 16 }],
                            4,
                        );
                        add("proj.scales", "F32", vec![2, 1], 4);
                        add("proj.biases", "F32", vec![2, 1], 4);
                        std::fs::write(
                            dir.join("quantize_config.json"),
                            format!(
                                "{{\"bits\":{},\"quantization\":{{\"group_size\":64}}}}",
                                quant.bits()
                            ),
                        )
                        .unwrap();
                    } else {
                        add("weight", "F32", vec![2, 64], 4);
                    }
                    let mut header = serde_json::to_vec(&headers).unwrap();
                    while !header.len().is_multiple_of(8) {
                        header.push(b' ');
                    }
                    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
                    bytes.extend(header);
                    bytes.resize(bytes.len() + offset, 0);
                    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
                }
                let mut spec =
                    LoadSpec::new(WeightsSource::Dir(root)).with_resolved_route(variant.id());
                spec.quantize = quant;
                let registry = crate::provider_registry().unwrap();
                assert!(registry
                    .load(variant.id(), &spec)
                    .unwrap()
                    .memory_strategy_contract()
                    .is_none());
                crate::i2v_memory_strategy::prepare_load_spec(&mut spec, variant.id()).unwrap();
                let prepared = crate::i2v_memory_strategy::prepare(&spec, variant.id()).unwrap();
                let loaded = registry.load(variant.id(), &spec).unwrap();
                let contract = loaded
                    .memory_strategy_contract()
                    .expect("prepared public loader retains its contract");
                assert_eq!(contract.provider_id, variant.id());
                assert_eq!(contract.calibration, prepared.contract.calibration);
                assert_eq!(contract.asset_facts, prepared.contract.asset_facts);
                assert_eq!(prepared.tier.quant, quant);
            }
        }
    }

    #[test]
    fn registers_both_as_candle_video() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        for (id, conditioning_len) in [(MODEL_ID_T2V_14B, 0usize), (MODEL_ID_I2V_14B, 1)] {
            let g = crate::provider_registry()
                .unwrap()
                .load(id, &spec)
                .expect("14b model is registered");
            assert_eq!(g.descriptor().id, id);
            assert_eq!(g.descriptor().family, "wan");
            assert_eq!(g.descriptor().backend, "candle");
            assert_eq!(g.descriptor().modality, Modality::Video);
            assert!(!g.descriptor().capabilities.mac_only);
            assert_eq!(
                g.descriptor().capabilities.conditioning.len(),
                conditioning_len
            );
        }
    }

    /// sc-8993: `cfg_active` is the single predicate gating the negative branch. CFG only affects the
    /// output at guidance > 1.0; at 1.0 the combine reduces to `pos` exactly and below 1.0 it's off, so
    /// both the encode-time and per-step negative work must be skipped. Defaults (3.0–4.0) keep it on.
    #[test]
    fn cfg_active_gates_negative_branch() {
        assert!(
            !cfg_active(1.0),
            "guidance 1.0 disables CFG (combine == pos)"
        );
        assert!(!cfg_active(0.0));
        assert!(!cfg_active(0.9));
        assert!(cfg_active(1.0001));
        assert!(cfg_active(3.0), "T2V low default keeps CFG on");
        assert!(cfg_active(4.0), "T2V high default keeps CFG on");
        // Per-expert independence: a mixed (low off / high on) request encodes+projects only the high
        // expert's negative, and vice-versa — mirroring the render's per-expert gating.
        let (g_low, g_high) = (1.0_f64, 4.0_f64);
        let neg_needed = cfg_active(g_low) || cfg_active(g_high);
        assert!(
            neg_needed,
            "shared UMT5 encode runs when either expert needs it"
        );
        assert!(
            !cfg_active(g_low),
            "low expert skips its negative projection"
        );
        assert!(
            cfg_active(g_high),
            "high expert keeps its negative projection"
        );
        // Both off: no negative work at all.
        assert!(!(cfg_active(1.0) || cfg_active(0.5)));
    }

    #[test]
    fn descriptor_surface() {
        let t2v = descriptor_t2v_14b();
        assert!(t2v.capabilities.supports_guidance);
        assert!(t2v.capabilities.supports_negative_prompt);
        assert!(!t2v.capabilities.supports_true_cfg);
        assert!(t2v.capabilities.conditioning.is_empty());
        assert!(t2v.capabilities.samplers.contains(&"uni_pc")); // curated spelling (sc-7296)
        assert!(t2v.capabilities.samplers.contains(&"unipc")); // legacy alias retained

        let i2v = descriptor_i2v_14b();
        assert!(i2v.capabilities.accepts(ConditioningKind::Reference));
    }

    #[test]
    fn validate_enforces_surface() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let t2v = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_T2V_14B, &spec)
            .unwrap();
        let ok = GenerationRequest {
            prompt: "a cat walking across a sunny garden".into(),
            width: 256,
            height: 256,
            guidance: Some(4.0),
            frames: Some(17),
            sampler: Some("uni_pc".into()),
            ..Default::default()
        };
        assert!(t2v.validate(&ok).is_ok());
        assert!(t2v
            .validate(&GenerationRequest {
                frames: Some(1025),
                ..ok.clone()
            })
            .is_ok());
        let over = t2v
            .validate(&GenerationRequest {
                frames: Some(1029),
                ..ok.clone()
            })
            .expect_err("1029 must exceed the Wan frame ceiling");
        assert!(over.to_string().contains("maximum 1025"), "{over}");
        // Legacy `unipc` spelling stays accepted (sc-7296 alias).
        assert!(t2v
            .validate(&GenerationRequest {
                sampler: Some("unipc".into()),
                ..ok.clone()
            })
            .is_ok());
        for bad in [
            // empty prompt
            GenerationRequest::default(),
            // frames not ≡ 1 (mod 4)
            GenerationRequest {
                prompt: "x".into(),
                frames: Some(16),
                ..Default::default()
            },
            // size not a multiple of 16
            GenerationRequest {
                prompt: "x".into(),
                width: 300,
                ..Default::default()
            },
            // unadvertised sampler
            GenerationRequest {
                prompt: "x".into(),
                sampler: Some("dpmpp2m".into()),
                ..Default::default()
            },
            // over the MAX_AREA_14B envelope — 1280×1280 (both grid-aligned) is 1.8× the cap (sc-9028)
            GenerationRequest {
                prompt: "x".into(),
                width: 1280,
                height: 1280,
                frames: Some(17),
                sampler: Some("uni_pc".into()),
                ..Default::default()
            },
        ] {
            assert!(t2v.validate(&bad).is_err(), "should reject: {bad:?}");
        }

        // I2V rejects a request with no Reference image.
        let i2v = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_I2V_14B, &spec)
            .unwrap();
        assert!(i2v.validate(&ok).is_err(), "i2v needs a reference image");
        let reference = Conditioning::Reference {
            image: Image {
                width: 16,
                height: 16,
                pixels: vec![0; 16 * 16 * 3],
            },
            strength: None,
        };
        let i2v_at_cap = GenerationRequest {
            conditioning: vec![reference],
            frames: Some(1025),
            ..ok.clone()
        };
        assert!(i2v.validate(&i2v_at_cap).is_ok());
        let over = i2v
            .validate(&GenerationRequest {
                frames: Some(1029),
                ..i2v_at_cap
            })
            .expect_err("1029 must exceed the Wan frame ceiling");
        assert!(over.to_string().contains("maximum 1025"), "{over}");
    }

    #[test]
    fn validate_rejects_whitespace_only_prompt() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_T2V_14B, &spec)
            .unwrap();
        let req = GenerationRequest {
            prompt: " \t\n ".into(),
            frames: Some(17),
            sampler: Some("uni_pc".into()),
            ..Default::default()
        };
        assert!(g.validate(&req).is_err());
    }

    /// The documented `MAX_AREA_14B` cap is actually enforced: an at-cap request passes and a
    /// grid-aligned over-cap request is rejected with an actionable message (sc-9028 / F-044).
    #[test]
    fn validate_enforces_max_area() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let t2v = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_T2V_14B, &spec)
            .unwrap();
        let base = GenerationRequest {
            prompt: "a cat walking across a sunny garden".into(),
            frames: Some(17),
            sampler: Some("uni_pc".into()),
            ..Default::default()
        };

        // Exactly at the cap (1280×720 = 921 600 px, both multiples of 16) is accepted.
        assert_eq!(1280 * 720, MAX_AREA_14B);
        assert!(t2v
            .validate(&GenerationRequest {
                width: 1280,
                height: 720,
                ..base.clone()
            })
            .is_ok());

        // sc-12308 regression: `1280×720` is the 14B family's CANONICAL 720p (upstream
        // `SUPPORTED_SIZES[t2v-A14B]`), and 720 = 45·16 is on the family's grid. It was rejected
        // while this cap wrongly carried the TI2V-5B's `MAX_AREA_5B` (901 120) — a 5B number whose
        // 704 comes from the 5B's 32-px grid. Both orientations must validate.
        assert_ne!(
            MAX_AREA_14B,
            crate::config::MAX_AREA_5B,
            "the 14B family must not reuse the 5B's area budget (sc-12308)"
        );
        assert!(t2v
            .validate(&GenerationRequest {
                width: 720,
                height: 1280,
                ..base.clone()
            })
            .is_ok());

        // Over the cap while both edges stay within the per-edge range (1280×1024 = 1 310 720 px,
        // both grid-aligned and ≤ 1280) is rejected specifically by the area check, with an
        // actionable message that names the cap.
        let err = t2v
            .validate(&GenerationRequest {
                width: 1280,
                height: 1024,
                ..base.clone()
            })
            .expect_err("over-area request must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("max area"), "actionable message: {msg}");

        // The same cap applies to the I2V variant (both keep two resident 14B experts).
        let i2v = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_I2V_14B, &spec)
            .unwrap();
        assert!(
            i2v.validate(&GenerationRequest {
                width: 1280,
                height: 1024,
                ..base
            })
            .is_err(),
            "i2v enforces the same max-area cap"
        );
    }

    #[test]
    fn load_accepts_adapters_and_quant() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        // LoRA/LoKr are supported (sc-5167) — load is lazy, so attaching adapters resolves OK
        // (the merge happens at the first `generate`).
        let lora = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_adapters(vec![
            AdapterSpec::new("/lora.safetensors".into(), 1.0, AdapterKind::Lora),
        ]);
        assert!(load_t2v_14b(&lora).is_ok());
        // Quant is now a no-op tier-select marker (packed-detect load, sc-10025) — a q4/q8 A14B tier is
        // pre-quantized, so `spec.quantize` no longer rejects; both experts load packed at ingestion.
        let quant = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_quant(Quant::Q8);
        assert!(load_i2v_14b(&quant).is_ok());
    }

    // ── sc-12733: sequential component offload + expert swap (Pillar 1) ──

    /// Both A14B variants must now advertise `supports_sequential_offload` so the worker's fit-gate can
    /// tell "the staged path bounds peak VRAM here" from a no-op fallback (sc-11126 contract).
    #[test]
    fn descriptor_advertises_sequential_offload() {
        for d in [descriptor_t2v_14b(), descriptor_i2v_14b()] {
            assert!(
                d.capabilities.supports_sequential_offload,
                "A14B must advertise sequential offload (sc-12733)"
            );
        }
    }

    #[test]
    fn descriptors_classify_staging_as_selectable_not_unconditional() {
        for descriptor in [descriptor_t2v_14b(), descriptor_i2v_14b()] {
            assert!(
                !descriptor
                    .capabilities
                    .unconditionally_engages_staged_residency
            );
            assert_eq!(
                descriptor.capabilities.staged_residency_availability(),
                candle_gen::gen_core::StagedResidencyAvailability::Selectable,
                "{} only stages when the selectable policy is requested",
                descriptor.id
            );
        }
    }

    /// The load path copies the residency policy from `LoadSpec::offload_policy`: the default spec stays `Resident` (cached-components, unchanged
    /// path), an explicit `Sequential` spec flips the generator onto the staged expert-swap render.
    #[test]
    fn load_resolves_offload_policy_from_spec() {
        let resident = build_generator(
            &LoadSpec::new(WeightsSource::Dir("/snap".into())),
            Variant::T2v,
        )
        .unwrap();
        assert_eq!(resident.offload, OffloadPolicy::Resident);

        let sequential = build_generator(
            &LoadSpec::new(WeightsSource::Dir("/snap".into()))
                .with_offload_policy(OffloadPolicy::Sequential),
            Variant::I2v,
        )
        .unwrap();
        assert_eq!(sequential.offload, OffloadPolicy::Sequential);
    }

    /// PR #1530 review: the ComfyUI in-place lane carries the `sol_attention` engine option too
    /// (it used to keep `Wan14bEngineOptions::default()`), the offload-only loader stays the
    /// default engine, and an unservable option is refused at load on this lane as well.
    #[test]
    fn comfyui_load_carries_the_engine_options() {
        let on = Wan14bEngineOptions {
            sol_attention: Some(candle_gen::SolConfig::top_k(0.25)),
        };
        let load = |options| {
            load_from_comfyui_experts_with_options(
                "/comfy/high.safetensors",
                "/comfy/low.safetensors",
                None,
                None,
                "/snapshot",
                false,
                OffloadPolicy::Sequential,
                options,
            )
        };
        load(on).unwrap();
        assert_eq!(COMFYUI_TEST_ENGINE.get(), Some(on));
        assert_eq!(
            last_public_comfyui_offload_for_test(),
            Some(OffloadPolicy::Sequential)
        );
        load_from_comfyui_experts_with_offload(
            "/comfy/high.safetensors",
            "/comfy/low.safetensors",
            None,
            None,
            "/snapshot",
            true,
            OffloadPolicy::Resident,
        )
        .unwrap();
        assert_eq!(
            COMFYUI_TEST_ENGINE.get(),
            Some(Wan14bEngineOptions::default())
        );
        let bad = Wan14bEngineOptions {
            sol_attention: Some(candle_gen::SolConfig::top_k(0.0)),
        };
        assert!(matches!(
            load(bad),
            Err(gen_core::Error::Unsupported(m)) if m.contains("topk_ratio")
        ));
    }

    #[test]
    fn comfyui_public_load_honors_explicit_policy() {
        let call = |policy| {
            load_from_comfyui_experts_with_offload(
                "/comfy/high.safetensors",
                "/comfy/low.safetensors",
                None,
                None,
                "/snapshot",
                false,
                policy,
            )
            .unwrap();
            last_public_comfyui_offload_for_test().unwrap()
        };
        assert_eq!(
            call(OffloadPolicy::Sequential),
            OffloadPolicy::Sequential,
            "the public external production seam must carry explicit Sequential into Wan14bGenerator"
        );
        assert_eq!(
            call(OffloadPolicy::Resident),
            OffloadPolicy::Resident,
            "the compatibility loader's historical default remains resident"
        );
    }

    /// Parity guard for the residency change (sc-12733): the precomputed boundary-crossing index `k`
    /// reproduces the resident per-step `t ≥ boundary_ts` expert choice **exactly**. Flow-match
    /// timesteps are monotonically decreasing, so steps `0..k` (high) and `k..steps` (low) are the same
    /// split the resident loop makes step-by-step — the whole justification for driving the swap as one
    /// continuous scheduler. Checked against the real `FlowScheduler` sigma table for both samplers and
    /// both variants' boundaries.
    #[test]
    fn crossing_index_matches_the_per_step_boundary_choice() {
        let steps = 20;
        for sampler in [Sampler::UniPC, Sampler::Euler] {
            let sched = FlowScheduler::new(sampler, steps, T2V_14B_FLOW_SHIFT);
            // Precondition: strictly decreasing timesteps (else the prefix/suffix split is unsound).
            for i in 1..steps {
                assert!(
                    sched.timestep(i) < sched.timestep(i - 1),
                    "flow-match timesteps must be monotonically decreasing"
                );
            }
            for boundary in [T2V_14B_BOUNDARY, I2V_14B_BOUNDARY] {
                let boundary_ts = boundary * NUM_TRAIN_TIMESTEPS as f64;
                let k = crossing_index(&sched, steps, boundary_ts);
                for i in 0..steps {
                    assert_eq!(
                        i < k,
                        sched.timestep(i) >= boundary_ts,
                        "step {i}: prefix/suffix split must equal the per-step `t >= boundary_ts` \
                         choice (k={k}, boundary_ts={boundary_ts})"
                    );
                }
            }
        }
    }

    /// The boundary extremes collapse the swap to a single expert (never load one that owns no steps):
    /// a boundary above every timestep ⇒ all-low (`k == 0`, high skipped); below every timestep ⇒
    /// all-high (`k == steps`, low skipped).
    #[test]
    fn crossing_index_handles_boundary_extremes() {
        let steps = 12;
        let sched = FlowScheduler::new(Sampler::UniPC, steps, T2V_14B_FLOW_SHIFT);
        assert_eq!(
            crossing_index(&sched, steps, f64::INFINITY),
            0,
            "a boundary above every timestep ⇒ all-low (k == 0)"
        );
        assert_eq!(
            crossing_index(&sched, steps, f64::NEG_INFINITY),
            steps,
            "a boundary below every timestep ⇒ all-high (k == steps)"
        );
    }

    /// A liveness witness for the expert-swap residency tests, mirroring the drop-order witnesses in
    /// `candle_gen::residency`'s tests: it bumps a shared live-counter on construction and drops it on
    /// `Drop`, recording the peak concurrency and an ordered load/drop log.
    struct LiveTracker {
        live: std::cell::Cell<usize>,
        peak: std::cell::Cell<usize>,
        log: std::cell::RefCell<Vec<&'static str>>,
    }

    impl LiveTracker {
        fn new() -> Self {
            Self {
                live: std::cell::Cell::new(0),
                peak: std::cell::Cell::new(0),
                log: std::cell::RefCell::new(Vec::new()),
            }
        }
        fn born(&self, tag: &'static str) {
            self.live.set(self.live.get() + 1);
            if self.live.get() > self.peak.get() {
                self.peak.set(self.live.get());
            }
            self.log.borrow_mut().push(tag);
        }
        fn died(&self, tag: &'static str) {
            self.live.set(self.live.get() - 1);
            self.log.borrow_mut().push(tag);
        }
        fn note(&self, tag: &'static str) {
            self.log.borrow_mut().push(tag);
        }
    }

    /// Stands in for a loaded 14B expert: its lifetime on the live-counter is exactly the expert's GPU
    /// residency window in `staged_expert_swap`.
    struct ExpertWitness<'a> {
        tracker: &'a LiveTracker,
        drop_tag: &'static str,
    }

    impl<'a> ExpertWitness<'a> {
        fn new(tracker: &'a LiveTracker, born_tag: &'static str, drop_tag: &'static str) -> Self {
            tracker.born(born_tag);
            Self { tracker, drop_tag }
        }
    }

    impl Drop for ExpertWitness<'_> {
        fn drop(&mut self) {
            self.tracker.died(self.drop_tag);
        }
    }

    /// The Pillar-1 invariant (sc-12733): the two experts are **never co-resident**. Driven through the
    /// production `staged_expert_swap` with `0 < k < steps` (a real swap), the peak live-expert count is
    /// 1 and the high expert drops before the low expert loads — a drop-order witness, not a VRAM read
    /// (candle's cudarc pool makes `nvidia-smi` blind to the drop, so residency is asserted structurally).
    #[test]
    fn expert_swap_is_never_co_resident_and_high_drops_before_low_loads() {
        let tracker = LiveTracker::new();
        let mut state = ();
        let out = staged_expert_swap(
            3, // k: 0 < k < steps → both experts own steps → a genuine swap
            8, // steps
            &mut state,
            |_st| Ok(ExpertWitness::new(&tracker, "load-high", "drop-high")),
            |_w, _st| Ok(()),
            |_st| Ok(ExpertWitness::new(&tracker, "load-low", "drop-low")),
            |_w, _st| Ok(()),
            || Ok(()),
        );
        assert!(out.is_ok());
        assert_eq!(
            tracker.peak.get(),
            1,
            "the two 14B experts must NEVER be co-resident (the whole Pillar-1 win)"
        );
        assert_eq!(
            *tracker.log.borrow(),
            vec!["load-high", "drop-high", "load-low", "drop-low"],
            "the high expert must be dropped before the low expert loads"
        );
    }

    /// Mutation-check (sc-12733 acceptance): force both experts resident and confirm the
    /// never-co-resident assertion regresses — proving the passing test above is not a default-value
    /// false green. This is the exact both-resident bug the story removes (the old `Components` held both
    /// experts for the whole render): binding `high` and `low` in one scope co-resides them, and the SAME
    /// liveness witness the passing test relies on now reports peak concurrency 2, so its `peak == 1`
    /// assertion goes RED.
    #[test]
    fn forcing_both_experts_resident_regresses_the_never_co_resident_assertion() {
        let tracker = LiveTracker::new();
        {
            // MUTATION: the inactive expert is NOT dropped before the next loads.
            let _high = ExpertWitness::new(&tracker, "load-high", "drop-high");
            let _low = ExpertWitness::new(&tracker, "load-low", "drop-low");
            tracker.note("both-resident-denoise");
        }
        assert_eq!(
            tracker.peak.get(),
            2,
            "the forced-both-resident mutation co-resides the two experts"
        );
        assert!(
            tracker.peak.get() > 1,
            "the never-co-resident assertion (peak == 1) MUST fail under the both-resident mutation — \
             the passing test genuinely discriminates co-residence, it is not a false green"
        );
    }

    /// `staged_expert_swap` skips loading the expert whose step range is empty (memory-optimal single
    /// crossing): `k == 0` loads only the low expert, `k == steps` loads only the high expert.
    #[test]
    fn expert_swap_skips_the_expert_that_owns_no_steps() {
        // k == 0 → all-low: the high loader is never called.
        let low_only = LiveTracker::new();
        let mut st = ();
        staged_expert_swap(
            0,
            8,
            &mut st,
            |_st| Ok(ExpertWitness::new(&low_only, "load-high", "drop-high")),
            |_w, _st| Ok(()),
            |_st| Ok(ExpertWitness::new(&low_only, "load-low", "drop-low")),
            |_w, _st| Ok(()),
            || Ok(()),
        )
        .unwrap();
        assert_eq!(
            *low_only.log.borrow(),
            vec!["load-low", "drop-low"],
            "k == 0 must load ONLY the low expert"
        );

        // k == steps → all-high: the low loader is never called.
        let high_only = LiveTracker::new();
        let mut st = ();
        staged_expert_swap(
            8,
            8,
            &mut st,
            |_st| Ok(ExpertWitness::new(&high_only, "load-high", "drop-high")),
            |_w, _st| Ok(()),
            |_st| Ok(ExpertWitness::new(&high_only, "load-low", "drop-low")),
            |_w, _st| Ok(()),
            || Ok(()),
        )
        .unwrap();
        assert_eq!(
            *high_only.log.borrow(),
            vec!["load-high", "drop-high"],
            "k == steps must load ONLY the high expert"
        );
    }

    /// The sc-12195 eviction sync, applied per-swap (sc-12733), plus the sc-12768 **post-drop** sync: the
    /// boundary `sync` runs after each expert is used and **before** it drops, AND again after the high
    /// expert has dropped and **before** the low expert loads — so the churned cudarc caching pool's
    /// free→realloc is fully ordered before the low expert reuses it (the full-res illegal-memory-access
    /// fix). Mirrors residency.rs's boundary-sync ordering witness.
    #[test]
    fn expert_swap_syncs_before_each_expert_drops() {
        let tracker = LiveTracker::new();
        let mut st = ();
        staged_expert_swap(
            3,
            8,
            &mut st,
            |_st| Ok(ExpertWitness::new(&tracker, "load-high", "drop-high")),
            |_w, _st| {
                tracker.note("use-high");
                Ok(())
            },
            |_st| Ok(ExpertWitness::new(&tracker, "load-low", "drop-low")),
            |_w, _st| {
                tracker.note("use-low");
                Ok(())
            },
            || {
                tracker.note("sync");
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            *tracker.log.borrow(),
            vec![
                "load-high",
                "use-high",
                "sync",
                "drop-high", //
                "sync",      // sc-12768: drain the churned pool AFTER high drops, before low loads
                "load-low",
                "use-low",
                "sync",
                "drop-low",
            ],
            "each expert is synced before it drops; the churned pool is drained again before low loads"
        );
    }

    /// A load failure on the low expert still drops the (already-used-and-synced) high expert via scope
    /// drop on the `?` path — no leak, and the error propagates.
    #[test]
    fn expert_swap_propagates_a_low_load_failure_after_dropping_high() {
        let tracker = LiveTracker::new();
        let mut st = ();
        let out: CResult<()> = staged_expert_swap(
            3,
            8,
            &mut st,
            |_st| Ok(ExpertWitness::new(&tracker, "load-high", "drop-high")),
            |_w, _st| Ok(()),
            |_st| Err(CandleError::Msg("low expert OOM".into())),
            |_w: &ExpertWitness, _st| Ok(()),
            || Ok(()),
        );
        assert!(matches!(out, Err(CandleError::Msg(_))));
        assert_eq!(
            *tracker.log.borrow(),
            vec!["load-high", "drop-high"],
            "high must have dropped before the low load was even attempted"
        );
        assert_eq!(tracker.peak.get(), 1);
    }

    /// Tier 0 WGT-5 / PIPE-15 acceptance (Candle Wan 14B): cancellation mid-swap (during `load_low`
    /// or immediately after `load_low` returns) drops partial/loaded expert state, drains the
    /// device pool via `sync`, preserves peak concurrency == 1, and lets a subsequent request with
    /// a fresh `CancelFlag` run cleanly end-to-end.
    #[test]
    fn candle_staged_expert_swap_cancels_mid_swap_releases_state_and_subsequent_request_recovers() {
        let tracker = LiveTracker::new();
        let mut st = ();

        // Request 1: cancel arrives mid-load of the replacement low expert.
        let cancel1 = CancelFlag::new();
        let err = staged_expert_swap_cancelable(
            3,
            8,
            &cancel1,
            &mut st,
            |_| Ok(ExpertWitness::new(&tracker, "load-high", "drop-high")),
            |_, _| {
                tracker.note("use-high");
                Ok(())
            },
            |_| {
                let _partial = ExpertWitness::new(&tracker, "partial-low", "drop-partial-low");
                cancel1.cancel();
                Err::<ExpertWitness<'_>, _>(CandleError::Canceled)
            },
            |_, _| panic!("use_low must not run after cancelled load_low"),
            || {
                tracker.note("sync");
                Ok(())
            },
        )
        .unwrap_err();
        assert!(matches!(err, CandleError::Canceled));
        assert_eq!(tracker.live.get(), 0, "all partial expert state must drop");
        assert_eq!(tracker.peak.get(), 1, "experts must never be co-resident");
        assert_eq!(
            *tracker.log.borrow(),
            vec![
                "load-high",
                "use-high",
                "sync",
                "drop-high",
                "sync",
                "partial-low",
                "drop-partial-low",
                "sync",
            ]
        );

        // Request 2: cancel arrives right after load_low returns -> low drops and sync drains.
        tracker.log.borrow_mut().clear();
        let cancel2 = CancelFlag::new();
        let err2 = staged_expert_swap_cancelable(
            3,
            8,
            &cancel2,
            &mut st,
            |_| Ok(ExpertWitness::new(&tracker, "load-high", "drop-high")),
            |_, _| Ok(()),
            |_| {
                let w = ExpertWitness::new(&tracker, "load-low", "drop-low");
                cancel2.cancel();
                Ok(w)
            },
            |_, _| panic!("use_low must not run after post-load cancel"),
            || {
                tracker.note("sync");
                Ok(())
            },
        )
        .unwrap_err();
        assert!(matches!(err2, CandleError::Canceled));
        assert_eq!(tracker.live.get(), 0);
        assert_eq!(tracker.peak.get(), 1);
        assert_eq!(tracker.log.borrow().last(), Some(&"sync"));

        // Request 3: subsequent request with a fresh CancelFlag runs cleanly end-to-end.
        tracker.log.borrow_mut().clear();
        let fresh = CancelFlag::new();
        staged_expert_swap_cancelable(
            3,
            8,
            &fresh,
            &mut st,
            |_| Ok(ExpertWitness::new(&tracker, "load-high", "drop-high")),
            |_, _| {
                tracker.note("use-high");
                Ok(())
            },
            |_| Ok(ExpertWitness::new(&tracker, "load-low", "drop-low")),
            |_, _| {
                tracker.note("use-low");
                Ok(())
            },
            || {
                tracker.note("sync");
                Ok(())
            },
        )
        .expect("subsequent request after cancelled swap must succeed");
        assert_eq!(tracker.live.get(), 0);
        assert_eq!(tracker.peak.get(), 1);
        assert_eq!(
            *tracker.log.borrow(),
            vec![
                "load-high",
                "use-high",
                "sync",
                "drop-high",
                "sync",
                "load-low",
                "use-low",
                "sync",
                "drop-low",
            ]
        );
    }

    /// Tier 0 refusal-before-payload test (`SW-6993`, `WGT-1`, `WGT-5`): Candle Wan 14B expert
    /// load paths run header-only `WeightPlan` preflight before `component_vb` mmaps any tensor
    /// payload, failing closed on missing keys and dialect mismatches while honoring `CancelFlag`.
    #[test]
    fn wan14b_expert_preflight_refuses_missing_keys_and_dialect_mismatch_while_honoring_cancel() {
        let dir = tempfile::tempdir().unwrap();
        let high_dir = dir.path().join("transformer");
        std::fs::create_dir_all(&high_dir).unwrap();
        let mut tensors = std::collections::HashMap::new();
        tensors.insert(
            "unrelated.weight".to_owned(),
            Tensor::zeros((64, 64), DType::BF16, &Device::Cpu).unwrap(), // 8 KiB payload
        );
        candle_gen::candle_core::safetensors::save(
            &tensors,
            high_dir.join("diffusion_pytorch_model.safetensors"),
        )
        .unwrap();

        let pipe = Pipeline::load(dir.path(), &Device::Cpu, Variant::T2v, Vec::new());

        let saw_loading = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let max_bytes_read = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let observed_loading = saw_loading.clone();
        let observed_bytes = max_bytes_read.clone();
        let _observer = gen_core::LoadActivityObserver::new(move |ev| {
            if let Some(activity) = ev {
                if activity.phase == gen_core::LoadActivityPhase::Loading {
                    observed_loading.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                observed_bytes.fetch_max(activity.bytes_read, std::sync::atomic::Ordering::SeqCst);
            }
        });

        let cancel = CancelFlag::new();
        let err = pipe
            .load_expert_staged_cancelable(MoeExpert::High, None, &cancel)
            .err()
            .expect("missing required keys must refuse at header preflight");
        assert!(
            err.to_string().contains("patch_embedding.weight"),
            "expected missing key refusal, got {err}"
        );
        assert!(
            !saw_loading.load(std::sync::atomic::Ordering::SeqCst),
            "preflight refusal must occur before entering LoadActivityPhase::Loading"
        );
        assert!(
            max_bytes_read.load(std::sync::atomic::Ordering::SeqCst) < 1024,
            "preflight refusal must only read the safetensors header, not the 8 KiB payload"
        );

        // Dialect mismatch (.gguf single file passed to snapshot expert plan) fails closed.
        let wrong_file = dir.path().join("expert.gguf");
        std::fs::write(&wrong_file, b"GGUF\x03\x00\x00\x00").unwrap();
        let mut hooks = gen_core::weight_plan::RecordingLifecycleHooks::new();
        let err_dialect = crate::weight_plan::compile_component_weight_plan(
            &crate::weight_plan::wan_14b_expert_load_plan("transformer", 40),
            "transformer",
            &WeightsSource::File(wrong_file),
            None,
            None,
            &cancel,
            &mut hooks,
        )
        .unwrap_err();
        assert!(
            err_dialect.to_string().contains("dialect") || err_dialect.to_string().contains("gguf"),
            "expected dialect refusal, got {err_dialect}"
        );

        // Pre-set CancelFlag aborts immediately with CandleError::Canceled.
        let cancelled = CancelFlag::new();
        cancelled.cancel();
        let err_cancel = pipe
            .load_expert_staged_cancelable(MoeExpert::High, None, &cancelled)
            .err()
            .expect("cancelled Wan 14B expert load must abort");
        assert!(
            matches!(err_cancel, CandleError::Canceled),
            "expected Canceled, got {err_cancel}"
        );
    }
}
