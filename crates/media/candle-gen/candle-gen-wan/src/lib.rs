//! # candle-gen-wan
//!
//! The **Wan2.2 TI2V-5B** text-to-video provider for [`candle-gen`](candle_gen) — the candle
//! (Windows/CUDA) sibling of `mlx-gen-wan`. Wan has **no** `candle-transformers` reference: the
//! `WanTransformer3DModel` DiT ([`transformer`]), the causal-Conv3d `AutoencoderKLWan` temporal VAE
//! ([`vae`], built on a from-scratch [`conv3d`] since candle ships none), the UMT5-XXL encoder
//! ([`text_encoder`]), and the UniPC flow-match scheduler ([`scheduler`]) are all ported here from
//! the diffusers checkpoint.
//!
//! **TI2V-5B:** [`WanGenerator::generate`] runs UMT5-XXL → the 30-layer DiT (3-axis interleaved
//! RoPE, per-token AdaLN for image-conditioned masks, cross-attention, classifier-free guidance,
//! UniPC) → the temporal VAE decoder. The z48 VAE encoder supports a first-frame `Reference` and
//! arbitrary latent-index `Keyframe`s, including first/last-frame generation. Registered under
//! `"wan2_2_ti2v_5b"`.
//!
//! **Dtypes:** the 5B DiT runs **bf16** (its native dtype), norms/modulation upcast to f32; the UMT5
//! encoder runs **bf16** (sc-12778 — halving the f32 encoder resident + its ~24 GB ENCODE-stage
//! transient, the 5B sequential-offload <16 GB lever, epic sc-12732; the DiT `embed_text` already
//! casts the context to bf16, so this REMOVES the old f32→bf16 boundary); the VAE runs **f32**.
//! `backend = "candle"`, `mac_only = false`.
//!
//! The crate also registers the z16 A14B T2V/I2V pair, single-expert `wan_vace`, and dual-expert
//! `wan2_2_vace_fun_14b`. VACE-Fun switches its complete high/low VACE experts at 0.875 while
//! sharing the prepared control latent and preserving expert-aware LoRA/LoKr routing. The z48 vae22
//! decode is memory-bounded: the temporal axis streams per-frame ([`vae::WanVae::decode`]) and a
//! budgeted **spatial** tiler ([`vae::WanVae::decode_budgeted`], sc-7111) caps high-resolution VRAM.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod adapters;
pub mod candle_tier_build;
// ComfyUI single-file Wan2.2 expert → in-memory remap+dequant seam (epic 10451 Phase 2c, sc-10671):
// scaled-fp8 dequant (`w = w_fp8·scale_weight`) + native-Wan → diffusers key remap, so a user's existing
// ComfyUI Wan base experts load in place via `VarBuilder::from_tensors`. Entry: `load_from_comfyui_experts`.
mod comfyui;
pub mod config;
pub mod conv3d;
// Native GGUF k-quant DiT loader (sc-12735, epic 12732 Pillar 2 — the 24 GB lever): opens a
// `QuantStack/Wan2.2-TI2V-5B-GGUF` `.gguf` and holds the DiT as resident Q4_K_M `QTensor`s that
// dequantize per-matmul (ComfyUI-GGUF parity), NEVER pre-dequantized to dense at load. Selected on the
// 5B by the `CANDLE_GEN_WAN_GGUF` sub-story-1 test seam (manifest/catalog routing is sub-story 2).
mod gguf;
// The GGUF container route's public surface (epic 20398, sc-20649/sc-20651): the registered codec
// id this crate implements, the codec registry the route plans against, the refusing canonical
// mapping the checkpoint registry names, the plan producer, and its typed refusals. The module
// itself stays private — everything else in it is loader internals.
pub use gguf::{
    compile_gguf_dit_plan, gguf_codec_registry, load_wan_dit_gguf_with_facts,
    load_wan_dit_gguf_with_receipt, GgufDitPlan, GgufPlanError, WanNativeToDiffusersMapping,
    GGUF_CODEC_IMPLEMENTATION_ID,
};
pub mod i2v_memory_strategy;
pub mod memory_strategy;
pub mod model_vace;
pub mod model_vace_fun;
pub mod pipeline;
pub mod quant;
pub mod rope;
pub mod weight_plan;
// SC-20686 campaign observer (sc-27296): the real recorder only under the `campaign-observer`
// feature (and in this crate's unit tests); production builds get the inert hook stub.
#[cfg(any(test, feature = "campaign-observer"))]
pub mod sc20686_observer;
#[cfg(not(any(test, feature = "campaign-observer")))]
#[path = "sc20686_observer_off.rs"]
pub mod sc20686_observer;
pub mod scheduler;
mod text_encode;
pub use text_encode::umt5_prompt_ids;
pub mod text_encoder;
pub mod training;
pub mod transformer;
pub mod vace;
mod vace_fun_tier;
pub mod vae;
pub mod vae16;
pub mod wan14b;

pub const WAN_Z48_VAE_TILING: candle_gen::gen_core::tiling::VaeTiling = Ti2vProviderVae::VAE_TILING;
pub const WAN_Z16_VAE_TILING: candle_gen::gen_core::tiling::VaeTiling =
    wan14b::ProviderVae::VAE_TILING;

#[cfg(test)]
mod vae_tiling_assignment_tests {
    #[test]
    fn every_wan_generator_id_resolves_to_its_concrete_decoder() {
        assert_eq!(
            super::WAN_Z48_VAE_TILING,
            candle_gen::gen_core::tiling::VaeTiling::WAN22
        );
        assert_eq!(
            super::WAN_Z16_VAE_TILING,
            candle_gen::gen_core::tiling::VaeTiling {
                spatial_scale: 8,
                temporal_scale: 4,
                causal_temporal: true,
                full_res_channels: 96,
            }
        );

        assert_eq!(
            super::WAN_Z48_VAE_TILING,
            super::Ti2vProviderVae::VAE_TILING
        );
        assert_eq!(
            super::WAN_Z16_VAE_TILING,
            super::wan14b::ProviderVae::VAE_TILING
        );
        assert_eq!(
            super::ti2v_vae_tiling(super::MODEL_ID),
            Some(super::Ti2vProviderVae::VAE_TILING)
        );
        assert_eq!(super::pipeline::latent_dims(9, 160, 128), (3, 8, 10));
        for id in [
            super::config::MODEL_ID_T2V_14B,
            super::config::MODEL_ID_I2V_14B,
        ] {
            assert_eq!(
                super::wan14b::vae_tiling(id),
                Some(super::wan14b::ProviderVae::VAE_TILING)
            );
        }
        assert_eq!(super::wan14b::latent_dims(9, 80, 64), (3, 8, 10));
        assert_eq!(
            super::model_vace::vae_tiling(super::config::MODEL_ID_VACE),
            Some(super::model_vace::ProviderVae::VAE_TILING)
        );
        assert_eq!(
            super::vae_tiling(super::MODEL_ID),
            Some(super::WAN_Z48_VAE_TILING)
        );
        for id in [
            super::config::MODEL_ID_T2V_14B,
            super::config::MODEL_ID_I2V_14B,
            super::config::MODEL_ID_VACE,
        ] {
            assert_eq!(super::vae_tiling(id), Some(super::WAN_Z16_VAE_TILING));
        }
        assert_eq!(super::vae_tiling("not_wan"), None);
    }
}

fn curated_solver(name: Option<&str>) -> Option<Solver> {
    name.and_then(Solver::from_name).filter(|solver| {
        matches!(
            solver,
            Solver::EulerAncestral | Solver::Heun | Solver::DpmppSde | Solver::Ddim
        )
    })
}

/// Resolve the dense 5B text-to-video trajectory from the same request geometry and
/// native sigma builder used by both resident and sequential execution.
pub fn dense_curated_phase(
    req: &GenerationRequest,
    seed: u64,
) -> gen_core::Result<Option<VideoDenoisePhase<()>>> {
    let Some(solver) = curated_solver(req.sampler.as_deref()) else {
        return Ok(None);
    };
    if !req.conditioning.is_empty() {
        return Err(gen_core::Error::Unsupported(
            "wan: curated samplers are not supported with TI2V mask blending; use uni_pc/euler"
                .into(),
        ));
    }
    let RenderKnobs {
        frames,
        steps,
        shift,
        ..
    } = RenderKnobs::resolve(req, seed);
    if frames == 0 || steps == 0 {
        return Err(gen_core::Error::Unsupported(
            "Wan needs positive frame and step counts".into(),
        ));
    }
    let (latent_frames, _, _) = pipeline::latent_dims(frames, req.width, req.height);
    let phase = VideoDenoisePhase {
        identity: RenderPhaseIdentity {
            pass: 0,
            phase: 0,
            geometry: gen_core::MemoryGeometry {
                width: req.width,
                height: req.height,
                batch: 1,
                frames,
                reference_count: 0,
            },
        },
        latent_frames: latent_frames as u32,
        models: VideoModelRule::Fixed(()),
        solver,
        sigmas: scheduler::flow_sigmas(steps, shift),
        seed,
    };
    // Wan lowers only the first node from 1 by 1e-6 for its native log-SNR guard.
    // High shifts can put the second node between that guarded value and one.
    phase.validate_descending_schedule(Some(1.0))?;
    Ok(Some(phase))
}

// Only text-only curated 5B uses the shared sampler on Candle.
fn dense_video_layout(
    _: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::VideoPlanLayout>> {
    if curated_solver(req.sampler.as_deref()).is_none()
        || DitSource::from_environment().gguf_path().is_some()
    {
        return Ok(None);
    }
    validate_dense_request(&descriptor(), req)?;
    let phase = dense_curated_phase(req, req.seed.unwrap_or(0))?.expect("curated solver");
    let output = phase.identity.geometry;
    let (t, h, w) = pipeline::latent_dims(output.frames, output.width, output.height);
    let bytes = [Z_DIM, t, h, w]
        .into_iter()
        .try_fold(4u64, |n, d| n.checked_mul(d as u64))
        .ok_or_else(|| gen_core::Error::Unsupported("Wan latent size overflow".into()))?;
    let chunk = output
        .frames
        .min(Ti2vProviderVae::VAE_TILING.temporal_scale as u32);
    let mut layout = gen_core::VideoPlanLayout::single(
        output,
        &phase,
        bytes,
        output.frames,
        chunk,
        vec![],
        candle_gen::default_memory_budget_domain(),
    );
    let frame_rgb = u64::from(output.width) * u64::from(output.height) * 3;
    let clip_rgb = frame_rgb * u64::from(output.frames);
    // Both residency paths retain the final latent and original f32 decoded clip while
    // frames_to_images rounds its separate scaled tensor on the decoder device.
    let retained = bytes + clip_rgb * 4;
    layout.phases[0].decoded_tensor_bytes =
        gen_core_family::candle_round_rgb8_live_bytes(clip_rgb, retained)?;
    // frames_to_images retains the f32 decoded clip and its f32 scaled copy while the
    // separate CPU uint8 clip, final planar-to-interleaved frame and RGB result coexist.
    layout.output_conversion = gen_core::VideoOutputConversion {
        device_bytes: retained + clip_rgb * 4,
        host_bytes: clip_rgb + frame_rgb,
    };
    Ok(Some(layout))
}

/// Operational Wan video ceiling: `1 + 4 * 256` pixel frames.
pub(crate) const MAX_WAN_FRAMES: usize = 1025;
/// Matching temporal-conditioning budget after the z16 VAE's 4x causal compression.
pub(crate) const MAX_WAN_CONDITIONING_LATENTS: usize = 257;

pub(crate) fn combined_conditioning_latents(
    control_frames: usize,
    reference_images: usize,
) -> Option<usize> {
    let control_latents = control_frames
        .checked_sub(1)?
        .checked_div(4)?
        .checked_add(1)?;
    control_latents.checked_add(reference_images)
}

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::runtime::{CancelFlag, LoadPhase};
use candle_gen::gen_core::{
    self, AdapterSpec, Conditioning, ConditioningKind, GenerationOutput, GenerationRequest,
    Generator, Image, LoadSpec, Modality, ModelDescriptor, MoeExpert, OffloadPolicy, Progress,
    Quant, WeightsSource,
};
use candle_gen::{
    check_cancel as product_check_cancel, run_three_stage_sequential, CandleError,
    Result as CResult,
};
use gen_core_tokenizer::TextTokenizer;

use candle_gen::gen_core::render::{
    video::{VideoDenoisePhase, VideoModelRule},
    RenderPhaseIdentity,
};
use candle_gen::gen_core::sampling::Solver;
use config::{
    TextEncoderConfig, TransformerConfig, VaeConfig, DEFAULT_FPS, DEFAULT_FRAMES, DEFAULT_GUIDANCE,
    DEFAULT_STEPS, MAX_AREA_5B, MIN_SIZE, MODEL_ID, NEGATIVE_FALLBACK, SIZE_MULTIPLE,
};
use rope::WanRope;
use scheduler::{flow_shift, Sampler, WanNativeDriver};
use text_encoder::Umt5Encoder;
use transformer::WanTransformer;

fn check_cancel(cancel: &CancelFlag) -> CResult<()> {
    product_check_cancel(cancel).inspect_err(|_| {
        sc20686_observer::observe_cancelled();
    })
}

/// Preserve typed [`CandleError::Canceled`] across `candle_core::Result` forward boundaries when
/// deferred block streaming aborts on cooperative cancellation (`SW-7440`).
pub(crate) fn map_forward_err(
    err: candle_gen::candle_core::Error,
    cancel: &CancelFlag,
) -> CandleError {
    if cancel.is_cancelled() {
        CandleError::Canceled
    } else {
        CandleError::Candle(err)
    }
}

/// The DiT source is resolved exactly once when the generator is loaded. The native-GGUF seam is
/// process-global today, but generation must never re-read it: doing so could make a generator whose
/// admission contract was calibrated from the snapshot execute a different weight representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DitSource {
    Snapshot,
    NativeGguf(PathBuf),
}

impl DitSource {
    pub(crate) fn from_environment() -> Self {
        crate::gguf::env_gguf_path().map_or(Self::Snapshot, Self::NativeGguf)
    }

    fn gguf_path(&self) -> Option<&Path> {
        match self {
            Self::Snapshot => None,
            Self::NativeGguf(path) => Some(path),
        }
    }
}

/// Concrete z48 VAE assigned to the TI2V-5B route.
pub type Ti2vProviderVae = vae::WanVae;

/// Resolve the TI2V-5B route's load-bearing VAE geometry.
pub fn ti2v_vae_tiling(provider_id: &str) -> Option<candle_gen::gen_core::tiling::VaeTiling> {
    (provider_id == MODEL_ID).then_some(Ti2vProviderVae::VAE_TILING)
}

/// The 5B DiT runs bf16 (native checkpoint dtype); the UMT5 encoder runs bf16 (sc-12778 — halving the
/// f32 encoder's ~24 GB ENCODE-stage transient to ~12 GB, the 5B sequential <16 GB lever, epic
/// sc-12732; the DiT's `embed_text` already casts the context to bf16, so this REMOVES the old
/// f32→bf16 boundary rather than adding one); the VAE runs f32.
const DIT_DTYPE: DType = DType::BF16;
const ENC_DTYPE: DType = DType::BF16;
const VAE_DTYPE: DType = DType::F32;
const Z_DIM: usize = 48;

#[derive(Clone)]
struct Components {
    te: Arc<Umt5Encoder>,
    dit: Arc<WanTransformer>,
    vae: Arc<Ti2vProviderVae>,
    vae_has_encoder: bool,
    /// UMT5 tokenizer, loaded+parsed **once** at component load and reused across every prompt/branch
    /// encode (sc-8991 / F-011) rather than re-parsing `tokenizer.json` per request.
    tok: Arc<gen_core_tokenizer::TextTokenizer>,
}

#[derive(Clone)]
struct Ti2vConditioning {
    clean: Tensor,
    mask: Tensor,
    mask_tokens: Tensor,
    /// Latent frames that carry clean conditioning (reference image, keyframes); NAG leaves their
    /// tokens unguided (SW-7522).
    pinned: Vec<usize>,
}

/// NAG on the TI2V-5B route (SW-7522), declared by the route and read back by every request check.
pub fn ti2v_nag_capability() -> gen_core::NagCapability {
    gen_core_family::wan_nag::wan_ti2v_5b_nag_capability()
}

/// The NAG query rows of a token grid `(frames, h, w)` whose `pinned` latent frames carry clean
/// conditioning: those frames stay unguided, every other video token is guided (SW-7522).
pub(crate) fn video_nag_queries(
    grid: (usize, usize, usize),
    temporal_patch: usize,
    pinned: &[usize],
) -> Vec<candle_gen::gen_core::nag::NagSpan> {
    gen_core_family::wan_nag::video_query_spans(grid.0, grid.1 * grid.2, |frame| {
        pinned
            .iter()
            .any(|&latent| latent / temporal_patch.max(1) == frame)
    })
}

/// The NAG receipt of a finished Wan render: the resolved controls and the executed steps.
pub(crate) fn nag_execution_report(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    steps: u32,
) -> gen_core::Result<Option<gen_core::NagExecutionReport>> {
    Ok(descriptor
        .capabilities
        .resolve_nag(req)?
        .filter(|_| steps > 0)
        .map(|config| config.execution_report(steps)))
}

/// Embed the NAG negative prompt for `dit` (SW-7522): the raw UMT5 context through this DiT's own
/// text projection, so an A14B expert always reads its own negative keys.
pub(crate) fn embed_nag(
    dit: &WanTransformer,
    raw: Option<&Tensor>,
    config: Option<&gen_core::NagConfig>,
) -> CResult<Option<(Tensor, gen_core::NagConfig)>> {
    match (raw, config) {
        (Some(raw), Some(config)) => Ok(Some((dit.embed_text(raw)?, config.clone()))),
        (None, None) => Ok(None),
        _ => Err(CandleError::Msg(
            "wan NAG: the negative prompt was not encoded".into(),
        )),
    }
}

struct Pipeline {
    te_cfg: TextEncoderConfig,
    dit_cfg: TransformerConfig,
    vae_cfg: VaeConfig,
    root: PathBuf,
    device: Device,
    dit_source: DitSource,
    /// LoRA/LoKr adapters to apply to the DiT at load (sc-10095). On a dense tier they FOLD into the
    /// weights ([`adapters::merge_adapters`]); on a packed q4/q8 tier they attach as forward-time
    /// **additive** residuals ([`adapters::install_additive`], sc-10094) — a packed tier has no dense
    /// `W` to fold into.
    adapters: Vec<AdapterSpec>,
    /// The clonable seam that carries a GGUF DiT load's [`gen_core::CheckpointWeightFacts`] up to
    /// the [`WanGenerator`] handle a worker holds (sc-11045 fix round, BLOCKER 1). The snapshot
    /// (dense/packed-tier) routes compile no plan and publish nothing.
    facts: gen_core::CheckpointFactsSink,
}

fn validate_ti2v_adapter_routing(adapters: &[AdapterSpec]) -> CResult<()> {
    if let Some(spec) = adapters.iter().find(|spec| spec.moe_expert.is_some()) {
        return Err(CandleError::Msg(format!(
            "wan: TI2V-5B has one DiT and accepts only shared adapters; {} is tagged for {:?}",
            spec.path.display(),
            spec.moe_expert.unwrap()
        )));
    }
    Ok(())
}

impl Pipeline {
    fn load(
        root: &Path,
        device: &Device,
        adapters: Vec<AdapterSpec>,
        dit_source: DitSource,
        facts: gen_core::CheckpointFactsSink,
    ) -> Self {
        Self {
            adapters,
            te_cfg: TextEncoderConfig::umt5_xxl(),
            dit_cfg: TransformerConfig::ti2v_5b(),
            vae_cfg: VaeConfig::ti2v_5b(),
            root: root.to_path_buf(),
            device: device.clone(),
            dit_source,
            facts,
        }
    }

    fn component_vb(&self, sub: &str, dtype: DType) -> CResult<VarBuilder<'static>> {
        // Shared Wan component loader (sc-9000 / F-020); the crafted snapshot description stays local.
        text_encode::component_vb(
            &self.root,
            sub,
            dtype,
            &self.device,
            "wan",
            "Wan2.2-TI2V-5B diffusers",
        )
    }

    fn load_components(&self, with_vae_encoder: bool) -> CResult<Components> {
        let te = self.load_te()?;
        let dit = self.build_dit()?;
        let vae = if with_vae_encoder {
            self.load_vae_with_encoder()?
        } else {
            self.load_vae()?
        };
        let tok = text_encode::build_umt5_tokenizer(&self.root, &self.te_cfg, "wan")?;
        Ok(Components {
            te: Arc::new(te),
            dit: Arc::new(dit),
            vae: Arc::new(vae),
            vae_has_encoder: with_vae_encoder,
            tok: Arc::new(tok),
        })
    }

    /// Build the UMT5 text encoder (bf16, sc-12778) — the ~11 GB phase-A component (was ~21 GB f32) that
    /// is dead weight after the prompt encode; bf16 also halves its ~24 GB f32 ENCODE-stage transient
    /// (~12 GB), the residual peak sc-12757 measured. A single home shared by the resident
    /// [`load_components`](Self::load_components) build and the sequential-offload
    /// [`render_sequential`](Self::render_sequential) stage, so the two paths can never diverge in how
    /// the TE is built (sc-12757).
    fn load_te(&self) -> CResult<Umt5Encoder> {
        let plan = crate::weight_plan::text_encoder_load_plan();
        let source = WeightsSource::Dir(self.root.join("text_encoder"));
        let cancel = gen_core::CancelFlag::default();
        let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
        let (te, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &plan,
            "text_encoder",
            &source,
            None,
            None,
            &cancel,
            &mut hooks,
            |_compiled| self.component_vb("text_encoder", ENC_DTYPE),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(Umt5Encoder::new(&self.te_cfg, vb)?),
            |_compiled, te| Ok(te),
            |te, receipt| Ok((te, receipt)),
        )?;
        Ok(te)
    }

    /// Build the z48 vae22 VAE (f32) — the decode-stage component. Shared by the resident and staged
    /// paths so the residency change stays a residency change only (sc-12757).
    fn load_vae(&self) -> CResult<Ti2vProviderVae> {
        let plan = crate::weight_plan::vae_load_plan();
        let source = WeightsSource::Dir(self.root.join("vae"));
        let cancel = gen_core::CancelFlag::default();
        let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
        let (vae, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &plan,
            "vae",
            &source,
            None,
            None,
            &cancel,
            &mut hooks,
            |_compiled| self.component_vb("vae", VAE_DTYPE),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(Ti2vProviderVae::new(&self.vae_cfg, vb)?),
            |_compiled, vae| Ok(vae),
            |vae, receipt| Ok((vae, receipt)),
        )?;
        Ok(vae)
    }

    fn load_vae_with_encoder(&self) -> CResult<Ti2vProviderVae> {
        let plan = crate::weight_plan::vae_load_plan();
        let source = WeightsSource::Dir(self.root.join("vae"));
        let cancel = gen_core::CancelFlag::default();
        let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
        let (vae, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &plan,
            "vae",
            &source,
            None,
            None,
            &cancel,
            &mut hooks,
            |_compiled| self.component_vb("vae", VAE_DTYPE),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(Ti2vProviderVae::new_with_encoder(&self.vae_cfg, vb)?),
            |_compiled, vae| Ok(vae),
            |vae, receipt| Ok((vae, receipt)),
        )?;
        Ok(vae)
    }

    /// Build the TI2V-5B DiT, applying [`Self::adapters`] by tier (sc-10095): a **dense** tier folds the
    /// delta into the weights ([`adapters::merge_adapters`], the merge-not-residual fast path, byte
    /// identical to before); a **packed** q4/q8 tier attaches forward-time **additive** residuals on the
    /// packed `QLinear` ([`adapters::install_additive`], sc-10094) — a packed tier has no dense `W` to
    /// fold into; LoRA and structured LoKr remain additive while LoHa fails closed. The 5B is a single
    /// (non-MoE) DiT, so every adapter is shared (`moe_expert = None`); the `expert` arg is a formality.
    fn build_dit(&self) -> CResult<WanTransformer> {
        self.build_dit_with_memory(None, &gen_core::CancelFlag::default())
    }

    fn build_dit_with_memory(
        &self,
        block_window: Option<usize>,
        cancel: &gen_core::CancelFlag,
    ) -> CResult<WanTransformer> {
        validate_ti2v_adapter_routing(&self.adapters)?;
        if block_window.is_some() && !self.adapters.is_empty() {
            return Err(CandleError::Unsupported(
                "wan: bounded transformer residency does not support runtime adapters".into(),
            ));
        }
        // sub-story-1 test seam (sc-12735): a native-GGUF k-quant DiT path, selected once at generator
        // load from `CANDLE_GEN_WAN_GGUF`. Never re-read the environment here: the captured source is
        // part of the loaded generator's identity and a GGUF source has no SC-19223 calibration.
        // The DiT is held as resident Q4_K_M `QTensor`s (dequant-on-matmul) — the loader-proof this PR
        // lands. Manifest/catalog/tier routing is sub-story 2; adapter routing on this path is a later
        // sub-story, so a LoRA/LoKr spec on the GGUF seam is rejected loudly rather than silently ignored.
        if let Some(gguf) = self.dit_source.gguf_path() {
            if !self.adapters.is_empty() {
                return Err(CandleError::Msg(format!(
                    "wan: the env-only native-GGUF test seam ({}) is not a registered adapter tier",
                    crate::gguf::GGUF_ENV
                )));
            }
            return Ok(crate::gguf::load_wan_dit_gguf_publishing(
                gguf,
                &self.dit_cfg,
                &self.device,
                DIT_DTYPE,
                &self.facts,
            )?);
        }
        let plan = crate::weight_plan::transformer_load_plan(self.dit_cfg.num_layers);
        let source = WeightsSource::Dir(self.root.join("transformer"));
        let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
        let (dit, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &plan,
            "transformer",
            &source,
            None,
            None,
            cancel,
            &mut hooks,
            |_compiled| {
                let vb = self.component_vb("transformer", DIT_DTYPE)?;
                let packed = adapters::requires_additive(
                    &vb,
                    &self.root.join("transformer"),
                    "wan",
                    &self.adapters,
                )?;
                Ok((vb, packed))
            },
            |_compiled, state| Ok(state),
            |_compiled, state| Ok(state),
            |_compiled, state| Ok(state),
            |_compiled, (vb, packed)| {
                if self.adapters.is_empty() {
                    if let Some(window) = block_window {
                        Ok((
                            WanTransformer::new_deferred(
                                &self.dit_cfg,
                                vb,
                                window,
                                cancel.clone(),
                            )?,
                            packed,
                        ))
                    } else {
                        Ok((WanTransformer::new(&self.dit_cfg, vb)?, packed))
                    }
                } else if packed {
                    Ok((WanTransformer::new(&self.dit_cfg, vb)?, packed))
                } else {
                    drop(vb);
                    let mut map =
                        text_encode::load_component_map(&self.root, "transformer", "wan")?;
                    adapters::merge_adapters(&mut map, &self.adapters)?;
                    let vb = VarBuilder::from_tensors(map, DIT_DTYPE, &self.device);
                    Ok((WanTransformer::new(&self.dit_cfg, vb)?, false))
                }
            },
            |_compiled, (mut dit, packed)| {
                if packed && !self.adapters.is_empty() {
                    let report =
                        adapters::install_additive(&mut dit, &self.adapters, MoeExpert::High)?;
                    if report.applied == 0 {
                        return Err(CandleError::Msg(format!(
                            "wan: {} LoRA adapter file(s) matched no projection on the packed TI2V-5B DiT — \
                             check the key format (expected PEFT `<path>.lora_A/B.weight` or kohya \
                             `lora_unet_<flat>` targeting the DiT attention/FFN Linears)",
                            self.adapters.len()
                        )));
                    }
                }
                Ok(dit)
            },
            |dit, receipt| Ok((dit, receipt)),
        )?;
        Ok(dit)
    }

    /// Tokenize + UMT5-encode `prompt` → `[1, 512, 4096]` (bf16, zero-padded to `max_length`). Shared
    /// Wan text-encode routine (sc-9000 / F-020); ENC_DTYPE is bf16 (sc-12778) so the encoder resident +
    /// its ENCODE-stage transient halve, and the DiT `embed_text` bf16 cast is now a no-op.
    fn encode(&self, comps: &Components, prompt: &str) -> CResult<Tensor> {
        self.encode_raw(&comps.tok, &comps.te, prompt)
    }

    /// The tokenizer+encoder core of [`encode`](Self::encode), taking the two text components directly
    /// so the sequential path can drive it with its staged (about-to-be-dropped) UMT5 encoder rather
    /// than the resident [`Components`] bundle (sc-12757). Produces the same raw `[1, 512, 4096]` f32
    /// context either way — the DiT's `embed_text` projection happens later, once the DiT loads.
    fn encode_raw(&self, tok: &TextTokenizer, te: &Umt5Encoder, prompt: &str) -> CResult<Tensor> {
        text_encode::umt5_encode_padded(
            tok,
            &self.te_cfg,
            te,
            prompt,
            &self.device,
            ENC_DTYPE,
            "wan",
        )
    }

    /// Resolve the per-request knobs against the config defaults — shared verbatim by the resident
    /// [`render`](Self::render) and the sequential [`render_sequential`](Self::render_sequential) so the
    /// two paths can never resolve steps/guidance/shift differently (the residency change must be
    /// numerics-preserving, sc-12757).
    fn resolve_knobs(&self, req: &GenerationRequest) -> RenderKnobs {
        RenderKnobs::resolve(req, req.seed.unwrap_or_else(gen_core::default_seed))
    }

    /// Latent geometry (z48 strides) + the token-grid RoPE tables `(t_lat, h_lat, w_lat, cos, sin)`.
    /// Shared by both render paths so they seed the identical noise grid + RoPE (sc-12757).
    fn geometry(
        &self,
        req: &GenerationRequest,
        frames: u32,
    ) -> CResult<(usize, usize, usize, Tensor, Tensor)> {
        let (t_lat, h_lat, w_lat) = pipeline::latent_dims(frames, req.width, req.height);
        let (pt, ph, pw) = self.dit_cfg.patch;
        let (ppf, pph, ppw) = (t_lat / pt, h_lat / ph, w_lat / pw);
        let (cos, sin) = WanRope::new(&self.dit_cfg).cos_sin(ppf, pph, ppw, &self.device)?;
        Ok((t_lat, h_lat, w_lat, cos, sin))
    }

    fn prepare_ti2v(
        &self,
        req: &GenerationRequest,
        vae: &Ti2vProviderVae,
        noise: &Tensor,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> CResult<(Tensor, Option<Ti2vConditioning>)> {
        let reference = req
            .conditioning
            .iter()
            .find_map(|conditioning| match conditioning {
                Conditioning::Reference { image, strength } => {
                    Some((image, strength.or(req.strength).unwrap_or(1.0)))
                }
                _ => None,
            });
        let keyframes = req.keyframes();
        if reference.is_none() && keyframes.is_empty() {
            return Ok((noise.clone(), None));
        }
        let encode = |image: &Image| -> CResult<Tensor> {
            let pixels =
                pipeline::preprocess_ti2v_image(image, req.width, req.height, &self.device)?;
            Ok(vae.encode(&pixels)?)
        };
        let (clean, pins) = if !keyframes.is_empty() {
            let mut frames = Vec::with_capacity(keyframes.len());
            let mut pins = Vec::with_capacity(keyframes.len());
            for keyframe in keyframes {
                let index = if keyframe.frame_idx < 0 {
                    t_lat as i32 + keyframe.frame_idx
                } else {
                    keyframe.frame_idx
                };
                if index < 0 || index as usize >= t_lat {
                    return Err(CandleError::Msg(format!(
                        "wan: keyframe latent frame index {} out of bounds for {t_lat} latent frames",
                        keyframe.frame_idx
                    )));
                }
                let index = index as usize;
                frames.push((encode(keyframe.image)?, index));
                pins.push((index, keyframe.strength));
            }
            (
                pipeline::build_ti2v_keyframe_z(&frames, Z_DIM, t_lat, h_lat, w_lat, &self.device)?,
                pins,
            )
        } else {
            let (image, strength) = reference.expect("image-conditioned");
            (encode(image)?, vec![(0, strength)])
        };
        let (mask, mask_tokens) = pipeline::build_ti2v_mask(
            &pins,
            Z_DIM,
            t_lat,
            h_lat,
            w_lat,
            self.dit_cfg.patch,
            &self.device,
        )?;
        let init = pipeline::ti2v_blend(&clean, &mask, noise)?;
        let pinned = pins
            .iter()
            .filter(|&&(_, strength)| strength > 0.0)
            .map(|&(frame, _)| frame)
            .collect();
        Ok((
            init,
            Some(Ti2vConditioning {
                clean,
                mask,
                mask_tokens,
                pinned,
            }),
        ))
    }

    /// Run the whole denoise from `latents0` to the final latent on the resident (single, dense) DiT,
    /// returning the denoised latent. Extracted verbatim out of the monolithic render so the resident
    /// and sequential paths drive the **identical** per-step math — the epic 7114 P4 curated fold-in
    /// branch and the byte-exact native-`FlowScheduler` branch both (sc-12757, residency change only).
    ///
    /// epic 7114 P4 (sc-7124) Wan fold-in: the gen-core-only curated solvers (euler_ancestral / heun /
    /// dpmpp_sde / ddim) run over Wan's NATIVE flow σ schedule via the shared driver — one solver
    /// library. Wan's native UniPC (curated `uni_pc`, sc-7296) / `euler` (the diffusers FLOW-SNR
    /// multistep + flow Euler) stay the byte-exact default path; gen-core's VE-space `uni_pc`/`dpmpp_2m`
    /// are deliberately NOT routed through the fold-in (they would diverge from Wan's diffusers parity).
    /// The DiT timestep is `σ·N` (Sigma convention, ×N applied in the closure); the model output is the
    /// velocity (CFG combined inside).
    #[allow(clippy::too_many_arguments)]
    fn denoise(
        &self,
        dit: &WanTransformer,
        ctx_pos: &Tensor,
        ctx_neg: Option<&Tensor>,
        nag: Option<&(Tensor, gen_core::NagConfig)>,
        guidance: f64,
        cos: &Tensor,
        sin: &Tensor,
        latents0: Tensor,
        ti2v: Option<&Ti2vConditioning>,
        knobs: &RenderKnobs,
        req: &GenerationRequest,
        phase: Option<&VideoDenoisePhase<()>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<Tensor> {
        let cancel = &req.cancel;
        let attn_budget = i2v_memory_strategy::selected_attention_budget(req)?;
        transformer::with_dit_attn_scores_budget(attn_budget, || {
            candle_gen::execution::policy(
                "wan_denoise",
                serde_json::json!({
                    "guidance_bits": guidance.to_bits(), "i2v_mask": ti2v.is_some()
                }),
            );
            let steps = knobs.steps;
            let shift = knobs.shift;
            // Text K/V is invariant for the full request. Keep the cache local to this denoise call so it
            // cannot outlive the request, while both CFG branches reuse their own payload exactly once.
            check_cancel(cancel)?;
            crate::sc20686_observer::bind_cross_kv_geometry(0, 0, 0, cos.dim(0)? as u64, 0, "");
            let pos_kv = dit.prepare_cross_kv(ctx_pos)?;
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
                .map(|context| dit.prepare_cross_kv(context))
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
            // NAG (SW-7522): the text cross-attention guides the generated video tokens; pinned
            // TI2V conditioning frames keep the positive result.
            let pos_kv = match nag {
                Some((negative, config)) => {
                    let (_, _, frames, h, w) = latents0.dims5()?;
                    let (pt, ph, pw) = self.dit_cfg.patch;
                    let pinned = ti2v.map_or(&[][..], |conditioning| &conditioning.pinned);
                    let queries = video_nag_queries((frames / pt, h / ph, w / pw), pt, pinned);
                    let binding = transformer::WanCrossNag::new(
                        ctx_pos.dim(1)?,
                        negative.clone(),
                        &queries,
                        config.clone(),
                    )?;
                    dit.bind_cross_nag(pos_kv, &binding)?
                }
                None => pos_kv,
            };
            let latents = if let Some(phase) = phase {
                if ti2v.is_some() {
                    return Err(CandleError::Unsupported(
                    "wan: curated samplers are not supported with TI2V mask blending; use uni_pc/euler"
                        .into(),
                ));
                }
                let n_train = config::NUM_TRAIN_TIMESTEPS as f64;
                candle_gen::sampler::run_video_flow_sampler(
                    phase,
                    Some(1.0),
                    latents0,
                    cancel,
                    on_progress,
                    |latents, t, ()| -> CResult<Tensor> {
                        let ts = t as f64 * n_train;
                        let v_pos = dit
                            .forward_prepared(latents, ts, &pos_kv, cos, sin)
                            .map_err(|err| map_forward_err(err, cancel))?;
                        let v = match &neg_kv {
                            Some(neg_kv) => {
                                let v_neg = dit
                                    .forward_prepared(latents, ts, neg_kv, cos, sin)
                                    .map_err(|err| map_forward_err(err, cancel))?;
                                candle_gen::gen_core::guidance::cfg(
                                    &candle_gen::CandleLatentOps,
                                    &v_pos,
                                    &v_neg,
                                    guidance as f32,
                                )?
                            }
                            None => v_pos,
                        };
                        check_cancel(cancel)?;
                        Ok(v)
                    },
                )?
            } else {
                // Native FlowScheduler (UniPC default / flow Euler / flow DPM++2M) routed through
                // typed `WanNativeDriver` (`SW-6968`, `PIPE-7`, `PIPE-8`); TI2V mask blend attaches
                // via `StepHooks::on_post_step`.
                let driver = WanNativeDriver::new(
                    "wan_candle_ti2v_5b",
                    knobs.sampler,
                    steps,
                    shift,
                    |latents: &Tensor, step: usize, t: f64| -> CResult<Tensor> {
                        candle_gen::step_cache::begin_step(step, steps);
                        let timestep_tokens = ti2v
                            .map(|conditioning| conditioning.mask_tokens.affine(t, 0.0))
                            .transpose()?;
                        let predict =
                            |cross_kv: &transformer::PreparedWanCrossKv| -> CResult<Tensor> {
                                match &timestep_tokens {
                                    Some(tokens) => dit
                                        .forward_tokens_prepared(
                                            latents, tokens, cross_kv, cos, sin,
                                        )
                                        .map_err(|err| map_forward_err(err, cancel)),
                                    None => dit
                                        .forward_prepared(latents, t, cross_kv, cos, sin)
                                        .map_err(|err| map_forward_err(err, cancel)),
                                }
                            };
                        let v_pos = predict(&pos_kv)?;
                        match &neg_kv {
                            Some(neg_kv) => {
                                let v_neg = predict(neg_kv)?;
                                Ok(candle_gen::gen_core::guidance::cfg(
                                    &candle_gen::CandleLatentOps,
                                    &v_pos,
                                    &v_neg,
                                    guidance as f32,
                                )?)
                            }
                            None => Ok(v_pos),
                        }
                    },
                );
                let mut driver_state = candle_gen::driver::DriverRunState::new();
                let mut ti2v_blend_hook =
                    |_info: &candle_gen::driver::DriverStepInfo, latents: Tensor| {
                        if let Some(conditioning) = ti2v {
                            pipeline::ti2v_blend(&conditioning.clean, &conditioning.mask, &latents)
                                .map_err(|e| candle_gen::gen_core::Error::Msg(e.to_string()))
                        } else {
                            Ok(latents)
                        }
                    };
                let mut hooks = candle_gen::driver::StepHooks::new(on_progress);
                if ti2v.is_some() {
                    hooks.on_post_step = Some(&mut ti2v_blend_hook);
                }
                let out = candle_gen::driver::run_candle_driver_slices(
                    &driver,
                    [candle_gen::driver::SliceSpec::full(steps)],
                    candle_gen::gen_core::BoundaryState::XSigma(latents0),
                    steps,
                    knobs.seed,
                    cancel,
                    None,
                    &mut driver_state,
                    &mut hooks,
                    |_, out, _| Ok(out),
                )
                .inspect_err(|err| {
                    if matches!(err, CandleError::Canceled) {
                        sc20686_observer::observe_cancelled();
                    }
                })?;
                match out {
                    candle_gen::gen_core::BoundaryState::XSigma(t)
                    | candle_gen::gen_core::BoundaryState::CleanEstimate { latent: t, .. }
                    | candle_gen::gen_core::BoundaryState::RouteSpecific { state: t, .. } => t,
                }
            };
            Ok(latents)
        })
    }

    /// The resident render (unchanged residency: `Components` holds UMT5, the DiT and the VAE
    /// co-resident for the whole generation). Encodes once, projects the DiT context, denoises, decodes.
    fn render(
        &self,
        req: &GenerationRequest,
        nag: Option<&gen_core::NagConfig>,
        components: impl FnOnce() -> gen_core::Result<Components>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        let knobs = self.resolve_knobs(req);
        let phase = dense_curated_phase(req, knobs.seed)?;
        let active = phase
            .as_ref()
            .map(|phase| candle_gen::execution::enter_video_phase(phase, &req.cancel, observer))
            .transpose()?;
        let comps = components()?;
        crate::sc20686_observer::observe("process-start", 0, 0, 0);
        let latents = {
            // Text encode (pos + optional neg for CFG), then project to the DiT context once.
            let (_pos_embeds, ctx_pos, ctx_neg, ctx_nag) =
                candle_gen::gen_core::with_prompt_encoding(
                    on_progress,
                    || -> std::result::Result<_, candle_gen::CandleError> {
                        let pos_embeds = self.encode(&comps, &req.prompt)?;
                        crate::sc20686_observer::observe("weights-loaded", 0, 0, 0);
                        let ctx_pos = comps.dit.embed_text(&pos_embeds)?;
                        let ctx_neg = if knobs.guidance > 1.0 {
                            let neg = req.negative_prompt.as_deref().unwrap_or(NEGATIVE_FALLBACK);
                            Some(comps.dit.embed_text(&self.encode(&comps, neg)?)?)
                        } else {
                            None
                        };
                        let raw_nag = nag
                            .map(|config| self.encode(&comps, &config.negative_prompt))
                            .transpose()?;
                        let ctx_nag = embed_nag(&comps.dit, raw_nag.as_ref(), nag)?;
                        Ok((pos_embeds, ctx_pos, ctx_neg, ctx_nag))
                    },
                )?;
            let (t_lat, h_lat, w_lat, cos, sin) = self.geometry(req, knobs.frames)?;
            let noise =
                pipeline::create_noise(knobs.seed, Z_DIM, t_lat, h_lat, w_lat, &self.device)?;
            let (latents0, ti2v) =
                self.prepare_ti2v(req, &comps.vae, &noise, t_lat, h_lat, w_lat)?;
            crate::sc20686_observer::observe("prefill-peak", 0, 0, 0);

            self.denoise(
                &comps.dit,
                &ctx_pos,
                ctx_neg.as_ref(),
                ctx_nag.as_ref(),
                knobs.guidance,
                &cos,
                &sin,
                latents0,
                ti2v.as_ref(),
                &knobs,
                req,
                phase.as_ref(),
                on_progress,
            )?
        };
        if let Some(active) = active {
            active.finish()?;
        }
        crate::sc20686_observer::observe("decode-steady", 0, 0, 0);

        on_progress(Progress::Decoding);
        // Memory-bounded z48 vae22 decode (sc-7111): the per-frame streaming `decode` already bounds
        // the temporal axis; `decode_budgeted` adds budgeted **spatial** tiling so a single high-res
        // frame can't spike VRAM, and returns a catchable error rather than OOM-ing when over budget.
        let decode_cap = memory_strategy::selected_decode_cap(req)?;
        let decoded = comps.vae.decode_budgeted_with_cancel_and_tile_cap(
            &latents,
            &req.cancel,
            decode_cap,
        )?;
        let images = pipeline::frames_to_images(&decoded)?;
        crate::sc20686_observer::observe("post-run-release", 0, 0, 0);
        Ok((images, knobs.fps))
    }

    /// The **sequential-offload** render (sc-12757, epic 12732) — the staged twin of
    /// [`render`](Self::render) that keeps only **one** heavy component GPU-resident at a time, so the
    /// bf16 UMT5 encoder (~11 GB, dead weight after the encode) is off-GPU for the entire denoise and the
    /// DiT is freed before the VAE loads. sc-12757 measured the residual sequential peak at the UMT5
    /// **ENCODE-stage transient** (the f32 encoder's ~24 GB, in stage 1 before the drop — NOT the denoise
    /// or decode), so sc-12778 runs the encoder in bf16 to halve that transient (~12 GB), landing the 5B
    /// sequential peak under the epic's 16 GB target. The 5B is a single dense DiT (no MoE / expert swap),
    /// so the stages are linear:
    ///
    /// 1. **TE off-GPU during denoise.** Load UMT5, encode the pos (+ neg when CFG) **raw** `[1,512,4096]`
    ///    context, then DROP the ~11 GB bf16 encoder — only the small raw context tensors survive.
    /// 2. **DiT only for the denoise.** Load the DiT, project the raw context through its own
    ///    `embed_text`, run the full denoise, then DROP the DiT before the VAE materializes.
    /// 3. **VAE decode.** Load the VAE and `decode_budgeted`.
    ///
    /// Parity: the DiT `embed_text` projection is DiT-entangled, so it must happen after the DiT loads —
    /// the raw UMT5 context stays resident across the TE drop. The denoise runs the identical
    /// [`denoise`](Self::denoise) helper as the resident path, so the residency change is numerics-only.
    /// Each heavy component is a local bound to its own scope (driven through
    /// [`run_three_stage_sequential`]), so
    /// Rust's scope drop frees it before the next loads; a `device.synchronize()` at each boundary drains
    /// the async encode/denoise kernels before the freed pool is reused (the sc-12195 eviction race).
    fn render_sequential(
        &self,
        req: &GenerationRequest,
        nag: Option<&gen_core::NagConfig>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        let knobs = self.resolve_knobs(req);
        let cancel = &req.cancel;
        check_cancel(cancel)?;
        let mut active_observer = observer;

        // The tiny tokenizer is cheap and stays resident across the whole render; the heavy bf16 UMT5
        // encoder (~11 GB, sc-12778) is dropped right after encoding.
        let tok = text_encode::build_umt5_tokenizer(&self.root, &self.te_cfg, "wan")?;
        let prepare_inputs = || -> CResult<_> {
            let (t_lat, h_lat, w_lat, cos, sin) = self.geometry(req, knobs.frames)?;
            let noise =
                pipeline::create_noise(knobs.seed, Z_DIM, t_lat, h_lat, w_lat, &self.device)?;
            // TI2V has an extra staged VAE-encode phase before the DiT. The clean/mask tensors survive
            // that VAE drop; the decode-only VAE is loaded again after denoise.
            let (latents0, ti2v) = if req.conditioning.is_empty() {
                (noise, None)
            } else {
                let vae = self.load_vae_with_encoder()?;
                let prepared = self.prepare_ti2v(req, &vae, &noise, t_lat, h_lat, w_lat)?;
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )?;
                drop(vae);
                prepared
            };

            Ok((cos, sin, latents0, ti2v))
        };
        let phase = dense_curated_phase(req, knobs.seed)?;
        // Native mask conditioning needs its VAE before the text encoder loads. A
        // curated T2V run creates its request-local RoPE and noise inside stage 2.
        let native_inputs = if phase.is_none() {
            Some(prepare_inputs()?)
        } else {
            None
        };

        // The cross-stage tensors that must survive a component drop: the raw UMT5 context (stage 1 →
        // stage 2) and the denoised latents (seeded here, denoised in stage 2, decoded in stage 3).
        let mut state = SeqState {
            pos: None,
            neg: None,
            nag: None,
            latents: None,
            active: None,
            on_progress: &mut *on_progress,
        };

        run_three_stage_sequential(
            &mut state,
            // ── Stage 1: load UMT5 → raw pos/neg context. DROP the ~11 GB bf16 encoder at the brace. ──
            |st| {
                check_cancel(cancel)?;
                (st.on_progress)(Progress::Loading(LoadPhase::TextEncoder));
                self.load_te()
            },
            |te, st| {
                candle_gen::gen_core::with_prompt_encoding(st.on_progress, || {
                    st.pos = Some(self.encode_raw(&tok, te, &req.prompt)?);
                    st.neg = if knobs.guidance > 1.0 {
                        let neg_prompt =
                            req.negative_prompt.as_deref().unwrap_or(NEGATIVE_FALLBACK);
                        Some(self.encode_raw(&tok, te, neg_prompt)?)
                    } else {
                        None
                    };
                    st.nag = nag
                        .map(|config| self.encode_raw(&tok, te, &config.negative_prompt))
                        .transpose()?;
                    Ok::<_, CandleError>(())
                })?;
                Ok(())
            },
            // ── Stage 2: load the DiT → project + denoise. DROP the DiT before the VAE loads. ──
            |st| {
                check_cancel(cancel)?;
                st.active = phase
                    .as_ref()
                    .map(|phase| {
                        candle_gen::execution::enter_video_phase(
                            phase,
                            cancel,
                            active_observer.take(),
                        )
                    })
                    .transpose()?;
                (st.on_progress)(Progress::Loading(LoadPhase::Renderer));
                let block_window = i2v_memory_strategy::selected_transformer_window(req)?;
                self.build_dit_with_memory(block_window, cancel)
            },
            |dit, st| {
                let pos = st.pos.take().expect("pos context encoded in stage 1");
                let ctx_pos = dit.embed_text(&pos)?;
                let ctx_neg = match st.neg.take() {
                    Some(neg) => Some(dit.embed_text(&neg)?),
                    None => None,
                };
                let ctx_nag = embed_nag(dit, st.nag.take().as_ref(), nag)?;
                let (cos, sin, latents0, ti2v) = match native_inputs {
                    Some(inputs) => inputs,
                    None => prepare_inputs()?,
                };
                let latents = self.denoise(
                    dit,
                    &ctx_pos,
                    ctx_neg.as_ref(),
                    ctx_nag.as_ref(),
                    knobs.guidance,
                    &cos,
                    &sin,
                    latents0,
                    ti2v.as_ref(),
                    &knobs,
                    req,
                    phase.as_ref(),
                    st.on_progress,
                )?;
                st.latents = Some(latents);
                Ok(())
            },
            // ── Stage 3: load the VAE → decode. ──
            |st| {
                if let Some(active) = st.active.take() {
                    active.finish()?;
                }
                check_cancel(cancel)?;
                (st.on_progress)(Progress::Loading(LoadPhase::Renderer));
                self.load_vae()
            },
            |vae, st| {
                (st.on_progress)(Progress::Decoding);
                let latents = st.latents.as_ref().expect("latents denoised in stage 2");
                let decode_cap = memory_strategy::selected_decode_cap(req)?;
                let decoded =
                    vae.decode_budgeted_with_cancel_and_tile_cap(latents, cancel, decode_cap)?;
                let images = pipeline::frames_to_images(&decoded)?;
                Ok((images, knobs.fps))
            },
            // sc-12195 boundary sync: drain kernels before the used component's pool is reused.
            || {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
            },
        )
    }
}

/// Resolved per-request render knobs (steps/guidance/shift/…), produced by
/// [`Pipeline::resolve_knobs`] and consumed identically by the resident and sequential render paths so
/// the residency change stays numerics-preserving (sc-12757).
struct RenderKnobs {
    steps: usize,
    frames: u32,
    fps: u32,
    guidance: f64,
    seed: u64,
    sampler: Sampler,
    shift: f64,
}

impl RenderKnobs {
    fn resolve(req: &GenerationRequest, seed: u64) -> Self {
        RenderKnobs {
            steps: req
                .steps
                .map(|s| s as usize)
                .unwrap_or(DEFAULT_STEPS as usize),
            frames: resolved_frames(req),
            fps: req.fps.unwrap_or(DEFAULT_FPS),
            guidance: req.guidance.unwrap_or(DEFAULT_GUIDANCE) as f64,
            seed,
            sampler: Sampler::parse(req.sampler.as_deref()),
            shift: flow_shift(req.scheduler_shift),
        }
    }
}

/// The mutable render state threaded through [`run_three_stage_sequential`] (sc-12757): the
/// cross-stage tensors
/// that must outlive a component drop (the raw UMT5 context; the latents seeded → denoised → decoded)
/// plus the progress sink. Held so exclusive access moves between the load/use closures via the
/// `&mut SeqState` param rather than being captured by each closure — the borrow-checker-clean way to
/// let the `FnOnce` stages share state without a `RefCell` (mirrors `wan14b`'s `SwapState`).
struct SeqState<'a, 'o> {
    /// Raw UMT5 positive context, encoded in stage 1 (TE resident), projected + consumed in stage 2
    /// (DiT resident) — survives the TE drop.
    pos: Option<Tensor>,
    /// Raw UMT5 negative context (CFG only, else `None`), same lifetime as [`Self::pos`].
    neg: Option<Tensor>,
    /// Raw UMT5 context of the NAG negative prompt (NAG only), same lifetime as [`Self::pos`].
    nag: Option<Tensor>,
    /// Working latents: seeded before staging, denoised in stage 2 (survives the TE drop), decoded in
    /// stage 3 (survives the DiT drop).
    latents: Option<Tensor>,
    /// The staged DiT is dropped and synchronized before stage 3 closes this scope.
    active: Option<candle_gen::execution::ActiveVideoDenoiseObserver<'o>>,
    on_progress: &'a mut dyn FnMut(Progress),
}

pub struct WanGenerator {
    load_binding: gen_core::RenderLoadBinding,
    descriptor: ModelDescriptor,
    memory_strategy: Option<gen_core::MemoryProviderContract>,
    memory_tier: Option<gen_core::MemoryNumericTier>,
    i2v_memory: Option<i2v_memory_strategy::PreparedWanI2vMemory>,
    root: PathBuf,
    device: Device,
    dit_source: DitSource,
    /// LoRA/LoKr adapters applied to the DiT at first load (sc-10095) — folded (dense) or additive
    /// (packed q4/q8 tier).
    adapters: Vec<AdapterSpec>,
    /// Video component-residency policy (epic 12732, sc-12757), copied from `LoadSpec` at load.
    /// [`OffloadPolicy::Resident`] keeps the cached
    /// [`Components`] warm; [`OffloadPolicy::Sequential`] drives the staged
    /// [`Pipeline::render_sequential`] (TE-offload + DiT-drop-before-VAE), bounding the denoise peak by
    /// keeping the ~11 GB bf16 UMT5 encoder (sc-12778) off-GPU. The resident [`components`](Self::components) cache
    /// stays untouched under `Sequential` — the staged path never populates it.
    offload: OffloadPolicy,
    /// Serializes complete requests so a staged request can synchronize and release a prior warm
    /// resident cache without racing another request that holds cloned component `Arc`s.
    lifecycle: Mutex<()>,
    components: Mutex<Option<Components>>,
    /// The generator's end of the GGUF facts seam (sc-11045 fix round, BLOCKER 1): a clone travels
    /// into every [`Pipeline`] this generator builds, and the GGUF DiT load publishes into it. Read
    /// back through [`gen_core::Generator::checkpoint_weight_facts`].
    checkpoint_facts: gen_core::CheckpointFactsSink,
}

fn run_serialized_request<T>(
    lifecycle: &Mutex<()>,
    run: impl FnOnce() -> gen_core::Result<T>,
) -> gen_core::Result<T> {
    let _lifecycle = candle_gen::lock_recover(lifecycle);
    run()
}

fn release_warm_cache_for_staged<T>(
    cache: &Mutex<Option<T>>,
    synchronize: impl FnOnce() -> CResult<()>,
) -> CResult<bool> {
    let mut cached = candle_gen::lock_recover(cache);
    if cached.is_none() {
        return Ok(false);
    }
    // A completed resident request may still have queued kernels referencing the cached weights.
    // Fence first; on a fence failure retain the cache and fail closed rather than releasing live
    // allocations. The caller's lifecycle lock proves no concurrent request holds another clone.
    synchronize()?;
    drop(cached.take());
    Ok(true)
}

fn load_or_replace_cached_variant<T: Clone>(
    cache: &Mutex<Option<T>>,
    needs_replacement: impl FnOnce(&T) -> bool,
    synchronize: impl FnOnce() -> CResult<()>,
    load: impl FnOnce() -> CResult<T>,
) -> CResult<T> {
    let mut cached = candle_gen::lock_recover(cache);
    if cached.as_ref().is_some_and(needs_replacement) {
        // A completed request may still have queued kernels referencing the old VAE variant. Fence
        // before releasing it; on failure retain the live cache and fail closed.
        synchronize()?;
        drop(cached.take());
    }
    if cached.is_none() {
        *cached = Some(load()?);
    }
    Ok(cached.as_ref().expect("component cache populated").clone())
}

impl WanGenerator {
    fn generate_with_observer(
        &self,
        req: &GenerationRequest,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.validate(req)?;
        if let Some(prepared) = &self.i2v_memory {
            i2v_memory_strategy::validate_active_request(prepared, req)?;
        }
        let nag = self.descriptor.capabilities.resolve_nag(req)?;
        run_serialized_request(&self.lifecycle, || {
            let frames = resolved_frames(req);
            let (latent_frames, latent_height, latent_width) =
                pipeline::latent_dims(frames, req.width, req.height);
            let _campaign = crate::sc20686_observer::activate_requested(
                &self.root,
                &req.cancel,
                MODEL_ID,
                1,
                frames,
                req.width,
                req.height,
                latent_frames as u32,
                latent_height as u32,
                latent_width as u32,
                &req.prompt,
                req.guidance,
                0,
            )
            .map_err(|error| gen_core::Error::Msg(format!("campaign activation: {error}")))?;
            let pipe = self.pipeline();
            // Sequential offload (sc-12757): stage load→use→drop each heavy component so the
            // denoise peak is the DiT alone. A request-selected staged transition must first evict a
            // cache warmed by an earlier Resident request; otherwise it would load TE/DiT/VAE beside
            // the still-resident aggregate and invalidate the published phase envelope.
            let effective_offload = self.request_offload(req);
            candle_gen::execution::policy(
                "wan_offload",
                serde_json::json!(format!("{effective_offload:?}")),
            );
            let (frames, fps) = match effective_offload {
                OffloadPolicy::Sequential => {
                    release_warm_cache_for_staged(&self.components, || {
                        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                        )
                    })?;
                    pipe.render_sequential(req, nag, observer, on_progress)?
                }
                OffloadPolicy::Resident => pipe.render(
                    req,
                    nag,
                    || self.components(&pipe, needs_ti2v_encoder(req)),
                    observer,
                    on_progress,
                )?,
            };
            Ok(GenerationOutput::Video {
                frames,
                fps,
                audio: None,
            })
        })
    }

    fn pipeline(&self) -> Pipeline {
        Pipeline::load(
            &self.root,
            &self.device,
            self.adapters.clone(),
            self.dit_source.clone(),
            self.checkpoint_facts.clone(),
        )
    }

    fn components(&self, pipe: &Pipeline, with_vae_encoder: bool) -> gen_core::Result<Components> {
        Ok(load_or_replace_cached_variant(
            &self.components,
            |components| components.vae_has_encoder != with_vae_encoder,
            || {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
            },
            || pipe.load_components(with_vae_encoder),
        )?)
    }

    fn request_offload(&self, req: &GenerationRequest) -> OffloadPolicy {
        i2v_memory_strategy::selected_offload_policy(self.offload, self.i2v_memory.is_some(), req)
    }
}

/// Denoise steps a TI2V-5B request executes.
fn ti2v_steps(req: &GenerationRequest) -> u32 {
    req.steps.unwrap_or(DEFAULT_STEPS)
}

/// The clip length a TI2V-5B request renders: its `frames`, or the route default when unset. The
/// render, the keyframe bounds check and the NAG workspace price all read this one value.
fn resolved_frames(req: &GenerationRequest) -> u32 {
    req.frames.unwrap_or(DEFAULT_FRAMES)
}

/// Extra live bytes an active NAG request adds to a TI2V-5B render (SW-7522), priced at the
/// geometry the render runs: the validated canvas (exact, on the [`SIZE_MULTIPLE`] lattice) and the
/// clip [`resolved_frames`] gives, so an omitted `frames` is priced at the route default rather than
/// refused. `Ok(None)` without active NAG; a request the route refuses returns the route's error
/// instead of a price for a geometry that never runs.
fn ti2v_nag_workspace_bytes(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<Option<u64>> {
    if descriptor.capabilities.resolve_nag(req)?.is_none() {
        return Ok(None);
    }
    validate_dense_request(descriptor, req)?;
    gen_core::nag_request_workspace_bytes(
        &descriptor.capabilities,
        req,
        gen_core::NagRequestShape::of(req).with_frames(resolved_frames(req)),
    )
}

fn needs_ti2v_encoder(req: &GenerationRequest) -> bool {
    req.conditioning.iter().any(|conditioning| {
        matches!(
            conditioning,
            Conditioning::Reference { .. } | Conditioning::Keyframe { .. }
        )
    })
}

pub(crate) fn capture_wan_execution<G: Generator + ?Sized>(
    generator: &G,
    req: &GenerationRequest,
    on_progress: &mut dyn FnMut(Progress),
    loaded_adapter_count: usize,
) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
    candle_gen::execution::capture_with(generator, req, on_progress, || {
        // Dense folds and packed residual installs do not retain a byte-bound applied stack.
        record_wan_adapters(loaded_adapter_count);
    })
}

fn record_wan_adapters(count: usize) {
    candle_gen::execution::unobserved_adapters(count, "candle-gen-wan/src/lib.rs or wan14b.rs");
}

fn validate_dense_request(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    descriptor.capabilities.validate_request(MODEL_ID, req)?;
    descriptor.capabilities.resolve_nag(req)?;
    if req.prompt.trim().is_empty() {
        return Err(gen_core::Error::Msg("wan: prompt must not be empty".into()));
    }
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg("wan: steps must be >= 1".into()));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "wan: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    // sc-12308: the 5B carries an area budget too (upstream `ti2v-5B` supports only `1280*704` /
    // `704*1280`), but this lane checked only the per-edge range and the multiple — so a
    // grid-aligned 1280×1280 validated and ran to an opaque OOM, exactly the sc-9028 hole the
    // 14B lane already closed. mlx's 5B did cap (it silently refit instead); rejecting here is
    // what makes the two backends agree on one geometry per request.
    let area = req.width as usize * req.height as usize;
    if area > MAX_AREA_5B {
        return Err(gen_core::Error::Msg(format!(
            "wan: width×height ({}×{} = {area} px) exceeds the max area {MAX_AREA_5B} px \
                 (1280×704); reduce the resolution",
            req.width, req.height
        )));
    }
    if let Some(f) = req.frames {
        if f == 0 || f % 4 != 1 {
            return Err(gen_core::Error::Msg(format!(
                "wan: frames must satisfy frames % 4 == 1 (got {f})"
            )));
        }
        if f as usize > MAX_WAN_FRAMES {
            return Err(gen_core::Error::Msg(format!(
                "wan: frames {f} exceeds the maximum {MAX_WAN_FRAMES}"
            )));
        }
    }
    let reference_count = req
        .conditioning
        .iter()
        .filter(|c| matches!(c, Conditioning::Reference { .. }))
        .count();
    let check_strength = |label: &str, strength: f32| -> gen_core::Result<()> {
        if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
            return Err(gen_core::Error::Msg(format!(
                "wan: {label} strength must be finite and in [0,1] (got {strength})"
            )));
        }
        Ok(())
    };
    if let Some(strength) = req.strength {
        check_strength("image", strength)?;
    }
    for conditioning in &req.conditioning {
        match conditioning {
            Conditioning::Reference {
                strength: Some(strength),
                ..
            } => check_strength("Reference", *strength)?,
            Conditioning::Keyframe { strength, .. } => check_strength("Keyframe", *strength)?,
            _ => {}
        }
    }
    let image_conditioned = reference_count > 0 || !req.keyframes().is_empty();
    if reference_count > 1 {
        return Err(gen_core::Error::Msg(
            "wan: TI2V accepts at most one Reference image".into(),
        ));
    }
    if reference_count > 0 && !req.keyframes().is_empty() {
        return Err(gen_core::Error::Msg(
            "wan: Reference and Keyframe conditioning cannot be combined; express the first \
                 frame as Keyframe frame_idx=0"
                .into(),
        ));
    }
    if !req.keyframes().is_empty() {
        let frames = resolved_frames(req) as usize;
        let t_lat = (frames - 1) / config::VAE_STRIDE_TEMPORAL as usize + 1;
        for keyframe in req.keyframes() {
            let index = if keyframe.frame_idx < 0 {
                t_lat as i32 + keyframe.frame_idx
            } else {
                keyframe.frame_idx
            };
            if index < 0 || index as usize >= t_lat {
                return Err(gen_core::Error::Msg(format!(
                    "wan: keyframe latent frame index {} out of bounds for {t_lat} latent frames",
                    keyframe.frame_idx
                )));
            }
        }
    }
    if image_conditioned && curated_solver(req.sampler.as_deref()).is_some() {
        return Err(gen_core::Error::Unsupported(
            "wan: curated samplers are not supported with TI2V mask blending; use uni_pc/euler"
                .into(),
        ));
    }
    if image_conditioned
        && req
            .extensions
            .wan
            .as_ref()
            .and_then(|w| w.trim_first_frames)
            .unwrap_or(0)
            > 0
    {
        return Err(gen_core::Error::Msg(
            "wan: trim_first_frames is not supported with Reference/Keyframe conditioning".into(),
        ));
    }
    Ok(())
}

impl Generator for WanGenerator {
    fn video_load_binding(&self) -> Option<&gen_core::RenderLoadBinding> {
        self.dit_source
            .gguf_path()
            .is_none()
            .then_some(&self.load_binding)
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    /// The three correlated facts about the GGUF DiT this generator loaded (sc-11045 fix round,
    /// BLOCKER 1): what the container stores (`gguf-container-v1`), that ggml blocks execute in
    /// their stored packing on every host, and the measured receipt — published by the GGUF DiT
    /// load (`gguf::load_wan_dit_gguf_publishing`). `None` on the snapshot
    /// (dense/packed-tier) routes, which compile no plan, and before the lazy DiT has loaded.
    fn checkpoint_weight_facts(&self) -> Option<gen_core::CheckpointWeightFacts> {
        self.checkpoint_facts.facts()
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_dense_request(&self.descriptor, req)
    }

    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        ti2v_nag_workspace_bytes(&self.descriptor, req)
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let (out, step_cache) = candle_gen::step_cache::with_step_cache(req.step_cache, || {
            self.generate_with_observer(req, None, on_progress)
        });
        let mut report = gen_core::GenerationReport::from_output(out?);
        report.step_cache = step_cache;
        report.nag = nag_execution_report(&self.descriptor, req, ti2v_steps(req))?;
        Ok(report)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, on_progress)
    }

    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        candle_gen::execution::capture_generation(self.descriptor(), req, on_progress, |progress| {
            record_wan_adapters(self.adapters.len());
            let (out, step_cache) = candle_gen::step_cache::with_step_cache(req.step_cache, || {
                self.generate_with_observer(req, observer, progress)
            });
            let mut report = gen_core::GenerationReport::from_output(out?);
            report.step_cache = step_cache;
            report.nag = nag_execution_report(&self.descriptor, req, ti2v_steps(req))?;
            Ok(report)
        })
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        candle_gen::step_cache::with_step_cache(req.step_cache, || {
            self.generate_with_observer(req, None, on_progress)
        })
        .0
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.i2v_memory
            .as_ref()
            .map(|prepared| &prepared.contract)
            .or(self.memory_strategy.as_ref())
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        if let Some(prepared) = &self.i2v_memory {
            return i2v_memory_strategy::safety_check(prepared, context);
        }
        let (Some(contract), Some(tier)) = (self.memory_strategy.as_ref(), self.memory_tier) else {
            return if context.selection.strategy == gen_core::MemoryStrategy::Resident {
                gen_core::MemorySafetyDecision::Accept
            } else {
                gen_core::MemorySafetyDecision::Reject {
                    reason: format!(
                        "{MODEL_ID} loaded route has no calibrated memory-strategy contract"
                    ),
                }
            };
        };
        memory_strategy::safety_check(contract, tier, context)
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        if let Some(prepared) = &self.i2v_memory {
            return i2v_memory_strategy::prepare_execution(prepared, self.device.clone(), context);
        }
        let (Some(contract), Some(tier)) = (self.memory_strategy.as_ref(), self.memory_tier) else {
            return Ok(None);
        };
        memory_strategy::prepare_execution(contract, tier, self.device.clone(), context)
    }
}

/// Primary typed route declaration for Candle Wan2.2 TI2V-5B (`REG-1`, `AP5`).
pub(crate) fn route_ti2v() -> gen_core::RouteRecord {
    let bindings = gen_core::RouteBindings::generator(descriptor, load)
        .with_video_plan(gen_core::VideoPlanRegistration {
            provider_id: MODEL_ID,
            compile: dense_video_layout,
        })
        .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
        .with_memory_runtime_facts(memory_strategy::ti2v_runtime_facts);

    gen_core::RouteRecord {
        route_id: MODEL_ID,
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
                kinds: vec![ConditioningKind::Reference, ConditioningKind::Keyframe],
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: vec![
                    "uni_pc",
                    "euler",
                    "dpmpp_2m",
                    "euler_ancestral",
                    "heun",
                    "dpmpp_sde",
                    "ddim",
                    "unipc",
                    "dpmpp2m",
                ],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("wan2_2_ti2v_5b_dit")
                    .with_nag(ti2v_nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("wan_z48_vae"),
                output_latent_space: Some(&candle_gen::gen_core::WAN_Z48_LATENT_SPACE),
                tiling_law: Some(&candle_gen::gen_core::WAN_VAE22_TILING_LAW),
                ..Default::default()
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::ForwardResidual,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "wan-ti2v-candle",
                "transformer",
                gen_core::adapter_routing::families::wan_diffusers_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["umt5_xxl"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["wan2_2_ti2v_5b_dit"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["wan_z48_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                plan: Some(crate::weight_plan::wan_ti2v_5b_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(memory_strategy::ti2v_memory_contract_spec()),
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: MIN_SIZE,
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
            steps: Some(DEFAULT_STEPS),
            guidance: Some(DEFAULT_GUIDANCE),
            sampler: Some("uni_pc"),
            shift: Some(5.0),
            dimensions: Some((1280, 704)),
            ..Default::default()
        },
        bindings,
    }
}

/// Wan2.2 TI2V-5B descriptor — computed from `route_ti2v`.
pub fn descriptor() -> ModelDescriptor {
    route_ti2v().compute_descriptor()
}

/// Construct a lazy candle Wan generator. `spec.weights` must be a [`WeightsSource::Dir`] pointing at
/// a `Wan-AI/Wan2.2-TI2V-5B-Diffusers` dense snapshot OR a pre-quantized MLX tier
/// (`SceneWorks/wan2.2-ti2v-5b-mlx` q4/q8) — the packed-detect loaders (sc-10025) read whichever the
/// dir holds. `spec.quantize` is a no-op: the tier is already packed (or dense), never requantized at
/// load. **LoRA/LoKr adapters** apply at first `generate` (sc-10095: folded on a dense tier, additive on
/// a packed one); control / VACE / IP-adapter overlays are still rejected (not wired).
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    Ok(Box::new(build_generator(spec)?))
}

/// The concrete constructor behind [`load`] — validates the spec surface and resolves the residency
/// policy, returning the concrete [`WanGenerator`] so the offload-policy wiring is unit-testable without
/// a `dyn Generator` downcast (sc-12757, mirroring the A14B's `build_generator`).
fn build_generator(spec: &LoadSpec) -> gen_core::Result<WanGenerator> {
    build_generator_with_source(spec, DitSource::from_environment())
}

fn build_generator_with_source(
    spec: &LoadSpec,
    dit_source: DitSource,
) -> gen_core::Result<WanGenerator> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(
                "wan expects a snapshot directory (text_encoder/ transformer/ vae/ tokenizer/), \
                 not a single .safetensors file"
                    .into(),
            ));
        }
    };
    // Adapters are applied at first load (sc-10095): the packed-vs-dense branch lives in
    // `Pipeline::build_dit`. No `spec.quantize` reject (sc-10025): the quant matrix is packed-tier, not
    // on-the-fly — a q4/q8 tier is pre-quantized (the packed-detect loaders read its `.scales`), a dense
    // tier loads dense, so `spec.quantize` is a no-op tier-select marker resolved worker-side (ltx sc-9417).
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle wan does not support ControlNet / VACE / IP-Adapter load overlays".into(),
        ));
    }
    #[cfg(any(feature = "cuda", test))]
    let (memory_strategy, memory_tier) =
        match memory_strategy::contract_for_loaded(spec, &dit_source)? {
            Some((contract, tier)) => (Some(contract), Some(tier)),
            None => (None, None),
        };
    // The contract declares CandleCuda realization and must not leak from a CPU/Metal-loaded
    // generator merely because the provider crate is part of that platform's catalog.
    #[cfg(not(any(feature = "cuda", test)))]
    let (memory_strategy, memory_tier) = (None, None);
    let i2v_memory = if spec.resolved_route.as_deref() == Some(MODEL_ID)
        && spec.prepared_file_pins().is_prepared()
    {
        Some(i2v_memory_strategy::prepare(spec, MODEL_ID)?)
    } else {
        None
    };
    let device = candle_gen::default_device()?;
    // Video retains the explicit load-time policy contract (sc-12757).
    let offload = spec.offload_policy;
    Ok(WanGenerator {
        load_binding: gen_core::RenderLoadBinding::from_video_spec(spec),
        descriptor: descriptor(),
        memory_strategy,
        memory_tier,
        i2v_memory,
        root,
        device,
        dit_source,
        adapters: spec.adapters.clone(),
        offload,
        lifecycle: Mutex::new(()),
        components: Mutex::new(None),
        checkpoint_facts: gen_core::CheckpointFactsSink::new(),
    })
}

/// Add all Candle Wan generators and trainers to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    #[cfg_attr(not(any(feature = "cuda", test)), allow(unused_mut))]
    let mut ti2v = route_ti2v();
    let mut t2v_14b = wan14b::route_t2v_14b();
    t2v_14b.structure.weight_plan.plan = Some(crate::weight_plan::wan_14b_moe_weight_plan(
        "wan2_2_t2v_14b_candle",
    ));
    let mut i2v_14b = wan14b::route_i2v_14b();
    i2v_14b.structure.weight_plan.plan = Some(crate::weight_plan::wan_14b_moe_weight_plan(
        "wan2_2_i2v_14b_candle",
    ));
    let mut vace = model_vace::route();
    vace.structure.weight_plan.plan = Some(crate::weight_plan::wan_vace_weight_plan());
    let mut vace_fun = model_vace_fun::route();
    vace_fun.structure.weight_plan.plan = Some(crate::weight_plan::wan_vace_fun_weight_plan());
    #[cfg(any(feature = "cuda", test))]
    {
        ti2v.bindings = ti2v
            .bindings
            .with_memory_registration(memory_strategy::MEMORY_REGISTRATION)
            .with_memory_execution_registration(memory_strategy::memory_execution());
        t2v_14b.bindings = t2v_14b
            .bindings
            .with_memory_registration(i2v_memory_strategy::t2v_14b::MEMORY_REGISTRATION)
            .with_memory_execution_registration(i2v_memory_strategy::t2v_14b::memory_execution());
        i2v_14b.bindings = i2v_14b
            .bindings
            .with_memory_registration(i2v_memory_strategy::i2v_14b::MEMORY_REGISTRATION)
            .with_memory_execution_registration(i2v_memory_strategy::i2v_14b::memory_execution());
        vace_fun.bindings = vace_fun
            .bindings
            .with_memory_registration(i2v_memory_strategy::vace_fun::MEMORY_REGISTRATION)
            .with_memory_execution_registration(i2v_memory_strategy::vace_fun::memory_execution());
    }
    registry
        .register_route(ti2v)
        .register_route(t2v_14b)
        .register_route(i2v_14b)
        .register_route(vace)
        .register_route(vace_fun)
        // The Wan 2.2 ComfyUI expert pair (epic 20398, sc-20644). Registering it is what makes
        // `ProviderRegistry::checkpoint_adapters` — and therefore SceneWorks'
        // `inference_runtime::checkpoint_adapter("wan-video")` — actually resolve; the portable
        // const alone is inert metadata that nothing can reach (review major 6).
        //
        // ONE binding, onto the T2V provider. `ImportedModelOperation` has no video vocabulary —
        // T2V and I2V are the same `Generate` operation distinguished by an `i2v` flag on the
        // loader, not by the operation enum — so a second binding for this (backend, source) is not
        // expressible, and registering I2V as `Edit` would be a lie about what the enum means. The
        // SceneWorks lane refuses an I2V expert pair by name for exactly this reason.
        //
        // `required_components` is `None`: `load_from_comfyui_experts` takes the UMT5 encoder, the
        // VAE and the tokenizer from a resident snapshot tier that the CALLER resolves, not from
        // caller-staged `LoadSpec` components.
        .register_checkpoint_adapter(candle_gen::gen_core::CheckpointAdapterRegistration {
            backend_bindings: &[candle_gen::gen_core::CheckpointBackendBindingRegistration {
                backend: candle_gen::gen_core::CheckpointBackend::Candle,
                source: candle_gen::gen_core::ImportedModelSource::ComfyUiTree,
                operation: candle_gen::gen_core::ImportedModelOperation::Generate,
                provider_id: config::MODEL_ID_T2V_14B,
                required_components: None,
                // `load_from_comfyui_experts` has no adapter seam, so the imported route must not
                // advertise the provider's LoRA/LoKr flags.
                inherit_adapters: false,
            }],
            ..candle_gen::gen_core::WAN_CHECKPOINT_ADAPTER
        })
        .register_trainer(training::TRAINER_REGISTRATION)
        .register_trainer(training::I2V_14B_TRAINER_REGISTRATION)
        .register_trainer(training::TI2V_5B_TRAINER_REGISTRATION)
}

/// Register Wan's CUDA memory contract surfaces without requiring `--features cuda`, used by
/// hosted hardware-free CUDA capability export (`SW-6980`, `REG-3`).
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(memory_strategy::MEMORY_REGISTRATION)
        .register_memory_execution(memory_strategy::memory_execution())
        .register_memory_strategy(i2v_memory_strategy::t2v_14b::MEMORY_REGISTRATION)
        .register_memory_execution(i2v_memory_strategy::t2v_14b::memory_execution())
        .register_memory_strategy(i2v_memory_strategy::i2v_14b::MEMORY_REGISTRATION)
        .register_memory_execution(i2v_memory_strategy::i2v_14b::memory_execution())
        .register_memory_strategy(i2v_memory_strategy::vace_fun::MEMORY_REGISTRATION)
        .register_memory_execution(i2v_memory_strategy::vace_fun::memory_execution())
}

/// Build the complete explicit Candle Wan provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

/// Resolve the concrete Candle Wan VAE geometry used by a registered generator id.
pub fn vae_tiling(provider_id: &str) -> Option<candle_gen::gen_core::tiling::VaeTiling> {
    ti2v_vae_tiling(provider_id)
        .or_else(|| wan14b::vae_tiling(provider_id))
        .or_else(|| model_vace::vae_tiling(provider_id))
        .or_else(|| model_vace_fun::vae_tiling(provider_id))
}

/// Conservative single-pass Wan VAE decode working-set peak for a concrete Candle VAE geometry.
pub fn conservative_video_decode_peak_bytes_for_vae(
    vae: candle_gen::gen_core::tiling::VaeTiling,
    width: u32,
    height: u32,
    frames: u32,
) -> Option<u64> {
    if vae == wan14b::ProviderVae::VAE_TILING {
        vae16::conservative_video_decode_peak_bytes(width, height, frames)
    } else if vae == Ti2vProviderVae::VAE_TILING {
        vae::conservative_video_decode_peak_bytes(width, height, frames)
    } else {
        None
    }
}

/// Resolve the provider-owned conservative VAE decode working-set peak for a Wan generator id.
pub fn conservative_video_decode_memory_profile(
    provider_id: &str,
    width: u32,
    height: u32,
    frames: u32,
) -> Option<candle_gen::VideoDecodeMemoryProfile> {
    candle_gen::VideoDecodeMemoryProfile::new(
        conservative_video_decode_peak_bytes_for_vae(
            vae_tiling(provider_id)?,
            width,
            height,
            frames,
        )?,
        0,
    )
}

#[cfg(test)]
mod explicit_registry_tests {
    /// sc-20644 review major 6 — the Wan checkpoint adapter is REACHABLE from a built registry.
    ///
    /// The portable `WAN_CHECKPOINT_ADAPTER` const was declared but registered by no provider
    /// crate, so `ProviderRegistry::checkpoint_adapters` never yielded it and SceneWorks'
    /// `inference_runtime::checkpoint_adapter("wan-video")` answered `None`. A declaration nothing
    /// can reach is inert metadata: AC1's "family truth comes from the adapter" was unmet in fact
    /// however carefully the const was written.
    ///
    /// Reachability is asserted through the registry — the seam SceneWorks actually queries — not
    /// against the const, which would pass whether or not anything registered it.
    ///
    /// Failing mutations: delete the `register_checkpoint_adapter` call from `register_providers`;
    /// change the binding's `provider_id` to an id no generator registers.
    /// sc-22736 (epic sc-22723, E1): both A14B routes resolve a complete weights-free registry
    /// surface, and the shared conformance walk drives their behavior seam.
    ///
    /// The candle CATALOG cannot ask this question: this crate's memory registrations are
    /// `#[cfg(any(feature = "cuda", test))]`, and a catalog build compiles this crate as an
    /// ordinary dependency with neither cfg set. The walk therefore lives here, where the
    /// registrations exist, and it is the walk itself — not a hand-written probe — because
    /// `check_memory_registration` is what mutates the calibration ABI, fingerprint, load shape,
    /// numeric tier and budget and requires each mutation to be REFUSED.
    ///
    /// Mutation that fails this: making `a14b_safety_check` fall through to `Accept` on the
    /// weights-free branch, or dropping the `standard_memory_strategy_safety_check` call out of
    /// `validate_weights_free_context` (the ABI/fingerprint/shape/tier probes then all pass).
    #[test]
    fn both_a14b_routes_resolve_a_conformant_weights_free_registry_surface() {
        use candle_gen::gen_core::{LoadShape, LoadSpec, MemoryStrategySupport, WeightsSource};

        let registry = super::provider_registry().unwrap();
        gen_core_testkit::memory_contract_surface_registry_conformance(&registry);
        let all_surfaces = registry
            .memory_contract_surfaces()
            .expect("route-derived and legacy Wan surfaces build");

        for provider in [
            crate::config::MODEL_ID_T2V_14B,
            crate::config::MODEL_ID_I2V_14B,
        ] {
            assert!(
                registry
                    .route_record(provider)
                    .is_some_and(|route| route.structure.memory_contract.is_some()),
                "{provider} must derive surfaces from its RouteRecord"
            );
            let surfaces: Vec<_> = all_surfaces
                .iter()
                .filter(|surface| surface.contract.provider_id == provider)
                .collect();
            // Every shipped tier under BOTH residency policies and BOTH load shapes (eager +
            // deferred for S+D+A+T block streaming, SW-7440).
            assert_eq!(
                surfaces
                    .iter()
                    .map(|surface| surface.selector.id().to_owned())
                    .collect::<std::collections::BTreeSet<_>>(),
                ["bf16", "q4", "q8"]
                    .into_iter()
                    .flat_map(|tier| ["resident", "sequential"].into_iter().flat_map(
                        move |policy| ["eager", "deferred"]
                            .into_iter()
                            .map(move |shape| format!("{tier}:{policy}:{shape}"))
                    ))
                    .collect::<std::collections::BTreeSet<_>>(),
                "{provider} must witness every shipped tier under both residency policies and load shapes"
            );
            // The calibration identity is keyed per (provider, artifact tier, load shape) and NOT
            // per residency policy, so each tier's 4 (policy × load_shape) selectors share one
            // fingerprint string distinguished by `identity.load_shape`.
            let mut identities = std::collections::BTreeMap::<String, usize>::new();
            for surface in &surfaces {
                let contract = &surface.contract;
                assert_eq!(contract.provider_id, provider);
                let identity = contract
                    .calibration
                    .as_ref()
                    .unwrap_or_else(|| panic!("{provider} publishes a fixture identity"));
                assert!(
                    identity.fingerprint.contains("-weights-free-conformance-"),
                    "{provider}: a fixture must not publish a production string: {}",
                    identity.fingerprint
                );
                *identities.entry(identity.fingerprint.clone()).or_default() += 1;
                // S+D+A are always Implemented; T is Implemented on DeferredMaterialization.
                for strategy in [
                    candle_gen::gen_core::MemoryStrategy::StagedResidency,
                    candle_gen::gen_core::MemoryStrategy::BoundedDecode,
                    candle_gen::gen_core::MemoryStrategy::BoundedAttention,
                ] {
                    assert_eq!(
                        contract
                            .capability(strategy)
                            .map(|capability| capability.support.clone()),
                        Some(MemoryStrategySupport::Implemented)
                    );
                }
                let expected_t =
                    if surface.selector.load_shape == LoadShape::DeferredMaterialization {
                        MemoryStrategySupport::Implemented
                    } else {
                        MemoryStrategySupport::Missing
                    };
                assert_eq!(
                    contract
                        .capability(
                            candle_gen::gen_core::MemoryStrategy::BoundedTransformerResidency
                        )
                        .map(|capability| capability.support.clone()),
                    Some(expected_t)
                );
            }
            assert_eq!(
                identities.values().copied().collect::<Vec<_>>(),
                vec![4, 4, 4],
                "{provider}: exactly three fixture identities, each shared by that tier's four \
                 (policy × load_shape) selectors — {identities:?}"
            );
        }

        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()))
            .with_load_shape(LoadShape::EagerMaterialization);
        gen_core_testkit::memory_strategy_registry_conformance(&registry, &spec);
        gen_core_testkit::memory_execution_registry_conformance(&registry, &spec);
    }

    #[test]
    fn the_wan_checkpoint_adapter_is_reachable_from_the_built_registry() {
        let registry = super::provider_registry().unwrap();

        let adapter = registry
            .checkpoint_adapters()
            .find(|adapter| adapter.compatibility_projection.family == "wan-video")
            .expect("the Wan adapter must be reachable by the projection SceneWorks keys on");
        assert_eq!(adapter.adapter_id, "wan-comfyui-v1");

        // The binding is real: exactly one, Candle, ComfyUI tree, onto a provider this registry
        // actually registers.
        let bindings = adapter.backend_bindings;
        assert_eq!(
            bindings.len(),
            1,
            "one binding is expressible for this (backend, source)"
        );
        let binding = &bindings[0];
        assert_eq!(
            binding.backend,
            candle_gen::gen_core::CheckpointBackend::Candle
        );
        assert_eq!(
            binding.source,
            candle_gen::gen_core::ImportedModelSource::ComfyUiTree
        );
        assert_eq!(
            binding.operation,
            candle_gen::gen_core::ImportedModelOperation::Generate
        );
        assert!(
            !binding.inherit_adapters,
            "`load_from_comfyui_experts` has no adapter seam"
        );
        let registered: Vec<String> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();
        assert!(
            registered.iter().any(|id| id == binding.provider_id),
            "the binding must point at a generator this registry registers; it names {:?} and the \
             registry has {registered:?}",
            binding.provider_id
        );

        // And the route the binding creates resolves, which is what SceneWorks' descriptor lookup
        // does. This is the assertion that fails if the binding is registered but mis-keyed.
        assert!(
            registry
                .imported_model_descriptor(
                    "wan-video",
                    candle_gen::gen_core::ImportedModelSource::ComfyUiTree,
                    candle_gen::gen_core::ImportedModelOperation::Generate,
                )
                .is_some(),
            "the registered binding must produce a resolvable imported-model route"
        );
    }

    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = super::provider_registry().unwrap();
        let explicit_generators: Vec<String> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();
        let explicit_trainers: Vec<String> = registry
            .trainers()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();

        assert_eq!(
            explicit_generators,
            [
                "wan2_2_ti2v_5b",
                "wan2_2_t2v_14b",
                "wan2_2_i2v_14b",
                "wan_vace",
                "wan2_2_vace_fun_14b",
            ]
        );
        assert_eq!(
            explicit_trainers,
            ["wan2_2_t2v_14b", "wan2_2_i2v_14b", "wan2_2_ti2v_5b",]
        );
        assert!(
            explicit_generators.iter().all(|id| !id.contains("gguf")),
            "the native GGUF loader is an explicit env-only test seam, not a selectable catalog tier"
        );
    }

    #[test]
    fn candle_profiles_price_the_requested_frames_without_mlx_rounding() {
        let peak = |provider_id, frames| {
            super::conservative_video_decode_memory_profile(provider_id, 64, 64, frames)
                .map(|profile| profile.working_set_bytes())
        };
        for (frames, expected) in [(1, 262_553_600), (9, 265_830_400), (81, 295_321_600)] {
            assert_eq!(
                peak(super::config::MODEL_ID_T2V_14B, frames),
                Some(expected)
            );
        }
        for (frames, expected) in [(1, 377_487_360), (9, 382_730_240), (81, 429_916_160)] {
            assert_eq!(peak(super::config::MODEL_ID, frames), Some(expected));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::safetensors as cst;
    use candle_gen::gen_core::ConditioningKind;
    use std::collections::HashMap;

    fn nag_request(guidance: Option<f32>) -> GenerationRequest {
        GenerationRequest {
            prompt: "a cat walking across a sunny garden".into(),
            guidance,
            steps: Some(2),
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry, distorted".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// The request with its NAG made inactive three ways: absent, `phi` 0 and `alpha` 0.
    pub(crate) fn inactive_nag_requests(req: &GenerationRequest) -> [GenerationRequest; 3] {
        let mut absent = req.clone();
        absent.features.nag = None;
        let mut phi = req.clone();
        phi.features
            .nag
            .as_mut()
            .expect("an active NAG request")
            .phi = 0.0;
        let mut alpha = req.clone();
        alpha
            .features
            .nag
            .as_mut()
            .expect("an active NAG request")
            .alpha = 0.0;
        [absent, phi, alpha]
    }

    /// SW-7522 (Codex finding 1): an active NAG request on TI2V-5B is priced at the geometry the
    /// render runs. An omitted `frames` prices the route's default clip exactly like the explicit
    /// default (the shared default law would refuse it), a request `duration` changes nothing (Wan
    /// never derives frames from it), inactive NAG costs nothing, and an off-grid canvas the route
    /// refuses is never priced. Pure arithmetic: no weights load.
    #[test]
    fn ti2v_nag_workspace_prices_the_rendered_clip() {
        let descriptor = descriptor();
        let request = |frames: Option<u32>| GenerationRequest {
            width: 832,
            height: 480,
            count: 1,
            frames,
            ..nag_request(Some(1.0))
        };
        let price = |req: &GenerationRequest| ti2v_nag_workspace_bytes(&descriptor, req);

        let omitted = price(&request(None)).expect("an omitted clip is priced");
        assert!(omitted.is_some_and(|bytes| bytes > 0));
        assert_eq!(omitted, price(&request(Some(DEFAULT_FRAMES))).unwrap());
        let generator = crate::provider_registry()
            .unwrap()
            .load(
                MODEL_ID,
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
        assert!(
            price(&request(Some(5))).unwrap() < omitted,
            "the clip length drives the price"
        );

        let mut timed = request(None);
        timed.duration = Some(1.0);
        assert_eq!(price(&timed).unwrap(), omitted);

        for off in inactive_nag_requests(&request(None)) {
            assert_eq!(price(&off).unwrap(), None);
        }

        let mut off_grid = request(None);
        (off_grid.width, off_grid.height) = (838, 486);
        assert!(
            !matches!(price(&off_grid), Ok(Some(_))),
            "a canvas the route refuses is never priced"
        );
    }

    /// SW-7522: every Candle Wan route declares NAG on its denoiser through the shared route
    /// declaration (the same one the MLX provider of the route declares), with CFG off at guidance
    /// 1.0, the route's own default guidance, and a workspace that counts every token frame.
    /// The request check reads that declaration: CFG on (explicitly or by the route default) and
    /// PAG refuse with a typed error, and phi 0, alpha 0 or no NAG resolve to no guidance at all.
    #[test]
    fn wan_routes_declare_nag_and_refuse_cfg_and_pag() {
        use gen_core_family::wan_nag;
        for (route, capability) in [
            (route_ti2v(), wan_nag::wan_ti2v_5b_nag_capability()),
            (
                wan14b::route_t2v_14b(),
                wan_nag::wan_a14b_t2v_nag_capability(),
            ),
            (
                wan14b::route_i2v_14b(),
                wan_nag::wan_a14b_i2v_nag_capability(),
            ),
            (model_vace::route(), wan_nag::wan_vace_nag_capability()),
            (
                model_vace_fun::route(),
                wan_nag::wan_vace_fun_nag_capability(),
            ),
        ] {
            let route_default = route.defaults.guidance;
            let descriptor = route.compute_descriptor();
            let id = descriptor.id;
            let capabilities = &descriptor.capabilities;
            assert_eq!(capabilities.nag, Some(capability), "{id}");
            assert_eq!(
                Some(capability.default_guidance),
                route_default,
                "{id}: the declared default is the route default"
            );
            assert!(
                capabilities.nag.unwrap().workspace.is_some(),
                "{id} prices the NAG workspace"
            );
            assert_eq!(
                capability.video,
                Some(wan_nag::WAN_VIDEO_ROWS),
                "{id} counts every token frame"
            );
            let on = nag_request(Some(1.0));
            assert!(capabilities.resolve_nag(&on).unwrap().is_some(), "{id}");
            assert!(
                capabilities.resolve_nag(&nag_request(Some(4.0))).is_err(),
                "{id}"
            );
            assert!(
                capabilities.resolve_nag(&nag_request(None)).is_err(),
                "{id}: the route default is CFG"
            );
            let mut pag = nag_request(Some(1.0));
            pag.features.pag = Some(gen_core::PagConfig {
                scale: 1.5,
                ..Default::default()
            });
            assert!(capabilities.resolve_nag(&pag).is_err(), "{id}");
            for off in [
                |config: &mut gen_core::NagConfig| config.phi = 0.0,
                |config: &mut gen_core::NagConfig| config.alpha = 0.0,
            ] {
                let mut request = nag_request(Some(1.0));
                off(request.features.nag.as_mut().unwrap());
                assert!(
                    capabilities.resolve_nag(&request).unwrap().is_none(),
                    "{id}"
                );
            }
            let plain = GenerationRequest {
                features: gen_core::FeatureParams::default(),
                ..nag_request(Some(4.0))
            };
            assert!(capabilities.resolve_nag(&plain).unwrap().is_none(), "{id}");
            assert_eq!(
                nag_execution_report(&descriptor, &on, 2)
                    .unwrap()
                    .map(|report| report.active_steps),
                Some(2),
                "{id} reports the executed NAG steps"
            );
            assert!(nag_execution_report(&descriptor, &plain, 2)
                .unwrap()
                .is_none());
        }
    }

    /// SW-7522: the TI2V-5B query rows leave the pinned conditioning frames (a reference image or
    /// keyframes) unguided and guide every generated frame.
    #[test]
    fn ti2v_nag_queries_leave_pinned_frames_unguided() {
        use candle_gen::gen_core::nag::NagSpan;
        assert_eq!(
            video_nag_queries((3, 2, 2), 1, &[]),
            vec![NagSpan::target(12)]
        );
        assert_eq!(
            video_nag_queries((3, 2, 2), 1, &[0]),
            vec![NagSpan::shared(4), NagSpan::target(8)]
        );
        assert_eq!(
            video_nag_queries((3, 2, 2), 1, &[0, 2]),
            vec![NagSpan::shared(4), NagSpan::target(4), NagSpan::shared(4)]
        );
    }

    /// SW-7522 TI2V-5B provider denoise with NAG, weight-free: the request resolves NAG through the
    /// route capability, guided denoising moves the generated frame while the pinned first frame
    /// stays the clean conditioning bit for bit, the production denoise leaves the pinned frame's
    /// rows unguided (guiding them too moves the generated frame), and a request with phi 0 or
    /// alpha 0 denoises bit-identically to one without NAG.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn ti2v_nag_denoise_guides_generated_frames_and_off_is_bit_identical() {
        let dev = Device::Cpu;
        let mut pipe = tiny_pipeline(Path::new("."), vec![]);
        let cfg = crate::transformer::tests::tiny_cfg();
        pipe.dit_cfg = cfg;
        let dit = WanTransformer::new(
            &cfg,
            VarBuilder::from_tensors(
                crate::transformer::tests::tiny_dit_tensors(&cfg, &dev),
                DType::F32,
                &dev,
            ),
        )
        .unwrap();
        let descriptor = descriptor();
        let request = nag_request(Some(1.0));
        let config = descriptor.capabilities.resolve_nag(&request).unwrap();
        let ctx_pos = dit
            .embed_text(&Tensor::randn(0f32, 1f32, (1, 3, cfg.text_dim), &dev).unwrap())
            .unwrap();
        let raw_negative = Tensor::randn(0f32, 1f32, (1, 5, cfg.text_dim), &dev).unwrap();
        let nag = embed_nag(&dit, Some(&raw_negative), config).unwrap();
        assert!(nag.is_some());

        // Two latent frames of 2x2 tokens; the first carries a reference image at full strength.
        let (t_lat, h_lat, w_lat) = (2, 4, 4);
        let (mask, mask_tokens) =
            pipeline::build_ti2v_mask(&[(0, 1.0)], 16, t_lat, h_lat, w_lat, cfg.patch, &dev)
                .unwrap();
        let clean = Tensor::randn(0f32, 1f32, (1, 16, t_lat, h_lat, w_lat), &dev).unwrap();
        let noise = Tensor::randn(0f32, 1f32, (1, 16, t_lat, h_lat, w_lat), &dev).unwrap();
        let latents0 = pipeline::ti2v_blend(&clean, &mask, &noise).unwrap();
        let conditioning = Ti2vConditioning {
            clean: clean.clone(),
            mask,
            mask_tokens,
            pinned: vec![0],
        };
        let (cos, sin) = WanRope::new(&cfg).cos_sin(2, 2, 2, &dev).unwrap();
        let knobs = RenderKnobs {
            steps: 2,
            frames: 5,
            fps: 16,
            guidance: 1.0,
            seed: 7,
            sampler: Sampler::parse(Some("euler")),
            shift: 5.0,
        };
        let run_with = |nag: Option<&(Tensor, gen_core::NagConfig)>,
                        req: &GenerationRequest,
                        conditioning: &Ti2vConditioning| {
            pipe.denoise(
                &dit,
                &ctx_pos,
                None,
                nag,
                1.0,
                &cos,
                &sin,
                latents0.clone(),
                Some(conditioning),
                &knobs,
                req,
                None,
                &mut |_| {},
            )
            .unwrap()
        };
        let run = |nag: Option<&(Tensor, gen_core::NagConfig)>, req: &GenerationRequest| {
            run_with(nag, req, &conditioning)
        };
        let plain_request = GenerationRequest {
            features: gen_core::FeatureParams::default(),
            ..request.clone()
        };
        let plain = run(None, &plain_request);
        let proved = |latents: Tensor| -> std::result::Result<Tensor, CandleError> { Ok(latents) };
        let guided = __model_proof_output!(proved(run(nag.as_ref(), &request))).unwrap();
        let frame = |t: &Tensor, index: usize| t.narrow(2, index, 1).unwrap();
        let diff = candle_gen::testkit::tensor_max_abs_diff;
        assert_eq!(
            diff(&frame(&guided, 0), &frame(&clean, 0)),
            0.0,
            "the pinned conditioning frame stays clean"
        );
        assert!(
            diff(&frame(&guided, 1), &frame(&plain, 1)) > 1e-4,
            "NAG guides the generated frame"
        );
        // The post-step blend resets the pinned frame whatever the DiT predicts there, so its
        // latent proves nothing about the span. The span shows on the generated frame instead:
        // through the second block's self-attention, the pinned rows' cross-attention output
        // reaches frame 1. The same denoise with every row a target (the pinned span dropped)
        // must therefore move frame 1 away from the production run.
        let all_target = Ti2vConditioning {
            pinned: Vec::new(),
            ..conditioning.clone()
        };
        let all_target_run = run_with(nag.as_ref(), &request, &all_target);
        assert!(
            diff(&frame(&all_target_run, 1), &frame(&guided, 1)) > 1e-5,
            "the production denoise leaves the pinned frame's rows unguided"
        );
        assert_eq!(
            diff(&frame(&all_target_run, 0), &frame(&clean, 0)),
            0.0,
            "the blend still pins frame 0 when it is guided"
        );
        for off in [
            |config: &mut gen_core::NagConfig| config.phi = 0.0,
            |config: &mut gen_core::NagConfig| config.alpha = 0.0,
        ] {
            let mut off_request = request.clone();
            off(off_request.features.nag.as_mut().unwrap());
            let resolved = descriptor.capabilities.resolve_nag(&off_request).unwrap();
            assert!(resolved.is_none());
            let off_nag = embed_nag(&dit, None, resolved).unwrap();
            assert_eq!(
                diff(&run(off_nag.as_ref(), &off_request), &plain),
                0.0,
                "NAG off is bit-identical"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED tests::ti2v_nag_denoise_guides_generated_frames_and_off_is_bit_identical");
    }

    #[test]
    fn video_plan_candle_5b_streams_native_codec_and_preserves_native_aliases() {
        let spec = LoadSpec::new(WeightsSource::Dir("/no-weights".into()));
        let registry = provider_registry().unwrap();
        let mut req = GenerationRequest {
            prompt: "video".into(),
            width: 512,
            height: 512,
            frames: Some(9),
            steps: Some(2),
            sampler: Some("heun".into()),
            ..Default::default()
        };
        let plan = registry
            .compile_video_plan(MODEL_ID, &spec, &req)
            .unwrap()
            .unwrap();
        let phase = &plan.layout().phases[0];
        assert_eq!(
            (
                phase.latent_frames,
                phase.decoded_frames,
                phase.decode_chunk_frames
            ),
            (3, 9, 4)
        );
        assert_eq!(phase.latent_bytes, 4 * 48 * 3 * 32 * 32);
        let clip_rgb = 512 * 512 * 9 * 3;
        assert_eq!(
            phase.decoded_tensor_bytes,
            clip_rgb * 29 + phase.latent_bytes
        );
        assert_eq!(
            plan.minimum_decode_live_bytes(plan.layout().domain)
                .unwrap(),
            phase.decoded_tensor_bytes
        );
        assert!(registry
            .compile_video_plan(config::MODEL_ID_I2V_14B, &spec, &req)
            .unwrap()
            .is_none());
        req.sampler = Some("uni_pc".into());
        assert!(registry
            .compile_video_plan(MODEL_ID, &spec, &req)
            .unwrap()
            .is_none());
    }

    fn assert_video_solver_matches_legacy(
        req: &GenerationRequest,
        phase: &VideoDenoisePhase<()>,
        expected_evals: usize,
    ) {
        let x = Tensor::from_vec(vec![0.125f32, 1.], 2, &Device::Cpu).unwrap();
        let cancel = CancelFlag::new();
        let mut reference = Vec::new();
        let legacy = candle_gen::run_flow_sampler(
            req.sampler.as_deref(),
            gen_core::sampling::TimestepConvention::Sigma,
            &phase.sigmas,
            x.clone(),
            phase.seed,
            &cancel,
            &mut |_| {},
            None,
            |latent, sigma| {
                reference.push(sigma.to_bits());
                Ok(latent.affine(0.5, f64::from(sigma))?)
            },
        )
        .unwrap();
        let mut actual = Vec::new();
        let output = candle_gen::sampler::run_video_flow_sampler(
            phase,
            Some(1.0),
            x,
            &cancel,
            &mut |_| {},
            |latent, sigma, ()| {
                actual.push(sigma.to_bits());
                Ok(latent.affine(0.5, f64::from(sigma))?)
            },
        )
        .unwrap();
        assert_eq!(reference, actual);
        assert_eq!(
            output.to_vec1::<f32>().unwrap(),
            legacy.to_vec1::<f32>().unwrap()
        );
        assert_eq!(actual.len(), expected_evals);
    }

    #[test]
    fn curated_video_phase_preserves_guarded_first_sigma_for_high_shift_ddim() {
        let req = GenerationRequest {
            sampler: Some("ddim".into()),
            scheduler_shift: Some(100_000.0),
            steps: Some(50),
            ..Default::default()
        };
        let phase = dense_curated_phase(&req, 37).unwrap().unwrap();
        assert_eq!(phase.sigmas, scheduler::flow_sigmas(50, 100_000.0));
        assert!(phase.sigmas[1] > phase.sigmas[0]);
        assert!(phase.validate_descending_schedule(None).is_err());
        assert_video_solver_matches_legacy(&req, &phase, 50);
    }

    #[test]
    fn curated_video_phase_preserves_finite_first_sigma_above_one_for_small_shift_ddim() {
        let req = GenerationRequest {
            sampler: Some("ddim".into()),
            scheduler_shift: Some(2.6e-16),
            steps: Some(50),
            ..Default::default()
        };
        let phase = dense_curated_phase(&req, 37).unwrap().unwrap();
        assert!(phase.sigmas[0] > 1.0);
        phase.validate_descending_schedule(None).unwrap();
        assert_video_solver_matches_legacy(&req, &phase, 50);
    }

    #[test]
    fn curated_video_phase_refusal_precedes_resident_component_load() {
        struct AdmittedObserver(gen_core::MemoryGeometry);
        impl gen_core::PhaseObserver for AdmittedObserver {
            fn on_enter_phase(
                &mut self,
                _phase: gen_core::MemoryPhase,
                _identity: &RenderPhaseIdentity,
            ) -> gen_core::Result<()> {
                Ok(())
            }

            fn on_enter_video_phase(
                &mut self,
                identity: &RenderPhaseIdentity,
                _latent_frames: u32,
            ) -> gen_core::Result<()> {
                if identity.geometry != self.0 {
                    return Err(gen_core::Error::Unsupported(
                        "video phase geometry mismatch".into(),
                    ));
                }
                Ok(())
            }

            fn on_leave_phase(&mut self, _phase: gen_core::MemoryPhase) -> gen_core::Result<()> {
                Ok(())
            }
        }

        let req = GenerationRequest {
            sampler: Some("heun".into()),
            width: 192,
            height: 128,
            frames: Some(17),
            ..Default::default()
        };
        let mut geometry = dense_curated_phase(&req, 0)
            .unwrap()
            .unwrap()
            .identity
            .geometry;
        geometry.frames = 1;
        let mut observer = AdmittedObserver(geometry);
        let pipe = tiny_pipeline(Path::new("."), vec![]);
        let result = pipe.render(
            &req,
            None,
            || panic!("rejected scope must prevent component load or projection"),
            Some(&mut observer),
            &mut |_| panic!("rejected before preparation progress"),
        );
        assert!(matches!(result, Err(CandleError::Unsupported(_))));
    }

    #[test]
    fn curated_video_phase_matches_the_legacy_dense_solver_and_rejects_mask_blends() {
        let req = GenerationRequest {
            sampler: Some("heun".into()),
            frames: Some(17),
            width: 192,
            height: 128,
            steps: Some(4),
            scheduler_shift: Some(3.),
            ..Default::default()
        };
        let phase = dense_curated_phase(&req, 37).unwrap().unwrap();
        assert_eq!(phase.sigmas, scheduler::flow_sigmas(4, 3.));
        assert_eq!(phase.latent_frames, 5);
        assert_eq!(phase.identity.geometry.frames, 17);
        assert_video_solver_matches_legacy(&req, &phase, 7);
        for name in [
            None,
            Some("unipc"),
            Some("uni_pc"),
            Some("euler"),
            Some("dpmpp_2m"),
            Some("dpmpp2m"),
        ] {
            let native = GenerationRequest {
                sampler: name.map(Into::into),
                ..Default::default()
            };
            assert!(dense_curated_phase(&native, 37).unwrap().is_none());
        }
        let masked = GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0; 3],
                },
                strength: None,
            }],
            ..req
        };
        assert!(matches!(
            dense_curated_phase(&masked, 37),
            Err(gen_core::Error::Unsupported(_))
        ));
    }

    struct AdapterReportFixture(ModelDescriptor);

    impl Generator for AdapterReportFixture {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.0
        }

        fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _req: &GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            candle_gen::execution::rng_scheme("adapter-report-fixture");
            candle_gen::execution::draw("initial_noise", 7, 0);
            candle_gen::execution::without_schedule("fixture", "single-step", "flow");
            candle_gen::execution::policy("decoder", serde_json::json!("fixture"));
            candle_gen::execution::runtime(&Device::Cpu, DType::F32);
            Ok(GenerationOutput::Video {
                frames: vec![Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0; 3],
                }],
                fps: 1,
                audio: None,
            })
        }
    }

    #[test]
    fn wan_video_reports_refuse_loaded_adapters_without_receipt_but_allow_clean_attempts() {
        use candle_gen::gen_core::generator::ExecutionIdentity;

        let req = GenerationRequest::default();
        for descriptor in [
            descriptor(),
            wan14b::descriptor_t2v_14b(),
            wan14b::descriptor_i2v_14b(),
        ] {
            let fixture = AdapterReportFixture(descriptor);
            let clean = capture_wan_execution(&fixture, &req, &mut |_| {}, 0).unwrap();
            assert!(matches!(
                clean.execution,
                ExecutionIdentity::Resolved { .. }
            ));
            for count in [1, 2] {
                let adapted = capture_wan_execution(&fixture, &req, &mut |_| {}, count).unwrap();
                let ExecutionIdentity::Unavailable { reason } = adapted.execution else {
                    panic!("loaded adapters need an applied-stack receipt")
                };
                assert!(reason
                    .missing_facts
                    .iter()
                    .any(|fact| fact.contains(&format!("selected adapter count {count}"))));
            }
        }
    }

    #[test]
    fn combined_conditioning_latents_is_checked() {
        assert_eq!(super::combined_conditioning_latents(1025, 0), Some(257));
        assert_eq!(super::combined_conditioning_latents(5, 255), Some(257));
        assert_eq!(super::combined_conditioning_latents(5, usize::MAX), None);
        assert_eq!(super::combined_conditioning_latents(0, 0), None);
    }

    #[test]
    fn registers_and_resolves_as_candle_video() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .expect("wan is registered");
        assert_eq!(g.descriptor().id, MODEL_ID);
        assert_eq!(g.descriptor().family, "wan");
        assert_eq!(g.descriptor().backend, "candle");
        assert_eq!(g.descriptor().modality, Modality::Video);
    }

    #[test]
    fn descriptor_surface() {
        let d = descriptor();
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.supports_true_cfg);
        assert!(!d.capabilities.requires_sigma_shift);
        assert!(!d.capabilities.mac_only);
        assert!(d.capabilities.accepts(ConditioningKind::Reference));
        assert!(d.capabilities.accepts(ConditioningKind::Keyframe));
        assert!(d.capabilities.samplers.contains(&"uni_pc")); // curated spelling (sc-7296)
        assert!(d.capabilities.samplers.contains(&"unipc")); // legacy alias retained
        assert!(d.capabilities.samplers.contains(&"euler"));
    }

    /// sc-12308: the 5B's own area budget is enforced here. `validate` previously checked only the
    /// per-edge range and the ÷32 multiple, so a grid-aligned far-over-envelope request reached the
    /// DiT and died on an opaque OOM — while mlx's 5B capped (by silently refitting). The 5B keeps
    /// the 901 120 budget upstream gives `ti2v-5B`; it must NOT inherit the 14B family's larger one.
    #[test]
    fn validate_enforces_max_area_5b() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();
        let base = GenerationRequest {
            prompt: "a cat walking across a sunny garden".into(),
            frames: Some(17),
            ..Default::default()
        };

        // The 5B's grid is 32, so its 720p IS `1280×704` — exactly at the cap, and accepted.
        assert_eq!(1280 * 704, MAX_AREA_5B);
        assert!(g
            .validate(&GenerationRequest {
                width: 1280,
                height: 704,
                ..base.clone()
            })
            .is_ok());

        // Over the cap with both edges grid-aligned and within the per-edge range: rejected by the
        // area check specifically, with a message naming the cap.
        let err = g
            .validate(&GenerationRequest {
                width: 1280,
                height: 1280,
                ..base.clone()
            })
            .expect_err("over-area request must be rejected");
        assert!(
            err.to_string().contains("max area"),
            "actionable message: {err}"
        );

        // The 5B must not drift onto the 14B family's budget: `1280×720` is 921 600 px, over the
        // 5B's cap AND off its 32-px grid, so it stays rejected on this lane.
        const { assert!(config::MAX_AREA_14B > MAX_AREA_5B) };
        assert!(g
            .validate(&GenerationRequest {
                width: 1280,
                height: 720,
                ..base
            })
            .is_err());
    }

    #[test]
    fn validate_accepts_txt2video_and_rejects_unsupported() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();
        let ok = GenerationRequest {
            prompt: "a cat walking across a sunny garden".into(),
            width: 512,
            height: 512,
            count: 1,
            guidance: Some(5.0),
            negative_prompt: Some("blurry".into()),
            frames: Some(17),
            sampler: Some("uni_pc".into()),
            ..Default::default()
        };
        assert!(g.validate(&ok).is_ok());
        assert!(g
            .validate(&GenerationRequest {
                frames: Some(1025),
                ..ok.clone()
            })
            .is_ok());
        let over = g
            .validate(&GenerationRequest {
                frames: Some(1029),
                ..ok.clone()
            })
            .expect_err("1029 must exceed the Wan frame ceiling");
        assert!(over.to_string().contains("maximum 1025"), "{over}");
        // Legacy `unipc` spelling stays accepted (sc-7296 alias).
        assert!(g
            .validate(&GenerationRequest {
                sampler: Some("unipc".into()),
                ..ok.clone()
            })
            .is_ok());
        // Each bad case spreads from the valid `ok` so it is rejected for its OWN reason, not an
        // unrelated default.
        for bad in [
            // empty prompt
            GenerationRequest {
                prompt: String::new(),
                ..ok.clone()
            },
            // frames not ≡ 1 (mod 4)
            GenerationRequest {
                frames: Some(16),
                ..ok.clone()
            },
            // size not a multiple of 32 (500 is in-range but 500 % 32 != 0)
            GenerationRequest {
                width: 500,
                ..ok.clone()
            },
            // below the per-side min-size floor (sc-10306): 320² is 32-aligned but under 480 → the z48
            // token grid is too coarse to converge, so the descriptor rejects it up front.
            GenerationRequest {
                width: 320,
                height: 320,
                ..ok.clone()
            },
            // zero steps
            GenerationRequest {
                steps: Some(0),
                ..ok.clone()
            },
            // unadvertised sampler
            GenerationRequest {
                sampler: Some("lms".into()),
                ..ok.clone()
            },
        ] {
            assert!(g.validate(&bad).is_err(), "should reject: {bad:?}");
        }
    }

    #[test]
    fn validate_rejects_whitespace_only_prompt() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();
        let req = GenerationRequest {
            prompt: " \t\n ".into(),
            frames: Some(17),
            ..Default::default()
        };
        assert!(g.validate(&req).is_err());
    }

    #[test]
    fn validate_pins_reference_and_first_last_keyframe_contract() {
        let g = crate::provider_registry()
            .unwrap()
            .load(
                MODEL_ID,
                &LoadSpec::new(WeightsSource::Dir("/nonexistent".into())),
            )
            .unwrap();
        let image = Image {
            width: 32,
            height: 32,
            pixels: vec![0; 32 * 32 * 3],
        };
        let base = GenerationRequest {
            prompt: "a controlled shot".into(),
            width: 512,
            height: 512,
            frames: Some(17), // five latent frames
            sampler: Some("uni_pc".into()),
            ..Default::default()
        };
        let reference = Conditioning::Reference {
            image: image.clone(),
            strength: Some(0.35),
        };
        assert!(g
            .validate(&GenerationRequest {
                conditioning: vec![reference.clone()],
                ..base.clone()
            })
            .is_ok());
        let first_last = vec![
            Conditioning::Keyframe {
                image: image.clone(),
                frame_idx: 0,
                strength: 1.0,
            },
            Conditioning::Keyframe {
                image: image.clone(),
                frame_idx: -1,
                strength: 0.65,
            },
        ];
        assert!(g
            .validate(&GenerationRequest {
                conditioning: first_last.clone(),
                ..base.clone()
            })
            .is_ok());
        assert!(g
            .validate(&GenerationRequest {
                conditioning: [vec![reference], first_last].concat(),
                ..base.clone()
            })
            .is_err());
        assert!(g
            .validate(&GenerationRequest {
                conditioning: vec![Conditioning::Keyframe {
                    image,
                    frame_idx: 5,
                    strength: 1.0,
                }],
                ..base
            })
            .is_err());
    }

    #[test]
    fn validate_rejects_non_finite_or_out_of_range_ti2v_strengths() {
        let g = crate::provider_registry()
            .unwrap()
            .load(
                MODEL_ID,
                &LoadSpec::new(WeightsSource::Dir("/nonexistent".into())),
            )
            .unwrap();
        let image = Image {
            width: 32,
            height: 32,
            pixels: vec![0; 32 * 32 * 3],
        };
        let base = GenerationRequest {
            prompt: "a controlled shot".into(),
            width: 512,
            height: 512,
            frames: Some(17),
            sampler: Some("uni_pc".into()),
            ..Default::default()
        };
        for conditioning in [
            Conditioning::Reference {
                image: image.clone(),
                strength: Some(f32::NAN),
            },
            Conditioning::Reference {
                image: image.clone(),
                strength: Some(1.01),
            },
            Conditioning::Keyframe {
                image,
                frame_idx: 0,
                strength: -0.01,
            },
        ] {
            assert!(g
                .validate(&GenerationRequest {
                    conditioning: vec![conditioning],
                    ..base.clone()
                })
                .is_err());
        }
    }

    #[test]
    fn vae_encoder_is_requested_only_for_ti2v_conditioning() {
        let base = GenerationRequest::default();
        assert!(!needs_ti2v_encoder(&base));
        let image = Image {
            width: 1,
            height: 1,
            pixels: vec![0; 3],
        };
        assert!(needs_ti2v_encoder(&GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image,
                strength: Some(0.5),
            }],
            ..base
        }));
    }

    #[test]
    fn load_accepts_lora_and_quant() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        // LoRA/LoKr is wired (sc-10095) — load is lazy, so attaching adapters resolves OK (the fold /
        // additive install happens at the first `generate`).
        let lora = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_adapters(vec![
            AdapterSpec::new("/lora.safetensors".into(), 1.0, AdapterKind::Lora),
        ]);
        assert!(load(&lora).is_ok(), "LoRA is accepted (applied lazily)");
        // Quant is a no-op tier-select marker (packed-detect load, sc-10025), not a reject — a q4/q8
        // tier is pre-quantized, so `spec.quantize` no longer errors (lazy load, no fs touch here).
        let quant = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_quant(Quant::Q8);
        assert!(
            load(&quant).is_ok(),
            "quant is accepted (packed-tier select, no on-the-fly quant)"
        );
    }

    #[test]
    fn load_rejects_single_file_source() {
        let spec = LoadSpec::new(WeightsSource::File("/tmp/w.safetensors".into()));
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(err.contains("snapshot directory"), "got: {err}");
    }

    // ---- packed-tier adapter routing (sc-10095) -------------------------------------------------

    use candle_gen::candle_nn::VarMap;

    /// A tiny Wan DiT config — the `transformer::parity_tests` shape (z16, 2 layers), enough to exercise the packed-detect
    /// + additive-route path in `Pipeline::build_dit` cheaply on CPU.
    fn tiny_cfg() -> TransformerConfig {
        TransformerConfig {
            in_channels: 16,
            out_channels: 16,
            num_layers: 2,
            num_heads: 1,
            head_dim: 128,
            dim: 128,
            ffn_dim: 256,
            freq_dim: 256,
            text_dim: 64,
            patch: (1, 2, 2),
            eps: 1e-6,
            rope_theta: 10000.0,
            rope_max_seq_len: 1024,
        }
    }

    /// Build a tiny **packed** transformer tier on disk under `{root}/transformer/`: a randomized dense
    /// DiT map, MLX-affine-packed by the sc-10026 producer, written as `model.safetensors` (+ a
    /// `quantize_config.json`) — the exact packed-detect layout the sc-10025 seam loads.
    fn write_packed_transformer(root: &Path, cfg: &TransformerConfig) {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let _ = WanTransformer::new(cfg, vb).unwrap();
        for v in vm.all_vars() {
            v.set(&Tensor::randn(0f32, 0.1f32, v.dims(), &dev).unwrap())
                .unwrap();
        }
        let map: HashMap<String, Tensor> = {
            let data = vm.data().lock().unwrap();
            data.iter()
                .map(|(k, v)| (k.clone(), v.as_tensor().clone()))
                .collect()
        };
        let (packed, _n) = candle_tier_build::pack_transformer_component(map, 4).unwrap();
        let dir = root.join("transformer");
        std::fs::create_dir_all(&dir).unwrap();
        cst::save(&packed, dir.join("model.safetensors")).unwrap();
        std::fs::write(dir.join("quantize_config.json"), "{\"bits\":4}").unwrap();
    }

    fn tiny_pipeline(root: &Path, adapters: Vec<AdapterSpec>) -> Pipeline {
        Pipeline {
            adapters,
            te_cfg: TextEncoderConfig::umt5_xxl(),
            dit_cfg: tiny_cfg(),
            vae_cfg: VaeConfig::ti2v_5b(),
            root: root.to_path_buf(),
            device: Device::Cpu,
            dit_source: DitSource::Snapshot,
            facts: gen_core::CheckpointFactsSink::new(),
        }
    }

    /// `build_dit` loads a packed tier through the packed path (`is_packed()`), and with a LoRA it
    /// installs the residual additively (the base stays packed — no dense weight materialized) rather
    /// than folding, which a packed tier can't support. The core sc-10095 routing on a real tier layout.
    #[test]
    fn build_dit_routes_packed_tier_through_additive() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        write_packed_transformer(&root, &cfg);

        // No adapters: the packed tier loads packed, unadapted.
        let base = tiny_pipeline(&root, vec![]).build_dit().unwrap();
        assert!(
            base.is_packed(),
            "packed tier must load through the packed path"
        );

        // A LoRA on `blocks.0.attn1.to_q`: applies additively, base stays packed.
        let mut m: HashMap<String, Tensor> = HashMap::new();
        m.insert(
            "blocks.0.attn1.to_q.lora_A.weight".into(),
            (Tensor::randn(0f32, 1f32, (4, cfg.dim), &dev).unwrap() * 0.1).unwrap(),
        );
        m.insert(
            "blocks.0.attn1.to_q.lora_B.weight".into(),
            (Tensor::randn(0f32, 1f32, (cfg.dim, 4), &dev).unwrap() * 0.1).unwrap(),
        );
        let lora_path = root.join("lora.safetensors");
        cst::save(&m, &lora_path).unwrap();
        let specs = vec![candle_gen::gen_core::AdapterSpec::new(
            lora_path.clone(),
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        )];
        let adapted = tiny_pipeline(&root, specs).build_dit().unwrap();
        assert!(
            adapted.is_packed(),
            "the additive LoRA must not un-pack the base"
        );

        // TI2V-5B owns one DiT, so expert routing is meaningless. In particular, a valid shared
        // adapter must not mask a Low-tagged file that `install_additive(..., High)` would filter.
        let shared = candle_gen::gen_core::AdapterSpec::new(
            lora_path.clone(),
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        );
        let low = candle_gen::gen_core::AdapterSpec::new(
            lora_path,
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        )
        .with_moe_expert(MoeExpert::Low);
        let err = tiny_pipeline(&root, vec![shared, low])
            .build_dit()
            .err()
            .expect("mixed shared + expert-tagged stack must be rejected")
            .to_string();
        assert!(err.contains("accepts only shared adapters"), "{err}");
        // (The numeric forward shift is a CUDA-only check — the DiT runs bf16, and CPU has no bf16
        // matmul; that's the on-device sc-10026 gate. The QLinear-level additive-on-packed forward is
        // covered on CPU in `quant::tests::additive_lora_on_packed_shifts_and_finite`.)

        // A LoRA that matches NO projection is surfaced by the packed zero-match guard (proving the
        // additive install actually ran, not a silent no-op) — a misconfigured file hard-errors rather
        // than rendering unadapted.
        let mut bogus: HashMap<String, Tensor> = HashMap::new();
        bogus.insert(
            "blocks.99.attn1.to_q.lora_A.weight".into(),
            Tensor::randn(0f32, 1f32, (4, cfg.dim), &dev).unwrap(),
        );
        bogus.insert(
            "blocks.99.attn1.to_q.lora_B.weight".into(),
            Tensor::randn(0f32, 1f32, (cfg.dim, 4), &dev).unwrap(),
        );
        let bogus_path = root.join("bogus.safetensors");
        cst::save(&bogus, &bogus_path).unwrap();
        let bogus_specs = vec![candle_gen::gen_core::AdapterSpec::new(
            bogus_path,
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        )];
        assert!(
            tiny_pipeline(&root, bogus_specs).build_dit().is_err(),
            "a LoRA matching no packed projection must hard-error (zero-match guard)"
        );
    }

    // ── sc-12757: dense sequential component offload (TE/VAE off-GPU) — Pillar 1 ──

    /// The 5B must now advertise `supports_sequential_offload` so the worker's fit-gate can tell "the
    /// staged path bounds peak VRAM here" from a no-op fallback (sc-11126 contract). It was `false`
    /// before this story — the TI2V-5B was NOT touched by the A14B's sc-12733.
    #[test]
    fn descriptor_advertises_sequential_offload() {
        assert!(
            descriptor().capabilities.supports_sequential_offload,
            "the TI2V-5B must advertise sequential offload (sc-12757)"
        );
    }

    #[test]
    fn descriptor_classifies_staging_as_selectable_not_unconditional() {
        let caps = descriptor().capabilities;
        assert!(!caps.unconditionally_engages_staged_residency);
        assert!(caps.supports_sequential_offload);
        assert_eq!(
            caps.staged_residency_availability(),
            candle_gen::gen_core::StagedResidencyAvailability::Selectable
        );
    }

    /// The load path copies the residency policy from `LoadSpec::offload_policy`: the default spec stays `Resident` (cached-components, unchanged
    /// path), an explicit `Sequential` spec flips the generator onto the staged `render_sequential`.
    #[test]
    fn load_resolves_offload_policy_from_spec() {
        let resident = build_generator(&LoadSpec::new(WeightsSource::Dir("/snap".into()))).unwrap();
        assert_eq!(resident.offload, OffloadPolicy::Resident);

        let sequential = build_generator(
            &LoadSpec::new(WeightsSource::Dir("/snap".into()))
                .with_offload_policy(OffloadPolicy::Sequential),
        )
        .unwrap();
        assert_eq!(sequential.offload, OffloadPolicy::Sequential);
    }

    #[test]
    fn load_captures_dit_source_and_generation_pipeline_reuses_it() {
        let spec = LoadSpec::new(WeightsSource::Dir("/snap".into()));
        let snapshot = build_generator_with_source(&spec, DitSource::Snapshot).unwrap();
        assert_eq!(snapshot.pipeline().dit_source, DitSource::Snapshot);

        let original = DitSource::NativeGguf("/weights/original.gguf".into());
        let gguf = build_generator_with_source(&spec, original.clone()).unwrap();
        assert_eq!(gguf.memory_strategy_contract(), None);
        assert_eq!(gguf.pipeline().dit_source, original);
        assert_ne!(
            gguf.pipeline().dit_source,
            DitSource::NativeGguf("/weights/environment-drift.gguf".into()),
            "generation must use the source captured at load, not a later environment value"
        );
    }

    #[test]
    fn warm_resident_cache_is_fenced_then_released_before_staging() {
        struct DropWitness(std::sync::Arc<Mutex<Vec<&'static str>>>);
        impl Drop for DropWitness {
            fn drop(&mut self) {
                candle_gen::lock_recover(&self.0).push("drop-cache");
            }
        }

        let log = std::sync::Arc::new(Mutex::new(Vec::new()));
        let cache = Mutex::new(Some(DropWitness(log.clone())));
        assert!(release_warm_cache_for_staged(&cache, || {
            candle_gen::lock_recover(&log).push("synchronize");
            Ok(())
        })
        .unwrap());
        assert!(candle_gen::lock_recover(&cache).is_none());
        assert_eq!(
            *candle_gen::lock_recover(&log),
            ["synchronize", "drop-cache"],
            "queued resident work must be fenced before cached weights are dropped"
        );

        let retained = Mutex::new(Some(7_u8));
        assert!(release_warm_cache_for_staged(&retained, || {
            Err(CandleError::Msg("fence failed".into()))
        })
        .is_err());
        assert_eq!(
            *candle_gen::lock_recover(&retained),
            Some(7),
            "a failed fence must retain the warm cache and fail closed"
        );
    }

    #[test]
    fn resident_vae_variant_swap_fences_before_drop_and_retains_on_fence_failure() {
        #[derive(Clone)]
        struct CachedVariant {
            id: &'static str,
            log: std::sync::Arc<Mutex<Vec<&'static str>>>,
        }
        impl Drop for CachedVariant {
            fn drop(&mut self) {
                if self.id == "old" {
                    candle_gen::lock_recover(&self.log).push("drop-old");
                }
            }
        }

        let log = std::sync::Arc::new(Mutex::new(Vec::new()));
        let cache = Mutex::new(Some(CachedVariant {
            id: "old",
            log: log.clone(),
        }));
        let replacement = load_or_replace_cached_variant(
            &cache,
            |cached| cached.id != "new",
            || {
                candle_gen::lock_recover(&log).push("synchronize");
                Ok(())
            },
            || {
                candle_gen::lock_recover(&log).push("load-new");
                Ok(CachedVariant {
                    id: "new",
                    log: log.clone(),
                })
            },
        )
        .unwrap();
        assert_eq!(replacement.id, "new");
        assert_eq!(candle_gen::lock_recover(&cache).as_ref().unwrap().id, "new");
        assert_eq!(
            *candle_gen::lock_recover(&log),
            ["synchronize", "drop-old", "load-new"],
            "queued work must be fenced before the old resident VAE is dropped and replaced"
        );

        let retained = Mutex::new(Some(7_u8));
        assert!(load_or_replace_cached_variant(
            &retained,
            |_| true,
            || Err(CandleError::Msg("fence failed".into())),
            || Ok(9),
        )
        .is_err());
        assert_eq!(
            *candle_gen::lock_recover(&retained),
            Some(7),
            "a failed fence must retain the old resident VAE variant"
        );
    }

    #[test]
    fn request_lifecycle_serializes_resident_to_staged_transitions() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let lifecycle = std::sync::Arc::new(Mutex::new(()));
        let active = std::sync::Arc::new(AtomicUsize::new(0));
        let max_active = std::sync::Arc::new(AtomicUsize::new(0));
        let mut threads = Vec::new();
        for _ in 0..2 {
            let lifecycle = lifecycle.clone();
            let active = active.clone();
            let max_active = max_active.clone();
            threads.push(std::thread::spawn(move || {
                run_serialized_request(&lifecycle, || {
                    let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                    max_active.fetch_max(now, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    active.fetch_sub(1, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap();
            }));
        }
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(max_active.load(Ordering::SeqCst), 1);
    }

    /// A liveness witness for the sequential-offload residency tests, mirroring the drop-order witnesses
    /// in `wan14b`'s tests: it bumps a shared live-counter on construction and drops it on `Drop`,
    /// recording the peak concurrency and an ordered load/use/drop log.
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

    /// Stands in for a loaded heavy component (UMT5 / DiT / VAE): its lifetime on the live-counter is
    /// exactly that component's GPU-residency window in `run_three_stage_sequential`.
    struct CompWitness<'a> {
        tracker: &'a LiveTracker,
        drop_tag: &'static str,
    }

    impl<'a> CompWitness<'a> {
        fn new(tracker: &'a LiveTracker, born_tag: &'static str, drop_tag: &'static str) -> Self {
            tracker.born(born_tag);
            Self { tracker, drop_tag }
        }
    }

    impl Drop for CompWitness<'_> {
        fn drop(&mut self) {
            self.tracker.died(self.drop_tag);
        }
    }

    /// The Pillar-1 invariant (sc-12757): at most ONE heavy component is resident at a time, and the
    /// stages drop in order — the TE is off-GPU before the denoise runs, and the DiT drops before the
    /// VAE loads. Driven through the production `run_three_stage_sequential` with drop-order witnesses
    /// (candle's
    /// cudarc pool makes `nvidia-smi` blind to a drop, so residency is asserted structurally, not by a
    /// VRAM read). `use_vae` returns a sentinel to prove the value threads back out.
    #[test]
    fn sequential_stages_are_never_co_resident_and_drop_in_order() {
        let tracker = LiveTracker::new();
        let mut st = ();
        let out = run_three_stage_sequential(
            &mut st,
            |_st| Ok(CompWitness::new(&tracker, "load-te", "drop-te")),
            |_w, _st| {
                tracker.note("use-te");
                Ok(())
            },
            |_st| Ok(CompWitness::new(&tracker, "load-dit", "drop-dit")),
            |_w, _st| {
                tracker.note("use-dit");
                Ok(())
            },
            |_st| Ok(CompWitness::new(&tracker, "load-vae", "drop-vae")),
            |_w, _st| {
                tracker.note("use-vae");
                Ok(42usize)
            },
            || Ok(()),
        );
        assert_eq!(out.unwrap(), 42, "the decode result must thread back out");
        assert_eq!(
            tracker.peak.get(),
            1,
            "at most ONE heavy component may be GPU-resident at a time (the whole Pillar-1 win)"
        );
        assert_eq!(
            *tracker.log.borrow(),
            vec![
                "load-te", "use-te", "drop-te", //
                "load-dit", "use-dit", "drop-dit", //
                "load-vae", "use-vae", "drop-vae",
            ],
            "the stages must load → use → drop strictly in order"
        );
        // Explicit drop-order sub-assertions (the story's two named liveness guarantees).
        let log = tracker.log.borrow();
        let at = |tag: &str| log.iter().position(|x| *x == tag).unwrap();
        assert!(
            at("drop-te") < at("use-dit"),
            "the ~11 GB bf16 UMT5 encoder must be off-GPU BEFORE the denoise (use-dit) runs"
        );
        assert!(
            at("drop-dit") < at("load-vae"),
            "the DiT must be dropped BEFORE the VAE loads"
        );
    }

    /// Mutation-check (sc-12757 acceptance): force the TE resident across the DiT load+denoise and
    /// confirm the never-co-resident assertion regresses — proving the passing test above is not a
    /// default-value false green. This is the exact dead-weight-resident bug the story removes (the old
    /// `Components` held the f32 UMT5 for the whole render): binding `te` and `dit` in one scope
    /// co-resides them, and the SAME liveness witness the passing test relies on now reports peak
    /// concurrency 2, so its `peak == 1` assertion goes RED.
    #[test]
    fn forcing_te_resident_regresses_the_never_co_resident_assertion() {
        let tracker = LiveTracker::new();
        {
            // MUTATION: the TE is NOT dropped before the DiT loads / denoise runs.
            let _te = CompWitness::new(&tracker, "load-te", "drop-te");
            let _dit = CompWitness::new(&tracker, "load-dit", "drop-dit");
            tracker.note("te-resident-during-denoise");
        }
        assert_eq!(
            tracker.peak.get(),
            2,
            "the forced-resident mutation co-resides the TE + DiT"
        );
        assert!(
            tracker.peak.get() > 1,
            "the never-co-resident assertion (peak == 1) MUST fail under the TE-resident mutation — \
             the passing test genuinely discriminates residency, it is not a false green"
        );
    }

    /// The sc-12195 eviction sync, applied per stage boundary (sc-12757): the boundary `sync` runs after
    /// each heavy component is used and **before** it drops (and before the next load or job) — draining
    /// in-flight kernels so the freed allocator pool is never reused under them. Mirrors `wan14b`'s
    /// boundary-sync ordering witness.
    #[test]
    fn sequential_syncs_before_each_component_drops() {
        let tracker = LiveTracker::new();
        let mut st = ();
        run_three_stage_sequential(
            &mut st,
            |_st| Ok(CompWitness::new(&tracker, "load-te", "drop-te")),
            |_w, _st| {
                tracker.note("use-te");
                Ok(())
            },
            |_st| Ok(CompWitness::new(&tracker, "load-dit", "drop-dit")),
            |_w, _st| {
                tracker.note("use-dit");
                Ok(())
            },
            |_st| Ok(CompWitness::new(&tracker, "load-vae", "drop-vae")),
            |_w, _st| {
                tracker.note("use-vae");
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
                "load-te", "use-te", "sync", "drop-te", //
                "load-dit", "use-dit", "sync", "drop-dit", //
                "load-vae", "use-vae", "sync", "drop-vae",
            ],
            "each heavy component must be synced (kernels drained) before it drops and the next loads"
        );
    }

    /// A load failure on the DiT still drops the (already-used-and-synced) TE via scope drop on the `?`
    /// path — no leak, and the error propagates. The VAE is never loaded.
    #[test]
    fn sequential_propagates_a_dit_load_failure_after_dropping_te() {
        let tracker = LiveTracker::new();
        let mut st = ();
        let out: CResult<()> = run_three_stage_sequential(
            &mut st,
            |_st| Ok(CompWitness::new(&tracker, "load-te", "drop-te")),
            |_w, _st| Ok(()),
            |_st| Err(CandleError::Msg("DiT OOM".into())),
            |_w: &CompWitness, _st| Ok(()),
            |_st| Ok(CompWitness::new(&tracker, "load-vae", "drop-vae")),
            |_w, _st| Ok(()),
            || Ok(()),
        );
        assert!(matches!(out, Err(CandleError::Msg(_))));
        assert_eq!(
            *tracker.log.borrow(),
            vec!["load-te", "drop-te"],
            "the TE must have dropped before the DiT load was even attempted; the VAE never loads"
        );
        assert_eq!(tracker.peak.get(), 1);
    }
}
