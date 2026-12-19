//! # candle-gen-sdxl
//!
//! The **Stable Diffusion XL** provider crate for [`candle-gen`](candle_gen) — the candle
//! (Windows/CUDA) sibling of `mlx-gen-sdxl`. It implements the backend-neutral
//! [`gen_core::Generator`] contract and exposes the candle SDXL generator through its explicit
//! family catalog.
//!
//! **txt2img (sc-3675 + sc-3673):** [`SdxlGenerator::generate`] runs the GO-validated epic-3494
//! prototype (`pipeline`) through the contract: dual CLIP → UNet (real CFG) → f16 VAE, emitting
//! `Progress` and honoring `req.cancel`, with **deterministic CPU-seeded noise + the non-ancestral
//! DDIM sampler** (sc-3673) so output is launch-portable per seed.
//!
//! **LoRA/LoKr (sc-5165):** [`load`] accepts `spec.adapters` and merges a trained adapter's delta into
//! the UNet weights at component load (`adapters` + `pipeline`) — the inference half of the native
//! candle trainer, closing the train→infer loop. The descriptor advertises the wired surface
//! (txt2img, negative prompt, guidance, `ddim`, the few-step `lightning` sampler, **LoRA/LoKr**) — NOT
//! the full mlx-gen-sdxl conditioning / accel-sampler surface — so the worker routes the rest to the
//! Python fallback (sc-3678) rather than the candle backend silently dropping a control. The
//! descriptor's `backend` is `"candle"` and `mac_only` is `false` (Windows/CUDA target).
//!
//! **Lightning (sc-6128):** a `req.sampler == "lightning"` request runs the few-step Euler-trailing
//! denoise (`pipeline`) — diffusers `EulerDiscreteScheduler(timestep_spacing="trailing")`, ε-pred,
//! `final_sigmas_type="zero"`, **CFG-off** — reusing the backend-neutral `gen_core::sampling`
//! `LightningPolicy` (the same schedule `mlx-gen-sdxl`'s `LightningSampler` drives). This makes the
//! `realvisxl_lightning` model id renderable on the candle (Windows) lane at ~5 steps; base SDXL is
//! unaffected (it keeps the DDIM default).
//!
//! Perf (sc-3674): CLIP loads f16. The attention routes through the shared `candle_gen` helpers,
//! which take fused **flash-attention** on a `candle-gen/flash-attn` build when the one process-wide
//! toggle ([`set_flash_attn`] wraps it, default on) is set and the operands are bf16/f16 (SW-6130).
//!
//! Peak VRAM (sc-4987): the dual CLIP is loaded/run/freed before the UNet+VAE load (staged
//! sequential load), and the VAE decode tiles + blends above 512² output ([`set_vae_tiling`], default
//! on) — together targeting torch-parity peak VRAM at 1024².
//!
//! Component caching across `generate` calls (sc-5037 — a latency win, in tension with sc-4987's
//! mid-call frees) is wired. **RealVisXL + parity (sc-3677):** RealVisXL_V5.0 ships the standard
//! diffusers tree with the *same* `.fp16.safetensors` component filenames as SDXL-base, so it loads
//! through this identical path unmodified (no single-file loader needed); parity with the Python
//! `SdxlDiffusersAdapter` is locked by the CPU parity tests here + `tests/conformance.rs`
//! (`sdxl_conformance` / `realvisxl_conformance` on the CUDA lane). See `pipeline` for the layout
//! finding and the one accepted sampler difference (DDIM vs euler_ancestral, sc-3673).

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

mod control_provider;
mod memory_strategy;
mod pipeline;
mod route_wrappers;
pub mod weight_plan;
// The PiD backbone (latent-space) tag (epic 7840 / sc-8373), re-exported so `candle-gen-instantid`
// loads the same `sdxl` student through its own `with_pid` (it composes the SDXL VAE).
pub use pipeline::{SdxlLatentDecoder, PID_BACKBONE};

// The vendored, packed-detecting SDXL CLIP text-encoder tower (sc-9527, sc-9089j follow-up to the
// sc-9416 UNet packed-load): its Linear surface (attn q/k/v/out_proj, MLP fc1/fc2, bigG
// text_projection) routes through `candle_gen::quant` so the packed MLX tier's dual CLIP loads
// straight from the packed parts. A pure superset — a dense snapshot takes the stock path unchanged.
pub mod clip;

// Inference-side LoRA/LoKr adapter merge (sc-5165) — folds a trained adapter's delta into the dense
// UNet weights before the stock UNet is built (`pipeline` calls this on the adapter path). The candle
// twin of `mlx-gen-sdxl::adapters`; closes the train→infer loop with the trainer below.
mod adapters;
// The merge entry point + its report are public: the worker can introspect what merged (the candle
// analog of `mlx-gen-sdxl::apply_sdxl_adapters`'s report), and the trainer-verify lane
// (`tests/trainer_e2e.rs`) asserts a trained adapter merges into every target with nothing skipped.
pub use adapters::{merge_adapters, AdditiveReport, MergeReport};
// Adapters on a **packed** (pre-quantized MLX tier) UNet (sc-11103, epic 10765): the distill LoRA rides
// the packed Linears **additively** (`adapters::install_additive`, no dequant — the q4/q8 footprint
// survives) and any conv LoRA folds into the dense convs (`adapters::fold_conv_adapters`). This retired
// the sc-9528 dequant→fold→keep-dense path (`packed_adapters.rs`), which dequantized the FF (the bulk of
// the UNet) and defeated the point of the packed tier for SDXL-Lightning / RealVisXL-Lightning.

// IP-Adapter (sc-5491, epic 5480): the perceiver `Resampler` (`image_proj.*` → image/identity tokens)
// + the decoupled cross-attn K/V pairs (`ip_adapter.*`), the candle twin of `mlx-gen-sdxl::ip_adapter`.
// Built here (not in the InstantID glue crate) so the SDXL IP-Adapter-Plus path (sc-5488) reuses them.
// sc-5488 adds the CLIP-ViT image preprocessing + the `IpImageEncoder` (CLIP image encoder → Resampler).
pub mod ip_adapter;
// CLIP ViT vision tower (sc-5488) — the IP-Adapter image encoder (ViT-H/14 for SDXL, ViT-L/14-336 for
// Kolors), the one net-new model the general IP-Adapter port needs (candle-gen had only the text CLIP).
pub mod vision_encoder;
pub use vision_encoder::{ClipVisionEncoder, VisionConfig};
// The safetensors key→Tensor map for the IP-Adapter / ControlNet loads (non-VarBuilder weights).
// Hoisted to the `candle-gen` core crate (F-060, sc-9044); re-exported here for source compatibility.
pub mod weights;

// Euler / Euler-ancestral sampler (sc-5491) — the InstantID/diffusers-SDXL solver the InstantID
// denoise loop runs (the txt2img `pipeline` runs the unified curated framework: DDIM eta=0 by
// default, sc-10826). Port of `mlx-gen-sdxl::sampler::EulerSampler`, with the ancestral noise
// injected (the loop owns the seeded RNG, sc-3673) and the schedule scalars in host f64 (no Python
// parity to hold ULP-for-ULP).
pub mod sampler;
pub use sampler::EulerAncestralSampler;

// The 4-channel SDXL/Kolors per-step latent preview seam (epic 16948, sc-16954) — the reused epic
// 16624 RGB fit plus the VE→fit-domain renormalization the ε/DDPM cohort needs. `candle-gen-kolors`
// projects through this module rather than restating the coefficients.
pub mod preview;

// InstantID denoise loop + the SDXL conditioning/prior/control/decode helpers (sc-5491) — the candle
// twin of `mlx-gen-sdxl::pipeline`'s `denoise_ip_control` family, composing the IP-Adapter UNet, the
// IdentityNet ControlNet, and the euler-ancestral sampler. Driven by the `candle-gen-instantid` glue.
pub mod denoise;
pub use denoise::{
    decode_image, decode_image_with_tiling, denoise_curated, denoise_curated_nag,
    denoise_ip_control, denoise_ip_multi_control, denoise_ip_multi_control_nag,
    preprocess_control_image, seeded_prior, seeded_sigma_prior, text_time_ids, ControlContext,
    Denoiser, SdxlAncestralDriver, SdxlAncestralForward,
};
pub use pipeline::{SdxlLightningDriver, SdxlLightningForward};

// Long-prompt chunk-and-concatenate for the CLIP encoders (sc-20528) — the A1111/compel "long prompt
// weighting" shape that lets every CLIP-conditioned SDXL family accept a prompt past CLIP's
// architectural 77-token window instead of hard-erroring. Shared by the txt2img `pipeline`, the
// InstantID `conditioning` conditioner, and the `training` caption encoder so the three cannot drift.
mod long_prompt;

// SDXL dual-CLIP conditioning (sc-5491) — penultimate hidden (cross-attn) + pooled text-embeds
// (add_embedding), the micro-conditioning the txt2img `pipeline` skips but `forward_instantid` needs.
pub mod conditioning;
pub use conditioning::SdxlConditioner;

// SDXL component loaders for InstantID (sc-5491) — the vendored UNet (+ add_embedding), the fp16-fix
// VAE, and a diffusers ControlNet, built from an SDXL snapshot. The candle twins of mlx-gen-sdxl's
// load_unet_dtype/load_vae/load_controlnet.
pub mod ldm;
pub mod loaders;
pub use loaders::{
    load_instantid_unet, load_instantid_unet_with_adapters, load_sdxl_controlnet, load_sdxl_vae,
    load_sdxl_vae_encoder, load_vendored_unet_with_adapters,
};

// The SDXL VAE decode path (sc-19753). Ported natively rather than reusing candle-transformers'
// `AutoEncoderKL`, whose decoder internals are private and therefore cannot host the layer-wise,
// normalization-correct bounded decode. Re-exported so the `candle-gen-instantid` glue can hold one
// as a field + pass it to `decode_image` without depending on candle-transformers directly.
pub mod vae_decoder;
pub use vae_decoder::SdxlVaeDecoder;

// The vendored UNet itself, re-exported so the `candle-gen-instantid` glue can hold one + drive its
// InstantID surface (install_ip_adapter / set_ip_context / forward_instantid via the denoise loop).
// `sdxl_unet_config` + `UNet2DConditionModelConfig`/`BlockConfig` are re-exported too so the Kolors
// IP-Adapter provider (sc-5488) can build the same vendored stack from the SDXL-family Kolors UNet.
pub use unet::{
    cross_nag_layout, sdxl_unet_config, BlockConfig, NagText, UNet2DConditionModel,
    UNet2DConditionModelConfig, VaeMomentsEncoder,
};

// SDXL IP-Adapter-Plus reference-image provider (sc-5488, epic 5480) — the [`ip_adapter`] +
// [`denoise`] stack composed without a face embedder / ControlNet: CLIP ViT-H image tokens → pure-IP
// denoise. The reference-conditioning sibling of the InstantID glue crate, but for plain SDXL/RealVisXL.
pub mod ip_provider;
pub use ip_provider::{
    IpAdapterSdxl, IpAdapterSdxlPaths, IpAdapterSdxlRequest, DEFAULT_IP_ADAPTER_SCALE,
};

/// SDXL IP-Adapter-Plus real-weight GPU validation (sc-5488) — env-driven, `#[ignore]`d integration
/// test (the analog of the InstantID Phase-5 harness).
#[cfg(test)]
mod ip_validate;

// SDXL img2img / inpaint / outpaint edit provider (sc-6037, epic 5480) — pixel-conditioned editing,
// the candle twin of the `mlx-gen-sdxl` edit path and the provider half that unblocks the worker
// img2img/edit/inpaint routing (sc-5487). Reuses the IP/InstantID denoise stack with the IP branch
// inert (no install) + the deterministic VAE moments-encoder init + a per-step inpaint mask blend.
pub mod edit_provider;
pub use edit_provider::{
    SdxlEdit, SdxlEditPaths, SdxlEditRequest, DEFAULT_EDIT_STRENGTH, DEFAULT_INPAINT_STRENGTH,
};

// SDXL-family tile-ControlNet img2img provider for the image-detail utility (sc-18480). Kept as an
// explicit route instead of widening the generic `sdxl` descriptor to arbitrary ControlNet shapes.
pub mod detail_provider;
pub use detail_provider::{SdxlDetail, SdxlDetailPaths, SdxlDetailRequest};

/// SDXL edit (img2img / inpaint / outpaint) real-weight GPU validation (sc-6037) — env-driven,
/// `#[ignore]`d integration test (the analog of the IP-Adapter Phase-5 harness).
#[cfg(test)]
mod edit_validate;

// Route-level NAG proofs for the composed edit, detail and ControlNet routes (gated, registered).
#[cfg(test)]
mod nag_route_proofs;

// Weight-free NAG workspace pricing at the long-prompt window count (SW-7522).
#[cfg(test)]
mod nag_price_tests;

// Vendored, training-adapted SDXL UNet + VAE-encode stack (sc-5165) — used by the native LoRA/LoKr
// trainer below. Inference continues to use the stock candle-transformers UNet via `pipeline`; the
// vendored copy retains some unused upstream surface (decoder blocks, the additional-residuals
// forward), hence `allow(dead_code)`.
#[allow(dead_code)]
mod unet;

// The InstantID inference surface built on the vendored UNet (sc-5491, epic 5480): the SDXL ControlNet
// branch (the IdentityNet) — an encoder copy + conditioning embedding + zero-conv heads producing the
// scaled down/mid residuals the InstantID UNet adds in. Re-exported so the `candle-gen-instantid` glue
// crate composes it; also the SDXL ControlNet building block sc-5489 reuses.
pub use unet::{ControlNet, ControlNetConfig, ControlResiduals};

// The native candle SDXL LoRA/LoKr trainer (sc-5165) implements `gen_core::Trainer` and is included
// in the explicit family catalog.
mod training;
pub use training::{load_trainer, trainer_descriptor, SdxlTrainer};

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device};
use candle_gen::gen_core::generator::{
    ExecutionFact, ExecutionIdentity, ExecutionRandomness, ExecutionReplaySupport,
    ResolvedExecutionIdentity,
};
use candle_gen::gen_core::{
    self, AdapterSpec, GenerationOutput, GenerationRequest, Generator, LoadSpec, Modality,
    ModelDescriptor, PidWeights, Progress, Quant, WeightsSource,
};

use control_provider::SdxlControlGenerator;
use pipeline::{Components, Pipeline, SdxlComponents};

/// Registry id — matches the SceneWorks worker's `payload.model` (`MODEL_TABLE["sdxl"]`). The
/// worker maps both `sdxl` and `realvisxl` onto engine id `"sdxl"`, so — exactly like
/// `mlx-gen-sdxl` — this crate registers a SINGLE descriptor under `"sdxl"`.
pub const MODEL_ID: &str = "sdxl";

/// The no-adapter 1024² DDIM dense and q4 routes were each qualified with two
/// fresh final PNGs on one physical GPU and a pinned runtime. Other SDXL routes
/// retain their typed refusal.
fn qualified_replay_route(
    req: &GenerationRequest,
    identity: &ResolvedExecutionIdentity,
    tier: Option<Quant>,
) -> bool {
    let generic_refusal = "candle-execution-v1 observes execution choices but has no provider/runtime deterministic-kernel attestation; exact replay is not supported";
    if !matches!(&identity.deterministic_replay, ExecutionReplaySupport::NonDeterministic { reason } if reason == generic_refusal)
        || identity.provider_id != MODEL_ID
        || identity.backend != "candle"
        || identity.runtime_id != "candle-execution-v1"
        || identity.output_units != 1
        || req.width != 1024
        || req.height != 1024
        || req.count != 1
        || req.steps != Some(20)
        || req.guidance.map(f32::to_bits) != Some(7.5f32.to_bits())
        || req.sampler.as_deref() != Some("ddim")
        || req.scheduler.as_deref() != Some("normal")
        || req.seed.is_none()
        || req.enhance_prompt
        || !req.conditioning.is_empty()
        || !req.prompt_batch.is_empty()
        || req.extensions.moss_image.is_some()
    {
        return false;
    }
    let ExecutionFact::Resolved { value: sampling } = &identity.sampling else {
        return false;
    };
    let ExecutionFact::Resolved { value: schedule } = &identity.schedule else {
        return false;
    };
    let ExecutionFact::Resolved { value: geometry } = &identity.geometry else {
        return false;
    };
    let ExecutionFact::Resolved { value: quality } = &identity.quality_policy else {
        return false;
    };
    let ExecutionRandomness::Draws { scheme, draws } = &identity.randomness else {
        return false;
    };
    let representations = match tier {
        None => ["dense", "dense", "dense"],
        Some(Quant::Q4) => ["packed_or_imported", "packed_or_imported", "packed"],
        _ => return false,
    };
    sampling == &serde_json::json!(["ddim"])
        && schedule.as_array().is_some_and(|entries| {
            entries.len() == 1
                && entries[0]["sampler"] == "ddim"
                && entries[0]["schedule"]["count"] == 21
                && entries[0]["schedule"]["element"] == "f32_le_bits"
        })
        && geometry
            == &serde_json::json!([{"width":1024,"height":1024,"channels":3,"format":"rgb8"}])
        && quality["compute"].as_array().is_some_and(|entries| {
            entries.iter().any(|entry| {
                entry["device"]
                    .as_str()
                    .is_some_and(|device| device.starts_with("Cuda"))
            })
        })
        && [
            "sdxl/clip_l/representation",
            "sdxl/clip_bigg/representation",
            "sdxl/unet/representation",
        ]
        .iter()
        .zip(representations)
        .all(|(key, representation)| {
            quality["operations"][key]
                .as_array()
                .is_some_and(|observations| {
                    observations.len() == 1 && observations[0]["value"] == representation
                })
        })
        && scheme
            == "candle-ordered-provider-streams-v1:rand-0.9-StdRng-rand_distr-StandardNormal-f32"
        && matches!(draws.as_slice(), [outer, inner]
            if outer.output_index == 0
                && outer.purpose == "image_initial_noise"
                && outer.seed == req.seed
                && outer.noise_sha256.is_none()
                && inner.output_index == 0
                && inner.purpose == "sdxl/pipeline"
                && inner.seed == req.seed
                && inner.noise_sha256.is_none())
}

pub use memory_strategy::{
    controlnet_resident_bytes,
    provider_contract_for_spec,
    resolved_numeric_tier,
    // Exported so the sibling providers that load *this* crate's vendored SDXL UNet + VAE
    // (candle-gen-instantid, sc-5491) publish the identical architecture axes at their own pinned
    // activation width rather than duplicating the geometry constants.
    sdxl_unet_family_architecture_facts,
    snapshot_backbone_resident_bytes,
    SdxlArtifactSeal,
    SdxlSurface,
    REQUEST_EVIDENCE_REVISION,
    SDXL_ROUTES,
};

/// SDXL works in latent space at /8: both dims must be multiples of 8. Exposed as the pinned-engine
/// stride SceneWorks ties each advertised SDXL image bucket to (sc-12612), mirroring
/// `wan::config::SIZE_MULTIPLE_14B`. `validate` enforces exactly this value, so the const cannot drift
/// from the check; the bespoke edit provider imports this same crate-root const.
pub const SIZE_MULTIPLE: u32 = 8;

/// Enable/disable fused flash-attention (sc-3674): a thin wrapper over the **one** process-wide
/// switch, [`candle_gen::fused_attention::set_flash_attention_enabled`] (SW-6130), which every
/// candle provider's shared attention helpers read per call — so this is not SDXL-scoped, and it
/// takes effect at the next attention call rather than at pipeline load. Retained as worker API.
/// Default **on**. It has no effect on a build without `candle-gen/flash-attn`, or on SDXL
/// attention whose operands the UNet upcasts to f32 (the fused kernel is bf16/f16 only).
pub fn set_flash_attn(on: bool) {
    candle_gen::fused_attention::set_flash_attention_enabled(on);
}

/// Whether fused flash-attention is currently enabled: the shared switch
/// ([`candle_gen::fused_attention::flash_attention_enabled`]) behind [`set_flash_attn`].
pub fn flash_attn_enabled() -> bool {
    candle_gen::fused_attention::flash_attention_enabled()
}

/// Process-global VAE-tiling runtime toggle (sc-4987). When on, the VAE decode tiles the latent into
/// overlapping 64²-latent (512²-output) tiles and trapezoidally blends the seams — bounding the
/// decode's peak VRAM to one tile (the tallest single allocation at 1024², for torch-parity). Unlike
/// flash-attn there is no build feature: it is pure candle, so the switch alone decides. It only
/// *fires* above 512² output (smaller renders stay monolithic), so leaving it on is free at/below
/// 512². The SceneWorks worker/UI drives it; default **on** to hit the <12 GiB target out of the box.
static VAE_TILING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Enable/disable VAE tiling for subsequent decodes (sc-4987). Process-global; the worker drives it
/// from its backend setting. Off restores the monolithic single-pass decode (higher peak VRAM).
pub fn set_vae_tiling(on: bool) {
    VAE_TILING.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether VAE tiling is currently enabled (the runtime toggle, [`set_vae_tiling`]). The pipeline
/// additionally only tiles when the output exceeds the 512² threshold, so this returning `true` does
/// not change ≤512² output.
pub fn vae_tiling_enabled() -> bool {
    VAE_TILING.load(std::sync::atomic::Ordering::Relaxed)
}

/// A lazily loaded Candle SDXL generator. Resident execution caches both CLIP towers, UNet,
/// VAE and optional PiD together. Sequential execution releases the towers, UNet and decoder
/// in phase order and leaves no heavy request cache behind.
pub struct SdxlGenerator {
    descriptor: ModelDescriptor,
    root: PathBuf,
    device: Device,
    dtype: DType,
    /// LoRA/LoKr adapters to merge into the UNet weights at first-`generate` component load (sc-5165).
    /// Fixed for the generator's lifetime (from the `LoadSpec`), so they sit outside the component
    /// cache key. Empty ⇒ the stock no-adapter UNet load.
    adapters: Vec<AdapterSpec>,
    /// The `LoadSpec::pid` component captured at load (epic 7840 / sc-7853), threaded into the lazy
    /// component build so the PiD engine loads once alongside the UNet/VAE. `None` when not opted in.
    pid_spec: Option<PidWeights>,
    /// The three caller-staged SDXL components (epic 13657, sc-13663): the CLIP-L/bigG tokenizers +
    /// the fp16-fix VAE, validated at [`load`] and threaded into the lazy tokenizer/UNet+VAE build in
    /// place of the deleted render-path self-fetch.
    component_paths: SdxlComponents,
    /// Cached UNet and VAE. The lock is held for lookup or one-time load, never for denoising.
    components: Mutex<Option<Components>>,
    text_models: Mutex<Option<Arc<(conditioning::ClipTower, conditioning::ClipTower)>>>,
    /// Serialize cache transitions so a staged request cannot overlap a warm resident borrow.
    request: Mutex<()>,
    /// Cached dual CLIP tokenizers, loaded+parsed once and reused across `generate` calls (sc-8991 /
    /// F-011) rather than re-reading `tokenizer.json` from the staged component on every text encode. Shared
    /// behind an `Arc` (model-agnostic); `lock_recover` mirrors the components-cache poison recovery.
    tokenizers: Mutex<Option<Arc<pipeline::SdxlTokenizers>>>,
    ldm: Option<Arc<ldm::LdmComponents>>,
    /// Exact source token retained for the lifetime of an imported fused checkpoint. The checkpoint
    /// is split eagerly, but retaining the token keeps deferred component/adaptor materialization
    /// tied to the same caller-prepared identity.
    _ldm_source_pin: Option<gen_core::PinnedWeightsFile>,
    /// Complete prepared-file set, reused when the lazy UNet/VAE + adapter component cache fills.
    file_pin_spec: LoadSpec,
    /// Real load-time affine fold for an imported fused checkpoint. Snapshot directories select
    /// their packed tier on disk and leave this unset.
    quant: Option<Quant>,
    memory_contract: Option<gen_core::MemoryProviderContract>,
    artifact_seal: Option<SdxlArtifactSeal>,
}

impl SdxlGenerator {
    /// Get the cached UNet/VAE, loading them on a miss.
    fn components(&self, pipe: &Pipeline) -> gen_core::Result<Components> {
        // sc-9015 / F-031: recover from a poisoned lock (overwrite-on-miss cache; a prior panic
        // while locked must not turn every later `generate` into a panic).
        let mut guard = candle_gen::lock_recover(&self.components);
        if let Some(comps) = guard.as_ref() {
            return Ok(comps.clone());
        }
        let comps = self
            .file_pin_spec
            .read_prepared_files_unchanged(|| pipe.load_components())?;
        *guard = Some(comps.clone());
        Ok(comps)
    }

    /// Get the cached dual CLIP tokenizers, loading (and caching) them on a miss (sc-8991 / F-011). The
    /// tokenizers are model-agnostic (fixed upstream repos) so a single pair serves every request; parsing
    /// them once here removes the tens-of-ms `tokenizer.json` re-parse the per-encode load did. The
    /// shared [`candle_gen::cached`] read-through recovers a poisoned lock internally (the F-031 idiom).
    fn tokenizers(&self) -> gen_core::Result<Arc<pipeline::SdxlTokenizers>> {
        self.file_pin_spec.read_prepared_files_unchanged(|| {
            candle_gen::cached(&self.tokenizers, || {
                Ok(Arc::new(pipeline::SdxlTokenizers::load(
                    &self.component_paths.tokenizer_clip_l,
                    &self.component_paths.tokenizer_clip_bigg,
                )?))
            })
        })
    }

    fn run_generate(
        &self,
        req: &GenerationRequest,
        plan: Option<&gen_core::RenderPlan>,
        mut run: Option<gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let allow_planned_reference = plan.is_some_and(|p| p.produced_reference().is_some());
        if allow_planned_reference {
            validate_sdxl_request(&self.descriptor, Some(&self.file_pin_spec), req, true)?;
        } else {
            self.validate(req)?;
        }
        if let Some(plan) = plan {
            plan.check_request(&self.descriptor, req)?;
            plan.check_load_compatible(&self.file_pin_spec)?;
        }
        if let Some(seal) = &self.artifact_seal {
            seal.ensure_unchanged()?;
        }
        let _request = candle_gen::lock_recover(&self.request);
        let staged = staged_execution(self.file_pin_spec.offload_policy, req.memory);
        let stream_window_size = {
            let mem = req.memory.unwrap_or_default();
            if mem.stream_transformer_blocks {
                if !staged {
                    return Err(gen_core::Error::Unsupported(format!(
                        "{}: stream_transformer_blocks requires stage_residency=true",
                        self.descriptor.id
                    )));
                }
                if self.file_pin_spec.load_shape != gen_core::LoadShape::DeferredMaterialization {
                    return Err(gen_core::Error::Unsupported(format!(
                        "{}: stream_transformer_blocks requires LoadShape::DeferredMaterialization",
                        self.descriptor.id
                    )));
                }
                if !self.adapters.is_empty() || self.ldm.is_some() {
                    return Err(gen_core::Error::Unsupported(format!(
                        "{}: stream_transformer_blocks requires a clean directory snapshot without runtime adapters",
                        self.descriptor.id
                    )));
                }
                if let Some(component) = mem.transformer_window_component {
                    if component != gen_core::TransformerComponent::Dit {
                        return Err(gen_core::Error::Unsupported(format!(
                            "{}: transformer_window_component={component:?} is unsupported (expected Dit)",
                            self.descriptor.id
                        )));
                    }
                }
                let window = mem
                    .transformer_window_size
                    .unwrap_or(memory_strategy::TRANSFORMER_WINDOW_SIZE);
                if !memory_strategy::TRANSFORMER_WINDOW_SIZES.contains(&window) {
                    return Err(gen_core::Error::Unsupported(format!(
                        "{}: transformer_window_size={window} is outside published domain",
                        self.descriptor.id
                    )));
                }
                Some(window as usize)
            } else {
                if mem.transformer_window_size.is_some()
                    || mem.transformer_window_component.is_some()
                {
                    return Err(gen_core::Error::Unsupported(format!(
                        "{}: transformer window parameters require stream_transformer_blocks=true",
                        self.descriptor.id
                    )));
                }
                None
            }
        };
        let mut effective_req = req.clone();
        effective_req.seed = Some(resolve_effective_seed(req, plan));
        if staged {
            effective_req
                .memory
                .get_or_insert_with(|| gen_core::GenerationMemory {
                    tile_vae_decode: crate::vae_tiling_enabled(),
                    ..Default::default()
                })
                .stage_residency = true;
        }
        let req = &effective_req;
        candle_gen::residency::check_cancel(&req.cancel)?;
        if staged {
            clear_resident_caches(&self.components, &self.text_models, || {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
            })?;
        }
        let pipe = Pipeline::load(
            &self.root,
            &self.device,
            self.dtype,
            req.width,
            req.height,
            &self.adapters,
            self.pid_spec.clone(),
            self.component_paths.vae_fp16_fix.clone(),
            self.ldm.clone(),
            self.quant,
        )?;
        // NAG encodes its own negative prompt in the uncond row and binds it to the cross-attention;
        // the denoise then runs CFG off over the cond row.
        let nag = self.descriptor.capabilities.resolve_nag(req)?;
        let negative = req.negative_conditioning_prompt(true).unwrap_or_default();
        let bind_nag = |text: pipeline::TextConditioning| match nag {
            Some(config) => text.with_nag(config),
            None => Ok(text),
        };
        verify_artifacts(&self.artifact_seal)?;
        let tokenizers = self.tokenizers()?;
        let images = with_request_attention_budget(req, || -> candle_gen::Result<_> {
            if staged {
                // The shared driver synchronizes before every phase's owner is dropped, including
                // body failures. Only small embeddings/latents cross the boundaries.
                let mut state = (None, Vec::new(), on_progress, run.as_mut());
                let images = candle_gen::residency::run_three_stage_sequential(
                    &mut state,
                    |_| Ok(()),
                    |_, state| {
                        candle_gen::residency::check_cancel(&req.cancel)?;
                        verify_artifacts(&self.artifact_seal)?;
                        let mut encode_text = || {
                            self.file_pin_spec.read_prepared_files_unchanged(|| {
                                pipe.text_embeddings(&tokenizers, &req.prompt, negative, state.2)
                            })
                        };
                        let encoded = if let Some(ref mut run) = state.3 {
                            run.encode(&mut encode_text)?
                        } else {
                            encode_text()?
                        };
                        state.0 = Some(bind_nag(encoded)?);
                        Ok(())
                    },
                    |_| {
                        candle_gen::residency::check_cancel(&req.cancel)?;
                        verify_artifacts(&self.artifact_seal)?;
                        self.file_pin_spec.read_prepared_files_unchanged(
                            || match stream_window_size {
                                Some(window_size) => pipe.load_unet_streamed(window_size),
                                None => pipe.load_unet(),
                            },
                        )
                    },
                    |unet, state| {
                        if let Some(ref run) = state.3 {
                            run.begin_rendering()
                                .map_err(candle_gen::CandleError::from)?;
                        }
                        state.1 = pipe.denoise_images(
                            req,
                            state.0.as_ref().ok_or_else(|| {
                                candle_gen::CandleError::Msg(
                                    "sdxl: missing text phase output".into(),
                                )
                            })?,
                            unet,
                            state.3.as_deref(),
                            state.2,
                        )?;
                        state.0.take();
                        Ok(())
                    },
                    |_| {
                        candle_gen::residency::check_cancel(&req.cancel)?;
                        verify_artifacts(&self.artifact_seal)?;
                        self.file_pin_spec
                            .read_prepared_files_unchanged(|| pipe.load_decoders())
                    },
                    |(vae, pid), state| {
                        pipe.decode_images(
                            req,
                            &state.1,
                            vae,
                            pid.as_deref(),
                            state.3.as_deref(),
                            state.2,
                        )
                    },
                    || {
                        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                        )
                    },
                )?;
                if let Some(ref run) = state.3 {
                    run.finish_rendering();
                }
                Ok(images)
            } else {
                let text = self.file_pin_spec.read_prepared_files_unchanged(|| {
                    candle_gen::cached(&self.text_models, || -> candle_gen::Result<Arc<_>> {
                        Ok(Arc::new(pipe.load_text_models()?))
                    })
                })?;
                verify_artifacts(&self.artifact_seal)?;
                let components = self
                    .components(&pipe)
                    .map_err(candle_gen::CandleError::from)?;
                let result = (|| {
                    let embeddings = if let Some(ref mut run) = run {
                        run.encode(|| {
                            candle_gen::gen_core::with_prompt_encoding(on_progress, || {
                                pipe.text_embeddings_resident(
                                    &tokenizers,
                                    &text,
                                    &req.prompt,
                                    negative,
                                )
                            })
                        })?
                    } else {
                        candle_gen::gen_core::with_prompt_encoding(on_progress, || {
                            pipe.text_embeddings_resident(&tokenizers, &text, &req.prompt, negative)
                        })?
                    };
                    let embeddings = bind_nag(embeddings)?;
                    if let Some(ref run) = run {
                        run.begin_rendering()
                            .map_err(candle_gen::CandleError::from)?;
                    }
                    let images = pipe.render(
                        req,
                        &embeddings,
                        &components.unet,
                        &components.vae,
                        components.pid.as_deref(),
                        run.as_ref(),
                        on_progress,
                    )?;
                    if let Some(ref run) = run {
                        run.finish_rendering();
                    }
                    Ok(images)
                })();
                candle_gen::residency::synchronize_result(&self.device, result)
            }
        })?;
        Ok(GenerationOutput::Images(images))
    }
}

pub(crate) fn validate_low_res_start_sdxl(
    spec: Option<&LoadSpec>,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    let Some(low_res) = req.features.low_res_start.as_ref() else {
        return Ok(());
    };
    if spec.is_some_and(|s| {
        s.control.is_some()
            || !s.extra_controls.is_empty()
            || s.ip_adapter.is_some()
            || s.identity.is_some()
    }) {
        return Err(gen_core::Error::Unsupported(
            "sdxl: low_res_start conflicts with ControlNet, IP-Adapter, or InstantID load specs"
                .into(),
        ));
    }
    if req.conditioning.iter().any(|c| {
        matches!(
            c,
            gen_core::Conditioning::Control { .. } | gen_core::Conditioning::Mask { .. }
        )
    }) {
        return Err(gen_core::Error::Unsupported(
            "sdxl: low_res_start conflicts with pass-0 ControlNet or inpaint Mask conditioning"
                .into(),
        ));
    }
    if matches!(
        req.sampler.as_deref(),
        Some(pipeline::LIGHTNING_SAMPLER | "hyper")
    ) {
        return Err(gen_core::Error::Unsupported(
            "sdxl: low_res_start is supported only on the curated shared-driver sampler path, not distilled acceleration samplers (lightning/hyper)".into(),
        ));
    }
    if req.scheduler.as_deref() == Some("discrete") {
        return Err(gen_core::Error::Unsupported(
            "sdxl: low_res_start is supported only on curated schedules, not the native discrete schedule".into(),
        ));
    }
    if let Some(sampler) = req.sampler.as_deref() {
        if gen_core::sampling::Solver::from_name(sampler).is_none() {
            return Err(gen_core::Error::Unsupported(format!(
                "sdxl: low_res_start is not supported with non-curated sampler {sampler:?}"
            )));
        }
    }
    if let Some(scheduler) = req.scheduler.as_deref() {
        if gen_core::sampling::Scheduler::from_name(scheduler).is_none() {
            return Err(gen_core::Error::Unsupported(format!(
                "sdxl: low_res_start is not supported with non-curated scheduler {scheduler:?}"
            )));
        }
    }
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg(
            "sdxl: steps must be >= 1 (an explicit 0 renders undenoised noise)".into(),
        ));
    }
    let steps = req.steps.unwrap_or(30) as usize;
    let sched = pipeline::sdxl_alpha_schedule().map_err(gen_core::Error::from)?;
    let ms = gen_core::sampling::DiscreteModelSampling::sdxl(&sched);
    let native =
        gen_core::sampling::schedule_sigmas(gen_core::sampling::Scheduler::Normal, &ms, steps);
    let mut sigmas = candle_gen::resolve_schedule(req.scheduler.as_deref(), &ms, steps, &native);
    if req.source_image.is_some() {
        let raw_strength = req.strength.unwrap_or(DEFAULT_EDIT_STRENGTH);
        let start_step = gen_core::resolve_img2img_init_time_step(
            sigmas.len().saturating_sub(1),
            Some(raw_strength),
        )?;
        sigmas = sigmas[start_step..].to_vec();
    }
    let executed_steps = sigmas.len().saturating_sub(1);
    let desc = plain_descriptor();
    low_res.resolve_for_descriptor(&desc, req, executed_steps, SIZE_MULTIPLE)?;
    Ok(())
}

fn resolve_effective_seed(req: &GenerationRequest, plan: Option<&gen_core::RenderPlan>) -> u64 {
    plan.map_or_else(
        || req.seed.unwrap_or_else(gen_core::default_seed),
        |p| p.base_seed(),
    )
}

/// Extract the img2img reference input for planned SDXL execution (`SW-6966` / `SW-6967`).
///
/// Accepts either legacy `req.source_image` (with empty `req.conditioning`) or a single
/// `Conditioning::Reference` entry produced by `MultiPassRenderPlan::compile_image_refinement`
/// (with `req.source_image == None`). Standalone `SdxlGenerator::validate` continues to refuse
/// standalone `Conditioning::Reference` because `plain_descriptor().capabilities.conditioning` is
/// empty.
pub(crate) fn planned_reference_input(
    req: &GenerationRequest,
) -> gen_core::Result<Option<(&gen_core::Image, Option<f32>)>> {
    if req.conditioning.is_empty() {
        return Ok(req.source_image.as_ref().map(|img| (img, req.strength)));
    }
    if req.source_image.is_none() && req.conditioning.len() == 1 {
        if let gen_core::Conditioning::Reference { image, strength } = &req.conditioning[0] {
            return Ok(Some((image, strength.or(req.strength))));
        }
    }
    plain_descriptor()
        .capabilities
        .validate_request(MODEL_ID, req)?;
    Ok(None)
}

fn validate_sdxl_request(
    descriptor: &ModelDescriptor,
    spec: Option<&LoadSpec>,
    req: &GenerationRequest,
    allow_planned_reference: bool,
) -> gen_core::Result<()> {
    validate_low_res_start_sdxl(spec, req)?;
    if allow_planned_reference
        && req.source_image.is_none()
        && req.conditioning.len() == 1
        && matches!(
            &req.conditioning[0],
            gen_core::Conditioning::Reference { .. }
        )
    {
        let mut caps = descriptor.capabilities.clone();
        caps.conditioning = vec![gen_core::ConditioningKind::Reference];
        caps.validate_request(MODEL_ID, req)?;
    } else {
        descriptor.capabilities.validate_request(MODEL_ID, req)?;
    }
    if req.prompt.is_empty() {
        return Err(gen_core::Error::Msg(
            "sdxl: prompt must not be empty".into(),
        ));
    }
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg(
            "sdxl: steps must be >= 1 (an explicit 0 renders undenoised noise)".into(),
        ));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "sdxl: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    if req.sampler.as_deref() == Some(pipeline::LIGHTNING_SAMPLER) {
        if let Some(sched) = req.scheduler.as_deref() {
            let recognized = gen_core::sampling::Scheduler::from_name(sched);
            if recognized.is_some_and(|s| s != gen_core::sampling::Scheduler::Normal) {
                return Err(gen_core::Error::Msg(format!(
                    "sdxl: the `lightning` sampler uses its own fixed trailing schedule and \
                     ignores the `scheduler` axis (got `{sched}`) — omit `scheduler` (or use \
                     `normal`) for lightning"
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn compile_sdxl(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    compile_sdxl_for_mode(spec, req, true)
}

fn compile_sdxl_for_mode(
    spec: &LoadSpec,
    req: &GenerationRequest,
    allow_exact_load: bool,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    validate_low_res_start_sdxl(Some(spec), req)?;
    if spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.identity.is_some()
        || req.conditioning.iter().any(|c| {
            matches!(
                c,
                gen_core::Conditioning::Control { .. } | gen_core::Conditioning::Mask { .. }
            )
        })
        || req.sampler.as_deref() == Some("hyper")
        || req.scheduler.as_deref() == Some("discrete")
    {
        return Ok(None);
    }
    let desc = plain_descriptor();
    validate_sdxl_request(&desc, Some(spec), req, true)?;
    let reference = planned_reference_input(req)?;
    let is_lightning = req.sampler.as_deref() == Some(pipeline::LIGHTNING_SAMPLER);

    let (sigmas, executed_steps, sampler_name, guidance): (Vec<f32>, usize, &'static str, f32) =
        if is_lightning {
            if reference.is_some() {
                return Ok(None);
            }
            use candle_gen::gen_core::sampling::SamplerPolicy;
            let steps =
                req.steps
                    .unwrap_or(pipeline::LIGHTNING_DEFAULT_STEPS as u32) as usize;
            let policy = pipeline::lightning_policy(steps).map_err(gen_core::Error::from)?;
            let sigmas: Vec<f32> = (0..=policy.num_steps())
                .filter_map(|i| policy.sigma(i))
                .collect();
            let executed_steps = policy.num_steps();
            (sigmas, executed_steps, pipeline::LIGHTNING_SAMPLER, 1.0)
        } else {
            if req
                .sampler
                .as_deref()
                .is_some_and(|s| gen_core::sampling::Solver::from_name(s).is_none())
                || req
                    .scheduler
                    .as_deref()
                    .is_some_and(|s| gen_core::sampling::Scheduler::from_name(s).is_none())
            {
                return Ok(None);
            }
            let solver = req
                .sampler
                .as_deref()
                .and_then(gen_core::sampling::Solver::from_name)
                .unwrap_or(gen_core::sampling::Solver::Ddim);
            let steps = req.steps.unwrap_or(30) as usize;
            let sched = pipeline::sdxl_alpha_schedule().map_err(gen_core::Error::from)?;
            let ms = gen_core::sampling::DiscreteModelSampling::sdxl(&sched);
            let native = gen_core::sampling::schedule_sigmas(
                gen_core::sampling::Scheduler::Normal,
                &ms,
                steps,
            );
            let mut sigmas =
                candle_gen::resolve_schedule(req.scheduler.as_deref(), &ms, steps, &native);
            if let Some((_, strength_opt)) = reference {
                let raw_strength = strength_opt.unwrap_or(DEFAULT_EDIT_STRENGTH);
                let start_step = gen_core::resolve_img2img_init_time_step(
                    sigmas.len().saturating_sub(1),
                    Some(raw_strength),
                )?;
                sigmas = sigmas[start_step..].to_vec();
            }
            let executed_steps = sigmas.len().saturating_sub(1);
            if executed_steps == 0 && req.features.low_res_start.is_none() {
                return Ok(None);
            }
            (
                sigmas,
                executed_steps,
                solver.name(),
                req.guidance.unwrap_or(7.0),
            )
        };

    let pass = gen_core::render::PackedImagePass {
        pixel_stride: SIZE_MULTIPLE,
        token_width: 4,
        sampler: sampler_name,
        guidance,
        sigmas,
        executed_steps,
        capture_sigma: 0.0,
    };
    let pins = spec.prepared_file_pins();
    let use_exact_load = allow_exact_load
        && (pins.is_finalized() || pins.is_prepared() || spec.file_source_paths().is_empty());
    let plan = if use_exact_load {
        gen_core::RenderPlan::packed_image_trajectory_with_exact_load(&desc, spec, req, pass)?
    } else {
        gen_core::RenderPlan::packed_image_trajectory(&desc, req, pass)?.bind_load(spec)
    };
    Ok(Some(plan))
}

impl SdxlGenerator {
    fn finalize_completed_generation(
        &self,
        req: &GenerationRequest,
        mut completed: candle_gen::gen_core::generator::CompletedGeneration,
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        if self.adapters.is_empty()
            && self.pid_spec.is_none()
            && self.ldm.is_none()
            && self.quant.is_none()
            && self.dtype == DType::F16
        {
            if let (ExecutionIdentity::Resolved { identity }, Ok(tier)) = (
                &mut completed.execution,
                resolved_numeric_tier(&self.file_pin_spec),
            ) {
                if qualified_replay_route(req, identity, tier.quant) {
                    identity.deterministic_replay = ExecutionReplaySupport::Deterministic {
                        scope: "same_device_pinned_runtime".into(),
                    };
                }
            }
        }
        gen_core::generator::CompletedGeneration::new(
            completed.generation,
            completed.execution,
            self.descriptor(),
        )
    }

    fn effective_request<'r>(
        req: &'r GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
    ) -> std::borrow::Cow<'r, GenerationRequest> {
        let effective_memory = execution
            .and_then(|exec| exec.effective_memory_for(req))
            .or(req.memory);
        if effective_memory != req.memory {
            let mut cloned = req.clone();
            cloned.memory = effective_memory;
            std::borrow::Cow::Owned(cloned)
        } else {
            std::borrow::Cow::Borrowed(req)
        }
    }
}

impl Generator for SdxlGenerator {
    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        if let Some(plan) = compile_sdxl_for_mode(&self.file_pin_spec, req, false)? {
            return self.generate_planned_with_execution(req, &plan, None, None, on_progress);
        }
        let completed = candle_gen::execution::capture_with(self, req, on_progress, || {
            candle_gen::execution::unobserved_adapters(
                self.adapters.len(),
                "candle-gen-sdxl/src/lib.rs",
            );
            candle_gen::execution::policy("loaded/dtype", format!("{:?}", self.dtype).into());
            candle_gen::execution::policy("loaded/quant", format!("{:?}", self.quant).into());
        })?;
        self.finalize_completed_generation(req, completed)
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        if let Some(plan) = compile_sdxl_for_mode(&self.file_pin_spec, req, false)? {
            return self.generate_planned_with_memory_execution(
                req,
                &plan,
                None,
                None,
                on_progress,
            );
        }
        let output = self.run_generate(req, None, None, on_progress)?;
        let mut report = gen_core::GenerationReport::from_output(output);
        report.nag = nag_execution_report(&self.descriptor, req, None)?;
        Ok(report)
    }

    fn generate_planned_with_memory_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let req = Self::effective_request(req, execution);
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(
                exec.observer()
                    .with_decode_validator(memory_strategy::sdxl_decode_validator()),
            ),
            _ => None,
        };
        let active_observer: Option<&mut dyn gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn gen_core::PhaseObserver),
        };
        let run = gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer);
        let output = self.run_generate(req.as_ref(), Some(plan), Some(run), on_progress)?;
        let mut report = gen_core::GenerationReport::from_output(output);
        report.low_res_start = plan.low_res_start_execution_report("f16", 4, "base_unet")?;
        report.nag = nag_execution_report(&self.descriptor, req.as_ref(), Some(plan))?;
        Ok(report)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        let completed = candle_gen::execution::capture_planned_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || {
                candle_gen::execution::unobserved_adapters(
                    self.adapters.len(),
                    "candle-gen-sdxl/src/lib.rs",
                );
                candle_gen::execution::policy("loaded/dtype", format!("{:?}", self.dtype).into());
                candle_gen::execution::policy("loaded/quant", format!("{:?}", self.quant).into());
            },
        )?;
        self.finalize_completed_generation(req, completed)
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory_contract.as_ref()
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        let Some(contract) = self.memory_contract.as_ref() else {
            return gen_core::default_memory_strategy_safety_check(
                &gen_core::MemoryProviderContract::compatibility_default(
                    MODEL_ID,
                    memory_strategy::backend(),
                ),
                context,
            );
        };
        memory_strategy::safety_check(contract, context, self.artifact_seal.as_ref())
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let Some(contract) = self.memory_contract.as_ref() else {
            return Ok(None);
        };
        let seal = self.artifact_seal.as_ref().ok_or_else(|| {
            gen_core::Error::Unsupported(
                "sdxl: authoritative memory contract has no artifact seal".into(),
            )
        })?;
        seal.ensure_unchanged()?;
        memory_strategy::validate_context(contract, context, seal)?;
        memory_strategy::prepare_admitted_execution(self.device.clone(), contract, context)
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_sdxl_request(&self.descriptor, Some(&self.file_pin_spec), req, false)
    }

    /// The long-prompt chunker reads `77 x windows` caption rows on both NAG captions; price the
    /// exact request-wide window count from the generator's cached tokenizers (no weights).
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        gen_core_family::sdxl_nag::clip_windowed_nag_workspace_bytes(
            &self.descriptor.capabilities,
            req,
            &req.prompt,
            |prompt, negative| {
                Some(
                    self.tokenizers()
                        .and_then(|toks| Ok(toks.common_window_count(prompt, negative)? as u64)),
                )
            },
        )
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_report(req, on_progress)?
            .output
            .ok_or_else(|| gen_core::Error::Msg("sdxl: generator returned no output".into()))
    }
}

/// The NAG receipt of a finished render: the resolved controls and the denoise steps they guided.
fn nag_execution_report(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    plan: Option<&gen_core::RenderPlan>,
) -> gen_core::Result<Option<gen_core::NagExecutionReport>> {
    let Some(config) = descriptor.capabilities.resolve_nag(req)? else {
        return Ok(None);
    };
    let steps = match plan {
        Some(plan) => plan.executed_steps(),
        None => {
            let steps = req.steps.map_or(
                if req.sampler.as_deref() == Some(pipeline::LIGHTNING_SAMPLER) {
                    pipeline::LIGHTNING_DEFAULT_STEPS
                } else {
                    pipeline::DEFAULT_STEPS
                },
                |steps| steps as usize,
            );
            // The unplanned img2img denoise runs only the strength-selected tail of the resolved
            // schedule (`pipeline`'s `init_clean` start step), so the receipt counts that tail alone.
            if req.source_image.is_some() && steps > 0 {
                let sched = pipeline::sdxl_alpha_schedule().map_err(gen_core::Error::from)?;
                let ms = gen_core::sampling::DiscreteModelSampling::sdxl(&sched);
                let native = gen_core::sampling::schedule_sigmas(
                    gen_core::sampling::Scheduler::Normal,
                    &ms,
                    steps,
                );
                let scheduled =
                    candle_gen::resolve_schedule(req.scheduler.as_deref(), &ms, steps, &native)
                        .len()
                        .saturating_sub(1);
                let start = gen_core::resolve_img2img_init_time_step(
                    scheduled,
                    Some(req.strength.unwrap_or(DEFAULT_EDIT_STRENGTH)),
                )?;
                scheduled.saturating_sub(start)
            } else {
                steps
            }
        }
    };
    Ok((steps > 0).then(|| config.execution_report(steps as u32)))
}

fn verify_artifacts(seal: &Option<SdxlArtifactSeal>) -> candle_gen::Result<()> {
    if let Some(seal) = seal {
        seal.ensure_unchanged()?;
    }
    Ok(())
}

/// Drop warm owners only after their queued work has finished. Callers hold their request lock.
fn clear_resident_caches<T, U>(
    heavy: &Mutex<Option<T>>,
    text: &Mutex<Option<U>>,
    synchronize: impl FnOnce() -> candle_gen::Result<()>,
) -> candle_gen::Result<()> {
    synchronize()?;
    candle_gen::lock_recover(heavy).take();
    candle_gen::lock_recover(text).take();
    Ok(())
}

/// Either source can require phase release; an explicit resident request cannot undo a loader's
/// sequential policy. Resident loaders can still stage one request and rebuild their cache later.
fn staged_execution(
    policy: gen_core::OffloadPolicy,
    memory: Option<gen_core::GenerationMemory>,
) -> bool {
    policy == gen_core::OffloadPolicy::Sequential
        || memory.is_some_and(|memory| memory.stage_residency)
}

thread_local! {
    static REQUEST_SEQUENTIAL_CFG: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static REQUEST_ATTENTION_BUDGET: std::cell::Cell<usize> =
        const { std::cell::Cell::new(candle_gen::ATTN_SCORES_BUDGET) };
}

pub(crate) fn request_attention_budget() -> usize {
    REQUEST_ATTENTION_BUDGET.get()
}

fn with_request_attention_budget<T>(request: &GenerationRequest, f: impl FnOnce() -> T) -> T {
    with_attention_memory(request.memory, f)
}

pub use crate::unet::attention::{
    with_spatial_transformer_stream_source, SpatialTransformerStreamSource,
};

pub fn with_attention_memory<T>(
    memory: Option<gen_core::GenerationMemory>,
    f: impl FnOnce() -> T,
) -> T {
    let _guard = enter_attention_memory(memory);
    f()
}

pub(crate) fn sequential_cfg_enabled() -> bool {
    REQUEST_SEQUENTIAL_CFG.get()
}

pub(crate) struct AttentionMemoryGuard(usize, bool);

impl Drop for AttentionMemoryGuard {
    fn drop(&mut self) {
        REQUEST_ATTENTION_BUDGET.set(self.0);
        REQUEST_SEQUENTIAL_CFG.set(self.1);
    }
}

/// The effective score-element budget a request's `attention_chunk_size` selects: the knob
/// verbatim when it is at or under [`candle_gen::ATTN_SCORES_BUDGET`], else that bound
/// (sc-24114). The knob is a `u32` and was applied unclamped, so a value above `i32::MAX`
/// would have re-enabled the CUDA softmax `int`-index overflow the budget exists to prevent
/// — a request can ask for smaller attention chunks, never for larger-than-safe ones.
pub(crate) fn effective_attention_budget(memory: Option<gen_core::GenerationMemory>) -> usize {
    match memory {
        Some(memory) if memory.chunk_attention => {
            let requested = memory.attention_chunk_size.map_or(
                gen_core::attention_budget::CONSTRAINED_ATTN_SCORES_BUDGET as usize,
                |budget| budget as usize,
            );
            requested.min(candle_gen::ATTN_SCORES_BUDGET)
        }
        _ => candle_gen::ATTN_SCORES_BUDGET,
    }
}

pub(crate) fn enter_attention_memory(
    memory: Option<gen_core::GenerationMemory>,
) -> AttentionMemoryGuard {
    let previous = REQUEST_ATTENTION_BUDGET.get();
    REQUEST_ATTENTION_BUDGET.set(effective_attention_budget(memory));
    let previous_cfg = REQUEST_SEQUENTIAL_CFG.replace(memory.is_some_and(|m| m.stage_residency));
    AttentionMemoryGuard(previous, previous_cfg)
}

/// Extra activation geometry of NAG on the SDXL UNet's text cross-attention: the widest
/// cross-attention level (1280 channels, 5120-wide GEGLU), one 77-token dual-CLIP window (2048
/// wide) per caption and one token per 16 pixels at the finest attention level. Mirrors
/// `mlx-gen-sdxl`.
pub const SDXL_NAG_WORKSPACE: gen_core::NagWorkspace = gen_core::NagWorkspace {
    hidden_size: 1280,
    intermediate_size: 5120,
    text_embedding_width: 2048,
    max_text_tokens: 77,
    max_edit_text_tokens: 77,
    activation_element_bytes: 4,
    image_patch_edge: 16,
};

/// NAG on the SDXL UNet: classifier-free guidance (default 7.0) must be off (1.0); the guided
/// rows are each text cross-attention's latent queries.
pub fn sdxl_nag_capability() -> gen_core::NagCapability {
    sdxl_route_nag_capability(7.0)
}

/// The one NAG capability of every SDXL-family route that runs the shared UNet text
/// cross-attention, over the one [`SDXL_NAG_WORKSPACE`]. Routes differ only in the classifier-free
/// guidance they default to, which NAG requires the request to turn off (1.0).
pub fn sdxl_route_nag_capability(default_guidance: f32) -> gen_core::NagCapability {
    gen_core::NagCapability::new(default_guidance, 1.0).with_workspace(SDXL_NAG_WORKSPACE)
}

/// The CFG default the SDXL UNet's few-step `lightning` sampler selects: it is trained and run
/// CFG-free, so an omitted `guidance` means `1.0` (the plain pipeline's `use_guide` and the
/// ControlNet provider's effective guidance both run it CFG off). `None` for every other sampler,
/// which keeps the route default.
pub(crate) fn lightning_default_guidance(req: &GenerationRequest) -> Option<f32> {
    (req.sampler.as_deref() == Some(pipeline::LIGHTNING_SAMPLER)).then_some(1.0)
}

/// `lightning_default_guidance` as the NAG selected default of the routes whose provider runs the
/// `lightning` sampler CFG-free (the plain route and its ControlNet twin), so NAG on Lightning needs
/// no `guidance` (SW-F405).
pub const SDXL_NAG_SELECTED_DEFAULT: gen_core::nag::NagSelectedDefault =
    gen_core::nag::NagSelectedDefault::new(lightning_default_guidance);

/// Declare [`SDXL_NAG_SELECTED_DEFAULT`] on a route bound by [`bind_sdxl_route_nag`] whose provider
/// runs the `lightning` sampler CFG-free.
pub(crate) fn bind_sdxl_lightning_nag_default(route: &mut gen_core::RouteRecord) {
    if let gen_core::ModelBinding::FamilyModel(spec) = &mut route.structure.denoiser {
        spec.nag_selected_default = Some(SDXL_NAG_SELECTED_DEFAULT);
    }
}

/// Bind [`sdxl_route_nag_capability`] to a route's UNet at the route's own default guidance. The
/// guided rows are the latent queries of each text cross-attention; ControlNet residuals and the
/// IP-Adapter image term stay outside the guidance.
pub(crate) fn bind_sdxl_route_nag(route: &mut gen_core::RouteRecord) {
    let default_guidance = route
        .defaults
        .guidance
        .expect("every SDXL route declares its default guidance");
    if let gen_core::ModelBinding::FamilyModel(spec) = &mut route.structure.denoiser {
        spec.nag = Some(sdxl_route_nag_capability(default_guidance));
    }
}

/// Primary typed route declaration for Candle SDXL (`REG-1`, `AP5`).
pub(crate) fn route_sdxl() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "sdxl",
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![
                    gen_core::TextEncoderDeclaration::new("clip_l", Some(77)),
                    gen_core::TextEncoderDeclaration::new("clip_bigg", Some(77)),
                ],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![gen_core::ConditioningKind::Control],
                control_kinds: Some(gen_core::AcceptedControlKinds::Any),
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: candle_gen::menu_with_aliases(
                    candle_gen::curated_sampler_names(),
                    &["lightning"],
                ),
                schedulers: candle_gen::menu_with_aliases(
                    candle_gen::curated_scheduler_names(),
                    &["discrete"],
                ),
                guidance_methods: vec!["cfg", "cfg_pp"],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("sdxl_unet")
                    .with_low_res_start()
                    .with_nag(sdxl_nag_capability())
                    .with_nag_selected_default(SDXL_NAG_SELECTED_DEFAULT),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("sdxl_vae"),
                output_latent_space: Some(&candle_gen::gen_core::SDXL_LATENT_SPACE),
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: Some(4),
                tiling_law: Some(&candle_gen::gen_core::KL2D_SDXL_TILING_LAW),
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface {
                components: vec!["pid_decoder"],
                max_temporal_upsample_rounds: 0,
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::FusedMerge,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "sdxl-candle",
                "unet",
                gen_core::adapter_routing::families::sdxl_alias_table(),
                false,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["clip_l", "clip_bigg"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["sdxl_unet"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["sdxl_vae"],
                        false,
                    ),
                ],
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::DirectoryOrFile,
                supported_quants: &[Quant::Q4, Quant::Q8],
                required_components: pipeline::REQUIRED_COMPONENTS,
                plan: Some(crate::weight_plan::sdxl_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(memory_strategy::memory_contract_spec()),
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 512,
            max_size: 2048,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 8,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(30),
            guidance: Some(7.0),
            sampler: Some("ddim"),
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load)
            .with_render_plan(compile_sdxl)
            .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
            .with_memory_registration(memory_strategy::memory_registration())
            .with_memory_execution_registration(memory_strategy::memory_execution()),
    }
}

/// SDXL's identity + the surface candle wires — computed from `route_sdxl`.
pub fn descriptor() -> ModelDescriptor {
    route_sdxl().compute_descriptor()
}

/// The narrower descriptor installed on an ordinary base load without a ControlNet checkpoint.
/// Keeping it separate prevents a request from being admitted and then rendered without its control
/// residuals.
fn plain_descriptor() -> ModelDescriptor {
    let mut route = route_sdxl();
    route.structure.conditioning.kinds.clear();
    route.structure.conditioning.control_kinds = None;
    route.compute_descriptor()
}

/// Construct the (lazy) candle SDXL generator from a [`LoadSpec`]. `spec.weights` must be a
/// [`WeightsSource::Dir`] pointing at a `stabilityai/stable-diffusion-xl-base-1.0`-layout snapshot
/// (the diffusers multi-component tree: `text_encoder/`, `text_encoder_2/`, `unet/`, …).
///
/// `spec.adapters` (sc-5165) are LoRA/LoKr adapters to **merge into the UNet weights** — folded in at
/// the first `generate`'s component load (this `load` stays lazy: no file I/O here), via
/// `adapters::merge_adapters`. PEFT (the candle trainer's format) + kohya LoRA and
/// PEFT/kohya LoKr are supported; an adapter that matches no UNet target errors at that first
/// `generate` rather than rendering an unadapted image silently.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    spec.validate_prepared_file_pins()?;
    // Validate the model-agnostic staged components before opening a potentially multi-gigabyte
    // fused checkpoint.
    let component_paths = SdxlComponents::from_spec(spec, MODEL_ID)?;
    let authoritative_seal = if spec.resolved_route.is_some() {
        Some(SdxlArtifactSeal::capture(spec)?)
    } else {
        None
    };
    // A ControlNet changes the graph: route it through the vendored SDXL stack that carries the
    // add-embedding and residual-injection seams.  Do not let the historical txt2img pipeline
    // accept an overlay it would never read.
    if spec.control.is_some() {
        return Ok(Box::new(SdxlControlGenerator::new(
            spec,
            component_paths,
            candle_gen::default_device()?,
            authoritative_seal,
        )?));
    }
    if !spec.extra_controls.is_empty() {
        return Err(gen_core::Error::Unsupported(
            "sdxl: extra ControlNet checkpoints require LoadSpec::control as the first branch"
                .into(),
        ));
    }
    if spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(
            "sdxl: generic SDXL does not accept an IP-Adapter overlay; use its dedicated provider"
                .into(),
        ));
    }
    if matches!(spec.weights, WeightsSource::File(_)) && matches!(spec.quantize, Some(Quant::Nvfp4))
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: imported fused checkpoints support Q4/Q8 affine tiers, not NVFP4"
        )));
    }
    let (memory_contract, artifact_seal) = if let Some(seal) = authoritative_seal {
        (Some(seal.contract().clone()), Some(seal))
    } else {
        (None, None)
    };
    let device = candle_gen::default_device()?;
    let (root, ldm, ldm_source_pin) = match &spec.weights {
        WeightsSource::Dir(p) => (p.clone(), None, None),
        WeightsSource::File(file) => {
            let pin = spec
                .weights_file_pin()?
                .expect("File weights must resolve to a pin");
            let components = pin.read_unchanged(|path| ldm::split_ldm_checkpoint(path, &device))?;
            (
                file.parent()
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf(),
                Some(Arc::new(components)),
                Some(pin),
            )
        }
    };
    // epic 13657 (sc-13663) load gate: resolve + validate the three passed-in components
    // (`tokenizer_clip_l` / `tokenizer_clip_bigg` / `vae_fp16_fix`) before any work — a missing one is
    // a caller-actionable load-time error, and an unrecognized key is rejected. `load` stays lazy (the
    // component paths are read at the first `generate`), but the contract is checked up front here.
    // SDXL is fp16 (the production reference dtype) regardless of the CPU-default dtype; the device
    // is the backend selected at compile time (CUDA on Windows, Metal/CPU on Mac).
    Ok(Box::new(SdxlGenerator {
        descriptor: plain_descriptor(),
        root,
        device,
        dtype: DType::F16,
        adapters: spec.adapters.clone(),
        component_paths,
        // PiD is an optional aux decoder (epic 7840 / sc-7853): capture the load-spec component (if
        // any) so the lazy component build loads the engine once. Unlike adapters, it is not rejected
        // — `None` simply keeps the byte-exact native-VAE path.
        pid_spec: spec.pid.clone(),
        components: Mutex::new(None),
        text_models: Mutex::new(None),
        request: Mutex::new(()),
        tokenizers: Mutex::new(None),
        quant: ldm.as_ref().and(spec.quantize),
        ldm,
        _ldm_source_pin: ldm_source_pin,
        file_pin_spec: spec.clone(),
        memory_contract,
        artifact_seal,
    }))
}

/// Add the Candle SDXL generator and trainer to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(route_sdxl())
        .register_route(route_wrappers::route_sdxl_edit())
        .register_route(route_wrappers::route_sdxl_detail())
        .register_route(route_wrappers::route_sdxl_control())
        .register_route(route_wrappers::route_sdxl_ip_adapter())
        .register_checkpoint_adapter(gen_core::CheckpointAdapterRegistration {
            backend_bindings: &[
                gen_core::CheckpointBackendBindingRegistration {
                    backend: gen_core::CheckpointBackend::Candle,
                    source: gen_core::ImportedModelSource::FusedCheckpoint,
                    operation: gen_core::ImportedModelOperation::Generate,
                    provider_id: MODEL_ID,
                    required_components: Some(pipeline::LDM_REQUIRED_COMPONENTS),
                    inherit_adapters: true,
                },
                // **No `ImportedModelOperation::Edit` binding on Candle** (sc-20651 review, item 8).
                //
                // One was carried across from `main` when this epic replaced
                // `register_imported_model` with the checkpoint adapter, on the reasoning that a
                // capability `main` had added should not be silently dropped by the port. That
                // reasoning was wrong about what `main` had added: the binding named
                // `provider_id: MODEL_ID`, and `MODEL_ID`'s registered generator is
                // [`SdxlGenerator`], whose descriptor advertises `conditioning: [Control]` on the
                // registry route and `[]` on a plain load. `Capabilities::validate_request` rejects
                // every conditioning kind a descriptor does not list, so an Edit import resolving
                // through that binding got a generator that refuses `Conditioning::Reference` —
                // i.e. the operation was **declared and unreachable**, which is worse than absent:
                // SceneWorks stages components and routes a request that can only end in a refusal.
                //
                // It is not a wiring oversight; the fused route cannot reach the edit stack as
                // either side is currently shaped. Naming the exact blockers, since "it's hard" is
                // not evidence:
                //
                //  1. `registry.rs`'s builder requires a binding's `provider_id` to name a
                //     **registered `Generator`**. `edit_provider::SdxlEdit` does not implement
                //     `gen_core::Generator` at all — it has a bespoke `generate(&SdxlEditRequest,
                //     &Image, ..)` / `generate_masked(.., &Image, &Image, ..)` surface that takes
                //     the source image as a positional argument, not as request conditioning.
                //  2. `SdxlEdit::load` takes `SdxlEditPaths { sdxl_base: PathBuf, .. }` and hands
                //     it to `SdxlConditioner::load(root: &Path, ..)`, which reads the diffusers
                //     `text_encoder/` + `text_encoder_2/` subtrees (`load_clip_tower_with_vb`, for
                //     the bigG `text_projection` head) and to
                //     `loaders::load_instantid_unet_with_adapters(root, ..)`, which reads `unet/`.
                //     Both are directory-shaped. There is no `LdmComponents`-fed constructor for
                //     either: `ldm::split_ldm_checkpoint` has exactly one caller, `load` below,
                //     which threads its tensor maps into `pipeline::Pipeline` — a type `SdxlEdit`
                //     does not use and cannot borrow a VAE **encoder** from (`Pipeline` builds only
                //     `SdxlVaeDecoder` on the fused path; `VaeMomentsEncoder` has no fused caller).
                //  3. `SdxlEditPaths.vae_fp16_fix` is required, but this route's
                //     `LDM_REQUIRED_COMPONENTS` is `[tokenizer_clip_l, tokenizer_clip_bigg]` —
                //     deliberately no VAE, because a fused checkpoint carries its own. Nothing on
                //     the fused route can supply that field.
                //  4. `memory_strategy::validate_bespoke_spec_common` (via
                //     `SdxlEdit::load_admitted`) hard-requires
                //     `matches!(spec.weights, WeightsSource::Dir(p) if p == base)` and refuses a
                //     `WeightsSource::File` outright.
                //
                // Dropping the binding is structurally permitted: `SDXL_CHECKPOINT_ADAPTER`'s
                // `eligible_backends` is `[Mlx, Candle]`, so the builder's per-operation
                // completeness check (which fires only for a *sole* eligible backend) does not
                // require Candle to implement every operation — the same way Candle Krea
                // truthfully omits the MLX-only Pose route. MLX keeps its Edit binding, and its
                // descriptor really does declare `Reference`/`Mask` and really does consume them.
                //
                // `SdxlEdit` itself is untouched and still reachable as the name-driven worker
                // provider it has always been (a diffusers **snapshot dir** + a staged fp16-fix
                // VAE). What is gone is only the claim that a *fused single-file import* can edit.
                // Making that claim true is a feature, not a review fix: it needs
                // `LdmComponents`-fed CLIP/UNet/VAE-encoder constructors plus an edit-capable
                // registered generator id, mirroring `candle-gen-krea`'s `krea_2_edit`.
            ],
            ..gen_core::SDXL_CHECKPOINT_ADAPTER
        })
        .register_trainer(training::TRAINER_REGISTRATION)
}

/// Register SDXL's exhaustive weights-free q4/q8/bf16 contract and behavior surface.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(memory_strategy::memory_registration())
        .register_memory_execution(memory_strategy::memory_execution())
}

/// Build the complete explicit Candle SDXL provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod explicit_registry_tests {
    use super::{gen_core, pipeline};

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
                "sdxl",
                "sdxl_edit",
                "sdxl_detail",
                "sdxl_control",
                "sdxl_ip_adapter",
            ]
        );
        assert_eq!(explicit_trainers, ["sdxl"]);
        let imported = registry
            .imported_model_descriptor(
                "sdxl",
                gen_core::ImportedModelSource::FusedCheckpoint,
                gen_core::ImportedModelOperation::Generate,
            )
            .expect("fused SDXL route");
        assert_eq!(
            imported.required_components,
            pipeline::LDM_REQUIRED_COMPONENTS
        );
    }

    /// sc-20651 review (8). **Every checkpoint-import operation this crate binds must resolve to a
    /// descriptor that can actually accept the conditioning that operation is made of.**
    ///
    /// This is deliberately not `assert_eq!(operations, [Generate])` — that would only pin today's
    /// list and would go green again the moment someone re-adds an `Edit` binding pointing at a
    /// txt2img generator, which is exactly the defect. Instead it asks the question the registry
    /// consumer asks: resolve the binding the way SceneWorks does
    /// (`imported_model_descriptor(family, source, operation)`), then check the resolved descriptor
    /// against `Capabilities::accepts` for the kind that operation *requires*. An `Edit` route whose
    /// descriptor cannot take a `Reference` is a route that can only ever refuse.
    ///
    /// `Generate` requires no conditioning, so it is checked for resolvability only.
    #[test]
    fn every_bound_import_operation_resolves_to_a_descriptor_that_accepts_its_conditioning() {
        use gen_core::{ConditioningKind, ImportedModelOperation};

        let registry = super::provider_registry().unwrap();
        // The operation → conditioning kind an import of that operation cannot work without.
        let required_kind = |operation: ImportedModelOperation| match operation {
            ImportedModelOperation::Generate => None,
            _ => Some(ConditioningKind::Reference),
        };

        let mut checked = 0;
        for operation in [
            ImportedModelOperation::Generate,
            ImportedModelOperation::Edit,
        ] {
            let Some(descriptor) = registry.imported_model_descriptor(
                "sdxl",
                gen_core::ImportedModelSource::FusedCheckpoint,
                operation,
            ) else {
                // Not bound at all is fine and honest — the adapter's `eligible_backends` is
                // `[Mlx, Candle]`, so Candle is not obliged to implement every operation.
                continue;
            };
            checked += 1;
            if let Some(kind) = required_kind(operation) {
                assert!(
                    descriptor.capabilities.accepts(kind),
                    "fused-checkpoint {operation:?} binds provider '{}', whose descriptor does not \
                     accept {kind:?} — the operation is declared but every request through it is \
                     refused by the capability floor",
                    descriptor.id
                );
            }
        }
        // A guard that resolved nothing asks no question.
        assert!(
            checked > 0,
            "no fused-checkpoint route resolved; this crate must bind at least Generate"
        );
    }
}

#[cfg(test)]
mod endpoint_lifecycle_tests {
    use super::*;
    use std::cell::RefCell;

    struct Owner<'a>(&'static str, &'a RefCell<Vec<&'static str>>);
    impl Drop for Owner<'_> {
        fn drop(&mut self) {
            self.1.borrow_mut().push(self.0);
        }
    }

    #[test]
    fn endpoint_staging_honors_load_policy_and_request_override() {
        use gen_core::OffloadPolicy::{Resident, Sequential};
        let resident = Some(gen_core::GenerationMemory::default());
        let staged = Some(gen_core::GenerationMemory {
            stage_residency: true,
            ..Default::default()
        });
        assert!(!staged_execution(Resident, None));
        assert!(!staged_execution(Resident, resident));
        assert!(staged_execution(Resident, staged));
        assert!(staged_execution(Sequential, None));
        assert!(staged_execution(Sequential, resident));
    }

    #[test]
    fn endpoint_warm_cache_transition_syncs_before_releasing_all_owners() {
        let events = RefCell::new(Vec::new());
        let heavy = Mutex::new(Some(Owner("heavy", &events)));
        let text = Mutex::new(Some(Owner("text", &events)));
        clear_resident_caches(&heavy, &text, || {
            events.borrow_mut().push("sync");
            Ok(())
        })
        .unwrap();
        assert_eq!(*events.borrow(), ["sync", "heavy", "text"]);
        assert!(candle_gen::lock_recover(&heavy).is_none());
        assert!(candle_gen::lock_recover(&text).is_none());
    }

    #[test]
    fn endpoint_failed_cache_sync_preserves_warm_owners() {
        let heavy = Mutex::new(Some(1u8));
        let text = Mutex::new(Some(2u8));
        assert!(
            clear_resident_caches(&heavy, &text, || Err(candle_gen::CandleError::Canceled))
                .is_err()
        );
        assert_eq!(*candle_gen::lock_recover(&heavy), Some(1));
        assert_eq!(*candle_gen::lock_recover(&text), Some(2));
    }

    #[test]
    fn endpoint_request_strategy_restores_after_nested_error() {
        let previous = request_attention_budget();
        let previous_cfg = sequential_cfg_enabled();
        with_attention_memory(
            Some(gen_core::GenerationMemory {
                stage_residency: true,
                chunk_attention: true,
                attention_chunk_size: Some(8),
                ..Default::default()
            }),
            || {
                assert!(sequential_cfg_enabled());
                assert_eq!(request_attention_budget(), 8);
                let result: Result<(), ()> =
                    with_attention_memory(Some(Default::default()), || {
                        assert!(!sequential_cfg_enabled());
                        Err(())
                    });
                assert!(result.is_err());
                assert!(sequential_cfg_enabled());
                assert_eq!(request_attention_budget(), 8);
            },
        );
        assert_eq!(request_attention_budget(), previous);
        assert_eq!(sequential_cfg_enabled(), previous_cfg);
    }
}

#[cfg(test)]
mod tests {
    /// The unplanned NAG receipt counts the denoise steps that actually run: the whole schedule
    /// for text-to-image, only the strength-selected tail for img2img.
    #[test]
    fn unplanned_nag_receipt_counts_only_the_img2img_tail() {
        let desc = super::descriptor();
        let txt2img = gen_core::GenerationRequest {
            prompt: "a lighthouse".into(),
            guidance: Some(1.0),
            steps: Some(30),
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let receipt = |req: &gen_core::GenerationRequest| {
            super::nag_execution_report(&desc, req, None)
                .unwrap()
                .map(|report| report.active_steps)
        };
        assert_eq!(receipt(&txt2img), Some(30));
        let img2img = gen_core::GenerationRequest {
            source_image: Some(gen_core::Image {
                width: 64,
                height: 64,
                pixels: vec![128; 64 * 64 * 3],
            }),
            strength: Some(0.5),
            ..txt2img.clone()
        };
        let start = gen_core::resolve_img2img_init_time_step(30, Some(0.5)).unwrap();
        assert_eq!(receipt(&img2img), Some(30 - start as u32));
        assert!(start > 0);
    }

    /// An in-bound `attention_chunk_size` is honored verbatim; one above the kernel-safe bound
    /// is clamped to [`candle_gen::ATTN_SCORES_BUDGET`] (sc-24114); an unset or disabled knob is
    /// the default. The request-scoped guard sees the same value and restores on drop.
    #[test]
    fn attention_chunk_size_is_clamped_to_the_softmax_index_bound() {
        use candle_gen::ATTN_SCORES_BUDGET;
        let memory = |chunk: bool, size: Option<u32>| {
            Some(gen_core::GenerationMemory {
                chunk_attention: chunk,
                attention_chunk_size: size,
                ..Default::default()
            })
        };
        assert_eq!(super::effective_attention_budget(None), ATTN_SCORES_BUDGET);
        assert_eq!(
            super::effective_attention_budget(memory(false, Some(1 << 20))),
            ATTN_SCORES_BUDGET
        );
        assert_eq!(
            super::effective_attention_budget(memory(true, Some(1 << 20))),
            1 << 20
        );
        assert_eq!(
            super::effective_attention_budget(memory(true, Some(ATTN_SCORES_BUDGET as u32))),
            ATTN_SCORES_BUDGET
        );
        for over in [ATTN_SCORES_BUDGET as u32 + 1, i32::MAX as u32 + 1, u32::MAX] {
            assert_eq!(
                super::effective_attention_budget(memory(true, Some(over))),
                ATTN_SCORES_BUDGET,
                "{over} must clamp"
            );
        }
        assert!(ATTN_SCORES_BUDGET < i32::MAX as usize);
        super::with_attention_memory(memory(true, Some(u32::MAX)), || {
            assert_eq!(super::request_attention_budget(), ATTN_SCORES_BUDGET);
        });
        assert_eq!(super::request_attention_budget(), ATTN_SCORES_BUDGET);
    }

    use super::*;
    use candle_gen::gen_core::{Conditioning, ConditioningKind, Image, LoadSpec, WeightsSource};

    /// A lazy-loadable SDXL spec: the given `weights` plus the three staged components (epic 13657,
    /// sc-13663) the load gate now requires. The component paths are never read until `generate`, so
    /// nonexistent placeholders are fine for the lazy-resolution + validate tests here.
    pub(crate) fn sdxl_spec(weights: WeightsSource) -> LoadSpec {
        LoadSpec::new(weights)
            .with_component(
                "tokenizer_clip_l",
                WeightsSource::File("/nonexistent/clip_l/tokenizer.json".into()),
            )
            .with_component(
                "tokenizer_clip_bigg",
                WeightsSource::File("/nonexistent/clip_bigg/tokenizer.json".into()),
            )
            .with_component(
                "vae_fp16_fix",
                WeightsSource::File("/nonexistent/vae.safetensors".into()),
            )
    }

    /// The seam under test: resolving `"sdxl"` through the family registry returns this candle
    /// generator. `load` is
    /// lazy, so a nonexistent weights dir still resolves (no file I/O until `generate`).
    #[test]
    fn sdxl_registers_and_resolves_as_candle() {
        let spec = sdxl_spec(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load("sdxl", &spec)
            .expect("candle sdxl is registered");
        assert_eq!(g.descriptor().id, "sdxl");
        assert_eq!(g.descriptor().backend, "candle");
        assert_eq!(g.descriptor().modality, Modality::Image);
    }

    #[test]
    fn descriptor_advertises_only_wired_txt2img_surface() {
        let d = descriptor();
        assert!(d.capabilities.supports_negative_prompt);
        assert!(d.capabilities.supports_guidance);
        assert!(!d.capabilities.supports_true_cfg);
        assert!(!d.capabilities.mac_only);
        // The registry declares ControlNet so orchestration stages the overlay. A bare base load has
        // a narrower dynamic descriptor and rejects it; that is asserted below.
        assert_eq!(d.capabilities.conditioning, vec![ConditioningKind::Control]);
        assert_eq!(d.control_kinds, Some(gen_core::AcceptedControlKinds::Any));
        assert!(d.capabilities.supports_lora);
        assert!(d.capabilities.supports_lokr);
        // sc-10767 (epic 9083): the packed q4/q8 MLX-tier inference path (sc-9416/9527/9528) is now
        // advertised, so the worker keeps quant tier-selects on the candle lane rather than deferring.
        assert_eq!(d.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
        // sc-7124: the curated ε/DDPM sampler menu + the native `lightning` alias; `ddim` is part of
        // the curated vocabulary and (sc-10826) is now the omitted-sampler default's solver too. The
        // curated scheduler axis + `discrete`.
        assert_eq!(
            d.capabilities.samplers,
            candle_gen::menu_with_aliases(candle_gen::curated_sampler_names(), &["lightning"])
        );
        assert!(d.capabilities.samplers.contains(&"ddim"));
        assert!(d.capabilities.samplers.contains(&"dpmpp_2m"));
        assert!(d.capabilities.samplers.contains(&"lightning"));
        assert_eq!(
            d.capabilities.schedulers,
            candle_gen::menu_with_aliases(candle_gen::curated_scheduler_names(), &["discrete"])
        );
        // epic 13657 (sc-13663): SDXL advertises its three passed-in components (the CLIP tokenizers +
        // the fp16-fix VAE) that used to be self-fetched from pinned upstream repos on the render path.
        assert_eq!(
            d.required_components,
            &["tokenizer_clip_l", "tokenizer_clip_bigg", "vae_fp16_fix"]
        );
    }

    /// epic 13657 (sc-13663): the load gate. Every declared `required_components` id, removed in turn,
    /// makes `load` fail with a caller-actionable error that names the missing id (not a mid-render
    /// fetch), and an unrecognized component key is rejected at load. Weights-free — the testkit drives
    /// the real `load`, which stays lazy, so the placeholder component/weights paths are never read.
    #[test]
    fn missing_or_unknown_component_fails_at_load() {
        let base = sdxl_spec(WeightsSource::Dir("/nonexistent".into()));
        gen_core_testkit::check_component_load_gate(load, &base, descriptor().required_components)
            .expect("SDXL load must gate on every declared required component");
    }

    /// sc-3677 parity: the worker maps BOTH `sdxl` and `realvisxl` onto this single descriptor, so
    /// the contract surface it reads (capability advertisement + request validation) is identical for
    /// the two model ids. This pins the parity-relevant shape the Python `SdxlDiffusersAdapter` path
    /// is reconciled against — dims policy (min/max size, the latent-/8 size multiple), batch ceiling,
    /// and the deterministic `ddim` sampler. The accepted *differences* (DDIM vs the adapter's
    /// euler_ancestral default, sc-3673; the txt2img-only surface routing conditioning/LoRA to the
    /// Python fallback, sc-3678) are documented in the crate docs + tests/conformance.rs.
    #[test]
    fn realvisxl_shares_the_sdxl_contract_surface() {
        let d = descriptor();
        assert_eq!(d.family, "sdxl");
        assert_eq!(d.backend, "candle");
        assert_eq!(d.capabilities.min_size, 512);
        assert_eq!(d.capabilities.max_size, 2048);
        assert_eq!(d.capabilities.max_count, 8);
        // sc-7124: the curated sampler menu (incl. `ddim`) + the native `lightning` alias.
        assert_eq!(
            d.capabilities.samplers,
            candle_gen::menu_with_aliases(candle_gen::curated_sampler_names(), &["lightning"])
        );
        // SDXL works in latent space at /8 — the size policy both ids share (validate rejects
        // non-multiples). Anchored here so a change to the alignment is a parity-visible diff.
        assert_eq!(SIZE_MULTIPLE, 8);
    }

    /// sc-3674: the flash-attn runtime toggle defaults on and round-trips (what the worker/UI drive).
    #[test]
    fn flash_attn_toggle_roundtrips() {
        assert!(
            flash_attn_enabled(),
            "flash-attn runtime toggle defaults on"
        );
        set_flash_attn(false);
        assert!(!flash_attn_enabled());
        set_flash_attn(true);
        assert!(flash_attn_enabled());
    }

    /// sc-4987: the VAE-tiling runtime toggle defaults on (to hit the <12 GiB target out of the box)
    /// and round-trips — what the worker/UI drive.
    #[test]
    fn vae_tiling_toggle_roundtrips() {
        assert!(
            vae_tiling_enabled(),
            "vae-tiling runtime toggle defaults on"
        );
        set_vae_tiling(false);
        assert!(!vae_tiling_enabled());
        set_vae_tiling(true);
        assert!(vae_tiling_enabled());
    }

    /// A txt2img request passes validation; unsupported shapes are rejected clearly (not silently
    /// served). Uses the lazy generator so no weights are needed.
    #[test]
    fn validate_accepts_txt2img_and_rejects_unsupported() {
        let spec = sdxl_spec(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load("sdxl", &spec)
            .unwrap();

        let ok = GenerationRequest {
            prompt: "a rusty robot holding a lit candle".into(),
            guidance: Some(7.0),
            negative_prompt: Some("blurry".into()),
            ..Default::default()
        };
        assert!(g.validate(&ok).is_ok());

        // Empty prompt, non-multiple-of-8 size, explicit 0 steps, and any conditioning are rejected
        // by this base (no-overlay) load.
        for bad in [
            GenerationRequest::default(), // empty prompt
            GenerationRequest {
                prompt: "x".into(),
                width: 1020,
                ..Default::default()
            },
            GenerationRequest {
                prompt: "x".into(),
                steps: Some(0),
                ..Default::default()
            },
            GenerationRequest {
                prompt: "x".into(),
                conditioning: vec![Conditioning::Reference {
                    image: Image::default(),
                    strength: None,
                }],
                ..Default::default()
            },
            GenerationRequest {
                prompt: "x".into(),
                conditioning: vec![Conditioning::Control {
                    image: Image::default(),
                    kind: gen_core::ControlKind::Pose,
                    scale: None,
                }],
                ..Default::default()
            },
        ] {
            assert!(g.validate(&bad).is_err(), "should reject: {bad:?}");
        }
        // The registry advertises ControlNet, but this *base load* deliberately does not: the
        // capability and the loaded graph stay aligned, so an overlay can never be dropped.
        assert!(!g
            .descriptor()
            .capabilities
            .accepts(ConditioningKind::Control));

        // sc-12612: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties every advertised SDXL bucket
        // to. Pin the value and mutation-check that a size which is a multiple of 4 but not
        // SIZE_MULTIPLE (8) is rejected with the stride error, and an on-stride size passes.
        assert_eq!(SIZE_MULTIPLE, 8);
        let off_stride = g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1020, // 255×4 — a multiple of 4 but not SIZE_MULTIPLE
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        assert!(
            off_stride.contains("multiples of 8"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1024, // 128×8 — on-stride
                ..Default::default()
            })
            .is_ok());
    }

    /// sc-6128: `validate` accepts the advertised `lightning` sampler (the worker forces it for
    /// `realvisxl_lightning`) and still rejects an unadvertised one — the shared `validate_request`
    /// only passes a named sampler that is in `descriptor().samplers`. GPU-free (lazy generator).
    #[test]
    fn validate_accepts_lightning_sampler() {
        let spec = sdxl_spec(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load("sdxl", &spec)
            .unwrap();

        let lightning = GenerationRequest {
            prompt: "a rusty robot holding a lit candle".into(),
            sampler: Some("lightning".into()),
            steps: Some(5),
            guidance: Some(1.0),
            ..Default::default()
        };
        assert!(g.validate(&lightning).is_ok());

        // sc-7124: a curated ε/DDPM sampler is now advertised and accepted.
        let curated = GenerationRequest {
            prompt: "x".into(),
            sampler: Some("dpmpp_2m".into()),
            scheduler: Some("karras".into()),
            ..Default::default()
        };
        assert!(g.validate(&curated).is_ok());

        // An unadvertised sampler is still rejected (not silently downgraded).
        let bogus = GenerationRequest {
            prompt: "x".into(),
            sampler: Some("not_a_sampler".into()),
            ..Default::default()
        };
        assert!(g.validate(&bogus).is_err());

        // F-116: `lightning` + a NON-DEFAULT curated scheduler (`karras`) is rejected — lightning
        // ignores the scheduler axis, so honoring the selection is impossible and silently dropping it
        // would mislead.
        let lightning_sched = GenerationRequest {
            prompt: "x".into(),
            sampler: Some("lightning".into()),
            scheduler: Some("karras".into()),
            ..Default::default()
        };
        assert!(g.validate(&lightning_sched).is_err());

        // …but `lightning` with the DEFAULT `normal` scheduler PASSES — a worker that always populates
        // `scheduler:"normal"` alongside lightning must not hard-error, and `normal` resolves to
        // lightning's own trailing schedule anyway (nothing dropped).
        let lightning_normal = GenerationRequest {
            prompt: "x".into(),
            sampler: Some("lightning".into()),
            scheduler: Some("normal".into()),
            ..Default::default()
        };
        assert!(g.validate(&lightning_normal).is_ok());

        // …as does `lightning` with no scheduler at all, or the unrecognized native-fallback `discrete`
        // alias — both likewise resolve to lightning's own trailing schedule.
        let lightning_none = GenerationRequest {
            prompt: "x".into(),
            sampler: Some("lightning".into()),
            scheduler: None,
            ..Default::default()
        };
        assert!(g.validate(&lightning_none).is_ok());
        let lightning_discrete = GenerationRequest {
            prompt: "x".into(),
            sampler: Some("lightning".into()),
            scheduler: Some("discrete".into()),
            ..Default::default()
        };
        assert!(g.validate(&lightning_discrete).is_ok());
    }

    /// sc-5165: `load` now ACCEPTS LoRA/LoKr adapters — it carries them for a load-time merge into the
    /// UNet weights at the first `generate`. `load` stays lazy (no file I/O), so a nonexistent adapter
    /// path still resolves here; an unresolvable / mis-formatted adapter errors only when `generate`
    /// first builds the UNet. (The merge math + format routing are covered in `adapters`'s tests.)
    #[test]
    fn load_accepts_lora_adapters() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        let spec =
            sdxl_spec(WeightsSource::Dir("/snap".into())).with_adapters(vec![AdapterSpec::new(
                "/lora.safetensors".into(),
                1.0,
                AdapterKind::Lora,
            )]);
        let g = load(&spec).expect("load accepts adapters (lazy; merge defers to generate)");
        assert!(g.descriptor().capabilities.supports_lora);
        assert!(g.descriptor().capabilities.supports_lokr);
    }

    /// sc-14195, the **request** half of the seam: `validate` must ACCEPT `guidance = 1.0` (and the
    /// rest of the CFG-off range) rather than reject it with a 4xx. The story allowed either
    /// outcome — accept-and-run-CFG-off or reject — and this pins which one shipped, so a later
    /// "just validate it away" change has to break a test that says so out loud.
    ///
    /// The engine half (that accepting it actually renders, on the cond row) is
    /// `pipeline::tests::render_at_guidance_one_runs_cfg_off_without_batch_mismatch`; together they
    /// span request → engine. GPU-free (lazy generator, no weights touched).
    #[test]
    fn validate_accepts_cfg_off_guidance() {
        let spec = sdxl_spec(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load("sdxl", &spec)
            .unwrap();

        // The story's exact value, plus the rest of the range that resolves to the same CFG-off
        // branch (`use_guide = guidance > 1.0`). None of these is an error.
        for guidance in [1.0f32, 0.5, 0.0, -1.0] {
            let req = GenerationRequest {
                prompt: "a rusty robot holding a lit candle".into(),
                guidance: Some(guidance),
                ..Default::default()
            };
            assert!(
                g.validate(&req).is_ok(),
                "guidance {guidance} must be accepted and run CFG-off, not rejected"
            );
        }

        // A negative prompt alongside CFG-off is accepted too (it is dropped, by the contract
        // documented on `Capabilities` above — not a rejection, and not a hard error).
        assert!(g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                negative_prompt: Some("blurry".into()),
                guidance: Some(1.0),
                ..Default::default()
            })
            .is_ok());

        // Mutation guard: a NON-finite guidance is still rejected (the F-053 check), so this test
        // cannot pass by `validate` having become a blanket accept-everything.
        assert!(g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                guidance: Some(f32::NAN),
                ..Default::default()
            })
            .is_err());
    }

    #[test]
    fn load_reports_missing_single_file_source() {
        let spec = sdxl_spec(WeightsSource::File("/tmp/sdxl.safetensors".into()));
        let err = load(&spec).err().expect("expected an error").to_string();
        // The message is the OS's, so it is platform-specific: POSIX says "No such file or
        // directory", Windows says "The system cannot find the file specified. (os error 2)".
        // Accept either phrasing — what is under test is that the missing file is *reported*, not
        // how libc spells it. (Drive-by: the POSIX-only assertion made this test fail on every
        // Windows run of `cargo test -p candle-gen-sdxl`.)
        assert!(
            err.contains("No such file")
                || err.contains("not found")
                || err.contains("cannot find the file"),
            "got: {err}"
        );
    }

    #[test]
    fn exact_replay_declaration_requires_the_qualified_observed_route() {
        let request = GenerationRequest {
            prompt: "an apple".into(),
            width: 1024,
            height: 1024,
            count: 1,
            seed: Some(16402),
            steps: Some(20),
            guidance: Some(7.5),
            sampler: Some("ddim".into()),
            scheduler: Some("normal".into()),
            ..Default::default()
        };
        let identity = || {
            serde_json::from_value::<ResolvedExecutionIdentity>(serde_json::json!({
            "version": 1, "provider_id": "sdxl", "backend": "candle", "runtime_id": "candle-execution-v1",
            "sampling": {"state":"resolved","value":["ddim"]},
            "schedule": {"state":"resolved","value":[{"sampler":"ddim","estimator":"eps",
                "schedule":{"count":21,"element":"f32_le_bits","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}]},
            "estimator": {"state":"resolved","value":["eps"]},
            "randomness": {"kind":"draws","scheme":"candle-ordered-provider-streams-v1:rand-0.9-StdRng-rand_distr-StandardNormal-f32",
                "draws":[{"output_index":0,"purpose":"image_initial_noise","seed":16402,"noise_sha256":null},
                         {"output_index":0,"purpose":"sdxl/pipeline","seed":16402,"noise_sha256":null}]},
            "deterministic_replay": {"kind":"non_deterministic","reason":"candle-execution-v1 observes execution choices but has no provider/runtime deterministic-kernel attestation; exact replay is not supported"},
            "geometry": {"state":"resolved","value":[{"width":1024,"height":1024,"channels":3,"format":"rgb8"}]},
            "quality_policy": {"state":"resolved","value":{"compute":[{"device":"Cuda(0)","dtype":"F16"}],"operations":{
                "sdxl/clip_l/representation":[{"value":"dense","repetitions":1}],
                "sdxl/clip_bigg/representation":[{"value":"dense","repetitions":1}],
                "sdxl/unet/representation":[{"value":"dense","repetitions":1}]
            }}},
            "output_policy": {"state":"resolved","value":[{"width":1024,"height":1024,"channels":3,"format":"rgb8"}]},
            "provider_choices": {}, "output_units": 1
        })).unwrap()
        };
        assert!(qualified_replay_route(&request, &identity(), None));
        let mut changed = identity();
        changed.randomness = ExecutionRandomness::NoDraws {
            reason: "unobserved".into(),
        };
        assert!(!qualified_replay_route(&request, &changed, None));
        let mut changed = identity();
        if let ExecutionFact::Resolved { value } = &mut changed.quality_policy {
            value["operations"]["sdxl/unet/representation"][0]["value"] =
                serde_json::json!("packed");
        }
        assert!(!qualified_replay_route(&request, &changed, None));
        let mut packed = identity();
        if let ExecutionFact::Resolved { value } = &mut packed.quality_policy {
            for key in [
                "sdxl/clip_l/representation",
                "sdxl/clip_bigg/representation",
            ] {
                value["operations"][key][0]["value"] = serde_json::json!("packed_or_imported");
            }
            value["operations"]["sdxl/unet/representation"][0]["value"] =
                serde_json::json!("packed");
        }
        assert!(qualified_replay_route(&request, &packed, Some(Quant::Q4)));
        assert!(!qualified_replay_route(&request, &packed, Some(Quant::Q8)));
        assert!(!qualified_replay_route(&request, &packed, None));
        let mut changed = identity();
        if let ExecutionRandomness::Draws { draws, .. } = &mut changed.randomness {
            draws.swap(0, 1);
        }
        assert!(!qualified_replay_route(&request, &changed, None));
        let mut changed = identity();
        changed.sampling = ExecutionFact::resolved(serde_json::json!(["euler"]));
        assert!(!qualified_replay_route(&request, &changed, None));
        let mut changed = identity();
        changed.deterministic_replay = ExecutionReplaySupport::NonDeterministic {
            reason: "provider-specific limit".into(),
        };
        assert!(!qualified_replay_route(&request, &changed, None));
        let changed = GenerationRequest {
            count: 2,
            ..request.clone()
        };
        assert!(!qualified_replay_route(&changed, &identity(), None));
    }

    #[test]
    fn sdxl_curated_shared_driver_render_plan_and_eng5_refusals() {
        let registry = provider_registry().expect("candle sdxl provider registry");
        let spec = sdxl_spec(WeightsSource::Dir("/nonexistent/sdxl".into()));
        let all_features = registry.all_route_feature_applicability();
        assert!(
            all_features[MODEL_ID]["low_res_start"].applicable,
            "sdxl curated route must advertise low_res_start"
        );

        let req = GenerationRequest {
            prompt: "a lighthouse in a storm".into(),
            width: 1024,
            height: 1024,
            count: 1,
            seed: Some(7),
            steps: Some(8),
            guidance: Some(7.0),
            sampler: Some("euler".into()),
            scheduler: Some("karras".into()),
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(gen_core::LowResStartSpec::new(4, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan = registry
            .compile_render_plan(MODEL_ID, &spec, &req)
            .expect("compile sdxl render plan")
            .expect("curated sdxl request produces a RenderPlan");
        assert_eq!(plan.phase_output_size(0), (512, 512));
        assert_eq!(plan.output_size(), (1024, 1024));
        assert_eq!(plan.denoise_spans(), vec![0..4, 4..8]);
        let report = plan
            .low_res_start_execution_report("f16", 4, "base_unet")
            .expect("low_res_start execution report")
            .expect("report present");
        assert_eq!((report.low_width, report.low_height), (512, 512));
        assert_eq!((report.full_width, report.full_height), (1024, 1024));
        assert_eq!(report.k, 4);
        assert_eq!(report.executed_steps, 8);

        // Plain single-source img2img (`source_image`) compiles with phase-0 reduced grid and sliced schedule.
        let img2img_req = GenerationRequest {
            source_image: Some(Image {
                width: 64,
                height: 64,
                pixels: vec![128; 64 * 64 * 3],
            }),
            strength: Some(0.5),
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(gen_core::LowResStartSpec::new(2, Some(0.5))),
                ..Default::default()
            },
            ..req.clone()
        };
        let img2img_plan = registry
            .compile_render_plan(MODEL_ID, &spec, &img2img_req)
            .expect("compile sdxl img2img render plan")
            .expect("curated sdxl img2img produces a RenderPlan");
        assert_eq!(img2img_plan.phase_output_size(0), (512, 512));
        assert_eq!(img2img_plan.output_size(), (1024, 1024));
        assert_eq!(img2img_plan.denoise_spans(), vec![0..2, 2..4]);

        // CFG++ (`cfg_pp`) compiles with EndpointEvaluation.
        let cfgpp_req = GenerationRequest {
            guidance_method: Some("cfg_pp".into()),
            ..req.clone()
        };
        let cfgpp_plan = registry
            .compile_render_plan(MODEL_ID, &spec, &cfgpp_req)
            .expect("compile sdxl cfg_pp render plan")
            .expect("curated sdxl cfg_pp produces a RenderPlan");
        assert_eq!(cfgpp_plan.denoise_spans(), vec![0..4, 4..8]);

        // Verify transition_clean_estimate_f32 over DiscreteModelSampling::sdxl (4ch 8x8 unpacked).
        let low_res_plan = *plan.low_res_start().unwrap();
        let sigma_k = plan.denoise_sigmas()[low_res_plan.k];
        let sched = pipeline::sdxl_alpha_schedule().unwrap();
        let ms = gen_core::sampling::DiscreteModelSampling::sdxl(&sched);
        let low_latent = vec![0.25f32; 4 * 64 * 64];
        let transitioned = gen_core::transition_clean_estimate_f32(
            gen_core::BoundaryState::CleanEstimate {
                latent: &low_latent,
                source: gen_core::EstimateSource::EndpointEvaluation,
            },
            1,
            4,
            8,
            &low_res_plan,
            sigma_k,
            &ms,
            plan.base_seed(),
            0,
            0,
            0,
        )
        .unwrap();
        assert_eq!(transitioned.len(), 4 * 128 * 128);
        assert!(transitioned.iter().all(|v| v.is_finite()));

        // ENG-5 refusal: distilled `lightning` sampler refuses `low_res_start`.
        let mut lightning_req = req.clone();
        lightning_req.sampler = Some("lightning".into());
        lightning_req.scheduler = None;
        assert!(matches!(
            registry.compile_render_plan(MODEL_ID, &spec, &lightning_req),
            Err(gen_core::Error::Unsupported(_))
        ));

        // ENG-5 refusal: `"discrete"` schedule refuses `low_res_start`.
        let mut discrete_req = req.clone();
        discrete_req.scheduler = Some("discrete".into());
        assert!(matches!(
            registry.compile_render_plan(MODEL_ID, &spec, &discrete_req),
            Err(gen_core::Error::Unsupported(_))
        ));

        // ENG-5 refusal: ControlNet / IP-Adapter / InstantID load specs refuse `low_res_start`.
        let mut ip_spec = spec.clone();
        ip_spec.ip_adapter = Some(WeightsSource::File("/nonexistent/ip.safetensors".into()));
        let mut id_spec = spec.clone();
        id_spec.identity = Some(gen_core::IdentityWeights {
            encoder: Some(WeightsSource::File("/nonexistent/ip.safetensors".into())),
            eva: Some(WeightsSource::File("/nonexistent/eva.safetensors".into())),
            face_dir: Some(WeightsSource::Dir("/nonexistent/antelopev2".into())),
        });
        for eng5_spec in [
            spec.clone()
                .with_control(WeightsSource::Dir("/nonexistent/control".into())),
            ip_spec,
            id_spec,
        ] {
            assert!(matches!(
                registry.compile_render_plan(MODEL_ID, &eng5_spec, &req),
                Err(gen_core::Error::Unsupported(_))
            ));
        }

        // ENG-5 refusal: Control / Mask conditioning refuses `low_res_start`.
        let mut control_req = req.clone();
        control_req.conditioning = vec![Conditioning::Control {
            image: Image {
                width: 64,
                height: 64,
                pixels: vec![0; 64 * 64 * 3],
            },
            kind: gen_core::ControlKind::Canny,
            scale: Some(0.8),
        }];
        assert!(matches!(
            registry.compile_render_plan(MODEL_ID, &spec, &control_req),
            Err(gen_core::Error::Unsupported(_))
        ));
        let mut mask_req = req.clone();
        mask_req.conditioning = vec![Conditioning::Mask {
            image: Image {
                width: 64,
                height: 64,
                pixels: vec![255; 64 * 64 * 3],
            },
        }];
        assert!(matches!(
            registry.compile_render_plan(MODEL_ID, &spec, &mask_req),
            Err(gen_core::Error::Unsupported(_))
        ));

        let g = registry.load(MODEL_ID, &spec).expect("load sdxl");
        // Out-of-range img2img strength (`1.5`) with `low_res_start` must be refused with `Unsupported`
        // in both `compile_render_plan` and `validate`.
        let out_of_range_strength_req = GenerationRequest {
            source_image: Some(Image {
                width: 64,
                height: 64,
                pixels: vec![128; 64 * 64 * 3],
            }),
            strength: Some(1.5),
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(gen_core::LowResStartSpec::new(2, Some(0.5))),
                ..Default::default()
            },
            ..req.clone()
        };
        assert!(matches!(
            registry.compile_render_plan(MODEL_ID, &spec, &out_of_range_strength_req),
            Err(gen_core::Error::Unsupported(_))
        ));
        assert!(matches!(
            g.validate(&out_of_range_strength_req),
            Err(gen_core::Error::Unsupported(_))
        ));

        // `executed_steps == 0` (`strength == 1.0` -> `start_step == steps`) with `low_res_start` must
        // fail with `Error::Unsupported`, not return `Ok(None)` or `Ok(())`.
        let zero_executed_steps_req = GenerationRequest {
            source_image: Some(Image {
                width: 64,
                height: 64,
                pixels: vec![128; 64 * 64 * 3],
            }),
            strength: Some(1.0),
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(gen_core::LowResStartSpec::new(2, Some(0.5))),
                ..Default::default()
            },
            ..req.clone()
        };
        assert!(matches!(
            registry.compile_render_plan(MODEL_ID, &spec, &zero_executed_steps_req),
            Err(gen_core::Error::Unsupported(_))
        ));
        assert!(matches!(
            g.validate(&zero_executed_steps_req),
            Err(gen_core::Error::Unsupported(_))
        ));

        // `validate(&req)` must reject illegal `low_res_start` step splits (`k == 0`, `k >= executed_steps`)
        // and illegal phase-0 geometries (`scale: Some(0.3)`, phase-0 width not a multiple of `SIZE_MULTIPLE`,
        // or phase-0 dimensions below `min_size`).
        for bad_low_res_req in [
            GenerationRequest {
                features: candle_gen::gen_core::FeatureParams {
                    low_res_start: Some(gen_core::LowResStartSpec::new(0, Some(0.5))),
                    ..Default::default()
                },
                ..req.clone()
            },
            GenerationRequest {
                features: candle_gen::gen_core::FeatureParams {
                    low_res_start: Some(gen_core::LowResStartSpec::new(8, Some(0.5))),
                    ..Default::default()
                },
                ..req.clone()
            },
            GenerationRequest {
                features: candle_gen::gen_core::FeatureParams {
                    low_res_start: Some(gen_core::LowResStartSpec::new(4, Some(0.3))),
                    ..Default::default()
                },
                ..req.clone()
            },
            GenerationRequest {
                width: 544,
                height: 544,
                features: candle_gen::gen_core::FeatureParams {
                    low_res_start: Some(gen_core::LowResStartSpec::new(4, Some(0.5))),
                    ..Default::default()
                },
                ..req.clone()
            },
            GenerationRequest {
                width: 256,
                height: 256,
                features: candle_gen::gen_core::FeatureParams {
                    low_res_start: Some(gen_core::LowResStartSpec::new(4, Some(0.5))),
                    ..Default::default()
                },
                ..req.clone()
            },
        ] {
            assert!(
                matches!(
                    g.validate(&bad_low_res_req),
                    Err(gen_core::Error::Unsupported(_))
                ),
                "validate must reject illegal low_res_start request: {bad_low_res_req:?}"
            );
            assert!(
                matches!(
                    registry.compile_render_plan(MODEL_ID, &spec, &bad_low_res_req),
                    Err(gen_core::Error::Unsupported(_))
                ),
                "compile_render_plan must reject illegal low_res_start request: {bad_low_res_req:?}"
            );
        }

        // When `req.seed` is `None`, planned execution uses `plan.base_seed()` and validates
        // request and load bindings before materializing components.
        let unseeded_req = GenerationRequest {
            prompt: "a lighthouse in a storm".into(),
            width: 1024,
            height: 1024,
            steps: Some(8),
            seed: None,
            ..Default::default()
        };
        let unseeded_plan = registry
            .compile_render_plan(MODEL_ID, &spec, &unseeded_req)
            .unwrap()
            .expect("compiled plan for unseeded request");
        assert_eq!(
            super::resolve_effective_seed(&unseeded_req, Some(&unseeded_plan)),
            unseeded_plan.base_seed()
        );
        let mut mutated_req = unseeded_req.clone();
        mutated_req.steps = Some(12);
        let req_err = g
            .generate_planned_with_memory_execution(
                &mutated_req,
                &unseeded_plan,
                None,
                None,
                &mut |_| {},
            )
            .unwrap_err()
            .to_string();
        assert!(
            req_err.contains("compiled render plan does not match"),
            "unexpected error: {req_err}"
        );
        let other_spec = sdxl_spec(WeightsSource::Dir("/other_nonexistent".into()));
        let other_plan = registry
            .compile_render_plan(MODEL_ID, &other_spec, &unseeded_req)
            .unwrap()
            .expect("compiled plan for other spec");
        let load_err = g
            .generate_planned_with_memory_execution(
                &unseeded_req,
                &other_plan,
                None,
                None,
                &mut |_| {},
            )
            .unwrap_err()
            .to_string();
        assert!(
            load_err.contains("different model or adapter stack"),
            "unexpected error: {load_err}"
        );
    }

    #[test]
    fn candle_sdxl_lightning_and_hires_multipass_compile_with_exact_load_rebind() {
        let registry = provider_registry().expect("sdxl registry");
        let tmp = tempfile::tempdir().expect("tempdir");
        let tok_l = tmp.path().join("clip_l.json");
        let tok_g = tmp.path().join("clip_g.json");
        let vae = tmp.path().join("vae.safetensors");
        std::fs::write(&tok_l, "{}").unwrap();
        std::fs::write(&tok_g, "{}").unwrap();
        std::fs::write(&vae, [0u8; 8]).unwrap();

        let mut pinned_spec = LoadSpec::new(WeightsSource::Dir(tmp.path().to_path_buf()))
            .with_component("tokenizer_clip_l", WeightsSource::File(tok_l))
            .with_component("tokenizer_clip_bigg", WeightsSource::File(tok_g))
            .with_component("vae_fp16_fix", WeightsSource::File(vae));
        pinned_spec.prepare_file_sources().unwrap();

        // 1. Native Lightning compiles a RenderPlan with exact load binding (while still refusing
        //    low_res_start via the test above).
        let lightning_req = GenerationRequest {
            prompt: "a lighthouse in a storm".into(),
            width: 1024,
            height: 1024,
            steps: Some(4),
            guidance: Some(1.0),
            sampler: Some("lightning".into()),
            seed: Some(9),
            ..Default::default()
        };
        let lightning_plan = registry
            .compile_render_plan(MODEL_ID, &pinned_spec, &lightning_req)
            .unwrap()
            .expect("native lightning must compile a RenderPlan");
        assert_eq!(lightning_plan.sampler(), "lightning");
        assert_eq!(lightning_plan.executed_steps(), 4);
        assert_eq!(lightning_plan.sigmas().last(), Some(&0.0));

        // 2. MultiPassRenderPlan (base + Hires.fix pass-1 Conditioning::Reference, SW-6967 readiness)
        //    compiles cleanly and supports rebind_load_placement while standalone validate STILL
        //    refuses standalone Conditioning::Reference.
        let base_req = GenerationRequest {
            prompt: "a lighthouse in a storm".into(),
            width: 512,
            height: 512,
            steps: Some(8),
            guidance: Some(7.0),
            sampler: Some("euler".into()),
            scheduler: Some("karras".into()),
            seed: Some(11),
            ..Default::default()
        };
        let refine_req = GenerationRequest {
            width: 1024,
            height: 1024,
            steps: Some(8),
            ..base_req.clone()
        };
        let multi = gen_core::MultiPassRenderPlan::compile(
            &[
                gen_core::PlannedPassRequest {
                    request: &base_req,
                    produced_reference: None,
                },
                gen_core::PlannedPassRequest {
                    request: &refine_req,
                    produced_reference: Some(gen_core::ProducedReference {
                        from_pass: 0,
                        width: 1024,
                        height: 1024,
                        strength: Some(0.5),
                    }),
                },
            ],
            |req| registry.compile_render_plan(MODEL_ID, &pinned_spec, req),
        )
        .expect(
            "MultiPassRenderPlan must compile pass-1 Conditioning::Reference on candle-gen-sdxl",
        )
        .expect("MultiPassRenderPlan present");
        assert_eq!(multi.passes().len(), 2);
        assert!(multi.passes()[1].produced_reference().is_some());
        assert_eq!(multi.passes()[1].executed_steps(), 4);

        let placed = pinned_spec
            .clone()
            .with_offload_policy(gen_core::OffloadPolicy::Sequential);
        let rebound = multi.rebind_load_placement(&placed).unwrap();
        rebound.passes()[0].check_load_compatible(&placed).unwrap();
        rebound.passes()[1].check_load_compatible(&placed).unwrap();

        // Standalone SdxlGenerator::validate MUST still refuse standalone Conditioning::Reference.
        let g = registry.load(MODEL_ID, &pinned_spec).expect("load sdxl");
        let standalone_ref_req = GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![0; 64 * 64 * 3],
                },
                strength: Some(0.5),
            }],
            ..refine_req
        };
        assert!(
            g.validate(&standalone_ref_req).is_err(),
            "standalone SdxlGenerator::validate must still refuse Conditioning::Reference"
        );
    }
}
