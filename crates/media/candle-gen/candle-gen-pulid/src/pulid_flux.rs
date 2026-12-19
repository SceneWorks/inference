//! PuLID-FLUX end-to-end provider (sc-5492) — the candle (Windows/CUDA) twin of `mlx-gen-pulid`'s
//! `pulid_flux.rs`. Assembles the full face-identity path on top of the candle FLUX.1-dev backbone:
//!
//!   1. **Face analysis** (native, `candle-gen-face`): the reference face → `FaceAnalysis::analyze` →
//!      largest face's ArcFace embedding (512-d) + `face_features_image` (512² aligned, bg-whitened
//!      grayscale via BiSeNet). No Python/onnx.
//!   2. **EVA-CLIP** ([`crate::eva_clip`]): `face_features_image` → resize/normalize → `id_cond_vit`
//!      (768-d, L2-normalized) + 5 hidden states.
//!   3. **IDFormer** ([`crate::idformer`]): `id_cond = cat(arcface 512, id_cond_vit 768)` + hidden →
//!      `id_embedding` `[1,32,2048]`.
//!   4. **CA injection** ([`crate::ca`]): build a [`PulidCa`] bound to the id_embedding and run the FLUX
//!      flow-match denoise through `IpFlux::forward_injected` → AutoEncoder decode.
//!
//! The conditioning path (EVA tower + IDFormer + the 20 CA modules) runs in **f32** for identity
//! fidelity; the candle FLUX DiT image stream is bf16, so the CA residual is cast to the image dtype at
//! injection (the `r.to_dtype(img.dtype())` in `IpFlux::forward_injected`). FLUX.1-dev is the only PuLID
//! backbone (guidance-distilled, single distilled forward per step — real-CFG / uncond-id is a later
//! slice, matching the candle `supports_true_cfg: false` stance).
//!
//! Like the candle InstantID / IP-Adapter providers, [`PulidFlux`] is a plain struct the worker drives
//! **directly** (a bespoke reference stream), NOT a gen-core-registered generator.

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use candle_transformers::models::flux::sampling::State;
use rand::{rngs::StdRng, SeedableRng};

use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::sampling::TimestepConvention;
use candle_gen::gen_core::{
    Conditioning, ConditioningKind, GenerationMemory, GenerationRequest, IdentityWeights, Image,
    LoadSpec, MemoryProviderContract, MemoryRunContext, MemoryRunOutcome, ModelDescriptor,
    PidWeights, PreviewSink, Progress, RenderLoadBinding, RenderPlan, RenderRun, WeightsSource,
};
use candle_gen::preview::PreviewHook;
use candle_gen::weights::Weights;
use candle_gen::{CandleError, Result};
#[cfg(test)]
use candle_gen_flux::{flow_mu, BASE_SHIFT, MAX_SHIFT};
use candle_gen_flux::{DitImageInjector, FluxRefBackbone, FluxRefHeavy, Variant};
use candle_gen_pid::{PidDecoder, PidEngine};

use crate::ca::PulidCa;
use crate::eva_clip::{transform, EvaConfig, EvaVisionTransformer};
use crate::idformer::{IdFormer, IdFormerConfig};

/// FLUX.1-dev DiT block counts (the PuLID injection schedule is defined over these).
const NUM_DOUBLE_BLOCKS: usize = 19;
const NUM_SINGLE_BLOCKS: usize = 38;
/// FLUX runs at bf16; the conditioning path runs at f32 (identity fidelity).
const DTYPE: DType = DType::BF16;
const COND_DTYPE: DType = DType::F32;
/// FLUX latent channel count (the raw VAE latent / initial noise; the DiT packs it 2×2 to 64).
pub(crate) const LATENT_CHANNELS: usize = 16;
// FLUX dev's flow-match time-shift endpoints (`BASE_SHIFT`/`MAX_SHIFT`) and the `flow_mu` linear map
// are shared from `candle-gen-flux` (sc-11249 / F-140) — PuLID (always dev) reuses the exact
// parity-critical schedule constants rather than maintaining a third copy.

/// FLUX packs the /8 VAE latent 2×2, so both render dims must be multiples of 16 (the flux1 txt2img /
/// IP-Adapter / control size floor). Exposed as the pinned-engine stride SceneWorks ties each
/// advertised PuLID-FLUX image bucket to (sc-12612), mirroring `wan::config::SIZE_MULTIPLE_14B`.
/// `reject_below_floor` enforces exactly this value, so the const cannot drift from the check.
pub const SIZE_MULTIPLE: u32 = 16;

/// Reject a below-floor request loudly before any tensor work. Without it `get_schedule(0, …)` returns
/// `[NaN]` — zero sampler steps, so the pure seeded noise is decoded and returned as a "success",
/// burning GPU time for garbage. A fast typed error mirrors the sibling bespoke lanes (`reject_zero_steps`
/// in sdxl-IP / scail2 / instantid, sc-9016, F-032); this worker-driven PuLID path has no gen-core
/// capability floor upstream of it, and (like flux1-IP) previously had no size floor either
/// (sc-11182, F-102).
fn reject_below_floor(req: &PulidFluxRequest) -> Result<()> {
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(CandleError::Msg(format!(
            "pulid_flux: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    if req.steps == 0 {
        return Err(CandleError::Msg(
            "pulid_flux: steps must be >= 1 (an explicit 0 renders undenoised noise)".into(),
        ));
    }
    Ok(())
}

/// Poll cancellation at every boundary of the expensive identity preparation stack. A cancellation
/// that arrives while a synchronous face/EVA/IDFormer stage is running is observed before the next
/// stage or any generation setup begins.
fn identity_stage<T>(cancel: &CancelFlag, work: impl FnOnce() -> Result<T>) -> Result<T> {
    if cancel.is_cancelled() {
        return Err(CandleError::Canceled);
    }
    let output = work()?;
    if cancel.is_cancelled() {
        return Err(CandleError::Canceled);
    }
    Ok(output)
}

#[cfg(test)]
fn complete_pulid_image(
    cancel: &CancelFlag,
    route: &'static str,
    run: impl FnOnce() -> Result<Image>,
) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
    complete_pulid_image_with_pag(cancel, route, None, || Ok((run()?, None)))
}

fn complete_pulid_image_with_pag(
    cancel: &CancelFlag,
    route: &'static str,
    nag: Option<candle_gen::gen_core::NagExecutionReport>,
    run: impl FnOnce() -> Result<(Image, Option<candle_gen::gen_core::PagExecutionReport>)>,
) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
    candle_gen::execution::capture_direct_report(&PulidFlux::execution_descriptor(), cancel, || {
        candle_gen::execution::policy("direct_route", route.into());
        candle_gen::execution::unavailable(
            "candle-gen-pulid/src/pulid_flux.rs: face analysis, identity injection, and loaded decoder have no complete execution receipt",
        );
        let (image, pag) = run().map_err(candle_gen::gen_core::Error::from)?;
        let mut report = candle_gen::gen_core::GenerationReport::from_output(
            candle_gen::gen_core::GenerationOutput::Images(vec![image]),
        );
        report.pag = pag;
        report.nag = nag;
        Ok(report)
    })
}

#[cfg(test)]
mod direct_completion_tests {
    use super::*;
    use candle_gen::gen_core::{generator::ExecutionIdentity, GenerationOutput};

    fn image(width: u32) -> Image {
        Image {
            width,
            height: 1,
            pixels: vec![0; width as usize * 3],
        }
    }

    #[test]
    fn pulid_direct_completion_binds_only_successful_attempts() {
        let cancel = CancelFlag::default();
        let first =
            complete_pulid_image(&cancel, "pulid/pulid_flux/generate", || Ok(image(2))).unwrap();
        assert!(
            matches!(first.execution, ExecutionIdentity::Unavailable { reason } if reason.missing_facts.iter().any(|fact| fact.contains("face analysis")))
        );
        assert!(
            matches!(first.generation.output, Some(GenerationOutput::Images(images)) if images[0].width == 2)
        );

        assert!(
            complete_pulid_image(&cancel, "pulid/pulid_flux/generate", || {
                Err(CandleError::Msg("test failure".into()))
            })
            .is_err()
        );
        let retry =
            complete_pulid_image(&cancel, "pulid/pulid_flux/generate", || Ok(image(4))).unwrap();
        assert!(
            matches!(retry.generation.output, Some(GenerationOutput::Images(images)) if images[0].width == 4)
        );

        let canceled = CancelFlag::default();
        let signal = canceled.clone();
        let result = complete_pulid_image(&canceled, "pulid/pulid_flux/generate", || {
            signal.cancel();
            Ok(image(8))
        });
        assert!(matches!(result, Err(candle_gen::gen_core::Error::Canceled)));
    }

    #[test]
    fn pulid_pag_resolution_and_report_preserve_flux1_dev_contract() {
        let req = PulidFluxRequest {
            prompt: "a portrait".into(),
            width: 512,
            height: 512,
            steps: 4,
            pag: Some(candle_gen::gen_core::PagConfig {
                scale: 1.5,
                ..Default::default()
            }),
            ..Default::default()
        };
        let resolved = resolve_pulid_pag(&req).unwrap().expect("active pag");
        let pag_report = resolved.execution_report(4);
        assert_eq!(pag_report.layers, vec![28]);
        assert_eq!(pag_report.active_steps, 4);
        assert_eq!(pag_report.total_steps, 4);

        let completed = complete_pulid_image_with_pag(
            &CancelFlag::default(),
            "pulid/pulid_flux/generate",
            None,
            || Ok((image(2), Some(pag_report.clone()))),
        )
        .unwrap();
        assert_eq!(completed.generation.pag, Some(pag_report));

        let bad = PulidFluxRequest {
            pag: Some(candle_gen::gen_core::PagConfig {
                scale: 1.5,
                layers: Some(vec![57]),
                ..Default::default()
            }),
            ..req
        };
        assert!(resolve_pulid_pag(&bad).is_err());
    }
}

/// Default PuLID `id_weight` (the reference-face strength; 0–3, upstream default 1.0).
pub const DEFAULT_ID_WEIGHT: f32 = 1.0;
/// Default dev guidance for the PuLID photoreal recipe.
pub const DEFAULT_GUIDANCE: f32 = 4.0;

/// Paths to the PuLID-FLUX checkpoints.
#[derive(Clone)]
pub struct PulidFluxPaths {
    /// The FLUX.1-dev backbone snapshot dir — auto-detected (sc-10103): either a dense black-forest-labs
    /// `FLUX.1-dev` snapshot (`flux1-dev.safetensors`, `ae.safetensors`, `text_encoder{,_2}/`,
    /// `tokenizer_2/`) OR a packed/dense `SceneWorks/flux1-dev-mlx` turnkey **tier subdir**
    /// (`…/q4`, `…/q8`, `…/bf16`: `transformer/` + `text_encoder{,_2}/` + `vae/` + `tokenizer_2/`). The
    /// [`FluxRefBackbone`] loader picks the right layout — the worker resolves the tier subdir.
    pub flux_base: PathBuf,
    /// `guozinan/PuLID` `pulid_flux_v0.9.1.safetensors` (holds both `pulid_encoder.*` = the IDFormer and
    /// `pulid_ca.*` = the 20 cross-attn modules).
    pub pulid_weights: PathBuf,
    /// The converted EVA02-CLIP-L-14-336 safetensors (the `convert_eva_clip.py` output; bare key names).
    pub eva_weights: PathBuf,
    /// The native face-stack dir (`scrfd_10g` / `arcface_iresnet100` / `bisenet_parsing`).
    pub face_dir: PathBuf,
    pub adapters: Vec<candle_gen::gen_core::AdapterSpec>,
}

/// One PuLID-FLUX generation request.
#[derive(Clone)]
pub struct PulidFluxRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    /// Guidance scale — embedded by the dev DiT.
    pub guidance: f32,
    /// PuLID id_weight (reference-face strength; `0.0` ⇒ the no-id ablation = plain FLUX).
    pub id_weight: f32,
    /// Curated unified-sampler selection (epic 7114, sc-7297). `None` (or `flow_match` / `euler`) keeps
    /// the native flow-match Euler default; a curated [`Solver`](candle_gen::gen_core::sampling::Solver)
    /// name routes the PuLID-injected flow denoise through that integrator (the candle PuLID runs its
    /// OWN flow loop, vs the mlx PuLID which delegates to the FLUX backbone — so the knob is threaded
    /// here directly through [`candle_gen::run_flow_sampler`]).
    pub sampler: Option<String>,
    /// Curated σ-schedule selection (epic 7114). `None` (or a native alias) ⇒ FLUX's verbatim
    /// time-shifted `get_schedule`; a curated scheduler name re-strides σ over the dev time-shift `mu`.
    pub scheduler: Option<String>,
    pub scheduler_shift: Option<f32>,
    pub seed: u64,
    /// Opt into the PiD super-resolving decoder (epic 7840, sc-8044): when `true` **and** the model was
    /// loaded with [`with_pid`](PulidFlux::with_pid), the final latent is decoded by the `flux` PiD student
    /// (4× SR → 2K/4K) instead of the native FLUX.1 VAE. PiD is a *generative* decoder, so face likeness
    /// may shift — the user judges per-generation. `false` (default) keeps the byte-exact VAE decode.
    pub use_pid: bool,
    /// Per-step latent-preview sink (epic 16948, sc-16956) - the bespoke-request twin of
    /// [`gen_core::GenerationRequest::preview`](candle_gen::gen_core::GenerationRequest::preview),
    /// which PuLID cannot carry because it registers no descriptor at all (a `BESPOKE_UTILITY_CRATES`
    /// member the worker drives by name). Frames are the *image* latent alone; the identity embedding
    /// is injected inside the DiT forward and never joins it (see [`crate::preview`]). Default is
    /// inert, and an inert sink makes a seeded render byte-identical to one with no preview at all.
    pub preview: PreviewSink,
    /// Optional Perturbed-Attention Guidance configuration for PuLID-FLUX.
    pub pag: Option<candle_gen::gen_core::PagConfig>,
    /// Optional Normalized Attention Guidance against a negative caption.
    pub nag: Option<candle_gen::gen_core::NagConfig>,
    /// Cooperative cancellation, checked before each denoise step (the engine contract).
    pub cancel: CancelFlag,
}

impl Default for PulidFluxRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            width: 1024,
            height: 1024,
            steps: 25,
            guidance: DEFAULT_GUIDANCE,
            id_weight: DEFAULT_ID_WEIGHT,
            sampler: None,
            scheduler: None,
            scheduler_shift: None,
            seed: 0,
            use_pid: false,
            preview: PreviewSink::default(),
            pag: None,
            nag: None,
            cancel: CancelFlag::default(),
        }
    }
}

/// L2-normalize each row of `[B, D]` over the feature axis (the PuLID `id_cond_vit` normalization),
/// clamping the norm to a tiny epsilon so a degenerate zero-norm row yields a zero vector, not NaN.
fn l2_normalize_rows(x: &Tensor) -> candle_core::Result<Tensor> {
    let norm = x
        .sqr()?
        .sum_keepdim(1)?
        .sqrt()?
        .clamp(1e-12f32, f32::INFINITY)?;
    x.broadcast_div(&norm)
}

/// The loaded PuLID-FLUX model: the tier-detected FLUX backbone (text encoders, DiT, VAE, tokenizers),
/// the EVA tower, the IDFormer, the kept PuLID checkpoint (for the per-generate [`PulidCa`]), and the
/// native face stack.
pub struct PulidFlux {
    device: Device,
    dtype: DType,
    /// The FLUX.1-dev backbone — CLIP + T5 + DiT + VAE + both tokenizers, tier-detected at load
    /// (sc-10103): a dense BFL snapshot or a packed/dense `SceneWorks/flux1-dev-mlx` turnkey tier. The
    /// PuLID CA identity injection drives its post-block [`DitImageInjector`]
    /// [`forward_injected`](FluxRefBackbone::forward_injected) seam. Reuses the base FLUX txt2img pipeline
    /// load path, so PuLID and `flux_dev` never drift on tokenization / tier detection / VAE decode.
    backbone: FluxRefBackbone,
    eva: EvaVisionTransformer,
    idformer: IdFormer,
    /// The PuLID checkpoint (f32) — kept to build a per-generate [`PulidCa`] from `pulid_ca.*`
    /// (`pulid_encoder.*` is already consumed by `idformer`).
    pulid: Weights,
    face: candle_gen_face::CandleFaceAnalysis,
    /// Optional PiD super-resolving decoder (epic 7840, sc-8044), attached via [`with_pid`](Self::with_pid).
    /// PuLID composes the FLUX.1-dev VAE, so it loads the `flux` student (same tag as the base FLUX provider).
    pid: Option<PidEngine>,
    /// Exact request-scoped contract/context selected for the bespoke route. Legacy callers that use
    /// `load`/`load_with_memory` leave these empty; the SceneWorks route uses
    /// `load_with_memory_context` and must then call `generate_with_memory_context_planned`.
    memory_contract: Option<MemoryProviderContract>,
    admitted_context: Option<MemoryRunContext>,
    loaded_spec: LoadSpec,
}

/// The load contract [`PulidFlux::load`], [`PulidFlux::load_with_memory`] and
/// [`PulidFlux::load_with_memory_context`] bind, so a caller of those paths-only loaders can compile
/// [`compile_pulid_plan`] before loading. A later [`PulidFlux::with_pid`] adds its overlay to this
/// spec; plan a PiD request against the spec with that overlay set.
pub fn pulid_load_spec(paths: &PulidFluxPaths) -> LoadSpec {
    let mut spec = LoadSpec::new(WeightsSource::Dir(paths.flux_base.clone()))
        .with_adapters(paths.adapters.clone());
    spec.identity = Some(IdentityWeights {
        encoder: Some(WeightsSource::File(paths.pulid_weights.clone())),
        eva: Some(WeightsSource::File(paths.eva_weights.clone())),
        face_dir: Some(WeightsSource::Dir(paths.face_dir.clone())),
    });
    spec
}

fn validate_pulid_spec(
    paths: &PulidFluxPaths,
    spec: &LoadSpec,
) -> candle_gen::gen_core::Result<()> {
    let expected = pulid_load_spec(paths);
    let slots = |identity: Option<&IdentityWeights>| {
        identity.map(|identity| {
            (
                identity.encoder.clone(),
                identity.eva.clone(),
                identity.face_dir.clone(),
            )
        })
    };
    if spec.weights != expected.weights
        || slots(spec.identity.as_ref()) != slots(expected.identity.as_ref())
        || spec.adapters != paths.adapters
        || spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || !spec.components.is_empty()
        || spec.text_encoder.is_some()
        || spec.quantize.is_some()
        || spec.precision != candle_gen::gen_core::Precision::Bf16
    {
        return Err(candle_gen::gen_core::Error::Unsupported(
            "PuLID-FLUX load contract differs from resolved paths".into(),
        ));
    }
    Ok(())
}

fn plan_descriptor() -> ModelDescriptor {
    let mut descriptor = candle_gen_flux::descriptor_dev();
    candle_gen_flux::add_conditioned_native_aliases(&mut descriptor);
    // PuLID's legacy size gate is the FLUX pack stride, not the base txt2img
    // descriptor's 256..=2048 range.
    descriptor.capabilities.min_size = SIZE_MULTIPLE;
    descriptor.capabilities.max_size = u32::MAX;
    descriptor.capabilities.size_floor = candle_gen::gen_core::SizeFloor::RangeCheckedOnGridArea {
        multiple: SIZE_MULTIPLE,
        max_cells: u32::MAX,
    };
    descriptor.id = "pulid_flux";
    descriptor.capabilities.conditioning = vec![ConditioningKind::Reference];
    descriptor.capabilities.max_count = 1;
    descriptor
}

fn typed_pulid_request(
    req: &PulidFluxRequest,
    reference: &Image,
) -> candle_gen::gen_core::Result<GenerationRequest> {
    let steps = u32::try_from(req.steps).map_err(|_| {
        candle_gen::gen_core::Error::Unsupported("PuLID step count exceeds u32".into())
    })?;
    Ok(GenerationRequest {
        prompt: req.prompt.clone(),
        width: req.width,
        height: req.height,
        count: 1,
        steps: Some(steps),
        seed: Some(req.seed),
        guidance: Some(req.guidance),
        sampler: req.sampler.clone().map(Into::into),
        scheduler: req.scheduler.clone().map(Into::into),
        scheduler_shift: req.scheduler_shift,
        conditioning: vec![Conditioning::Reference {
            image: reference.clone(),
            strength: Some(req.id_weight),
        }],
        features: candle_gen::gen_core::FeatureParams {
            pag: req.pag.clone(),
            nag: req.nag.clone(),
            pid: req.use_pid.then(candle_gen::gen_core::PidParams::enabled),
            ..Default::default()
        },
        preview: req.preview.clone(),
        cancel: req.cancel.clone(),
        ..Default::default()
    })
}

/// Freeze the face source, identity stack, optional PiD decoder and trajectory before load.
pub fn compile_pulid_plan(
    paths: &PulidFluxPaths,
    spec: &LoadSpec,
    req: &PulidFluxRequest,
    reference: &Image,
) -> candle_gen::gen_core::Result<RenderPlan> {
    validate_pulid_spec(paths, spec)?;
    reject_below_floor(req)?;
    if req.prompt.trim().is_empty() {
        return Err(candle_gen::gen_core::Error::Unsupported(
            "PuLID needs a prompt".into(),
        ));
    }
    if req.use_pid && spec.pid.is_none() {
        return Err(candle_gen::gen_core::Error::Unsupported(
            "PuLID PiD decode needs a loaded overlay".into(),
        ));
    }
    if req.cancel.is_cancelled() {
        return Err(candle_gen::gen_core::Error::Canceled);
    }
    let typed = typed_pulid_request(req, reference)?;
    let descriptor = plan_descriptor();
    descriptor
        .capabilities
        .validate_request(descriptor.id, &typed)?;
    candle_gen_flux::compile_conditioned_plan(Variant::Dev, &descriptor, spec, &typed)
}

impl PulidFlux {
    fn execution_descriptor() -> candle_gen::gen_core::ModelDescriptor {
        // PuLID is a direct provider rather than a registered Generator. Keep the FLUX.1-dev
        // backbone contract while naming the provider that actually produced the image.
        let mut descriptor = candle_gen_flux::descriptor_dev();
        descriptor.id = "pulid_flux";
        descriptor.family = "pulid";
        descriptor
    }

    /// Load the FLUX.1-dev backbone + the EVA tower + the IDFormer + the PuLID CA weights + the native
    /// face stack (with the BiSeNet parser) from the [`PulidFluxPaths`].
    pub fn load(paths: &PulidFluxPaths) -> Result<Self> {
        Self::load_with_memory(paths, GenerationMemory::default())
    }

    /// Load PuLID with the shared FLUX request memory plan. Identity modules remain resident while the
    /// base backbone may stage text→DiT/VAE, stream its two block stacks, and CPU-decode through the
    /// calibrated bounded-host path.
    pub fn load_with_memory(paths: &PulidFluxPaths, memory: GenerationMemory) -> Result<Self> {
        Self::load_internal(paths, memory, None, None, &pulid_load_spec(paths))
    }

    pub fn load_with_memory_spec(
        paths: &PulidFluxPaths,
        memory: GenerationMemory,
        spec: &LoadSpec,
    ) -> Result<Self> {
        Self::load_internal(paths, memory, None, None, spec)
    }

    /// Load under an exact shared-ladder admission context. The provider rebuilds and validates the
    /// contract from the actual resolved paths, derives `GenerationMemory` from the admitted
    /// selection, and retains the handshake for every subsequent bespoke request.
    pub fn load_with_memory_context(
        paths: &PulidFluxPaths,
        context: MemoryRunContext,
    ) -> Result<Self> {
        let contract = crate::memory_strategy::provider_contract(paths)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        crate::memory_strategy::validate_context(paths, &contract, &context)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        let memory = contract
            .generation_memory(&context.selection)
            .unwrap_or_default();
        Self::load_internal(
            paths,
            memory,
            Some(contract),
            Some(context),
            &pulid_load_spec(paths),
        )
    }

    pub fn load_with_memory_context_spec(
        paths: &PulidFluxPaths,
        context: MemoryRunContext,
        spec: &LoadSpec,
    ) -> Result<Self> {
        validate_pulid_spec(paths, spec)?;
        let (contract, memory) = crate::memory_strategy::admit_load_spec(spec, &context)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        Self::load_internal(paths, memory, Some(contract), Some(context), spec)
    }

    pub(crate) fn registered_memory_contract(&self) -> Option<&MemoryProviderContract> {
        self.memory_contract.as_ref()
    }

    pub(crate) fn registered_memory_safety_check(
        &self,
        context: &MemoryRunContext,
    ) -> candle_gen::gen_core::MemorySafetyDecision {
        use candle_gen::gen_core::{MemorySafetyDecision, MemoryStrategy};
        match &self.memory_contract {
            Some(contract) => crate::memory_strategy::registered_safety_check(
                &self.loaded_spec,
                contract,
                context,
            ),
            None if context.selection.strategy == MemoryStrategy::Resident => {
                MemorySafetyDecision::Accept
            }
            None => MemorySafetyDecision::Reject {
                reason: "pulid_flux requires a load admitted with a memory context".into(),
            },
        }
    }

    pub(crate) fn prepare_registered_memory_execution(
        &self,
        context: &MemoryRunContext,
        req: &PulidFluxRequest,
        reference: &Image,
        plan: Option<&RenderPlan>,
    ) -> candle_gen::gen_core::Result<Option<candle_gen::gen_core::MemoryRunHandle<'static>>> {
        use candle_gen::gen_core::{Error, MemoryStrategy};
        let Some(admitted) = &self.admitted_context else {
            return if context.selection.strategy == MemoryStrategy::Resident {
                Ok(None)
            } else {
                Err(Error::Unsupported(
                    "pulid_flux requires request-scoped load admission".into(),
                ))
            };
        };
        let contract = self.memory_contract.as_ref().ok_or_else(|| {
            Error::Msg("pulid_flux admitted model lost its memory contract".into())
        })?;
        // Cold and warm executions share the same loaded artifact and admitted request.
        let mut expected = admitted.clone();
        expected.cache_state = context.cache_state;
        if expected != *context {
            return Err(Error::Unsupported(
                "pulid_flux request memory context changed after provider load".into(),
            ));
        }
        candle_gen::request_scope::admit(self.registered_memory_safety_check(context))?;
        validate_request_geometry(
            &context.geometry,
            context.has_reference,
            context.use_pid,
            req,
        )
        .map_err(Error::from)?;
        if let Some(plan) = plan {
            self.check_plan(req, reference, plan).map_err(Error::from)?;
        }
        candle_gen_flux::memory_strategy::reference_backbone_execution(
            "pulid_flux",
            self.device.clone(),
            contract,
            context,
        )
        .map(Some)
    }

    fn load_internal(
        paths: &PulidFluxPaths,
        memory: GenerationMemory,
        memory_contract: Option<MemoryProviderContract>,
        admitted_context: Option<MemoryRunContext>,
        spec: &LoadSpec,
    ) -> Result<Self> {
        validate_pulid_spec(paths, spec)?;
        let device = candle_gen::default_device()?;
        let dtype = DTYPE;

        // FLUX.1-dev backbone — tier-detected (sc-10103): a dense BFL snapshot or a packed/dense
        // `SceneWorks/flux1-dev-mlx` turnkey tier subdir. Reuses the base FLUX txt2img pipeline's
        // detect-and-load, so PuLID consumes the SAME q4/q8/bf16 tiers `flux_dev` does. The PuLID CA
        // injection runs through the backbone's post-block `forward_injected` seam (on the BFL `IpFlux`
        // or the diffusers `PackedFluxDit`, whichever tier loaded).
        let backbone = FluxRefBackbone::load_with_memory(
            &paths.flux_base,
            Variant::Dev,
            &device,
            dtype,
            memory,
            paths.adapters.clone(),
        )?;

        // EVA-CLIP tower (f32 conditioning path).
        let eva_w = Weights::from_file(&paths.eva_weights, &device, COND_DTYPE).map_err(|e| {
            CandleError::Msg(format!(
                "pulid_flux: load EVA weights {:?}: {e}",
                paths.eva_weights
            ))
        })?;
        let eva = EvaVisionTransformer::from_weights(&eva_w, "", EvaConfig::default())?;

        // PuLID encoder (IDFormer) + CA weights (f32).
        let pulid = Weights::from_file(&paths.pulid_weights, &device, COND_DTYPE).map_err(|e| {
            CandleError::Msg(format!(
                "pulid_flux: load PuLID weights {:?}: {e}",
                paths.pulid_weights
            ))
        })?;
        let idformer = IdFormer::from_weights(&pulid, "pulid_encoder", IdFormerConfig::default())?;

        // Native face stack + BiSeNet parser (the `face_features_image` path).
        let face = candle_gen_face::load_with_parser_on(&paths.face_dir, &device)?;

        Ok(Self {
            device,
            dtype,
            backbone,
            eva,
            idformer,
            pulid,
            face,
            pid: None,
            memory_contract,
            admitted_context,
            loaded_spec: spec.clone(),
        })
    }

    /// Attach the optional PiD super-resolving decoder (epic 7840, sc-8044). Same [`PidWeights`] load-spec
    /// as the registry FLUX.1 provider; PuLID composes the FLUX.1-dev VAE, so it loads the `flux` student.
    /// A `use_pid = true` request then decodes through it (4× SR) instead of the native VAE; without it,
    /// `use_pid` errors loudly. Face likeness may shift under the generative decode — the user's per-gen
    /// call. Call after [`load`](Self::load).
    pub fn with_pid(mut self, pid: &PidWeights) -> Result<Self> {
        if self.loaded_spec.pid.as_ref().is_some_and(|expected| {
            expected.checkpoint != pid.checkpoint || expected.gemma != pid.gemma
        }) {
            return Err(CandleError::Unsupported(
                "PuLID PiD decoder differs from the pre-load plan".into(),
            ));
        }
        self.pid = Some(PidEngine::from_spec(pid, "flux", &self.device)?);
        self.loaded_spec.pid = Some(pid.clone());
        Ok(self)
    }

    /// Mint the per-generation PiD decoder when the request opted in (`use_pid`) and a student is loaded;
    /// `None` keeps the native VAE decode. Errors loudly if `use_pid` is set without a prior
    /// [`with_pid`](Self::with_pid). A clean-latent (σ=0) decoder bound to the prompt + seed; the request
    /// cancel threads in for a cancellable SR decode.
    fn pid_decoder_for(&self, req: &PulidFluxRequest) -> Result<Option<PidDecoder>> {
        // Route through the shared guarded seam (sc-11242 / F-091) so the SR decode is budgeted
        // (F-013 sc-9095) and spatially tiled (sc-10087). Clean-latent σ=0 decode, single image.
        candle_gen_pid::resolve_pid_decoder_for_fields(
            self.pid.as_ref(),
            req.use_pid,
            &req.prompt,
            1,
            req.width,
            req.height,
            &req.cancel,
            req.seed,
            "pulid",
            0.0,
        )
    }

    /// Reference face (RGB [`Image`]) → `id_embedding` `[1,32,2048]` (f32). Mirrors PuLID's
    /// `get_id_embedding` (the conditional side). Direct callers retain the historical non-cancelable
    /// API; generation uses the cancellation-aware internal path below.
    pub fn compute_id_embedding(&self, reference: &Image) -> Result<Tensor> {
        self.compute_id_embedding_with_cancel(reference, &CancelFlag::new())
    }

    /// Cancellation-aware identity preparation used by generation. Polls `cancel` between each
    /// synchronous face/EVA/IDFormer stage before any denoise setup can begin.
    fn compute_id_embedding_with_cancel(
        &self,
        reference: &Image,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        let inner = self.face.inner();
        let (h, w) = (reference.height as usize, reference.width as usize);
        // Detect-then-embed-the-largest (sc-11249 / F-138), matching the `candle-gen-face` /
        // InstantID pattern: `detect` returns detections largest-first (no ArcFace forward), and
        // `embed` runs the single `[1,3,112,112]` iresnet100 forward on the largest one only. This
        // avoids `analyze`'s N−1 wasted host norm-crops + N-row batched forward for a group-photo
        // reference; iresnet100 has no cross-batch ops, so the kept embedding is bit-identical to the
        // old `analyze(..).first()`.
        let dets = identity_stage(cancel, || inner.detect(&reference.pixels, h, w))?;
        let det = dets.first().ok_or_else(|| {
            CandleError::Msg("pulid_flux: no face detected in the reference image".into())
        })?;
        let face = identity_stage(cancel, || inner.embed(&reference.pixels, h, w, det))?;
        // ArcFace 512-d (raw, un-normalized) → [1, 512] f32.
        let dim = face.embedding.len();
        let arcface = identity_stage(cancel, || {
            Ok(Tensor::from_vec(
                face.embedding.clone(),
                (1, dim),
                &self.device,
            )?)
        })?;
        // face_features_image (512² NCHW) → EVA 336² transform → tower.
        let ffi = identity_stage(cancel, || {
            inner.face_features_image(&reference.pixels, h, w, &face)
        })?;
        let eva_in = identity_stage(cancel, || {
            transform::eva_transform(&ffi, self.eva.config().image_size)
        })?;
        let eva_out = identity_stage(cancel, || Ok(self.eva.forward(&eva_in)?))?;
        let id_cond_vit = identity_stage(cancel, || Ok(l2_normalize_rows(&eva_out.id_cond_vit)?))?; // [1,768]
        let id_cond = identity_stage(cancel, || Ok(Tensor::cat(&[&arcface, &id_cond_vit], 1)?))?; // [1,1280]
        identity_stage(cancel, || self.idformer.forward(&id_cond, &eva_out.hidden))
    }

    /// Bind a completed planned image to observations from this same PuLID attempt.
    pub fn generate_with_execution_report(
        &self,
        req: &PulidFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        self.generate_planned_with_execution_and_report(
            req,
            reference,
            plan,
            None,
            None,
            on_progress,
        )
    }

    /// Bind a completed planned image with an optional admitted [`PreparedMemoryExecution`] and
    /// [`PhaseObserver`] to observations from this same PuLID attempt.
    pub(crate) fn generate_planned_with_execution_and_report(
        &self,
        req: &PulidFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        execution: Option<&candle_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn candle_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let (pag, nag) = resolve_pulid_reports(req, plan)?;
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        complete_pulid_image_with_pag(&req.cancel, "pulid/pulid_flux/generate", nag, || {
            let image = self.generate_planned_with_execution(
                req,
                reference,
                plan,
                execution,
                observer,
                &mut report_progress,
            )?;
            Ok((image, pag))
        })
    }

    /// Reference-image identity T2I from the trajectory [`compile_pulid_plan`] froze before load:
    /// condition the FLUX.1-dev generation on `reference`'s PuLID id_embedding at `req.id_weight` (a
    /// single distilled forward per step — no true-CFG).
    pub fn generate_planned(
        &self,
        req: &PulidFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        self.generate_planned_with_execution(req, reference, plan, None, None, on_progress)
    }

    fn generate_planned_with_execution(
        &self,
        req: &PulidFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        execution: Option<&candle_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn candle_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if self.admitted_context.is_some() && execution.is_none() && observer.is_none() {
            return Err(CandleError::Msg(
                "pulid_flux: admitted model requires generate_with_memory_context_planned".into(),
            ));
        }
        self.check_plan(req, reference, plan)?;
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(exec.observer().with_decode_validator(
                candle_gen_flux::memory_strategy::decode_validator("pulid_flux"),
            )),
            _ => None,
        };
        let active_observer: Option<&mut dyn candle_gen::gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn candle_gen::gen_core::PhaseObserver),
        };
        let run = RenderRun::with_phase_observer(plan, &req.cancel, active_observer);
        self.generate_inner(req, reference, plan, &run, on_progress)
    }

    /// Bind an admitted planned PuLID render's output to observations from that same attempt.
    pub fn generate_with_memory_context_with_execution_report(
        &self,
        context: &MemoryRunContext,
        req: &PulidFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let (pag, nag) = resolve_pulid_reports(req, plan)?;
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        complete_pulid_image_with_pag(
            &req.cancel,
            "pulid/pulid_flux/generate_with_memory_context",
            nag,
            || {
                let image = self.generate_with_memory_context_planned(
                    context,
                    req,
                    reference,
                    plan,
                    &mut report_progress,
                )?;
                Ok((image, pag))
            },
        )
    }

    /// Execute one bespoke PuLID request, planned before load, under the exact admission handshake
    /// retained at load. The route and geometry are revalidated at the last responsible moment and the
    /// CUDA device is synchronized on both success and failure so request-scoped materializations
    /// cannot leak into the next job's budget snapshot.
    pub fn generate_with_memory_context_planned(
        &self,
        context: &MemoryRunContext,
        req: &PulidFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let admitted = self.admitted_context.as_ref().ok_or_else(|| {
            CandleError::Msg("pulid_flux: model was not loaded with a memory context".into())
        })?;
        let contract = self.memory_contract.as_ref().ok_or_else(|| {
            CandleError::Msg("pulid_flux: admitted model lost its memory contract".into())
        })?;
        if admitted != context {
            return Err(CandleError::Msg(
                "pulid_flux: request memory context changed after provider load".into(),
            ));
        }
        validate_request_geometry(
            &context.geometry,
            context.has_reference,
            context.use_pid,
            req,
        )?;
        crate::memory_strategy::validate_context_from_loaded(contract, context)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        self.check_plan(req, reference, plan)?;
        let mut handle = candle_gen_flux::memory_strategy::reference_backbone_execution(
            "pulid_flux",
            self.device.clone(),
            contract,
            context,
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?;
        let result = {
            let mut observer = handle.execution().observer().with_decode_validator(
                candle_gen_flux::memory_strategy::decode_validator("pulid_flux"),
            );
            let run = RenderRun::with_phase_observer(plan, &req.cancel, Some(&mut observer));
            self.generate_inner(req, reference, plan, &run, on_progress)
        };
        let outcome = match &result {
            Ok(_) => MemoryRunOutcome::Complete,
            Err(CandleError::Canceled) => MemoryRunOutcome::Canceled,
            Err(error) => MemoryRunOutcome::Error {
                message: error.to_string(),
            },
        };
        let synchronized = handle
            .finish(outcome)
            .map_err(|error| CandleError::Msg(error.to_string()));
        match (result, synchronized) {
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
            (Ok(image), Ok(())) => Ok(image),
        }
    }

    fn check_plan(
        &self,
        req: &PulidFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
    ) -> Result<()> {
        if req.use_pid && self.pid.is_none() {
            return Err(CandleError::Unsupported(
                "PuLID PiD decode was planned but the decoder was not attached".into(),
            ));
        }
        let typed = typed_pulid_request(req, reference)?;
        plan.check_request(&plan_descriptor(), &typed)?;
        plan.check_load(&RenderLoadBinding::from_spec(&self.loaded_spec))?;
        Ok(())
    }

    fn generate_inner(
        &self,
        req: &PulidFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        run: &RenderRun<'_, '_>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        reject_below_floor(req)?;
        let pag = resolve_pulid_pag(req).map_err(|e| CandleError::Msg(e.to_string()))?;
        let nag = resolve_pulid_nag(req)?;
        self.backbone
            .validate_native_vae_request(req.use_pid, &req.cancel)?;

        // Identity, text and the PiD caption encode (minting the decoder runs Gemma) are all
        // conditioning; the queued kernels finish before the phase closes.
        let (pulid_ca, t5_emb, clip_emb, negative_t5, pid_decoder) = run.encode(|| {
            let id_embedding = self.compute_id_embedding_with_cancel(reference, &req.cancel)?;
            let pulid_ca = identity_stage(&req.cancel, || {
                PulidCa::from_weights(
                    &self.pulid,
                    "pulid_ca",
                    id_embedding,
                    req.id_weight as f64,
                    NUM_DOUBLE_BLOCKS,
                    NUM_SINGLE_BLOCKS,
                )
            })?;
            let (t5_emb, clip_emb) = self.backbone.encode_text_with_memory_and_progress(
                &req.prompt,
                &req.cancel,
                on_progress,
            )?;
            // Active NAG: the raw T5 rows of the negative caption; global conditioning stays positive.
            let negative_t5 = nag
                .map(|config| {
                    self.backbone
                        .encode_text_with_memory_and_progress(
                            &config.negative_prompt,
                            &req.cancel,
                            on_progress,
                        )
                        .map(|(t5, _)| t5)
                })
                .transpose()?;
            let pid_decoder = self.pid_decoder_for(req)?;
            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            )?;
            Ok::<_, CandleError>((pulid_ca, t5_emb, clip_emb, negative_t5, pid_decoder))
        })?;
        let heavy = self.backbone.load_heavy(&req.cancel)?;

        // candle's get_noise geometry: latent is /8 of a multiple-of-16 request.
        let lat_h = (req.height as usize).div_ceil(16) * 2;
        let lat_w = (req.width as usize).div_ceil(16) * 2;
        let images = run.images_with_denoise_phases(
            on_progress,
            |seed| {
                let n = LATENT_CHANNELS * lat_h * lat_w;
                let mut rng = StdRng::seed_from_u64(seed);
                let noise = candle_gen::seeded_normal_vec(&mut rng, n);
                Ok::<_, CandleError>(
                    Tensor::from_vec(noise, (1, LATENT_CHANNELS, lat_h, lat_w), &Device::Cpu)?
                        .to_device(&self.device)?
                        .to_dtype(self.dtype)?,
                )
            },
            |seed, noise, on_progress| {
                run.begin_denoise_phase(0)?;
                let state = State::new(&t5_emb, &clip_emb, &noise)?;
                if state.img.dim(1)? != plan.packed_tokens() {
                    return Err(CandleError::Msg(
                        "PuLID packed geometry changed after planning".into(),
                    ));
                }
                let preview = crate::preview::hook(&req.preview, req.width, req.height);
                self.denoise(
                    &state,
                    plan,
                    run,
                    &pulid_ca,
                    heavy.as_ref(),
                    pag.as_ref(),
                    nag.zip(negative_t5.as_ref()),
                    seed,
                    &preview,
                    &req.cancel,
                    on_progress,
                )
            },
            |_, latents, on_progress| {
                on_progress(Progress::Decoding);
                self.backbone.decode_with_memory(
                    heavy.as_ref(),
                    &latents,
                    req.height as usize,
                    req.width as usize,
                    pid_decoder.as_ref(),
                    &req.cancel,
                )
            },
        )?;
        images
            .into_iter()
            .next()
            .ok_or_else(|| CandleError::Msg("PuLID plan produced no image".into()))
    }

    /// The flow-match denoise with the PuLID CA injector, routed through the unified curated
    /// sampler/scheduler driver (epic 7114, sc-7297). The `scheduler` axis re-strides FLUX's native
    /// `get_schedule(..)` over the dev time-shift `mu`; the `sampler` axis picks the integrator. The
    /// forked [`IpFlux::forward_injected`] (`Some(injector)`) is the model forward, and the PuLID CA
    /// identity injection stays INSIDE the `predict` closure so a multi-eval solver (heun / dpmpp) re-runs
    /// the whole step. The DEFAULT (`sampler`/`scheduler` unset ⇒ euler over the native schedule) is the
    /// N1 path for the legacy inline flow-match Euler loop `img += pred·(σ_{i+1} − σ_i)`. FLUX feeds the
    /// raw timestep (`Sigma` convention: `t == σ`); guidance is a per-batch tensor the dev DiT embeds.
    /// Cancellation + progress are owned by the driver.
    #[allow(clippy::too_many_arguments)]
    fn denoise(
        &self,
        state: &State,
        render_plan: &RenderPlan,
        run: &RenderRun<'_, '_>,
        injector: &PulidCa,
        heavy: Option<&FluxRefHeavy>,
        pag: Option<&candle_gen::gen_core::PagResolved>,
        nag: Option<(&candle_gen::gen_core::NagConfig, &Tensor)>,
        seed: u64,
        preview: &PreviewHook<'_>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Tensor> {
        candle_gen::execution::policy(
            "pulid.pag",
            serde_json::to_value(pag).unwrap_or(serde_json::Value::Null),
        );
        let canonical_solver =
            candle_gen::gen_core::sampling::canonical_solver_or_euler(Some(render_plan.sampler()));
        let total_steps = render_plan.denoise_sigmas().len().saturating_sub(1);
        let mut eval_idx = 0usize;
        let b_sz = state.img.dim(0)?;
        let guidance_t = Tensor::full(render_plan.guidance(), b_sz, &self.device)?;
        let nag = nag
            .map(|(config, negative)| {
                self.backbone
                    .bind_nag(heavy, &state.img_ids, &state.txt_ids, negative, config)
            })
            .transpose()?;
        candle_gen::run_flow_sampler_spans(
            Some(render_plan.sampler()),
            TimestepConvention::Sigma,
            render_plan.denoise_sigmas(),
            &render_plan.denoise_spans(),
            Some(run),
            true,
            state.img.clone(),
            seed,
            cancel,
            on_progress,
            Some(preview),
            |img, t| -> Result<Tensor> {
                // The backbone dispatches to the loaded tier's DiT (BFL `IpFlux` or packed
                // `PackedFluxDit`) `forward_injected`; the PuLID CA identity injection lives inside this
                // closure so a multi-eval solver re-runs the whole step.
                let current_eval = eval_idx;
                eval_idx += 1;
                let step_idx = candle_gen::gen_core::sampling::step_index_for_eval(
                    canonical_solver,
                    current_eval,
                    total_steps,
                );
                let step_pag = pag.map_or(0.0, |p| p.step_scale(step_idx, total_steps));
                let t_vec = Tensor::full(t, b_sz, &self.device)?;
                let pos = self.backbone.forward_injected_with_memory_pag(
                    heavy,
                    img,
                    &state.img_ids,
                    &state.txt,
                    &state.txt_ids,
                    &t_vec,
                    &state.vec,
                    Some(&guidance_t),
                    Some(injector as &dyn DitImageInjector),
                    cancel,
                    None,
                    nag.as_ref(),
                )?;
                if step_pag > 0.0 {
                    let layers = pag.map_or(&[][..], |p| p.step_layers(step_idx, total_steps));
                    let pert = self.backbone.forward_injected_with_memory_pag(
                        heavy,
                        img,
                        &state.img_ids,
                        &state.txt,
                        &state.txt_ids,
                        &t_vec,
                        &state.vec,
                        Some(&guidance_t),
                        Some(injector as &dyn DitImageInjector),
                        cancel,
                        Some(layers),
                        None,
                    )?;
                    candle_gen_flux::apply_pag_blend(&pos, &pert, step_pag)
                } else {
                    Ok(pos)
                }
            },
        )
    }
}

fn resolve_pulid_pag(
    req: &PulidFluxRequest,
) -> candle_gen::gen_core::Result<Option<candle_gen::gen_core::PagResolved>> {
    let descriptor = plan_descriptor();
    let mut pag_req = GenerationRequest::default();
    pag_req.features.pag = req.pag.clone();
    descriptor.capabilities.resolve_pag(descriptor.id, &pag_req)
}

/// The guidance features of a PuLID request, as its typed request carries them.
fn guidance_request(req: &PulidFluxRequest) -> GenerationRequest {
    let mut typed = GenerationRequest {
        guidance: Some(req.guidance),
        ..Default::default()
    };
    typed.features.pag = req.pag.clone();
    typed.features.nag = req.nag.clone();
    typed
}

/// Active NAG of a PuLID request, refused with active PAG like on the base route.
fn resolve_pulid_nag(
    req: &PulidFluxRequest,
) -> candle_gen::gen_core::Result<Option<&candle_gen::gen_core::NagConfig>> {
    plan_descriptor()
        .capabilities
        .resolve_nag(&guidance_request(req))?;
    Ok(req.nag.as_ref().filter(|nag| nag.is_active()))
}

fn resolve_pulid_reports(
    req: &PulidFluxRequest,
    plan: &RenderPlan,
) -> candle_gen::gen_core::Result<(
    Option<candle_gen::gen_core::PagExecutionReport>,
    Option<candle_gen::gen_core::NagExecutionReport>,
)> {
    let total_steps = u32::try_from(plan.denoise_sigmas().len().saturating_sub(1))
        .map_err(|_| candle_gen::gen_core::Error::Unsupported("step count overflow".into()))?;
    let pag = resolve_pulid_pag(req)?.map(|pag| pag.execution_report(total_steps));
    let nag = plan_descriptor()
        .capabilities
        .resolve_nag(&guidance_request(req))?
        .map(|nag| nag.execution_report(total_steps));
    Ok((pag, nag))
}

fn validate_request_geometry(
    geometry: &candle_gen::gen_core::MemoryGeometry,
    has_reference: bool,
    use_pid: bool,
    req: &PulidFluxRequest,
) -> Result<()> {
    if geometry.width != req.width
        || geometry.height != req.height
        || geometry.batch != 1
        || geometry.frames != 1
        || geometry.reference_count != 1
        || has_reference != (geometry.reference_count > 0)
        || use_pid != req.use_pid
    {
        return Err(CandleError::Msg(
            "pulid_flux: request route or geometry changed after memory admission".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    /// The identity embedding, the text encode and the PiD decoder mint (which runs the Gemma
    /// caption encode) all happen inside `run.encode`, which synchronizes before Conditioning
    /// closes; nothing learned runs between Conditioning and the first denoise phase. Pinned
    /// against the shipped source; nothing executes.
    #[test]
    fn pulid_conditioning_work_stays_inside_the_conditioning_phase() {
        let source = include_str!("pulid_flux.rs");
        let shipped = source.split("#[cfg(test)]\nmod tests").next().unwrap();
        let render = &shipped[shipped
            .find("let (pulid_ca, t5_emb, clip_emb, negative_t5, pid_decoder) = run.encode(|| {")
            .unwrap()..];
        let end = "Ok::<_, CandleError>((pulid_ca, t5_emb, clip_emb, negative_t5, pid_decoder))";
        let closure = &render[..render.find(end).unwrap()];
        let identity = closure
            .find("self.compute_id_embedding_with_cancel(")
            .unwrap();
        let text = closure
            .find("encode_text_with_memory_and_progress(")
            .unwrap();
        let pid = closure.find("self.pid_decoder_for(req)?").unwrap();
        let sync = closure.find("ExecPolicy::synchronize(").unwrap();
        assert!(identity < sync && text < sync && pid < sync);
        let between = &render
            [render.find(end).unwrap()..render.find("run.images_with_denoise_phases(").unwrap()];
        assert!(
            !between.contains("pid_decoder_for("),
            "PiD mint escaped Conditioning"
        );
        assert_eq!(shipped.matches("self.pid_decoder_for(req)").count(), 1);
    }

    use super::*;

    #[derive(Default)]
    struct PhaseTrace(Vec<(bool, candle_gen::gen_core::MemoryPhase)>);

    impl candle_gen::gen_core::PhaseObserver for PhaseTrace {
        fn on_enter_phase(
            &mut self,
            phase: candle_gen::gen_core::MemoryPhase,
            identity: &candle_gen::gen_core::render::RenderPhaseIdentity,
        ) -> candle_gen::gen_core::Result<()> {
            assert_eq!((identity.pass, identity.phase), (0, 0));
            assert_eq!(
                (
                    identity.geometry.batch,
                    identity.geometry.frames,
                    identity.geometry.reference_count
                ),
                (1, 1, 1)
            );
            self.0.push((true, phase));
            Ok(())
        }
        fn on_leave_phase(
            &mut self,
            phase: candle_gen::gen_core::MemoryPhase,
        ) -> candle_gen::gen_core::Result<()> {
            self.0.push((false, phase));
            Ok(())
        }
    }

    #[test]
    #[allow(clippy::drop_non_drop)]
    fn pulid_plan_binds_face_identity_and_pid_before_weights() {
        let paths = PulidFluxPaths {
            flux_base: "/missing/flux-dev".into(),
            pulid_weights: "/missing/pulid".into(),
            eva_weights: "/missing/eva".into(),
            face_dir: "/missing/face".into(),
            adapters: Vec::new(),
        };
        let spec = pulid_load_spec(&paths);
        let req = PulidFluxRequest {
            prompt: "a portrait".into(),
            width: 512,
            height: 512,
            steps: 4,
            seed: 17,
            ..Default::default()
        };
        let mut reference = Image {
            width: 16,
            height: 16,
            pixels: vec![5; 16 * 16 * 3],
        };
        let plan = compile_pulid_plan(&paths, &spec, &req, &reference).unwrap();
        let large = PulidFluxRequest {
            width: 2304,
            height: 1024,
            ..req.clone()
        };
        compile_pulid_plan(&paths, &spec, &large, &reference).unwrap();
        assert_eq!(plan.base_seed(), 17);
        for name in ["flow_match", "flow_match_euler"] {
            let mut alias = req.clone();
            alias.sampler = Some(name.into());
            assert_eq!(
                compile_pulid_plan(&paths, &spec, &alias, &reference)
                    .unwrap()
                    .sampler(),
                name
            );
        }
        for name in ["native", "flow_match", "flow_match_euler"] {
            let mut alias = req.clone();
            alias.scheduler = Some(name.into());
            assert_eq!(
                compile_pulid_plan(&paths, &spec, &alias, &reference)
                    .unwrap()
                    .denoise_sigmas(),
                plan.denoise_sigmas()
            );
        }
        for (sampler, scheduler) in [(Some("unknown"), None), (None, Some("unknown"))] {
            let mut invalid = req.clone();
            invalid.sampler = sampler.map(str::to_owned);
            invalid.scheduler = scheduler.map(str::to_owned);
            assert!(compile_pulid_plan(&paths, &spec, &invalid, &reference).is_err());
        }
        let mut trace = PhaseTrace::default();
        let run = RenderRun::with_phase_observer(&plan, &req.cancel, Some(&mut trace));
        run.encode(|| Ok::<_, candle_gen::gen_core::Error>(()))
            .unwrap();
        run.images_with_denoise_phases(
            &mut |_| {},
            |_| Ok::<_, candle_gen::gen_core::Error>(()),
            |_, _, _| {
                run.begin_denoise_phase(0)?;
                run.end_denoise_phase(0)?;
                Ok::<_, candle_gen::gen_core::Error>(())
            },
            |_, _, _| Ok::<_, candle_gen::gen_core::Error>(()),
        )
        .unwrap();
        drop(run);
        use candle_gen::gen_core::MemoryPhase;
        assert_eq!(
            trace.0,
            vec![
                (true, MemoryPhase::Conditioning),
                (false, MemoryPhase::Conditioning),
                (true, MemoryPhase::Denoise),
                (false, MemoryPhase::Denoise),
                (true, MemoryPhase::Decode),
                (false, MemoryPhase::Decode),
            ]
        );
        reference.pixels[0] ^= 1;
        assert!(plan
            .check_request(
                &plan_descriptor(),
                &typed_pulid_request(&req, &reference).unwrap()
            )
            .is_err());
        let mut changed = spec.clone();
        changed.identity.as_mut().unwrap().eva = Some(WeightsSource::File("/other/eva".into()));
        assert!(plan
            .check_load(&RenderLoadBinding::from_spec(&changed))
            .is_err());
        let pid_req = PulidFluxRequest {
            use_pid: true,
            ..req.clone()
        };
        assert!(compile_pulid_plan(&paths, &spec, &pid_req, &reference).is_err());
        let mut missing_overlay = spec.clone();
        missing_overlay.identity = None;
        assert!(compile_pulid_plan(&paths, &missing_overlay, &req, &reference).is_err());
        let mut invalid = req.clone();
        invalid.steps = 0;
        assert!(compile_pulid_plan(&paths, &spec, &invalid, &reference).is_err());
        invalid.steps = req.steps;
        invalid.width = 513;
        assert!(compile_pulid_plan(&paths, &spec, &invalid, &reference).is_err());
    }

    /// `steps == 0` and a non-multiple-of-16 size are fast typed errors (never a decoded pure-noise
    /// "success"); the defaults pass (sc-11182, F-102).
    #[test]
    fn reject_below_floor_floors_steps_and_size() {
        let base = PulidFluxRequest::default();

        let zero_steps = PulidFluxRequest {
            steps: 0,
            ..base.clone()
        };
        let err = reject_below_floor(&zero_steps).unwrap_err();
        assert!(err.to_string().contains("steps must be >= 1"), "{err}");

        let bad_size = PulidFluxRequest {
            height: 1000, // not a multiple of 16
            ..base.clone()
        };
        let err = reject_below_floor(&bad_size).unwrap_err();
        assert!(err.to_string().contains("multiples of 16"), "{err}");

        assert!(reject_below_floor(&base).is_ok());

        // sc-12612: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties every advertised PuLID-FLUX
        // bucket to. Pin the value and mutation-check that a size which is a multiple of 8 (the VAE
        // scale) but not SIZE_MULTIPLE (16) is still rejected with the stride error, and on-stride passes.
        assert_eq!(SIZE_MULTIPLE, 16);
        let off_stride = reject_below_floor(&PulidFluxRequest {
            width: 1000, // 125×8 — a multiple of 8 but not SIZE_MULTIPLE
            ..base.clone()
        })
        .unwrap_err()
        .to_string();
        assert!(
            off_stride.contains("multiples of 16"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(reject_below_floor(&PulidFluxRequest {
            width: 1024, // 64×16 — on-stride
            ..base.clone()
        })
        .is_ok());
    }

    /// The request defaults match the PuLID-FLUX dev knobs (1024², 25 steps, guidance 4.0, id 1.0).
    #[test]
    fn request_defaults() {
        let r = PulidFluxRequest::default();
        assert_eq!((r.width, r.height), (1024, 1024));
        assert_eq!(r.steps, 25);
        assert_eq!(r.guidance, DEFAULT_GUIDANCE);
        assert_eq!(r.id_weight, DEFAULT_ID_WEIGHT);
        assert!(!r.cancel.is_cancelled());
    }

    /// F-108: a request canceled before identity preparation starts returns the shared cancellation
    /// error without invoking the first identity stage.
    #[test]
    fn identity_stage_pre_cancelled_skips_work() {
        let cancel = CancelFlag::new();
        cancel.cancel();
        let mut calls = 0;
        let result = identity_stage(&cancel, || {
            calls += 1;
            Ok(())
        });

        assert!(matches!(result, Err(CandleError::Canceled)));
        assert_eq!(calls, 0);
    }

    /// F-108: cancellation observed after an identity operation prevents every later identity or
    /// generation stage from starting, and preserves the shared `CandleError::Canceled` result.
    #[test]
    fn identity_stage_cancellation_checkpoint_stops_before_next_stage() {
        let cancel = CancelFlag::new();
        let mut first_calls = 0;
        let mut next_calls = 0;
        let result: Result<()> = (|| {
            identity_stage(&cancel, || {
                first_calls += 1;
                cancel.cancel();
                Ok(())
            })?;
            identity_stage(&cancel, || {
                next_calls += 1;
                Ok(())
            })
        })();

        assert!(matches!(result, Err(CandleError::Canceled)));
        assert_eq!(first_calls, 1);
        assert_eq!(
            next_calls, 0,
            "generation setup must not follow a canceled identity stage"
        );
    }

    #[test]
    fn admitted_generation_geometry_rejects_zero_or_multi_image_batches() {
        let req = PulidFluxRequest::default();
        let mut geometry = candle_gen::gen_core::MemoryGeometry {
            width: req.width,
            height: req.height,
            batch: 1,
            frames: 1,
            reference_count: 1,
        };

        assert!(validate_request_geometry(&geometry, true, false, &req).is_ok());
        for batch in [0, 2] {
            geometry.batch = batch;
            let error = validate_request_geometry(&geometry, true, false, &req).unwrap_err();
            assert!(error.to_string().contains("geometry changed"), "{error}");
        }
    }

    /// `l2_normalize_rows` returns unit-norm rows (and the FLUX block counts the schedule is built over
    /// are the canonical 19 / 38).
    #[test]
    fn l2_normalize_and_block_counts() {
        let dev = Device::Cpu;
        let x = Tensor::from_vec(vec![3f32, 4.0, 0.0, 0.0], (2, 2), &dev).unwrap();
        let n = l2_normalize_rows(&x).unwrap();
        let rows = n.to_vec2::<f32>().unwrap();
        assert!((rows[0][0] - 0.6).abs() < 1e-5 && (rows[0][1] - 0.8).abs() < 1e-5);
        // Second row is all-zero → stays zero (epsilon-clamped, no NaN).
        assert!(rows[1].iter().all(|&v| v == 0.0));
        assert_eq!((NUM_DOUBLE_BLOCKS, NUM_SINGLE_BLOCKS), (19, 38));
    }

    /// The shared `candle-gen-flux` `flow_mu`/shift constants (sc-11249 / F-140) reproduce the deleted
    /// PuLID-local copy bit-for-bit: `BASE_SHIFT`/`MAX_SHIFT` are the dev endpoints and
    /// `flow_mu(Variant::Dev, ..)` equals the old inlined linear map at every seq_len.
    #[test]
    fn shared_flow_mu_matches_deleted_pulid_copy() {
        assert_eq!((BASE_SHIFT, MAX_SHIFT), (0.5, 1.15));
        // The exact formula the PuLID copy used before the dedup.
        let old = |seq_len: usize| -> f32 {
            let m = (MAX_SHIFT - BASE_SHIFT) / (4096.0 - 256.0);
            let b = BASE_SHIFT - m * 256.0;
            (m * seq_len as f64 + b) as f32
        };
        for &seq_len in &[256usize, 512, 1024, 4096, 4224] {
            assert_eq!(
                flow_mu(Variant::Dev, seq_len),
                old(seq_len),
                "seq_len={seq_len}"
            );
        }
        // Endpoints land on the shift constants (m·256+b = BASE_SHIFT, m·4096+b = MAX_SHIFT).
        assert!((flow_mu(Variant::Dev, 256) as f64 - BASE_SHIFT).abs() < 1e-6);
        assert!((flow_mu(Variant::Dev, 4096) as f64 - MAX_SHIFT).abs() < 1e-6);
    }
}
