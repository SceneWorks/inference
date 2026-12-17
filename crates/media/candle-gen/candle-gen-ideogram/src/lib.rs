//! # candle-gen-ideogram
//!
//! The **Ideogram 4** provider crate for [`candle-gen`](candle_gen) — the candle (Windows/CUDA)
//! sibling of `mlx-gen-ideogram`. Registers two engine ids:
//!
//! * **`ideogram_4`** — the quality variant: a 9.3B single-stream flow-matching DiT with **asymmetric
//!   two-DiT CFG** (a conditional + an unconditional transformer) + a Qwen3-VL-8B text encoder.
//!   `V4_QUALITY_48` default (48 steps, guidance 7.0).
//! * **`ideogram_4_turbo`** — the same base + the bundled ostris **TurboTime LoRA** installed at load
//!   (single DiT, CFG-free, ~8 steps; guidance inert).
//!
//! **Reuse:** Ideogram's VAE is the FLUX.2 `AutoencoderKLFlux2`, reused verbatim from
//! [`candle_gen_flux2`] (`Flux2Vae`), exactly as the MLX provider reuses `mlx-gen-flux2`. The Qwen3-VL
//! text path ([`text_encoder`]) is adapted from flux2's Qwen3 encoder (θ=5e6, 13 interleaved
//! captured states). The single-stream DiT + the denoise pipeline are ported here.
//!
//! **Status:** both `ideogram_4` (quality, asymmetric two-DiT CFG) and `ideogram_4_turbo` (CFG-free
//! single DiT + the bundled TurboTime LoRA merged at load, [`adapters`]) are wired end-to-end —
//! Qwen3-VL text encode → single-stream DiT → VAE decode — for **T2I** (sc-6596) and **edit**
//! (sc-6598: img2img/Remix `Reference` + mask inpaint `Mask`, via the FLUX.2 VAE encoder). `backend =
//! "candle"`, `mac_only = false`.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod adapters;
mod adapters_dev;
pub mod config;
pub mod loader;
mod memory_strategy;
pub mod pipeline;
pub mod preview;
pub mod quant;
pub mod scheduler;
pub mod text_encoder;
pub mod training;
pub mod transformer;
pub mod weight_plan;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device};
use candle_gen::gen_core::{
    self, AdapterSpec, Conditioning, ConditioningKind, GenerationOutput, GenerationRequest,
    Generator, LoadSpec, Modality, ModelDescriptor, PidWeights, Progress, Quant, WeightsSource,
};
use gen_core_family::ideogram_4_6::magic_prompt::{
    plan_prompt, resolve_prompt, MagicPromptAssets, MagicPromptStage, PromptPlan, MAX_NEW_TOKENS,
};

pub use adapters::TurboLoraReport;
/// Re-export the pinned width/height stride at the crate root so SceneWorks can tie each advertised
/// Ideogram image bucket to `candle_gen_ideogram::SIZE_MULTIPLE` (sc-12612) instead of a hand-copied
/// literal.
pub use config::{MODEL_ID_DEV, SIZE_MULTIPLE};
pub use memory_strategy::dev_weights::{CONVROT_SNAPSHOT, FP8_SNAPSHOT, NF4_SNAPSHOT};
pub use memory_strategy::prompt_token_count;
pub use pipeline::{IdeogramEulerDriver, IdeogramVelocityForward};

pub(crate) fn observe_component_precision(component: &str, device: &Device, dtype: DType) {
    candle_gen::execution::runtime(device, dtype);
    candle_gen::execution::policy(
        "ideogram/component_precision",
        serde_json::json!({
            "component": component,
            "device": format!("{:?}", device.location()),
            "compute_dtype": format!("{dtype:?}"),
        }),
    );
}

/// Release a component only after the backend fence succeeds. On a failed fence the allocation is
/// intentionally retained because queued device work may still reference it.
pub(crate) fn synchronized_release<T, E>(
    component: T,
    synchronize: impl FnOnce() -> Result<(), E>,
) -> Result<(), E> {
    match synchronize() {
        Ok(()) => {
            drop(component);
            Ok(())
        }
        Err(error) => {
            std::mem::forget(component);
            Err(error)
        }
    }
}

use config::{MODEL_ID, MODEL_ID_TURBO, RES_MAX, RES_MIN};
use gen_core_family::ideogram_4_6::{plan_request, Plan as DevPlan};
use gen_core_tokenizer::TextTokenizer;
use pipeline::Components;

/// A lazily-loaded Ideogram 4 generator. `turbo` selects the CFG-free single-DiT + TurboTime LoRA
/// path; otherwise the asymmetric two-DiT quality path. Components are loaded on the first
/// `generate` and cached.
pub struct Ideogram4Generator {
    descriptor: ModelDescriptor,
    root: PathBuf,
    turbo: bool,
    device: Device,
    /// The `LoadSpec::pid` component captured at load (epic 7840 / sc-7853), threaded into the lazy
    /// component build so the PiD engine loads once alongside the base model. `None` when not opted in.
    pid_spec: Option<PidWeights>,
    adapters: Vec<AdapterSpec>,
    components: Mutex<Option<Arc<Components>>>,
    dev_tokenizer: Option<TextTokenizer>,
    dev_components: Mutex<Option<Arc<pipeline::dev::DevComponents>>>,
    lifecycle: Mutex<()>,
    memory_contract: gen_core::MemoryProviderContract,
    load_receipt: Option<memory_strategy::IdeogramLoadReceipt>,
    memory_admission: memory_strategy::AdmissionRegistry,
}

impl Ideogram4Generator {
    fn components(&self) -> gen_core::Result<Arc<Components>> {
        candle_gen::cached(&self.components, || {
            let components = if self.turbo {
                pipeline::load_components_turbo(
                    &self.root,
                    &self.device,
                    self.pid_spec.as_ref(),
                    &self.adapters,
                )?
            } else {
                pipeline::load_components(
                    &self.root,
                    &self.device,
                    self.pid_spec.as_ref(),
                    &self.adapters,
                )?
            };
            Ok(Arc::new(components))
        })
    }
}

impl Generator for Ideogram4Generator {
    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_with(self, req, on_progress, || {
            candle_gen::execution::unobserved_adapters(
                self.adapters.len(),
                "candle-gen-ideogram/src/lib.rs",
            );
        })
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        nag_workspace_bytes(&self.descriptor, req)
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory_contract)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        if let Some(receipt) = &self.load_receipt {
            if let Err(error) = receipt.ensure_unchanged() {
                self.memory_admission.clear_approval();
                return gen_core::MemorySafetyDecision::rejected(error);
            }
        }
        match memory_strategy::safety_check(
            &self.memory_contract,
            context,
            self.load_receipt
                .as_ref()
                .map(|receipt| receipt.route.tier)
                .unwrap_or_else(
                    || match self.root.file_name().and_then(|name| name.to_str()) {
                        Some("q4") => Some(Quant::Q4),
                        Some("q8") => Some(Quant::Q8),
                        _ => None,
                    },
                ),
        ) {
            gen_core::MemorySafetyDecision::Accept => {
                gen_core::MemorySafetyDecision::from_validation(
                    self.memory_admission.approve(context),
                )
            }
            reject => {
                self.memory_admission.clear_approval();
                reject
            }
        }
    }

    fn prepare_memory_execution(
        &self,
        request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        if let Some(receipt) = &self.load_receipt {
            receipt.ensure_unchanged()?;
        }
        let tier = self
            .load_receipt
            .as_ref()
            .map(|receipt| receipt.route.tier)
            .unwrap_or_else(
                || match self.root.file_name().and_then(|name| name.to_str()) {
                    Some("q4") => Some(Quant::Q4),
                    Some("q8") => Some(Quant::Q8),
                    _ => None,
                },
            );
        memory_strategy::validate_context(
            self.descriptor.id,
            &self.memory_contract,
            context,
            tier,
        )?;
        let dev_output_size = if self.descriptor.id == MODEL_ID_DEV {
            Some(plan_request(request)?.output_size)
        } else {
            None
        };
        let execution = memory_strategy::prepare_bound_execution(
            self.descriptor.id,
            self.device.clone(),
            &self.memory_contract,
            context,
            self.memory_admission.clone(),
        )?;
        Ok(execution.map(|handle| {
            if let Some(output_size) = dev_output_size {
                handle.with_request_size((request.width, request.height), output_size)
            } else {
                handle
            }
        }))
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        if self.descriptor.id == MODEL_ID_DEV {
            return self.validate_dev_request(req).map(|_| ());
        }
        self.descriptor
            .capabilities
            .validate_request(self.descriptor.id, req)?;
        if req.prompt.is_empty() {
            return Err(gen_core::Error::Msg(format!(
                "{}: prompt must not be empty",
                self.descriptor.id
            )));
        }
        if req.steps == Some(0) {
            return Err(gen_core::Error::Msg(format!(
                "{}: steps must be >= 1",
                self.descriptor.id
            )));
        }
        if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
            return Err(gen_core::Error::Msg(format!(
                "{}: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
                self.descriptor.id, req.width, req.height
            )));
        }
        // Edit: an inpaint `Mask` is meaningless without a source `Reference` to keep/blend against
        // (the capability floor admits both kinds individually; this enforces the pairing). Multiple
        // references / masks are caught in `resolve_edit` at generate time.
        let has_ref = req
            .conditioning
            .iter()
            .any(|c| matches!(c, Conditioning::Reference { .. }));
        let has_mask = req
            .conditioning
            .iter()
            .any(|c| matches!(c, Conditioning::Mask { .. }));
        if has_mask && !has_ref {
            return Err(gen_core::Error::Msg(format!(
                "{}: an inpaint mask requires a reference (source) image",
                self.descriptor.id
            )));
        }
        Ok(())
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
        // NAG receipt (SW-7519) from the route's declared capability.
        if let Some(nag) = self.descriptor.capabilities.resolve_nag(req)? {
            let steps = if self.descriptor.id == MODEL_ID_DEV {
                req.steps
                    .unwrap_or(gen_core_family::ideogram_4_6::DEFAULT_STEPS)
                    as usize
            } else {
                pipeline::executed_steps(req, self.turbo)?
            };
            report.nag = (steps > 0).then(|| nag.execution_report(steps as u32));
        }
        Ok(report)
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
}

/// Active-NAG workspace for one of this crate's routes (SW-7522). Ideogram 4.6 dev renders at the
/// canvas and packed reference rows its own planner resolves, which a 0×0 or reference-bearing
/// request does not state; quality and turbo render the request's own canvas and keep the default.
fn nag_workspace_bytes(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<Option<u64>> {
    if descriptor.id == MODEL_ID_DEV {
        gen_core_family::ideogram_4_6::ideogram_4_6_nag_workspace_bytes(
            &descriptor.capabilities,
            req,
        )
    } else {
        gen_core::nag_request_workspace_bytes(
            &descriptor.capabilities,
            req,
            gen_core::NagRequestShape::of(req),
        )
    }
}

impl Ideogram4Generator {
    fn validate_dev_request<'a>(
        &self,
        req: &'a GenerationRequest,
    ) -> gen_core::Result<(DevPlan<'a>, PromptPlan, Option<Vec<i32>>)> {
        self.descriptor
            .capabilities
            .validate_request(self.descriptor.id, req)?;
        let plan = plan_request(req)?;
        let mode = plan_prompt(req, &plan)?;
        let ids = if mode.needs_magic() {
            None
        } else {
            Some(self.tokenize_dev_prompt(&plan, &req.prompt)?)
        };
        Ok((plan, mode, ids))
    }

    fn tokenize_dev_prompt(&self, plan: &DevPlan<'_>, prompt: &str) -> gen_core::Result<Vec<i32>> {
        let tokenizer = self.dev_tokenizer.as_ref().ok_or_else(|| {
            gen_core::Error::Msg("Ideogram 4.6 Dev tokenizer was not loaded".into())
        })?;
        Ok(pipeline::dev::tokenize_dev(
            tokenizer,
            prompt,
            !plan.references.is_empty(),
        )?)
    }

    fn resolve_dev_prompt(
        &self,
        req: &GenerationRequest,
        plan: &DevPlan<'_>,
        mode: PromptPlan,
        ids: Option<Vec<i32>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<Vec<i32>> {
        let magic_pins = if mode.needs_magic() {
            let source = LoadSpec::new(WeightsSource::Dir(self.root.clone()));
            gen_core_family::ideogram_4_6::artifacts::bind_magic_prompt_files(&source, &self.root)?
        } else {
            Vec::new()
        };
        let assets = mode
            .needs_magic()
            .then(|| MagicPromptAssets::load(&self.root))
            .transpose()?;
        let mut runtime = None;
        let mut tokens = 0;
        let turns = if mode == PromptPlan::TextToImage {
            2
        } else {
            1
        };
        if assets.is_some() {
            // The adapted generator uses its own weights and head. Avoid retaining a previously
            // warmed DiT and stock encoder across this extra phase.
            self.release_dev_components()?;
        }
        let prompt = resolve_prompt(req, plan, mode, assets.as_ref(), |turn, sampling| {
            let stage = turn.stage;
            let max_tokens = turns * sampling.max_new_tokens;
            if runtime.is_none() {
                on_progress(Progress::Upsampling { tokens, max_tokens });
                req.cancel.check()?;
                let assets = assets.as_ref().ok_or_else(|| {
                    gen_core::Error::Msg(
                        "Ideogram 4.6 Dev Magic Prompt assets were not loaded".into(),
                    )
                })?;
                runtime = Some(pipeline::magic_prompt::Runtime::load(
                    &self.root,
                    assets,
                    !turn.references.is_empty(),
                    &self.device,
                    &req.cancel,
                )?);
            }
            let result = runtime
                .as_ref()
                .expect("Magic Prompt runtime was loaded")
                .generate(turn, sampling, &req.cancel, &mut || {
                    tokens += 1;
                    on_progress(Progress::Upsampling { tokens, max_tokens });
                })?;
            if stage != MagicPromptStage::TextToImageBrief {
                runtime
                    .take()
                    .expect("Magic Prompt runtime was loaded")
                    .release()?;
            }
            Ok(result)
        })?;
        req.cancel.check()?;
        for pin in magic_pins {
            pin.verify_unchanged()?;
        }
        let ids = ids.map_or_else(|| self.tokenize_dev_prompt(plan, &prompt), Ok)?;
        if mode.needs_magic() {
            on_progress(Progress::PromptUpsamplingComplete);
            req.cancel.check()?;
        }
        Ok(ids)
    }

    fn release_dev_components(&self) -> gen_core::Result<()> {
        if let Some(warm) = candle_gen::lock_recover(&self.dev_components).take() {
            synchronized_release(warm, || {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
            })?;
        }
        Ok(())
    }

    fn render_dev(
        &self,
        req: &GenerationRequest,
        plan: &DevPlan<'_>,
        ids: &[i32],
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<Vec<gen_core::Image>> {
        let weights = self
            .load_receipt
            .as_ref()
            .and_then(|receipt| receipt.dev.as_ref())
            .ok_or_else(|| {
                gen_core::Error::Msg("Ideogram 4.6 requires a sealed weight selection".into())
            })?;
        candle_gen::execution::policy("ideogram_4_6_framed_prompt_tokens", ids.len().into());
        let resources = plan.reference_resources();
        candle_gen::execution::policy(
            "ideogram_4_6_geometry",
            serde_json::json!({
                "generation_size": plan.generation_size,
                "output_size": plan.output_size,
                "reference_sizes": plan.references.iter().map(|r| (r.image.width, r.image.height)).collect::<Vec<_>>(),
                "prepared_canvases": resources.as_ref().map(|r| r.prepared_canvases.as_slice()).unwrap_or_default(),
                "conditioning_tokens": resources.as_ref().map_or(0, |r| r.conditioning_tokens),
                "snapback": plan.snapback && plan.references.first().is_some_and(|reference|
                    plan.output_size == (reference.image.width, reference.image.height)),
            }),
        );
        candle_gen::execution::policy(
            "ideogram/weight_artifact",
            serde_json::json!({ "tier": weights.tier.label() }),
        );
        let empty = if req.guidance.is_some_and(|guidance| guidance > 1.0) {
            let tokenizer = self.dev_tokenizer.as_ref().ok_or_else(|| {
                gen_core::Error::Msg("Ideogram 4.6 Dev tokenizer was not loaded".into())
            })?;
            Some(pipeline::dev::tokenize_dev(tokenizer, "", false)?)
        } else {
            None
        };
        // NAG (SW-7519): the negative caption is framed like the prompt, references included.
        let negative = match req
            .negative_conditioning_prompt(false)
            .filter(|_| req.active_nag().is_some())
        {
            Some(negative) => Some(self.tokenize_dev_prompt(plan, negative)?),
            None => None,
        };
        let tokens = pipeline::dev::PromptTokens {
            prompt: ids,
            empty: empty.as_deref(),
            negative: negative.as_deref(),
        };
        let memory = req.memory.unwrap_or_default();
        if memory.stage_residency {
            self.release_dev_components()?;
            return Ok(pipeline::dev::render_staged(
                weights,
                &self.adapters,
                plan,
                tokens,
                req,
                &self.device,
                on_progress,
            )?);
        }
        let components = candle_gen::cached(&self.dev_components, || {
            Ok::<_, candle_gen::CandleError>(Arc::new(pipeline::dev::load_resident(
                weights,
                &self.device,
                &self.adapters,
            )?))
        })?;
        Ok(pipeline::dev::render(
            &components,
            plan,
            tokens,
            req,
            &self.device,
            on_progress,
        )?)
    }

    fn generate_inner(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let dev_request = if self.descriptor.id == MODEL_ID_DEV {
            Some(self.validate_dev_request(req)?)
        } else {
            self.validate(req)?;
            None
        };
        let _lifecycle = candle_gen::lock_recover(&self.lifecycle);
        self.memory_admission.consume_for_generate(req)?;
        if let Some(receipt) = &self.load_receipt {
            receipt.ensure_unchanged()?;
        }
        let memory = req.memory.unwrap_or_default();
        candle_gen::execution::policy("ideogram/lib/memory", format!("{memory:?}").into());
        let images = if let Some((plan, mode, ids)) = dev_request {
            let ids = self.resolve_dev_prompt(req, &plan, mode, ids, on_progress)?;
            let images = self.render_dev(req, &plan, &ids, on_progress)?;
            if let Some(receipt) = &self.load_receipt {
                receipt.ensure_unchanged()?;
            }
            images
        } else if memory.stage_residency {
            if let Some(warm) = candle_gen::lock_recover(&self.components).take() {
                synchronized_release(warm, || {
                    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                        &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                    )
                })
                .map_err(gen_core::Error::from)?;
            }
            pipeline::render_staged(
                &self.root,
                self.turbo,
                self.pid_spec.as_ref(),
                &self.adapters,
                req,
                &self.device,
                on_progress,
            )?
        } else {
            let comps = self.components()?;
            pipeline::render(&comps, req, &self.device, on_progress)?
        };
        Ok(GenerationOutput::Images(images))
    }
}

/// Primary typed route declaration for Candle Ideogram 4 Quality (`SW-6979`, `REG-1`).
pub(crate) fn route_quality() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "ideogram",
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new(
                    "qwen3_vl",
                    Some(config::MAX_TEXT_TOKENS as u32),
                )],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                // Edit (sc-6303/6330 → candle sc-6598): one img2img/inpaint source Reference +
                // optional inpaint Mask. No control/pose/multi-reference. Works in both quality and
                // turbo.
                kinds: vec![ConditioningKind::Reference, ConditioningKind::Mask],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: false,
                modules: vec![],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: vec![],
                schedulers: vec!["flow_match_euler"],
                guidance_methods: vec![],
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_driver(
                gen_core::FamilyDriverSpec::new(pipeline::euler_driver_support(
                    "candle_ideogram_quality",
                ))
                .with_nag(config::nag_capability(config::DEFAULT_GUIDANCE)),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("flux2_ae"),
                output_latent_space: Some(&candle_gen::gen_core::FLUX2_PACKED_LATENT_SPACE),
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: Some(128),
                tiling_law: Some(&candle_gen::gen_core::KL2D_FLUX2_TILING_LAW),
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface {
                components: vec!["pid_decoder"],
                max_temporal_upsample_rounds: 0,
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::ForwardResidual,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "ideogram-candle",
                "transformer",
                gen_core::adapter_routing::families::ideogram_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen3_vl"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["ideogram4_dit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["flux2_ae"],
                        false,
                    ),
                ],
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::ideogram_weight_plan()),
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
            min_size: RES_MIN,
            max_size: RES_MAX,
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
            steps: Some(config::DEFAULT_STEPS),
            guidance: Some(config::DEFAULT_GUIDANCE),
            sampler: None,
            schedule: Some("flow_match_euler"),
            shift: None,
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load)
            .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
            .with_memory_runtime_facts(|provider_id, spec| {
                let receipt = memory_strategy::IdeogramLoadReceipt::capture(provider_id, spec)?;
                Ok(memory_strategy::receipt_runtime_facts(spec, &receipt))
            })
            .with_memory_registration(QUALITY_MEMORY_REGISTRATION)
            .with_memory_execution_registration(QUALITY_MEMORY_EXECUTION),
    }
}

/// Primary typed route declaration for Candle Ideogram 4 Turbo (`SW-6979`, `REG-1`).
pub(crate) fn route_turbo() -> gen_core::RouteRecord {
    let mut route = route_quality();
    route.route_id = MODEL_ID_TURBO;
    route.structure.sampling.supports_guidance = false;
    // CFG-free: its guidance is already off, so NAG needs no guidance setting.
    route.structure.denoiser = gen_core::ModelBinding::family_driver(
        gen_core::FamilyDriverSpec::new(pipeline::euler_driver_support("candle_ideogram_turbo"))
            .with_nag(config::nag_capability(config::NAG_CFG_OFF_GUIDANCE)),
    );
    route.defaults.steps = Some(config::DEFAULT_TURBO_STEPS);
    route.defaults.guidance = None;
    route.bindings = gen_core::RouteBindings::generator(descriptor_turbo, load_turbo)
        .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
        .with_memory_runtime_facts(|provider_id, spec| {
            let receipt = memory_strategy::IdeogramLoadReceipt::capture(provider_id, spec)?;
            Ok(memory_strategy::receipt_runtime_facts(spec, &receipt))
        })
        .with_memory_registration(TURBO_MEMORY_REGISTRATION)
        .with_memory_execution_registration(TURBO_MEMORY_EXECUTION);
    route
}

/// Ideogram 4.6 Dev uses the same native trunk with a separate weight and conditioning contract.
pub(crate) fn route_dev() -> gen_core::RouteRecord {
    let mut route = route_quality();
    route.route_id = MODEL_ID_DEV;
    route.structure.text_encoders.supports_prompt_enhancement = true;
    route.structure.text_encoders.max_enhance_tokens = Some(MAX_NEW_TOKENS);
    route.structure.conditioning.kinds = vec![
        ConditioningKind::Reference,
        ConditioningKind::MultiReference,
    ];
    route.structure.sampling.supports_guidance = false;
    route.structure.supported_family_extensions = vec![gen_core::FamilyExtensionKind::Ideogram46];
    // Dev guidance defaults to 1.0, which is CFG off.
    route.structure.denoiser = gen_core::ModelBinding::family_driver(
        gen_core::FamilyDriverSpec::new(pipeline::euler_driver_support(pipeline::dev::DRIVER_ID))
            .with_nag(config::nag_capability(config::NAG_CFG_OFF_GUIDANCE)),
    );
    route.structure.latent_codec.codec_id = Some("ideogram_4_6_autoencoder");
    // The upstream channel order and statistics are specific to this route.
    route.structure.latent_codec.output_latent_space = None;
    route.structure.upsamplers = Default::default();
    route.structure.residency.lifetime_graph = vec![
        gen_core::ResidencyPhaseNode::new(
            gen_core::ResidencyPhaseKind::PromptEncode,
            ["qwen3_vl"],
            true,
        ),
        gen_core::ResidencyPhaseNode::new(
            gen_core::ResidencyPhaseKind::ConditioningEncode,
            ["ideogram_4_6_reference_encoder"],
            true,
        ),
        gen_core::ResidencyPhaseNode::new(
            gen_core::ResidencyPhaseKind::Denoise,
            ["ideogram_4_6_dit"],
            true,
        ),
        gen_core::ResidencyPhaseNode::new(
            gen_core::ResidencyPhaseKind::Decode,
            ["ideogram_4_6_vae_decoder"],
            false,
        ),
    ];
    route.structure.weight_plan.supported_quants = &[Quant::Q4, Quant::Q8];
    route.structure.weight_plan.plan = Some(crate::weight_plan::ideogram_dev_weight_plan());
    let mut memory = memory_strategy::memory_contract_spec();
    memory.load_rules.validate_supported_quants_from_weight_plan = true;
    memory.load_rules.allow_pid_when_clean_base = false;
    route.structure.memory_contract = Some(memory);
    route.limits.max_size = gen_core_family::ideogram_4_6::MAX_IMAGE_SIDE;
    route.limits.size_floor = gen_core::SizeFloor::ResolvedDownstreamExplicitGrid {
        multiple: SIZE_MULTIPLE,
    };
    route.defaults.steps = Some(gen_core_family::ideogram_4_6::DEFAULT_STEPS);
    route.defaults.guidance = None;
    route.defaults.dimensions = None;
    route.bindings = gen_core::RouteBindings::generator(descriptor_dev, load_dev)
        .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
        .with_memory_runtime_facts(|provider_id, spec| {
            let receipt = memory_strategy::IdeogramLoadReceipt::capture(provider_id, spec)?;
            Ok(memory_strategy::receipt_runtime_facts(spec, &receipt))
        })
        .with_reference_workspace(memory_strategy::reference_workspace_bytes)
        .with_memory_registration(DEV_MEMORY_REGISTRATION)
        .with_memory_execution_registration(DEV_MEMORY_EXECUTION);
    route
}

pub fn descriptor_dev() -> ModelDescriptor {
    route_dev().compute_descriptor()
}

/// Ideogram 4 (quality) descriptor, computed from `route_quality`.
pub fn descriptor() -> ModelDescriptor {
    route_quality().compute_descriptor()
}

/// Ideogram 4 Turbo descriptor, computed from `route_turbo`.
pub fn descriptor_turbo() -> ModelDescriptor {
    route_turbo().compute_descriptor()
}

fn build(
    spec: &LoadSpec,
    descriptor: ModelDescriptor,
    turbo: bool,
) -> gen_core::Result<Box<dyn Generator>> {
    let provider_id = descriptor.id;
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(format!(
                "{} expects a snapshot directory (transformer/ [unconditional_transformer/] \
                 text_encoder/ vae/ tokenizer/), not a single .safetensors file",
                descriptor.id
            )));
        }
    };
    // User LoRA/LoKr stacks are installed with the bundled TurboTime adapter (turbo) or on both CFG
    // DiTs (quality). ControlNet+IP-Adapter overlays remain separate unsupported combinations.
    // img2img/Remix + mask inpaint edit is NOT a LoadSpec overlay —
    // it arrives as per-request `Reference`/`Mask` conditioning (sc-6598), handled in the pipeline, so
    // it is unaffected by these load-time rejects.
    // sc-9607: `spec.quantize` (Q4/Q8) is ACCEPTED and is a no-op. The per-tier turnkey is already
    // MLX-packed; `loader::linear_detect` builds each `QLinear` (shared `AdaptLinear`) with a packed
    // base straight from the packed parts (sc-9412), so the resolved q4/q8 subdir self-describes its
    // tier and no on-the-fly quant
    // pass runs (there is no post-load `.quantize()` to double-quantize). Advertising `supported_quants`
    // lets the worker's A-B tier toggle engage; the requested quant is carried for the recipe only.
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {} does not support ControlNet / IP-Adapter overlays (img2img/mask edit is \
             request-time Reference/Mask conditioning, which is supported)",
            descriptor.id
        )));
    }
    if provider_id == MODEL_ID_DEV {
        adapters_dev::validate_adapters(&spec.adapters)?;
    }
    let device = candle_gen::default_device()?;
    if provider_id == MODEL_ID_DEV {
        memory_strategy::dev_weights::selected_tier(spec)?.validate_device(&device)?;
    }
    let (load_receipt, memory_contract) =
        match memory_strategy::IdeogramLoadReceipt::capture(provider_id, spec) {
            Ok(receipt) => {
                let contract = memory_strategy::contract_from_receipt(provider_id, spec, &receipt);
                (Some(receipt), contract)
            }
            #[cfg(test)]
            Err(_) if !root.exists() => {
                let mut fixture_spec = spec.clone();
                fixture_spec.resolved_route = Some(provider_id.to_owned());
                (
                    None,
                    memory_strategy::uncalibrated_contract(provider_id, &fixture_spec)?,
                )
            }
            Err(error) => return Err(error),
        };
    let dev_tokenizer = (provider_id == MODEL_ID_DEV)
        .then(|| {
            load_receipt
                .as_ref()
                .ok_or_else(|| {
                    gen_core::Error::Msg("Ideogram 4.6 requires a sealed tokenizer".into())
                })?
                .read_dev_tokenizer(|path| pipeline::build_tokenizer_file(path).map_err(Into::into))
        })
        .transpose()?;
    Ok(Box::new(Ideogram4Generator {
        descriptor,
        root,
        turbo,
        device,
        // PiD is an optional aux decoder (epic 7840 / sc-7853): capture the load-spec component (if
        // any) so the lazy component build loads the engine once. Unlike control/IP above, it is not
        // rejected — `None` simply keeps the byte-exact native-VAE path.
        pid_spec: spec.pid.clone(),
        adapters: spec.adapters.clone(),
        components: Mutex::new(None),
        dev_tokenizer,
        dev_components: Mutex::new(None),
        lifecycle: Mutex::new(()),
        memory_contract,
        load_receipt,
        memory_admission: memory_strategy::AdmissionRegistry::new(provider_id),
    }))
}

/// Construct a lazy candle Ideogram 4 (quality) generator. `spec.weights` must be a
/// [`WeightsSource::Dir`] pointing at a candle-readable (bf16) Ideogram 4 snapshot.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    build(spec, descriptor(), false)
}

/// Construct a lazy candle Ideogram 4 **Turbo** generator (CFG-free single DiT + bundled TurboTime
/// LoRA). The snapshot must additionally carry [`config::TURBO_LORA_FILE`].
pub fn load_turbo(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    build(spec, descriptor_turbo(), true)
}

/// Load an exact Ideogram 4.6 Dev artifact selection and its pinned BF16 companion.
pub fn load_dev(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    let mut descriptor = descriptor_dev();
    descriptor.capabilities.supports_guidance = !spec.adapters.is_empty();
    build(spec, descriptor, false)
}

/// Add all Candle Ideogram providers to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(route_quality())
        .register_route(route_turbo())
        .register_route(route_dev())
        .register_trainer(training::TRAINER_REGISTRATION)
}

fn quality_memory_contract(spec: &LoadSpec) -> gen_core::Result<gen_core::MemoryProviderContract> {
    memory_strategy::provider_contract(MODEL_ID, spec)
}

fn turbo_memory_contract(spec: &LoadSpec) -> gen_core::Result<gen_core::MemoryProviderContract> {
    memory_strategy::provider_contract(MODEL_ID_TURBO, spec)
}

const DEV_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID_DEV,
    contract: |spec| memory_strategy::provider_contract(MODEL_ID_DEV, spec),
    safety_check: memory_strategy::registered_safety_check,
};

const DEV_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID_DEV,
        valid_fixtures: memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            memory_strategy::registered_prepare_execution(MODEL_ID_DEV, spec, contract, context)
        },
    };

const QUALITY_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID,
    contract: quality_memory_contract,
    safety_check: memory_strategy::registered_safety_check,
};

const TURBO_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID_TURBO,
    contract: turbo_memory_contract,
    safety_check: memory_strategy::registered_safety_check,
};

const QUALITY_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            memory_strategy::registered_prepare_execution(MODEL_ID, spec, contract, context)
        },
    };

const TURBO_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID_TURBO,
        valid_fixtures: memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            memory_strategy::registered_prepare_execution(MODEL_ID_TURBO, spec, contract, context)
        },
    };

pub fn register_memory_contract_surfaces(
    registry: gen_core::ProviderRegistryBuilder,
) -> gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(QUALITY_MEMORY_REGISTRATION)
        .register_memory_execution(QUALITY_MEMORY_EXECUTION)
        .register_memory_strategy(TURBO_MEMORY_REGISTRATION)
        .register_memory_execution(TURBO_MEMORY_EXECUTION)
        .register_memory_strategy(DEV_MEMORY_REGISTRATION)
        .register_memory_execution(DEV_MEMORY_EXECUTION)
}

/// Build the complete explicit Candle Ideogram provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod sw6979_route_conformance_tests {
    #[test]
    fn sw6979_route_records_pass_tier0_conformance() {
        let registry = super::provider_registry().unwrap();
        assert_eq!(registry.route_records().len(), 3);
        assert!(
            registry.route_conformance_errors().is_empty(),
            "route conformance errors: {:?}",
            registry.route_conformance_errors()
        );
        assert!(
            registry.descriptor_conformance_errors().is_empty(),
            "descriptor conformance errors: {:?}",
            registry.descriptor_conformance_errors()
        );
    }
}

#[cfg(test)]
mod explicit_registry_tests {
    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = super::provider_registry().unwrap();
        let explicit: Vec<String> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();

        assert_eq!(
            explicit,
            ["ideogram_4", "ideogram_4_turbo", "ideogram_4_6_dev"]
        );
    }

    /// The registry-level memory lifecycle seams must be reachable on a build with no CUDA
    /// feature: building the provider catalog is contract-only (no device, no weights), so
    /// `register_providers` publishes the memory-strategy, weights-free contract-fixture and
    /// memory-execution rows on every platform. Gating these behind `cuda` left registry
    /// lifecycle conformance running on no CPU CI configuration at all.
    #[test]
    fn register_providers_publishes_memory_lifecycle_seams_without_cuda() {
        let registry = super::provider_registry().unwrap();

        let strategies: Vec<&str> = registry
            .memory_strategy_registrations()
            .map(|registration| registration.provider_id)
            .collect();
        let executions: Vec<&str> = registry
            .memory_execution_registrations()
            .map(|registration| registration.provider_id)
            .collect();

        assert_eq!(
            strategies,
            ["ideogram_4", "ideogram_4_turbo", "ideogram_4_6_dev"]
        );
        for id in ["ideogram_4", "ideogram_4_turbo", "ideogram_4_6_dev"] {
            assert!(registry
                .route_record(id)
                .is_some_and(|route| route.structure.memory_contract.is_some()));
        }
        assert_eq!(
            executions,
            ["ideogram_4", "ideogram_4_turbo", "ideogram_4_6_dev"]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::Image;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn consumed_component_precision_changes_completed_identity() {
        let report = |dit_dtype| {
            candle_gen::execution::capture_direct(
                &descriptor(),
                &gen_core::CancelFlag::default(),
                || {
                    candle_gen::execution::rng_scheme("precision-fixture");
                    candle_gen::execution::draw("initial_noise", 7, 0);
                    candle_gen::execution::without_schedule("fixture", "single-step", "flow");
                    candle_gen::execution::policy("decoder", serde_json::json!("fixture"));
                    observe_component_precision("text_encoder", &Device::Cpu, DType::F32);
                    observe_component_precision("dit", &Device::Cpu, dit_dtype);
                    observe_component_precision("vae", &Device::Cpu, DType::F32);
                    Ok(GenerationOutput::Images(vec![Image {
                        width: 1,
                        height: 1,
                        pixels: vec![0; 3],
                    }]))
                },
            )
            .unwrap()
            .execution
            .resolved()
            .unwrap()
            .quality_policy
            .clone()
        };
        let bf16 = report(DType::BF16);
        let f32 = report(DType::F32);
        assert_ne!(bf16, f32);
        let gen_core::generator::ExecutionFact::Resolved { value } = bf16 else {
            panic!("completed precision policy must resolve")
        };
        assert_eq!(
            value["operations"]["ideogram/component_precision"][1]["value"]["component"],
            "dit"
        );
        assert_eq!(
            value["operations"]["ideogram/component_precision"][1]["value"]["compute_dtype"],
            "BF16"
        );
        assert_eq!(
            value["operations"]["ideogram/component_precision"][1]["value"]["device"],
            "Cpu"
        );
        assert_eq!(
            value["operations"]["ideogram/component_precision"][0]["value"]["component"],
            "text_encoder"
        );
        assert_eq!(
            value["operations"]["ideogram/component_precision"][2]["value"]["component"],
            "vae"
        );
    }

    struct DropProbe(Arc<AtomicUsize>);

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn synchronized_release_drops_after_success_and_retains_after_failed_fence() {
        let dropped = Arc::new(AtomicUsize::new(0));
        synchronized_release(DropProbe(Arc::clone(&dropped)), || Ok::<_, ()>(())).unwrap();
        assert_eq!(dropped.load(Ordering::SeqCst), 1);

        let error = synchronized_release(DropProbe(Arc::clone(&dropped)), || Err::<(), _>("fence"))
            .expect_err("failed synchronization must surface");
        assert_eq!(error, "fence");
        assert_eq!(
            dropped.load(Ordering::SeqCst),
            1,
            "in-flight storage must be retained rather than dropped"
        );
    }

    #[test]
    fn registers_both_ids_as_candle() {
        for id in [MODEL_ID, MODEL_ID_TURBO] {
            let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
            let g = crate::provider_registry()
                .unwrap()
                .load(id, &spec)
                .unwrap_or_else(|_| panic!("{id} is registered"));
            assert_eq!(g.descriptor().id, id);
            assert_eq!(g.descriptor().family, "ideogram");
            assert_eq!(g.descriptor().backend, "candle");
            assert!(!g.descriptor().capabilities.mac_only);
        }
    }

    #[test]
    fn descriptor_surfaces() {
        let q = descriptor();
        assert!(q.capabilities.supports_guidance);
        assert!(!q.capabilities.supports_negative_prompt);
        // sc-9607: advertises the packed tiers so the worker A-B toggle engages (turbo inherits it).
        assert_eq!(q.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
        assert_eq!(
            descriptor_turbo().capabilities.supported_quants,
            &[Quant::Q4, Quant::Q8]
        );
        // Edit surface (sc-6598): img2img Reference + inpaint Mask.
        assert!(q.capabilities.accepts(ConditioningKind::Reference));
        assert!(q.capabilities.accepts(ConditioningKind::Mask));
        assert!(!q.capabilities.accepts(ConditioningKind::Control));
        let t = descriptor_turbo();
        assert_eq!(t.id, MODEL_ID_TURBO);
        assert!(!t.capabilities.supports_guidance);
        // Turbo shares the edit surface.
        assert!(t.capabilities.accepts(ConditioningKind::Reference));
    }

    #[test]
    fn ideogram_46_has_its_own_registered_request_surface() {
        let registry = provider_registry().unwrap();
        let route = registry.route_record(MODEL_ID_DEV).unwrap();
        let descriptor = route.compute_descriptor();
        assert_eq!(route.defaults.steps, Some(12));
        assert_eq!(route.defaults.dimensions, None);
        assert!(descriptor.capabilities.accepts(ConditioningKind::Reference));
        assert!(descriptor
            .capabilities
            .accepts(ConditioningKind::MultiReference));
        assert!(!descriptor.capabilities.accepts(ConditioningKind::Mask));
        assert!(!descriptor.capabilities.supports_guidance);
        assert!(!descriptor.capabilities.supports_negative_prompt);
        assert!(descriptor
            .capabilities
            .supports_family_extension(gen_core::FamilyExtensionKind::Ideogram46));
        assert!(!descriptor_turbo()
            .capabilities
            .supports_family_extension(gen_core::FamilyExtensionKind::Ideogram46));
    }

    /// NAG (SW-7519) is declared on every text route; validation derives from that declaration.
    #[test]
    fn nag_capability_requires_cfg_off_and_drives_validation() {
        let nag_request = |guidance| GenerationRequest {
            prompt: "a lighthouse at dusk".into(),
            guidance,
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blur".into(),
                    phi: 4.0,
                    tau: 2.5,
                    alpha: 0.25,
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        for (descriptor, default_guidance) in [
            (descriptor(), config::DEFAULT_GUIDANCE),
            (descriptor_turbo(), 1.0),
            (descriptor_dev(), 1.0),
        ] {
            let nag = descriptor
                .capabilities
                .nag
                .expect("Ideogram advertises NAG");
            assert_eq!(nag.default_guidance, default_guidance, "{}", descriptor.id);
            assert_eq!(nag.cfg_off_guidance, config::NAG_CFG_OFF_GUIDANCE);
            assert_eq!(nag.guidance, gen_core::NagGuidance::Cfg);
            let workspace = nag.workspace.expect("NAG workspace");
            assert!(workspace.is_valid());
            assert_eq!(workspace, config::NAG_WORKSPACE);
        }
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let registry = crate::provider_registry().unwrap();
        let quality = registry.load(MODEL_ID, &spec).unwrap();
        // Quality's asymmetric CFG defaults to 7.0: NAG needs it explicitly off.
        assert!(quality.validate(&nag_request(Some(1.0))).is_ok());
        assert!(quality.validate(&nag_request(None)).is_err());
        assert!(quality.validate(&nag_request(Some(7.0))).is_err());
        let turbo = registry.load(MODEL_ID_TURBO, &spec).unwrap();
        assert!(turbo.validate(&nag_request(None)).is_ok());
        assert!(descriptor_dev()
            .capabilities
            .validate_request(MODEL_ID_DEV, &nag_request(None))
            .is_ok());
    }

    /// SW-7522: only the dev route prices NAG at its planner's geometry; quality and turbo render
    /// the request's own canvas and keep the trait default.
    #[test]
    fn nag_workspace_prices_dev_geometry_and_keeps_the_default_elsewhere() {
        let nag_request = |width, height, guidance| {
            let mut req = GenerationRequest {
                prompt: "a lighthouse at dusk".into(),
                width,
                height,
                guidance,
                conditioning: vec![Conditioning::Reference {
                    image: Image {
                        width: 1000,
                        height: 700,
                        pixels: vec![9; 1000 * 700 * 3],
                    },
                    strength: None,
                }],
                ..Default::default()
            };
            req.features.nag = Some(gen_core::NagConfig {
                negative_prompt: "blur".into(),
                ..Default::default()
            });
            req
        };
        let default = |descriptor: &ModelDescriptor, req: &GenerationRequest| {
            gen_core::nag_request_workspace_bytes(
                &descriptor.capabilities,
                req,
                gen_core::NagRequestShape::of(req),
            )
            .unwrap()
        };

        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let registry = crate::provider_registry().unwrap();
        for (id, guidance) in [(MODEL_ID, Some(1.0)), (MODEL_ID_TURBO, None)] {
            let generator = registry.load(id, &spec).unwrap();
            let req = nag_request(1024, 768, guidance);
            let price = generator.request_nag_workspace_bytes(&req).unwrap();
            assert!(price.is_some(), "{id} prices active NAG");
            assert_eq!(price, default(generator.descriptor(), &req), "{id}");
        }

        let dev = descriptor_dev();
        let auto = nag_request(0, 0, None);
        let price = nag_workspace_bytes(&dev, &auto).unwrap();
        assert_eq!(
            price,
            gen_core_family::ideogram_4_6::ideogram_4_6_nag_workspace_bytes(
                &dev.capabilities,
                &auto
            )
            .unwrap()
        );
        // 0×0 renders at the reference's 992×672 snap, the same as stating it explicitly.
        assert_eq!(
            price,
            nag_workspace_bytes(&dev, &nag_request(992, 672, None)).unwrap()
        );
        assert!(price.unwrap() > default(&dev, &auto).unwrap());
        let mut inactive = auto;
        inactive.features.nag = None;
        assert_eq!(nag_workspace_bytes(&dev, &inactive).unwrap(), None);
    }

    #[test]
    fn validate_accepts_txt2img_and_rejects_unsupported() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();
        let ok = GenerationRequest {
            prompt: "a neon city skyline at dusk".into(),
            guidance: Some(7.0),
            ..Default::default()
        };
        assert!(g.validate(&ok).is_ok());
        for bad in [
            GenerationRequest::default(),
            GenerationRequest {
                prompt: "x".into(),
                width: 1000,
                ..Default::default()
            },
            GenerationRequest {
                prompt: "x".into(),
                steps: Some(0),
                ..Default::default()
            },
        ] {
            assert!(g.validate(&bad).is_err(), "should reject: {bad:?}");
        }

        // sc-12612: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties every advertised Ideogram
        // bucket to. Pin the value and mutation-check that a size which is a multiple of 8 (the VAE
        // scale) but not SIZE_MULTIPLE (16) is still rejected with the stride error, and an on-stride
        // size passes.
        assert_eq!(SIZE_MULTIPLE, 16);
        let off_stride = g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1000, // 125×8 — a multiple of 8 but not SIZE_MULTIPLE
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        assert!(
            off_stride.contains("multiples of 16"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1024, // 64×16 — on-stride
                ..Default::default()
            })
            .is_ok());
    }

    #[test]
    fn validate_edit_conditioning_surface() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();
        let img = |w: u32, h: u32| Image {
            width: w,
            height: h,
            pixels: vec![0u8; (w * h * 3) as usize],
        };
        let base = GenerationRequest {
            prompt: "a fox".into(),
            width: 512,
            height: 512,
            ..Default::default()
        };
        // img2img: a single source Reference is accepted.
        assert!(g
            .validate(&GenerationRequest {
                conditioning: vec![Conditioning::Reference {
                    image: img(512, 512),
                    strength: Some(0.6),
                }],
                ..base.clone()
            })
            .is_ok());
        // inpaint: Reference + Mask is accepted.
        assert!(g
            .validate(&GenerationRequest {
                conditioning: vec![
                    Conditioning::Reference {
                        image: img(512, 512),
                        strength: None,
                    },
                    Conditioning::Mask {
                        image: img(512, 512)
                    },
                ],
                ..base.clone()
            })
            .is_ok());
        // A Mask without a Reference is rejected (pairing).
        let e = g
            .validate(&GenerationRequest {
                conditioning: vec![Conditioning::Mask {
                    image: img(512, 512),
                }],
                ..base.clone()
            })
            .unwrap_err()
            .to_string();
        assert!(e.contains("requires a reference"), "got: {e}");
        // An out-of-surface Control conditioning is rejected by the capability floor.
        assert!(g
            .validate(&GenerationRequest {
                conditioning: vec![Conditioning::Control {
                    image: img(512, 512),
                    kind: candle_gen::gen_core::ControlKind::Pose,
                    scale: Some(1.0),
                }],
                ..base
            })
            .is_err());
    }

    #[test]
    fn both_variants_reach_pipeline() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-ideogram-snap".into()));
        let req = GenerationRequest {
            prompt: "a fox".into(),
            ..Default::default()
        };
        // Both quality and turbo are wired — generate() passes the capability gate and fails on the
        // missing snapshot dir (a load error, NOT Unsupported), proving the pipeline path is reached.
        for id in [MODEL_ID, MODEL_ID_TURBO] {
            let g = crate::provider_registry().unwrap().load(id, &spec).unwrap();
            let err = g.generate(&req, &mut |_| {}).unwrap_err();
            assert!(
                !matches!(err, gen_core::Error::Unsupported(_)),
                "{id} should reach the pipeline, got {err:?}"
            );
        }
    }

    #[test]
    fn load_accepts_adapters_and_rejects_single_file() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        let file = LoadSpec::new(WeightsSource::File("/tmp/q.safetensors".into()));
        assert!(load(&file).is_err());
        // `/snap` exists on Ubuntu hosts, which accidentally turns this weights-free loader
        // fixture into a physical-receipt probe. Use a guaranteed-missing path with the exact
        // Ideogram bf16 repository/revision/tier and provider identity instead.
        let temp = tempfile::tempdir().unwrap();
        let root = temp
            .path()
            .join(format!(
                "models--SceneWorks--{}",
                memory_strategy::BF16_REPOSITORY
            ))
            .join("snapshots")
            .join(memory_strategy::BF16_REVISION)
            .join("bf16");
        let lora = LoadSpec::new(WeightsSource::Dir(root))
            .with_resolved_route(MODEL_ID)
            .with_adapters(vec![AdapterSpec::new(
                "/lora.safetensors".into(),
                1.0,
                AdapterKind::Lora,
            )]);
        assert!(load(&lora).is_ok());
    }
}
