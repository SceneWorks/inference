//! `ZImageBaseGenerator` — the **base** (non-distilled, full-CFG) candle Z-Image generator (sc-8414,
//! the candle sibling of `mlx-gen-z-image::model_base`, mlx sc-8320). Registered as its own engine id
//! `z_image`, coexisting in the same crate with the distilled `z_image_turbo` ([`crate`]'s top-level
//! descriptor/load) — a distinct id and registration, no clash.
//!
//! The base and Turbo share the **identical** `ZImageTransformer2DModel` architecture (n_layers=30,
//! dim=3840, n_heads=30, cap_feat_dim=2560, qk_norm, rope_theta=256, t_scale=1000), so this generator
//! reuses `crate::pipeline`'s components, loader, VAE, and text encoder unchanged — even the DiT
//! config (`Config::z_image_turbo()`) is shared. The deltas (all from the base model card /
//! `scheduler/scheduler_config.json`) are:
//!
//! * **Scheduler shift = 6.0** (Turbo = 3.0) — static, resolution-independent. See
//!   `crate::pipeline::base_scheduler_config`.
//! * **Default steps = 50** (Turbo = 4) — the base is undistilled.
//! * **Real classifier-free guidance** (Turbo is guidance-distilled → CFG-free). The base supports
//!   full CFG (`guidance` 3.0–5.0, default 4.0) + a negative prompt: each step runs the DiT twice
//!   (cond + uncond) and combines `v = v_uncond + guidance·(v_cond − v_uncond)`. `guidance == 1.0`
//!   collapses to a single cond forward (Turbo-equivalent cost). See
//!   `crate::pipeline::Pipeline::render_base`.
//!
//! [`load`] assembles the model from a `Tongyi-MAI/Z-Image` snapshot directory (the same diffusers
//! multi-component tree the Turbo loader consumes; the base weights repo is `Tongyi-MAI/Z-Image`, the
//! Turbo's is `Tongyi-MAI/Z-Image-Turbo`). The Turbo path is **completely untouched** — this is
//! additive.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::common::VaeEncoder;
use candle_gen::candle_core::{DType, Device};
use candle_gen::gen_core::{
    self, AdapterSpec, ConditioningKind, GenerationOutput, GenerationRequest, Generator, LoadSpec,
    Modality, ModelDescriptor, PidWeights, Progress, Quant, WeightsSource,
};

use crate::pipeline::{self, Components, Pipeline, BASE_DEFAULT_STEPS};
use crate::SIZE_MULTIPLE;

/// Registry id for the **base** Z-Image (non-Turbo). Matches the SceneWorks catalog `z_image` entry
/// (added by mlx sc-8320) and the macOS `mlx-gen-z-image::model_base` descriptor. Coexists with
/// `z_image_turbo` — a distinct id and registration, no clash.
pub const MODEL_ID: &str = "z_image";

/// A loaded candle **base** Z-Image generator. Loading is **tensor-lazy**: [`load`] reads only the
/// transformer's small tier marker; heavy components are built on the first [`generate`](Generator::generate) call
/// and cached (keyed by the accelerated-attention setting), exactly as the Turbo generator. The base
/// reuses the Turbo's `Pipeline` + `Components` verbatim — only the render path (real CFG, shift
/// 6.0) differs.
pub struct ZImageBaseGenerator {
    descriptor: ModelDescriptor,
    root: PathBuf,
    text_encoder_source: gen_core::ValidatedEncoderSource,
    device: Device,
    dtype: DType,
    loaded_quant: Option<gen_core::Quant>,
    loaded_spec: LoadSpec,
    /// Serializes resident cache use with request-scoped staged eviction.
    lifecycle: Mutex<()>,
    /// LoRA/LoKr adapters merged into the DiT weights at component-load (sc-5166). Fixed for this
    /// generator instance; empty ⇒ the stock unadapted build.
    adapters: Vec<AdapterSpec>,
    /// The `LoadSpec::pid` component captured at load (epic 7840 / sc-7853), threaded into the lazy
    /// component build so the PiD engine loads once alongside the base model. `None` when not opted in.
    pid_spec: Option<PidWeights>,
    /// Executable shared-memory contract captured from the exact load shape.
    memory_strategy: Option<gen_core::MemoryProviderContract>,
    /// Cached components + the accel-attn flag they were built with. `Mutex` because `Generator` is
    /// shared and `generate` takes `&self`; the lock is held only to read/populate the cache.
    components: Mutex<Option<(bool, Components)>>,
    /// Lazily-built, cached f32 VAE encoder for the img2img / `Reference` path (sc-8646). Built on the
    /// **first img2img request only** — a pure txt2img workload never populates it, so the txt2img cost
    /// is unchanged. Accel-independent (the encoder has no attention-dispatch toggle), so a single
    /// cached instance serves every request.
    vae_encoder: Mutex<Option<Arc<VaeEncoder>>>,
    /// Retained deterministic [`gen_core::weight_plan::WeightPlanReceipt`]s emitted by every
    /// component load (`SW-6992`, `WGT-1`, `WGT-2`).
    weight_plan_receipts: Mutex<Vec<gen_core::weight_plan::WeightPlanReceipt>>,
}

impl ZImageBaseGenerator {
    /// Return all typed [`gen_core::weight_plan::WeightPlanReceipt`]s emitted while loading
    /// components for this generator.
    pub fn weight_plan_receipts(&self) -> Vec<gen_core::weight_plan::WeightPlanReceipt> {
        candle_gen::lock_recover(&self.weight_plan_receipts).clone()
    }

    fn record_pipeline_receipts(&self, pipe: &Pipeline) {
        let mut guard = candle_gen::lock_recover(&self.weight_plan_receipts);
        guard.extend(pipe.weight_plan_receipts());
    }

    /// Get the cached components, loading (and caching) them on a miss. Keyed by the effective
    /// accel-attn setting (baked into the DiT config at build), identical to the Turbo generator.
    fn components(
        &self,
        pipe: &Pipeline,
        cancel: &gen_core::CancelFlag,
    ) -> gen_core::Result<Components> {
        // sc-9032: no-op `flash-attn` feature removed; flash path is never wired, so `false` is
        // byte-identical to the old `cfg!(feature = "flash-attn") && accel_attn_enabled()`.
        let accel = false;
        let mut guard = candle_gen::lock_recover(&self.components);
        if let Some((cached_accel, comps)) = guard.as_ref() {
            if *cached_accel == accel {
                return Ok(comps.clone());
            }
        }
        let comps = pipe.load_components_cancelable(accel, cancel)?;
        candle_gen::lock_recover(&self.weight_plan_receipts)
            .extend(comps.weight_plan_receipts().iter().cloned());
        *guard = Some((accel, comps.clone()));
        Ok(comps)
    }

    /// Get the cached f32 VAE encoder for the img2img / `Reference` path (sc-8646), building it on a
    /// miss. Only ever called when a request carries a `Reference` at a strength that yields a non-empty
    /// denoise (`start_step > 0`), so a txt2img-only workload never builds it.
    fn vae_encoder(&self, pipe: &Pipeline) -> gen_core::Result<Arc<VaeEncoder>> {
        // The inner `?` bridges the candle-side `load_vae_encoder` error into `gen_core::Error`.
        candle_gen::cached(&self.vae_encoder, || {
            let encoder = pipe.load_vae_encoder()?;
            self.record_pipeline_receipts(pipe);
            Ok(Arc::new(encoder))
        })
    }
}

impl Generator for ZImageBaseGenerator {
    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let plan = crate::compile_base_trajectory(req)?;
        self.generate_planned_with_execution_report(req, &plan, None, on_progress)
    }

    fn generate_planned_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        plan: &candle_gen::gen_core::RenderPlan,
        scope: Option<&mut dyn candle_gen::gen_core::MemoryRequestScope>,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_planned_with(self, req, plan, scope, on_progress, || {
            candle_gen::execution::unobserved_adapters(
                self.adapters.len(),
                "candle-gen-z-image/src/base.rs",
            );
            candle_gen::execution::policy(
                "loaded/loaded_quant",
                format!("{:?}", self.loaded_quant).into(),
            );
        })
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory_strategy.as_ref()
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        let Some(contract) = self.memory_strategy.as_ref() else {
            return gen_core::MemorySafetyDecision::Accept;
        };
        crate::memory_strategy::admission_safety_check(
            MODEL_ID,
            contract,
            context,
            self.loaded_quant,
        )
    }

    fn begin_memory_strategy_request(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope + '_>>> {
        let Some(contract) = self.memory_strategy.as_ref() else {
            return Ok(None);
        };
        crate::memory_strategy::validate_context(MODEL_ID, contract, context, self.loaded_quant)?;
        Ok(Some(Box::new(crate::memory_strategy::request_scope(
            MODEL_ID,
            self.device.clone(),
            contract,
            context,
        )?)))
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let Some(contract) = self.memory_strategy.as_ref() else {
            return Ok(None);
        };
        crate::memory_strategy::validate_context(MODEL_ID, contract, context, self.loaded_quant)?;
        crate::memory_strategy::prepare_execution(MODEL_ID, self.device.clone(), contract, context)
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        // The shared capability floor: the base advertises guidance + negative prompt, so those are
        // accepted; anything outside the advertised set (e.g. conditioning) is rejected here.
        self.descriptor
            .capabilities
            .validate_request(MODEL_ID, req)?;
        if req.prompt.is_empty() {
            return Err(gen_core::Error::Msg(
                "z_image: prompt must not be empty".into(),
            ));
        }
        if req.steps == Some(0) {
            return Err(gen_core::Error::Msg(
                "z_image: steps must be >= 1 (an explicit 0 renders undenoised noise)".into(),
            ));
        }
        if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
            return Err(gen_core::Error::Msg(format!(
                "z_image: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
                req.width, req.height
            )));
        }
        crate::validate_low_res_start_for(&self.descriptor, req, true)?;
        Ok(())
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_report(req, on_progress)?
            .output
            .ok_or_else(|| gen_core::Error::Msg("z_image: generator returned no output".into()))
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let plan = crate::compile_base_trajectory(req)?;
        self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)
    }

    fn generate_planned(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        scope: Option<&mut dyn gen_core::MemoryRequestScope>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let mut scope_observer = scope.map(gen_core::LegacyScopePhaseObserver);
        let observer = scope_observer
            .as_mut()
            .map(|obs| obs as &mut dyn gen_core::PhaseObserver);
        self.generate_planned_inner(req, plan, None, observer, on_progress)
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
        self.generate_planned_inner(req, plan, execution, observer, on_progress)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_planned_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || {
                candle_gen::execution::unobserved_adapters(
                    self.adapters.len(),
                    "candle-gen-z-image/src/base.rs",
                );
                candle_gen::execution::policy(
                    "loaded/loaded_quant",
                    format!("{:?}", self.loaded_quant).into(),
                );
            },
        )
    }
}

impl ZImageBaseGenerator {
    fn generate_planned_inner(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.validate(req)?;
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&self.loaded_spec))?;
        let mut default_observer =
            match (observer.is_none(), execution) {
                (true, Some(exec)) => Some(exec.observer().with_decode_validator(
                    crate::memory_strategy::z_image_decode_validator(MODEL_ID),
                )),
                _ => None,
            };
        let active_observer: Option<&mut dyn gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn gen_core::PhaseObserver),
        };
        let run = gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer);
        let effective_memory = execution
            .and_then(|exec| exec.effective_memory_for(req))
            .or(req.memory);
        let effective_request;
        let effective_req = if effective_memory != req.memory {
            effective_request = {
                let mut cloned = req.clone();
                cloned.memory = effective_memory;
                cloned
            };
            &effective_request
        } else {
            req
        };
        let resolved_pag = self.descriptor.capabilities.resolve_pag(MODEL_ID, req)?;
        let _lifecycle = candle_gen::lock_recover(&self.lifecycle);
        let selected_tier = self.loaded_spec.quantize.or(self.loaded_quant);
        let pipe = Pipeline::load_with_text_encoder(
            &self.root,
            self.text_encoder_source.clone(),
            &self.device,
            self.dtype,
            &self.adapters,
            self.pid_spec.clone(),
        )
        .with_selected_tier(selected_tier)
        .with_prepared_pins(self.loaded_spec.prepared_file_pins().clone());

        if let Some(memory) = effective_memory.as_ref().filter(|memory| {
            memory.stage_residency
                || memory.tile_vae_decode
                || memory.chunk_attention
                || memory.stream_transformer_blocks
        }) {
            if !memory.stage_residency {
                return Err(gen_core::Error::Unsupported(
                    "z_image: bounded decode, attention, and transformer residency require \
                     request-scoped staged residency"
                        .into(),
                ));
            }
            if req.use_pid() {
                return Err(gen_core::Error::Unsupported(
                    "z_image: PiD decode is not supported under sequential residency; use the \
                     native VAE route or resident policy"
                        .into(),
                ));
            }
            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            )?;
            drop(candle_gen::lock_recover(&self.components).take());
            drop(candle_gen::lock_recover(&self.vae_encoder).take());
            let sequential_result = pipe.render_base_sequential(
                effective_req,
                Some(&run),
                resolved_pag.as_ref(),
                on_progress,
            );
            self.record_pipeline_receipts(&pipe);
            let (images, actual_steps) = sequential_result?;
            let mut report =
                gen_core::GenerationReport::from_output(GenerationOutput::Images(images));
            report.pag = resolved_pag
                .as_ref()
                .map(|resolved| resolved.execution_report(actual_steps));
            report.low_res_start = plan.low_res_start_execution_report("bf16", 2, "base_dit")?;
            return Ok(report);
        }
        let components = self.components(&pipe, &req.cancel)?;

        // img2img / `Reference` (sc-8646): resolve the single reference + its effective strength, and —
        // when the strength yields a non-empty structure-preserving denoise (`start_step > 0`) —
        // VAE-encode it to the clean init latent. `resolve_reference` errors on >1 reference; the
        // capability floor in `validate` already rejects any non-`Reference` conditioning. Mirrors
        // `mlx-gen-z-image::model_base::generate_impl`.
        let reference = pipeline::resolve_reference(effective_req)?;
        let steps = effective_req
            .steps
            .map(|s| s as usize)
            .unwrap_or(BASE_DEFAULT_STEPS);
        let start_step = match &reference {
            Some((_, strength)) => {
                if effective_req.features.low_res_start.is_some() {
                    gen_core::resolve_img2img_init_time_step(steps, *strength)?
                } else {
                    pipeline::init_time_step(steps, *strength)
                }
            }
            None => 0,
        };
        let (init_w, init_h) = run.plan().phase_output_size(0);
        let clean = if start_step > 0 {
            let (image, _) = reference.expect("start_step > 0 implies a reference");
            let encoder = self.vae_encoder(&pipe)?;
            Some(pipe.encode_reference(&encoder, image, init_w, init_h)?)
        } else {
            None
        };

        let (images, actual_steps) = pipe.render_base(
            effective_req,
            Some(&run),
            &components,
            clean.as_ref(),
            start_step,
            resolved_pag.as_ref(),
            on_progress,
        )?;
        let mut report = gen_core::GenerationReport::from_output(GenerationOutput::Images(images));
        report.pag = resolved_pag
            .as_ref()
            .map(|resolved| resolved.execution_report(actual_steps));
        report.low_res_start = plan.low_res_start_execution_report("bf16", 2, "base_dit")?;
        Ok(report)
    }
}

/// Perturbed-Attention Guidance (PAG) capability descriptor for base (non-Turbo) Z-Image.
pub fn base_pag_capability() -> gen_core::PagCapability {
    gen_core::PagCapability {
        num_blocks: 30,
        block_domain: std::borrow::Cow::Borrowed("layers"),
        default_layers: vec![15],
        default_start: 0.0,
        default_stop: 1.0,
        recommended_scale: 1.5,
        max_scale: gen_core::DEFAULT_PAG_MAX_SCALE,
    }
}

/// Primary typed route declaration for Candle base Z-Image (`REG-1`, `AP5`).
pub(crate) fn route_base() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "z-image",
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("qwen3_4b", None)],
                encoder_contract: Some(crate::ENCODER_CONTRACT),
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![ConditioningKind::Reference],
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: candle_gen::curated_sampler_names(),
                schedulers: candle_gen::curated_scheduler_names(),
                supports_guidance: true,
                supports_true_cfg: true,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("z_image_base_dit")
                    .with_low_res_start()
                    .with_pag(base_pag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("flux1_ae"),
                output_latent_space: Some(&candle_gen::gen_core::FLUX1_LATENT_SPACE),
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: Some(16),
                tiling_law: Some(&candle_gen::gen_core::KL2D_16CH_TILING_LAW),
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
                "z-image-base-candle",
                "transformer",
                gen_core::adapter_routing::families::z_image_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen3_4b"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["z_image_base_dit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["flux1_ae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[],
                plan: Some(crate::weight_plan::z_image_weight_plan()),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 256,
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
            steps: Some(BASE_DEFAULT_STEPS as u32),
            guidance: Some(4.0),
            sampler: Some("euler"),
            shift: Some(6.0),
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load),
    }
}

/// Base Z-Image's identity + capabilities — computed from `route_base`.
pub fn descriptor() -> ModelDescriptor {
    route_base().compute_descriptor()
}

/// Construct the (lazy) candle **base** Z-Image generator from a [`LoadSpec`]. `spec.weights` must be a
/// [`WeightsSource::Dir`] pointing at a `Tongyi-MAI/Z-Image`-layout snapshot (the diffusers
/// multi-component tree: `tokenizer/`, `text_encoder/`, `transformer/`, `vae/`). LoRA/LoKr adapters are
/// accepted and merged into the DiT at first `generate` (sc-5166); on-the-fly quantization and
/// control/IP-adapter overlays are rejected (not wired — refusing is more honest than silently
/// dropping; the worker falls back to Python).
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(
                "z_image expects a snapshot directory (tokenizer/ text_encoder/ transformer/ vae/), \
                 not a single .safetensors file"
                    .into(),
            ));
        }
    };
    gen_core::reject_unknown_components(spec, &[], MODEL_ID)?;
    if spec.quantize.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle z_image does not support on-the-fly Q4/Q8 quantization yet".into(),
        ));
    }
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle z_image does not support control / IP-adapter overlays yet (txt2img only)"
                .into(),
        ));
    }
    if spec.identity.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle z_image does not support identity weights".into(),
        ));
    }
    let text_encoder_source = crate::ENCODER_CONTRACT.source_for_load(spec, &root)?;
    let loaded_quant = crate::memory_strategy::snapshot_quant_tier(spec, MODEL_ID)?;
    let load_time_quant =
        text_encoder_source.load_time_quant_bits(loaded_quant.map(Quant::bits), MODEL_ID)?;
    if let Some(bits) = load_time_quant {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {MODEL_ID} requires a selected text encoder already packed at Q{bits}; this provider does not quantize a dense Z-Image encoder on the fly"
        )));
    }
    // Z-Image is a bf16 model; load at bf16 regardless of the CPU-default dtype.
    let device = candle_gen::default_device()?;
    #[cfg(any(feature = "cuda", test))]
    let memory_strategy = Some(crate::memory_strategy::provider_contract(MODEL_ID, spec)?);
    #[cfg(not(any(feature = "cuda", test)))]
    let memory_strategy = None;
    Ok(Box::new(ZImageBaseGenerator {
        descriptor: descriptor(),
        root,
        text_encoder_source,
        device,
        dtype: DType::BF16,
        loaded_quant,
        loaded_spec: spec.clone(),
        lifecycle: Mutex::new(()),
        adapters: spec.adapters.clone(),
        // PiD is an optional aux decoder (epic 7840 / sc-7853): capture the load-spec component (if
        // any) so the lazy component build loads the engine once. Unlike quant/control above, it is not
        // rejected — `None` simply keeps the byte-exact native-VAE path.
        pid_spec: spec.pid.clone(),
        memory_strategy,
        components: Mutex::new(None),
        vae_encoder: Mutex::new(None),
        weight_plan_receipts: Mutex::new(Vec::new()),
    }))
}

// The explicit `z_image` registration has a distinct id from `z_image_turbo`.
#[cfg(test)]
candle_gen::register_generators! { pub(crate) const REGISTRATION = descriptor => load }

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{Conditioning, ConditioningKind, Image};

    fn valid_model_root() -> tempfile::TempDir {
        let root = tempfile::tempdir().expect("model root");
        gen_core_testkit::write_encoder_contract_fixture(
            &root.path().join("text_encoder"),
            crate::ENCODER_CONTRACT,
        )
        .expect("valid encoder fixture");
        root
    }

    /// The seam under test: resolving `"z_image"` through the family registry returns this candle
    /// base generator. `load`
    /// is tensor-lazy, so a nonexistent weights dir still resolves (the absent tier marker is dense).
    #[test]
    fn base_registers_and_resolves_as_candle() {
        let root = valid_model_root();
        let spec = LoadSpec::new(WeightsSource::Dir(root.path().into()));
        let g = crate::provider_registry()
            .unwrap()
            .load("z_image", &spec)
            .expect("candle base z-image is registered");
        assert_eq!(g.descriptor().id, "z_image");
        assert_eq!(g.descriptor().family, "z-image");
        assert_eq!(g.descriptor().backend, "candle");
        assert_eq!(g.descriptor().modality, Modality::Image);
    }

    /// The base descriptor advertises the undistilled-CFG surface: guidance, negative prompt, true CFG
    /// — the delta vs the guidance-distilled Turbo. And it is not Mac-only (candle is Windows/CUDA).
    #[test]
    fn base_descriptor_advertises_cfg_surface() {
        let d = descriptor();
        assert!(d.capabilities.supports_guidance, "base is undistilled CFG");
        assert!(d.capabilities.supports_true_cfg);
        assert!(d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.mac_only);
        assert!(d.capabilities.supports_lora && d.capabilities.supports_lokr);
        assert_eq!(d.capabilities.samplers, candle_gen::curated_sampler_names());
        assert_eq!(
            d.capabilities.schedulers,
            candle_gen::curated_scheduler_names()
        );
        // img2img / `Reference` is advertised (sc-8646) — the candle base path now VAE-encodes a
        // reference and denoises the reduced schedule tail, matching the mlx base provider.
        assert!(d.capabilities.accepts(ConditioningKind::Reference));
    }

    /// The base differs from Turbo where it must (CFG support, distinct id) and agrees on the shared
    /// envelope (family/backend/modality/size). Turbo must stay guidance-distilled (untouched).
    #[test]
    fn base_and_turbo_expose_cfg_with_distinct_native_defaults() {
        let base = descriptor();
        let turbo = crate::descriptor();
        assert_eq!(base.family, turbo.family);
        assert_eq!(base.backend, turbo.backend);
        assert_eq!(base.modality, turbo.modality);
        assert_eq!(base.capabilities.min_size, turbo.capabilities.min_size);
        assert_eq!(base.capabilities.max_size, turbo.capabilities.max_size);
        assert_ne!(base.id, turbo.id);
        // Both accept CFG; the Turbo default remains guidance-off.
        assert!(turbo.capabilities.supports_guidance);
        assert!(base.capabilities.supports_guidance);
        assert!(turbo.capabilities.supports_negative_prompt);
        assert!(base.capabilities.supports_negative_prompt);
    }

    /// A txt2img request with guidance + a negative prompt passes base validation (the Turbo descriptor
    /// rejects them), and an img2img `Reference` request passes too (sc-8646); unsupported shapes are
    /// still rejected clearly. Uses the lazy generator (no GPU).
    #[test]
    fn validate_accepts_cfg_and_reference_and_rejects_unsupported() {
        let root = valid_model_root();
        let spec = LoadSpec::new(WeightsSource::Dir(root.path().into()));
        let g = crate::provider_registry()
            .unwrap()
            .load("z_image", &spec)
            .unwrap();

        let ok = GenerationRequest {
            prompt: "a rusty robot holding a lit candle".into(),
            guidance: Some(4.0),
            negative_prompt: Some("blurry, low quality".into()),
            ..Default::default()
        };
        assert!(
            g.validate(&ok).is_ok(),
            "base accepts guidance + negative prompt"
        );

        // img2img: a single `Reference` is now an accepted conditioning (sc-8646).
        let img2img = GenerationRequest {
            prompt: "a rusty robot holding a lit candle".into(),
            conditioning: vec![Conditioning::Reference {
                image: Image::default(),
                strength: Some(0.6),
            }],
            ..Default::default()
        };
        assert!(g.validate(&img2img).is_ok(), "base accepts a Reference");

        for bad in [
            // empty prompt
            GenerationRequest::default(),
            // non-multiple-of-16 size
            GenerationRequest {
                prompt: "x".into(),
                width: 1000,
                ..Default::default()
            },
            // explicit 0 steps
            GenerationRequest {
                prompt: "x".into(),
                steps: Some(0),
                ..Default::default()
            },
            // an unadvertised conditioning kind (control) is still rejected — only `Reference` is wired.
            GenerationRequest {
                prompt: "x".into(),
                conditioning: vec![Conditioning::Depth {
                    image: Image::default(),
                }],
                ..Default::default()
            },
        ] {
            assert!(g.validate(&bad).is_err(), "should reject: {bad:?}");
        }
        // Sanity: img2img Reference IS a kind the candle base slice now advertises.
        assert!(descriptor()
            .capabilities
            .accepts(ConditioningKind::Reference));
    }

    #[test]
    fn load_rejects_single_file_source() {
        let spec = LoadSpec::new(WeightsSource::File("/tmp/z.safetensors".into()));
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(err.contains("snapshot directory"), "got: {err}");
    }

    #[test]
    fn load_rejects_unwired_surfaces() {
        use candle_gen::gen_core::Quant;
        let quant = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_quant(Quant::Q8);
        assert!(matches!(
            load(&quant).err().expect("err"),
            gen_core::Error::Unsupported(_)
        ));
        let control = LoadSpec::new(WeightsSource::Dir("/snap".into()))
            .with_control(WeightsSource::Dir("/ctrl".into()));
        assert!(matches!(
            load(&control).err().expect("err"),
            gen_core::Error::Unsupported(_)
        ));
    }

    #[test]
    fn base_pag_capability_and_validation_match_contract() {
        use candle_gen::gen_core::PagConfig;

        let cap = base_pag_capability();
        assert_eq!(cap.num_blocks, 30);
        assert_eq!(cap.block_domain, "layers");
        assert_eq!(cap.default_layers, vec![15]);
        assert_eq!(cap.default_start, 0.0);
        assert_eq!(cap.default_stop, 1.0);
        assert_eq!(cap.recommended_scale, 1.5);
        assert_eq!(cap.max_scale, gen_core::DEFAULT_PAG_MAX_SCALE);

        let desc = descriptor();
        assert_eq!(desc.capabilities.pag.as_ref(), Some(&cap));

        let active = GenerationRequest {
            prompt: "a test".into(),
            features: candle_gen::gen_core::FeatureParams {
                pag: Some(PagConfig {
                    scale: 1.5,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let resolved = desc
            .capabilities
            .resolve_pag(MODEL_ID, &active)
            .unwrap()
            .expect("active PAG resolves");
        assert_eq!(resolved.layers, vec![15]);
        assert_eq!(resolved.start, 0.0);
        assert_eq!(resolved.stop, 1.0);
        assert_eq!(resolved.execution_report(50).active_steps, 50);

        let noop = GenerationRequest {
            prompt: "a test".into(),
            features: candle_gen::gen_core::FeatureParams {
                pag: Some(PagConfig {
                    scale: 0.0,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(
            desc.capabilities.resolve_pag(MODEL_ID, &noop).unwrap(),
            None
        );

        let bad_scale = GenerationRequest {
            prompt: "a test".into(),
            features: candle_gen::gen_core::FeatureParams {
                pag: Some(PagConfig {
                    scale: 15.5,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(desc
            .capabilities
            .validate_request(MODEL_ID, &bad_scale)
            .is_err());
    }
}
