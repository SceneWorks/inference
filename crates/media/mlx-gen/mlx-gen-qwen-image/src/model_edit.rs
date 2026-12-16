//! `QwenImageEdit` — the Qwen-Image-**Edit** implementation of [`mlx_gen::Generator`] (id
//! `qwen_image_edit`), plus its [`descriptor`]/[`load`] entry points and registration constant.
//!
//! [`load`] assembles the model from a `Qwen/Qwen-Image-Edit` snapshot (the validated reference is
//! `-2511`; `-2509` is superseded — same architecture, sc-2782/sc-2997) — tokenizer + Qwen2-VL
//! image processor, the Qwen2.5-VL vision-language encoder (LM + vision transformer), the 60-layer
//! MMDiT, and the causal-Conv3d VAE. [`QwenImageEdit::generate`] runs the reference-conditioned
//! pipeline: tokenize the edit template with the reference image → VL-encode (vision embeds spliced
//! into the prompt) → **dual-latent** conditioning (VAE-encode the reference, pack, concat with the
//! noise over the sequence axis) → flow-match Euler denoise with the reference `cond_grid` in the
//! RoPE (two forwards/step, CFG) → slice the noise prefix → VAE decode → RGB8. The dual-latent
//! denoise core is parity-proven against the fork (`tests/edit_real_weights.rs`).
//!
//! Component residency (epic 10834 Phase 1, sc-11006 — the fan-out sibling of the T2I sc-11000):
//! under [`OffloadPolicy::Sequential`] the heavy Qwen2.5-VL vision-language encoder (~16 GB) is
//! dropped after the encode phase — which for Edit spans BOTH the **vision tower** pass over the
//! reference image and the **LM** pass over the prompts — so peak unified memory is bounded to
//! `max(VL-encoder, DiT+VAE)` instead of the sum. The dual-latent reference VAE-encode uses the VAE
//! (not the VL encoder) and so runs after the drop, byte-identically. See [`crate::model::QwenImage`]
//! for the T2I template this mirrors.

use mlx_gen::array::host_i32;
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::tokenizer::TextTokenizer;
use mlx_gen::{
    gen_core, Conditioning, ConditioningKind, Error, GenerationOutput, GenerationRequest,
    Generator, Image, LatentDecoder, LoadSpec, ModelDescriptor, OffloadPolicy, Precision, Progress,
    Quant, Residency, Result, WeightsSource, VAE_COMPONENT,
};
use mlx_gen_pid::{flow_capture_for_request, resolve_pid_decoder_at_sigma, PidEngine};
use mlx_gen_wan::OwnedWanSingleFrameDecoder;
use mlx_rs::ops::concatenate_axis;
use mlx_rs::{Array, Dtype};
use std::path::Path;

use crate::image_processor::{ImageInput, QwenImageProcessor};
use crate::loader;
use crate::model::{pag_capability, validate_request, SIZE_MULTIPLE};
use crate::pipeline::{create_noise, resolve_run_params, PID_BACKBONE};
use crate::text_encoder::QwenVisionLanguageEncoder;
use crate::transformer::QwenTransformer;
use crate::vae::QwenVae;
use crate::vl_tokenizer::{
    condition_resize_dims, encode_reference_latents, preprocess_edit_image, tokenize_edit_text,
};
use mlx_llm::models::VisionGrid as Grid;

/// Registry id for Qwen-Image-Edit.
pub const MODEL_ID: &str = "qwen_image_edit";

/// Primary typed route declaration for Qwen-Image-Edit (`REG-1`, `AP5`).
pub(crate) fn route_qwen_image_edit() -> gen_core::RouteRecord {
    let mut route = crate::model::route_qwen_image();
    route.route_id = MODEL_ID;
    route.structure.conditioning.kinds = vec![
        ConditioningKind::Reference,
        ConditioningKind::MultiReference,
    ];
    route.structure.conditioning.pass0_requirement =
        gen_core::Pass0ConditioningRequirement::RequiresEdit;
    route.structure.conditioning.modules = vec!["qwen2_5_vl_vision"];
    route.structure.conditioning.module_specs =
        vec![crate::transformer::transformer::qwen_image_edit_ref_concat_module_spec()];
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("qwen_image_mmdit_edit")
            .with_pag(pag_capability())
            .with_nag(crate::model::nag_capability(
                crate::pipeline::DEFAULT_GUIDANCE,
            ))
            .with_nag_selected_default(crate::model::NAG_SELECTED_DEFAULT),
    );
    route.bindings =
        gen_core::RouteBindings::generator(descriptor, |spec| load(spec).map_err(Into::into))
            .with_footprint(crate::model::edit_component_footprint)
            .with_render_plan(compile_render_plan)
            .with_memory_registration(MEMORY_REGISTRATION)
            .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
            .with_memory_execution_registration(MEMORY_EXECUTION_REGISTRATION);
    route
}

/// Qwen-Image-Edit's identity + capabilities. Accepts one `Reference` or N `MultiReference`
/// conditioning images — the fork's `use_picture_prefix=False` edit path, where every reference is
/// VAE-encoded and folded into the transformer's dual-latent sequence (sc-2529).
pub fn descriptor() -> ModelDescriptor {
    route_qwen_image_edit().compute_descriptor()
}

/// A loaded Qwen-Image-Edit generator: the cached descriptor, the (tiny, always-warm) tokenizer +
/// image processor, and the heavy-component residency strategy (sc-11006).
pub struct QwenImageEdit {
    descriptor: ModelDescriptor,
    tokenizer: TextTokenizer,
    processor: QwenImageProcessor,
    /// Component-residency strategy (epic 10834 Phase 1, sc-11006; hoisted to the shared seam in
    /// sc-11125), selected from [`LoadSpec::offload_policy`]. `Resident` (default) holds the
    /// Qwen2.5-VL vision-language encoder, the DiT, and the VAE warm; `Sequential` holds only the
    /// per-phase loader closures and re-loads per generation in phase order (VL-encode, then **drop
    /// the VL encoder**, then dual-latent/denoise/decode), bounding peak unified memory to
    /// `max(VL-encoder, DiT+VAE)` — the Qwen2.5-VL encoder ≈16 GB is comparable to the DiT. The
    /// [`Residency`] seam owns the eval/drop/clear discipline, the stage-boundary cancel checks, and
    /// the error-safe cache flush.
    residency: Residency<QwenVisionLanguageEncoder, QwenEditHeavyOwned>,
    memory_strategy: gen_core::MemoryProviderContract,
    precision: Precision,
    quant: Option<Quant>,
    adapters: Vec<mlx_gen::AdapterSpec>,
    loaded_spec: LoadSpec,
}

/// The heavy render-phase components (the edit MMDiT transformer, the VAE, and the optional PiD
/// decoder) — everything but the VL encoder. Owned by the `Resident` components or by a `Sequential`
/// generate.
struct QwenEditHeavyOwned {
    transformer: QwenTransformer,
    vae: QwenVae,
    /// Optional PiD super-resolving decoder (epic 7840, sc-7845); see [`crate::model::QwenImage`].
    pid: Option<PidEngine>,
    alternate_decoder: Option<OwnedWanSingleFrameDecoder>,
}

/// A borrow of the heavy render-phase components, so the denoise/decode body runs identically whether
/// they are held resident or were just loaded by the `Sequential` path (candle's `DitRef`).
struct QwenEditHeavy<'a> {
    transformer: &'a QwenTransformer,
    vae: &'a QwenVae,
    pid: Option<&'a PidEngine>,
    alternate_decoder: Option<&'a OwnedWanSingleFrameDecoder>,
}

impl QwenEditHeavyOwned {
    fn as_ref(&self) -> QwenEditHeavy<'_> {
        QwenEditHeavy {
            transformer: &self.transformer,
            vae: &self.vae,
            pid: self.pid.as_ref(),
            alternate_decoder: self.alternate_decoder.as_ref(),
        }
    }
}

/// Construct a [`QwenImageEdit`] from a [`LoadSpec`] (a `Qwen/Qwen-Image-Edit` snapshot dir; the
/// validated reference is `-2511`, `-2509` superseded — sc-2782/sc-2997).
/// `spec.quantize` (Q4/Q8) quantizes the **transformer only** (group_size 64) after the dense bf16
/// load — same as T2I ([`crate::model::load`]). This is the fork's full `quantize=N` scope, not a
/// descope: the Edit variant uses the same `QwenWeightDefinition`, whose `text_encoder` component
/// (the VL model — **LM + vision tower**, all under `text_encoder/`) is `skip_quantization=True`,
/// and whose VAE is all-conv (no `to_quantized` leaves). So the VL encoder and VAE stay bf16,
/// matching the fork (sc-2565).
///
/// Component residency (epic 10834 Phase 1, sc-11006; hoisted to the shared [`Residency::from_policy`]
/// seam in sc-11126, F-180): `Resident` (default) builds every heavy component now via
/// `build_residency` and holds it warm; `Sequential` keeps only the spec and re-loads per generate in
/// phase order (VL-encode → drop the VL encoder → dual-latent/denoise/decode) to bound peak memory to
/// `max(VL-encoder, DiT+VAE)`. Both use the same per-phase loaders, so the components are
/// byte-identical.
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    mlx_gen::gen_core::reject_unknown_components(spec, &[VAE_COMPONENT], MODEL_ID)?;
    mlx_gen_wan::validate_selected_single_frame_decoder(spec, &descriptor())?;
    // Resolve the snapshot dir up front — fail-fast for BOTH policies — then the always-warm
    // tokenizer/processor, then the shared [`build_residency`] dispatch.
    let root = resolve_root(spec)?;
    // F-181: Sequential + a load-time quant over a dense snapshot re-quantizes every generate. An
    // already-packed turnkey loads packed (no re-quant); `Resident` quantizes once. So warn only for
    // the Sequential-over-dense combination that actually pays the repeated cost.
    if let Some(q) = spec.quantize {
        if matches!(spec.offload_policy, OffloadPolicy::Sequential)
            && mlx_gen::quant::needs_load_time_quant(root, "transformer", q.bits(), MODEL_ID)?
        {
            mlx_gen::residency::warn_sequential_requantize(MODEL_ID, q.bits());
        }
    }
    let text_encoder_source = crate::active_encoder_contract().source_for_load(spec, root)?;
    text_encoder_source.load_time_quant_bits(None, MODEL_ID)?;
    let tokenizer = loader::load_validated_tokenizer(&text_encoder_source)?;
    Ok(Box::new(QwenImageEdit {
        descriptor: descriptor(),
        tokenizer,
        processor: QwenImageProcessor::default(),
        residency: build_residency_with_source(spec, text_encoder_source)?,
        memory_strategy: crate::memory_strategy::memory_strategy_contract(MODEL_ID, spec)?,
        precision: spec.precision,
        quant: spec.quantize,
        adapters: spec.adapters.clone(),
        loaded_spec: spec.clone(),
    }))
}

/// The policy→[`Residency`] dispatch, routed through the single [`Residency::from_policy`] seam
/// (sc-11006; hoisted to the shared seam in sc-11126, F-180) so the `match offload_policy` lives in one
/// place rather than a bespoke per-crate copy. `Resident` eager-loads the VL encoder + heavy bundle now
/// (the heavy loader with `use_pid = true`, loading any PiD overlay once and reusing it); `Sequential`
/// captures the two per-phase loaders and loads nothing now, deferring each to [`Residency::run`]. Both
/// use the same [`load_vl_encoder_only`] / [`load_heavy`], so the `Resident` composition is
/// byte-identical to the pre-seam one. The deferral is weight-free-testable: under `Sequential` this
/// touches no component weights, so a dispatch that ignored `offload_policy` would eager-load and fail
/// the "Sequential defers" unit test.
fn build_residency_with_source(
    spec: &LoadSpec,
    text_encoder_source: mlx_gen::gen_core::ValidatedEncoderSource,
) -> Result<Residency<QwenVisionLanguageEncoder, QwenEditHeavyOwned>> {
    let root = resolve_root(spec)?;
    let encoder_contract = crate::active_encoder_contract();
    let vision_encoder_source = encoder_contract
        .validate_source_against_base(&WeightsSource::Dir(root.join("text_encoder")), root)?;
    vision_encoder_source
        .validate_vision(&crate::active_vision_encoder_contract(), &encoder_contract)?;
    let spec_heavy = spec.clone();
    crate::model::residency_from_spec(
        spec,
        move || load_vl_encoder_only(&text_encoder_source, &vision_encoder_source),
        move |use_pid| load_heavy(&spec_heavy, resolve_root(&spec_heavy)?, use_pid),
    )
}

/// Precision guard (only dense bf16 is wired) + snapshot-dir resolution (rejecting a single-file
/// source), shared by [`load`] and [`build_residency`]'s per-phase loaders (sc-11006).
fn resolve_root(spec: &LoadSpec) -> Result<&Path> {
    if spec.precision != Precision::Bf16 {
        return Err(Error::Msg(
            "qwen_image_edit: only dense bf16 is wired in the Rust port (drop the precision override)"
                .into(),
        ));
    }
    match &spec.weights {
        WeightsSource::Dir(p) => Ok(p),
        WeightsSource::File(_) => Err(Error::Msg(
            "qwen_image_edit expects a snapshot directory (tokenizer/ text_encoder/ transformer/ \
             vae/), not a single .safetensors file"
                .into(),
        )),
    }
}

/// Load the Qwen2.5-VL vision-language encoder — the phase-A component dropped first under
/// `Sequential`. This is the LM (`model.*`) + the vision transformer (`visual.*`), both parsed once
/// from the shared `text_encoder/` shard set (F-080). Never quantized (the fork marks the
/// `text_encoder` component `skip_quantization=True`), so the `Resident` and `Sequential` paths build
/// byte-identical encoders.
fn load_vl_encoder_only(
    language_source: &mlx_gen::gen_core::ValidatedEncoderSource,
    vision_source: &mlx_gen::gen_core::ValidatedEncoderSource,
) -> Result<QwenVisionLanguageEncoder> {
    language_source.read_unchanged(|language| {
        vision_source.read_unchanged(|vision| {
            loader::load_vision_language_encoder_from_sources(language, vision)
        })
    })
}

/// Load the heavy render-phase components — the edit MMDiT transformer (+ Q4/Q8 + LoRA/LoKr
/// residuals), VAE, and the optional PiD overlay — everything but the VL encoder. Factored so the
/// `Sequential` path loads these AFTER the encoder is dropped (bounding peak to `max(VL, DiT+VAE)`).
/// Quantize-then-adapters order matches the pre-sc-11006 `load`; the components are independent of the
/// VL encoder (separate weight files, deterministic RNG-free quant), so the `Resident` composition is
/// byte-identical.
fn load_heavy(spec: &LoadSpec, root: &Path, load_pid: bool) -> Result<QwenEditHeavyOwned> {
    // Edit-2511 transformer (zero_cond_t on): clean-timestep modulation for the conditioning tokens.
    let streamed = crate::memory_strategy::should_arm_block_stream(MODEL_ID, spec);
    let mut transformer = loader::load_transformer_with(
        root,
        &crate::transformer::QwenTransformerConfig::qwen_image_edit(),
        streamed,
    )?;
    if streamed {
        transformer =
            transformer.with_block_stream(WeightsSource::Dir(root.join("transformer")), "");
    }
    if let Some(q) = spec.quantize {
        // F-076: reject a requested-vs-packed quant-tier mismatch instead of silently serving the
        // snapshot's tier; skip the no-op quantize when the turnkey is already packed at the
        // requested bits (see `loader::needs_load_time_quant`) — same guard as the T2I loader.
        if mlx_gen::quant::needs_load_time_quant(root, "transformer", q.bits(), MODEL_ID)? {
            transformer.quantize(q.bits())?;
        }
    }
    // LoRA/LoKr (sc-2528): same load-time, post-quantize, residual-over-base path as T2I.
    if !spec.adapters.is_empty() {
        crate::adapters::apply_qwen_adapters(&mut transformer, &spec.adapters)?;
    }
    transformer.capture_block_adapters();
    // Optional PiD overlay, loaded only when the spec carries it AND this generate uses it (`load_pid`,
    // F-177) — Resident passes `true`, Sequential passes `req.use_pid` so a non-PiD generate skips the
    // student + its Gemma-2 caption encoder entirely.
    let pid = if load_pid {
        spec.pid
            .as_ref()
            .map(|p| PidEngine::from_spec(p, PID_BACKBONE))
            .transpose()?
    } else {
        None
    };
    let vae = loader::load_vae(root)?;
    let alternate_decoder = mlx_gen_wan::load_selected_single_frame_decoder(spec, &descriptor())?;
    Ok(QwenEditHeavyOwned {
        transformer,
        vae,
        pid,
        alternate_decoder,
    })
}

impl QwenImageEdit {
    /// Edit conditioning embeds (f16, matching the fork) for one prompt: tokenize the edit template
    /// (the `<|image_pad|>` run length is `n_image_tokens`, from the shared image preprocess), then
    /// run the LM over the spliced sequence reusing the already-computed `vision` embeds — so the
    /// vision tower is **not** re-run for the positive vs negative prompt (F-004). Takes the encoder
    /// as an argument so the `Resident` (warm) and `Sequential` (just-loaded) paths share this body.
    fn encode_edit(
        &self,
        vl: &QwenVisionLanguageEncoder,
        prompt: &str,
        n_image_tokens: usize,
        vision: &Array,
    ) -> Result<Array> {
        let tok = tokenize_edit_text(&self.tokenizer, prompt, n_image_tokens)?;
        let (input_ids, attention_mask) = mlx_gen::tokenizer::to_arrays(&tok);
        let embeds = vl.encode_with_vision(&input_ids, &attention_mask, vision)?;
        Ok(embeds.as_dtype(Dtype::Float16)?)
    }

    /// Run the full phase-A VL pass (epic 10834 Phase 1, sc-11006): preprocess the **first** reference,
    /// run the **vision tower** over it, then the **LM** over the positive (and, for true CFG, negative)
    /// prompts reusing that vision output. The tower runs once (image-only), so the positive + negative
    /// encodes reuse it (F-004). `neg` is `None` under Lightning (CFG-distilled → one forward/step).
    /// Called by the shared residency seam's encode closure with the phase-A `vl` encoder.
    fn encode_phase_a(
        &self,
        vl: &QwenVisionLanguageEncoder,
        req: &GenerationRequest,
        cfg_off: bool,
    ) -> Result<(Array, Option<Array>)> {
        // The fork's `use_picture_prefix=False` edit template carries a single `<|image_pad|>`, so
        // only the **first** reference enters the prompt embeds; its block-diagonal vision output is
        // identical whether computed alone or alongside the others. `generate_impl` validates
        // non-empty before calling this.
        let references = reference_images(req);
        let first = *references
            .first()
            .ok_or_else(|| Error::Msg("qwen_image_edit: no reference image to encode".into()))?;
        let pre = preprocess_edit_image(&self.processor, image_input(first))?;
        let grids: Vec<Grid> = host_i32(&pre.grid_thw)?
            .chunks(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        let vision = vl.encode_vision(&pre.pixel_values, &grids)?;
        let pos = self.encode_edit(vl, &req.prompt, pre.n_image_tokens, &vision)?;
        // The NAG negative when NAG is active (CFG off), else the CFG negative.
        let neg = match req.negative_conditioning_prompt(!cfg_off) {
            Some(negative) => Some(self.encode_edit(vl, negative, pre.n_image_tokens, &vision)?),
            None => None,
        };
        Ok((pos, neg))
    }
}

impl Generator for QwenImageEdit {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_request(self.descriptor.id, &self.descriptor.capabilities, req)?;
        validate_reference_images(req).map_err(Into::into)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        mlx_gen::image_execution::without_capture(|| self.generate_observed(req, on_progress))
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    /// Every reference packs at the condition size the dual-latent encode uses, not at the canvas
    /// the default prices it at, and the negative edit caption carries the first reference's pads.
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        crate::vl_tokenizer::edit_request_nag_workspace_bytes(
            &self.descriptor.capabilities,
            &self.processor,
            req,
        )
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        crate::memory_strategy::safety_check(
            &self.memory_strategy,
            self.precision,
            self.quant,
            context,
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        crate::memory_strategy::prepare_execution(
            MODEL_ID,
            &self.memory_strategy,
            self.precision,
            self.quant,
            context,
        )
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let plan = compile_trajectory_for(req)?;
        mlx_gen::image_execution::without_capture(|| {
            self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)
        })
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, on_progress)
    }

    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let plan = compile_trajectory_for(req)?;
        self.generate_planned_with_execution(req, &plan, execution, observer, on_progress)
    }

    fn generate_planned_with_memory_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.validate(req)?;
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&self.loaded_spec))?;
        let mut default_observer = if observer.is_none() {
            execution.map(|exec| exec.observer())
        } else {
            None
        };
        let active_observer: Option<&mut dyn gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn gen_core::PhaseObserver),
        };
        let run = gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer);
        self.generate_with_report_observed_with_run(req, execution, Some(&run), on_progress)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        mlx_gen::image_execution::complete_planned_image_report_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || {
                mlx_gen::image_execution::policy_debug("QwenImageEdit.precision", &self.precision);
                mlx_gen::image_execution::policy_debug("QwenImageEdit.quant", &self.quant);
                mlx_gen::image_execution::policy_debug(
                    "QwenImageEdit.loaded_sequential_residency",
                    &self.residency.is_sequential(),
                );
                mlx_gen::image_execution::applied_adapter_controls(
                    "QwenImageEdit.applied_adapter_controls",
                    &self.adapters,
                );
            },
        )
    }
}

impl QwenImageEdit {
    fn generate_observed(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let plan = compile_trajectory_for(req)?;
        mlx_gen::image_execution::without_capture(|| {
            self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)
        })?
        .output
        .ok_or_else(|| gen_core::Error::Msg(format!("{MODEL_ID}: the render produced no output")))
    }

    fn generate_with_report_observed_with_run(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.generate_impl_with_run(req, execution, run, on_progress)
            .map_err(Into::into)
    }
}

impl QwenImageEdit {
    /// The rich-`Result` body behind [`Generator::generate`]. Kept on the crate's own
    /// [`mlx_gen::Error`] so the `?` operator lifts both `mlx_rs` device exceptions and the family
    /// helpers transparently; the trait wrapper bridges the tail into [`gen_core::Error`] (epic 3720).
    fn generate_impl_with_run(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<gen_core::GenerationReport> {
        self.validate(req)?;
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let resolved_pag = self.descriptor.capabilities.resolve_pag(MODEL_ID, req)?;
        mlx_gen::image_execution::policy_debug("qwen-image.pag", &resolved_pag);
        let resolved_nag = self.descriptor.capabilities.resolve_nag(req)?;
        let crate::pipeline::RequestRungs {
            block_window,
            attention_budget,
            decode_tiling,
        } = crate::pipeline::resolve_request_rungs(req, &self.memory_strategy)?;

        // Shared step/sampler/guidance/seed resolution (F-117): `req.sampler == "lightning"` selects
        // the few-step recipe (its matching Edit Lightning LoRA must be supplied via `spec.adapters`),
        // else the production resolution-dependent schedule.
        let (out_w, out_h) = (req.width, req.height);
        let mut params = resolve_run_params(req, out_w, out_h)?;
        if let Some(run) = run {
            params.base_seed = run.plan().base_seed();
        }
        mlx_gen::image_execution::scalar("qwen-image.guidance", params.guidance);
        mlx_gen::image_execution::policy_debug("qwen-image.lightning", &params.is_lightning);
        let lifetimes = crate::memory_strategy::component_lifetimes(MODEL_ID)?;
        let driver = self.residency.stage_driver(
            execution,
            lifetimes,
            self.residency.is_sequential(),
            false,
        )?;
        let mut actual_steps = 0u32;
        // Phase A: reference + prompts → conditioning embeds (epic 10834 Phase 1, sc-11006; sc-11125).
        // Under `Sequential` the shared seam loads the Qwen2.5-VL encoder, runs the vision tower over
        // the reference + the LM over pos/neg, materializes, then DROPS it + `clear_cache()` so its
        // ~16 GB frees before the DiT/VAE load below. Under `Resident` it borrows the warm encoder. The
        // encode carries no RNG, so ordering it before the dual-latent VAE-encode is byte-identical.
        let output = driver.run_two_phase(
            &req.cancel,
            req.use_pid(),
            on_progress,
            |vl: &QwenVisionLanguageEncoder| {
                let encode_body = || -> Result<_> {
                    let encoded = self.encode_phase_a(vl, req, params.guidance == 1.0)?;
                    crate::pipeline::finish_conditioning(req, MODEL_ID, || {
                        let policy = MlxExecPolicy::new();
                        match &encoded.1 {
                            Some(neg) => policy.materialize_all([&encoded.0, neg])?,
                            None => policy.materialize(&encoded.0)?,
                        }
                        Ok(())
                    })?;
                    Ok(encoded)
                };
                match run {
                    Some(run) => run.encode(encode_body),
                    None => encode_body(),
                }
            },
            // The shared boundary already forced the vision tower and LM while the VL encoder was
            // alive, including Resident requests; Sequential has nothing left before its text drop.
            |_| Ok(()),
            // ── Establish the heavy render components (edit DiT + VAE + PiD) and run the dual-latent
            // VAE-encode + denoise/decode body once against the `heavy` borrow — identical for both.
            |heavy_owned, enc, on_progress| {
                let heavy = heavy_owned.as_ref();
                let (pos, neg) = enc;
                let references = reference_images(req);
                let last = *references.last().expect("validated non-empty");

                // VL condition / dual-latent reference resolution (~384² area, /32). The fork's
                // `_compute_dimensions` derives all dims from `image_paths[-1]`, so the dual-latent resolution
                // comes from the **last** reference's aspect (identical to the first when the references share
                // an aspect ratio, the common case).
                let (vl_w, vl_h) = condition_resize_dims(last.width as usize, last.height as usize);

                // Dual-latent references (static across steps + samples): VAE-encode **each** reference at the
                // VL resolution, pack, and concatenate over the sequence axis — one `cond_grid` per reference
                // so the MMDiT RoPE spans `[noise] + references` (fork
                // `QwenEditUtil.create_image_conditioning_latents` + `forward_multi`). This is a deterministic
                // VAE encode, independent of `pos`/`neg`, so under `Sequential` running it here — after the VL
                // drop, with the VAE just loaded — is byte-identical to the Resident order (same hoist
                // argument as the T2I img2img `encode_init_latents`).
                let mut packed = Vec::with_capacity(references.len());
                let mut cond_grids = Vec::with_capacity(references.len());
                for im in &references {
                    let (latents, grid) = encode_reference_latents(
                        heavy.vae,
                        image_input(im),
                        vl_w as u32,
                        vl_h as u32,
                    )?;
                    packed.push(latents);
                    cond_grids.push(grid);
                }
                let static_latents = if packed.len() == 1 {
                    packed.pop().expect("len checked")
                } else {
                    concatenate_axis(&packed.iter().collect::<Vec<_>>(), 1)?
                };

                // Decode seam (sc-7845) + `from_ldm` early-stop (sc-7993): the partially-denoised x_k at the
                // achieved σ (truncated schedule) when use_pid + pid_capture_sigma; else the clean σ=0 path.
                // Edit denoises from full noise (no img2img init), so `start_step = 0`.
                let (capture_sigma, keep) = flow_capture_for_request(req, &params.sigmas, 0);
                let pid_decoder = resolve_pid_decoder_at_sigma(
                    heavy.pid,
                    req,
                    params.base_seed,
                    MODEL_ID,
                    capture_sigma,
                )?;
                let denoise_sigmas = &params.sigmas[..keep];
                actual_steps = denoise_sigmas.len().saturating_sub(1) as u32;
                let decoder = pid_decoder
                    .as_ref()
                    .map(|decoder| decoder as &dyn LatentDecoder)
                    .or_else(|| {
                        heavy
                            .alternate_decoder
                            .map(|decoder| decoder as &dyn LatentDecoder)
                    });
                if let Some(run) = run {
                    run.begin_rendering()?;
                }
                let images = crate::pipeline::decode_and_collect_with_run(
                    heavy.vae,
                    decoder,
                    decode_tiling.as_ref(),
                    req,
                    MODEL_ID,
                    req.count,
                    params.base_seed,
                    out_w,
                    out_h,
                    run,
                    on_progress,
                    |seed, progress| {
                        let noise = create_noise(seed, out_w, out_h)?;
                        let latents =
                            crate::pipeline::denoise_edit_with_progress_windowed_pag_and_run(
                                heavy.transformer,
                                params.sampler_name.as_deref(),
                                denoise_sigmas,
                                seed,
                                noise,
                                &static_latents,
                                &cond_grids,
                                &pos,
                                neg.as_ref(),
                                params.guidance,
                                out_w,
                                out_h,
                                attention_budget,
                                block_window,
                                resolved_pag.as_ref(),
                                resolved_nag,
                                run,
                                &req.cancel,
                                &req.preview,
                                progress,
                            )?;
                        crate::pipeline::calibration_fault(
                            req,
                            mlx_gen::gen_core::MemoryPhase::Denoise,
                            MODEL_ID,
                        )?;
                        Ok(latents)
                    },
                )?;
                if let Some(run) = run {
                    run.finish_rendering();
                }
                Ok(GenerationOutput::Images(images))
            },
        )?;
        Ok(gen_core::GenerationReport {
            pag: resolved_pag
                .as_ref()
                .map(|p| p.execution_report(actual_steps)),
            nag: resolved_nag.map(|n| n.execution_report(actual_steps)),
            ..gen_core::GenerationReport::from_output(output)
        })
    }
}

pub fn compile_trajectory_for(req: &GenerationRequest) -> gen_core::Result<gen_core::RenderPlan> {
    let desc = descriptor();
    validate_request(MODEL_ID, &desc.capabilities, req)?;
    validate_reference_images(req)?;
    let params = resolve_run_params(req, req.width, req.height)?;
    let (capture_sigma, keep) = flow_capture_for_request(req, &params.sigmas, 0);
    let executed = params.sigmas[..keep].to_vec();
    let executed_steps = executed.len().saturating_sub(1);
    let solver = gen_core::sampling::canonical_solver_or_euler(params.sampler_name.as_deref());
    let pass = gen_core::render::PackedImagePass {
        pixel_stride: SIZE_MULTIPLE,
        token_width: 64,
        sampler: solver.name(),
        guidance: params.guidance,
        sigmas: executed,
        executed_steps,
        capture_sigma,
    };
    gen_core::RenderPlan::packed_image_trajectory(&desc, req, pass)
}

pub fn compile_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    crate::model::validate_plan_load_spec(spec, MODEL_ID)?;
    compile_trajectory_for(req).map(|plan| Some(plan.bind_load(spec)))
}

pub const RENDER_PLAN_REGISTRATION: gen_core::RenderPlanRegistration =
    gen_core::RenderPlanRegistration {
        provider_id: MODEL_ID,
        compile: compile_render_plan,
    };

/// Borrow an [`Image`] as an [`ImageInput`] (RGB uint8 HWC) for the preprocess/VAE-encode paths.
fn image_input(im: &Image) -> ImageInput<'_> {
    ImageInput {
        data: &im.pixels,
        height: im.height as usize,
        width: im.width as usize,
    }
}

/// The conditioning reference images, in order — a single `Reference` or every `MultiReference`
/// image. The first drives the text/VL prompt embeds (fork `use_picture_prefix=False`); all of them
/// are VAE-encoded into the dual-latent sequence.
fn reference_images(req: &GenerationRequest) -> Vec<&Image> {
    let mut out = Vec::new();
    for c in &req.conditioning {
        match c {
            Conditioning::Reference { image, .. } => out.push(image),
            Conditioning::MultiReference { images } => out.extend(images.iter()),
            _ => {}
        }
    }
    out
}

/// Require at least one reference image, each with nonzero dims and a `w*h*3` pixel buffer. The edit
/// path feeds reference pixels straight into `resize_bicubic_u8`/`resize_lanczos_u8` (which index
/// `src[(y*in_w + x)*3 + ch]`) and `condition_resize_dims` (which divides by the dims), so an
/// undersized buffer panics OOB, an oversized one reads garbage, and a zero dimension yields NaN dims
/// — exactly what the T2I path already rejects in `preprocess_init_image` (F-112). Validate once here,
/// at the request boundary, so a malformed `qwen_image_edit` request errors cleanly instead of
/// crashing the engine.
fn validate_reference_images(req: &GenerationRequest) -> Result<()> {
    let refs = reference_images(req);
    if refs.is_empty() {
        return Err(Error::Msg(
            "qwen_image_edit requires a Reference or MultiReference conditioning image".into(),
        ));
    }
    for img in refs {
        let (w, h) = (img.width as usize, img.height as usize);
        if w == 0 || h == 0 {
            return Err(Error::Msg(format!(
                "qwen_image_edit: reference image has a zero dimension ({w}x{h})"
            )));
        }
        if img.pixels.len()
            != mlx_gen::gen_core::imageops::checked_image_buffer_len(w, h, 3).unwrap_or(usize::MAX)
        {
            return Err(Error::Msg(format!(
                "qwen_image_edit: reference image pixel buffer {} != {w}x{h}x3",
                img.pixels.len()
            )));
        }
        // An extreme aspect ratio (a thin strip) survives the nonzero-dims check above but rounds
        // a condition-resize side down to 0 (`round_ties_even(side/32) == 0`), which then feeds a
        // zero-dim resize / `sqrt(minp/0)` downstream → empty latents or NaN. Reject it here so the
        // dual-latent (`last`) and VL (`first`) reference dims are both validated (F-005).
        let (cw, ch) = condition_resize_dims(w, h);
        if cw == 0 || ch == 0 {
            return Err(Error::Msg(format!(
                "qwen_image_edit: reference image aspect ratio ({w}x{h}) is too extreme; its \
                 condition-resize collapses to a zero dimension ({cw}x{ch})"
            )));
        }
    }
    Ok(())
}

pub const MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration =
    mlx_gen::gen_core::MemoryRegistration {
        provider_id: MODEL_ID,
        contract: |spec| crate::memory_strategy::memory_strategy_contract(MODEL_ID, spec),
        safety_check: crate::memory_strategy::registered_safety_check,
    };
pub const MEMORY_EXECUTION_REGISTRATION: mlx_gen::gen_core::MemoryExecutionRegistration =
    mlx_gen::gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: crate::memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            crate::memory_strategy::registered_prepare_execution(MODEL_ID, spec, contract, context)
        },
    };

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::Modality;

    #[test]
    fn descriptor_is_qwen_image_edit() {
        let d = descriptor();
        assert_eq!(d.id, "qwen_image_edit");
        assert_eq!(d.modality, Modality::Image);
        assert!(d.capabilities.accepts(ConditioningKind::Reference));
        assert!(d.capabilities.accepts(ConditioningKind::MultiReference));
        assert!(!d.capabilities.accepts(ConditioningKind::Depth));
    }

    #[test]
    fn load_accepts_q8_spec() {
        // Q8 is wired (transformer-only, slice 7b): a Q8 spec must get past the quant gate and fail
        // later on the missing snapshot, not on quantization being unsupported.
        let spec =
            LoadSpec::new(WeightsSource::Dir("/nonexistent".into())).with_quant(mlx_gen::Quant::Q8);
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(!err.contains("not wired"), "got: {err}");
    }

    #[test]
    fn load_rejects_single_file() {
        // A single-file source is rejected up front (the snapshot-dir guard), for both residencies.
        let spec = LoadSpec::new(WeightsSource::File("/tmp/q.safetensors".into()));
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(err.contains("snapshot directory"), "got: {err}");
    }

    #[test]
    fn generate_requires_a_reference_image() {
        let caps = descriptor().capabilities;
        // A valid-size request with no Reference conditioning fails validation.
        let req = GenerationRequest {
            prompt: "make it autumn".into(),
            ..Default::default()
        };
        // validate_request (size/conditioning) passes, but the edit generator needs a reference.
        assert!(validate_request(descriptor().id, &caps, &req).is_ok());
        assert!(reference_images(&req).is_empty());
    }

    #[test]
    fn validate_reference_images_rejects_bad_buffers() {
        use mlx_gen::Conditioning;
        let reference = |image| GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image,
                strength: None,
            }],
            ..Default::default()
        };

        // No reference at all.
        assert!(validate_reference_images(&GenerationRequest::default()).is_err());

        // Short pixel buffer (would index OOB in the resize inner loop).
        let short = reference(Image {
            width: 8,
            height: 8,
            pixels: vec![0u8; 8 * 8 * 3 - 1],
        });
        assert!(validate_reference_images(&short)
            .unwrap_err()
            .to_string()
            .contains("pixel buffer"));

        // Oversized buffer (would silently read garbage).
        let long = reference(Image {
            width: 8,
            height: 8,
            pixels: vec![0u8; 8 * 8 * 3 + 5],
        });
        assert!(validate_reference_images(&long).is_err());

        // Zero dimension (would drive condition_resize_dims to NaN).
        let zero = reference(Image {
            width: 0,
            height: 8,
            pixels: Vec::new(),
        });
        assert!(validate_reference_images(&zero)
            .unwrap_err()
            .to_string()
            .contains("zero dimension"));

        // A well-formed reference passes. One bad image in a MultiReference still fails.
        let good_img = Image {
            width: 8,
            height: 8,
            pixels: vec![0u8; 8 * 8 * 3],
        };
        assert!(validate_reference_images(&reference(good_img.clone())).is_ok());
        let mixed = GenerationRequest {
            conditioning: vec![Conditioning::MultiReference {
                images: vec![
                    good_img,
                    Image {
                        width: 8,
                        height: 8,
                        pixels: vec![0u8; 4],
                    },
                ],
            }],
            ..Default::default()
        };
        assert!(validate_reference_images(&mixed).is_err());
    }

    #[test]
    fn reference_images_collects_single_and_multi() {
        use mlx_gen::Conditioning;
        let img = |w| Image {
            width: w,
            height: 8,
            pixels: vec![0u8; (w * 8 * 3) as usize],
        };
        // A single `Reference` yields one image.
        let single = GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: img(8),
                strength: None,
            }],
            ..Default::default()
        };
        assert_eq!(reference_images(&single).len(), 1);
        // `MultiReference` yields every image, in order (first drives the text path, last the dims).
        let multi = GenerationRequest {
            conditioning: vec![Conditioning::MultiReference {
                images: vec![img(8), img(16), img(24)],
            }],
            ..Default::default()
        };
        let got = reference_images(&multi);
        assert_eq!(got.len(), 3);
        assert_eq!(got[0].width, 8);
        assert_eq!(got.last().unwrap().width, 24);
    }

    fn sealed_then_mutated_language_source(
        policy: OffloadPolicy,
    ) -> (
        tempfile::TempDir,
        LoadSpec,
        mlx_gen::gen_core::ValidatedEncoderSource,
    ) {
        let fixture = tempfile::tempdir().unwrap();
        let contract = crate::active_encoder_contract();
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &fixture.path().join("text_encoder"),
            contract,
            crate::active_vision_encoder_contract(),
        )
        .unwrap();
        let alternate = fixture.path().join("alternate-language");
        gen_core_testkit::write_encoder_contract_fixture(&alternate, contract).unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(fixture.path().to_path_buf()))
            .with_text_encoder(WeightsSource::Dir(alternate.clone()))
            .with_offload_policy(policy);
        let source = contract.source_for_load(&spec, fixture.path()).unwrap();
        std::fs::write(alternate.join("config.json"), b"{}\n").unwrap();
        (fixture, spec, source)
    }

    #[test]
    fn build_residency_sequential_defers_all_component_loads() {
        let _guard = crate::scoped_bounded_encoder_contract();
        let (_fixture, spec, source) =
            sealed_then_mutated_language_source(OffloadPolicy::Sequential);
        let residency = build_residency_with_source(&spec, source).unwrap();
        assert!(residency.is_sequential());
    }

    /// SW-7522: the loaded generator reports the condition-size NAG price, with the negative edit
    /// caption's image pads, through `Generator::request_nag_workspace_bytes`. Loaded weight-free:
    /// a bounded encoder fixture, header-only transformer/VAE files and a `Sequential` residency
    /// that defers every component load.
    #[test]
    fn loaded_edit_generator_prices_nag_at_the_condition_size() {
        let _guard = crate::scoped_bounded_encoder_contract();
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("qwen-edit");
        for component in ["transformer", "vae"] {
            let dir = root.join(component);
            std::fs::create_dir_all(&dir).unwrap();
            let mut header =
                br#"{"probe":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#.to_vec();
            while !header.len().is_multiple_of(8) {
                header.push(b' ');
            }
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend([0_u8; 2]);
            std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
        }
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &root.join("text_encoder"),
            crate::active_encoder_contract(),
            crate::active_vision_encoder_contract(),
        )
        .unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(root))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization);
        let generator = load(&spec).expect("a Sequential edit load defers every weight");

        let mut req = GenerationRequest {
            prompt: "relight portrait".into(),
            width: 256,
            height: 256,
            count: 1,
            guidance: Some(1.0),
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![128; 64 * 64 * 3],
                },
                strength: None,
            }],
            ..Default::default()
        };
        assert_eq!(generator.request_nag_workspace_bytes(&req).unwrap(), None);
        req.features.nag = Some(gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        });
        let priced = generator
            .request_nag_workspace_bytes(&req)
            .unwrap()
            .expect("active NAG is priced");
        // 576 condition rows for the reference; the negative caption's 1024 + 196 pad rows are
        // capped at the 1058 - 64 = 994 rows the edit encode keeps.
        assert_eq!(
            priced,
            crate::model::QWEN_IMAGE_NAG_WORKSPACE
                .incremental_workspace_bytes(256, 256, 1, 2048, 994, 576)
        );
        let default = gen_core::nag_request_workspace_bytes(
            &generator.descriptor().capabilities,
            &req,
            gen_core::NagRequestShape::of(&req),
        )
        .unwrap()
        .unwrap();
        assert!(priced > default);
        req.features.nag.as_mut().unwrap().phi = 0.0;
        assert_eq!(generator.request_nag_workspace_bytes(&req).unwrap(), None);
    }

    #[test]
    fn build_residency_resident_eagerly_invokes_the_text_loader() {
        let _guard = crate::scoped_bounded_encoder_contract();
        let (_fixture, spec, source) = sealed_then_mutated_language_source(OffloadPolicy::Resident);
        let error = build_residency_with_source(&spec, source)
            .err()
            .expect("Resident must eagerly invoke the production edit text loader")
            .to_string();
        assert!(error.contains("changed after load"), "{error}");
    }
}
