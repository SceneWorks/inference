//! Native Candle/CUDA transformer-only MOSS Base/SFT training. Source checkpoint precision is
//! independent of compute precision; frozen Qwen/VAE conditioning is cached before backward.
#[cfg(feature = "test-support")]
mod audit;
mod recovery;
#[cfg(feature = "test-support")]
use gen_core_testkit::moss_training_probe::{RunProbe, TrainingProbe};

use crate::{
    loader::{load_weights_cancellable, Sources},
    text_encoder::{self, Conditioning},
    training_memory as admission,
    transformer::{check_cancel, Geometry, Transformer},
};
use candle_gen::candle_core::{backprop::GradStore, DType, Device, Tensor};
use candle_gen::gen_core::{
    self, CancelFlag, LoadSpec, Modality, Trainer, TrainerDescriptor, TrainingConfig,
    TrainingOutput, TrainingProgress, TrainingRequest,
};
use candle_gen::train::{
    checkpoint,
    dataset::canvas_image_tensor,
    flow_match::{prepared_subject_mask_weight, sample_noise},
    lora::{self, LoraSet},
    optim::{accumulate_grads, scale_grads, TrainOptimizer},
    schedule::{lr_multiplier, schedule_updates},
};
use candle_gen::{CandleError, Result};
use gen_core_moss_image::{moss_image::*, moss_image_training as contract};
use std::{collections::HashMap, path::Path};

fn descriptor(variant: MossImageVariant) -> TrainerDescriptor {
    TrainerDescriptor {
        id: variant.provider_id(),
        family: "moss_image",
        backend: "candle",
        modality: Modality::Image,
        supports_lora: true,
        supports_lokr: true,
        supports_control: false,
        supports_full_finetune: false,
        max_reference_images: 0,
        techniques: gen_core::train::TrainingTechniques {
            resolution_buckets: true,
            subject_mask_loss: true,
            ..gen_core::train::TrainingTechniques::ADAPTER_NOISE
        },
    }
}
fn base_descriptor() -> TrainerDescriptor {
    descriptor(MossImageVariant::Base)
}
fn sft_descriptor() -> TrainerDescriptor {
    descriptor(MossImageVariant::Sft)
}
fn load_base(spec: &LoadSpec) -> Result<Box<dyn Trainer>> {
    Ok(Box::new(MossImageTrainer::load_on_device(
        MossImageVariant::Base,
        spec,
        candle_gen::default_device()?,
    )?))
}
fn load_sft(spec: &LoadSpec) -> Result<Box<dyn Trainer>> {
    Ok(Box::new(MossImageTrainer::load_on_device(
        MossImageVariant::Sft,
        spec,
        candle_gen::default_device()?,
    )?))
}
candle_gen::register_trainer! { pub(crate) const BASE_REGISTRATION = base_descriptor => load_base }
candle_gen::register_trainer! { pub(crate) const SFT_REGISTRATION = sft_descriptor => load_sft }

/// Header-only lazy trainer. Device identity is supplied by the allocator, never inferred from a
/// physical index. The optional native budget is also the explicit CPU numerical-oracle boundary.
pub struct MossImageTrainer {
    #[cfg(feature = "test-support")]
    test_probe: Option<TrainingProbe>,
    descriptor: TrainerDescriptor,
    variant: MossImageVariant,
    sources: Sources,
    facts: admission::FootprintFacts,
    device: Device,
    memory_budget_override: Option<u64>,
}
struct Preparation {
    plan: contract::recovery::DataPlan,
    estimate: admission::MemoryEstimate,
    budget: u64,
    host_budget: u64,
    #[cfg(feature = "test-support")]
    evaluation: Option<audit::Snapshot>,
}
fn admission_error(e: admission::AdmissionError) -> CandleError {
    CandleError::Unsupported(e.to_string())
}
fn admitted_load<T>(
    estimate: &admission::MemoryEstimate,
    budget: u64,
    load: impl FnOnce() -> Result<T>,
) -> Result<T> {
    estimate.check_all(budget).map_err(admission_error)?;
    load()
}
impl MossImageTrainer {
    pub fn load_on_device(
        variant: MossImageVariant,
        spec: &LoadSpec,
        device: Device,
    ) -> Result<Self> {
        if !spec.adapters.is_empty() {
            return Err(CandleError::Msg(
                "MOSS training requires the exact unadapted Base/SFT parent checkpoint".into(),
            ));
        }
        let sources = Sources::selected(
            variant,
            spec,
            if spec.components.contains_key(DMD_LORA_COMPONENT) {
                MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16)
            } else {
                MossImageAcceleration::Off
            },
        )?;
        Self::from_sources(variant, sources, device)
    }
    pub(crate) fn from_sources(
        variant: MossImageVariant,
        sources: Sources,
        device: Device,
    ) -> Result<Self> {
        let facts = admission::FootprintFacts::from_sources(&sources).map_err(admission_error)?;
        Ok(Self {
            descriptor: descriptor(variant),
            variant,
            sources,
            facts,
            device,
            memory_budget_override: None,
            #[cfg(feature = "test-support")]
            test_probe: None,
        })
    }
    /// Zero is a zero budget, never a guard bypass. This is not a generic request user-cap field.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn set_test_probe(&mut self, probe: Option<TrainingProbe>) {
        self.test_probe = probe;
    }
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn test_memory_plan(&self, req: &TrainingRequest) -> Result<serde_json::Value> {
        let estimate = self.prepare(req)?.estimate;
        Ok(
            serde_json::json!({"load_bytes":estimate.load,"cast_bytes":estimate.cast,"cache_bytes":estimate.cache,"backward_bytes":estimate.backward,"preview_bytes":estimate.preview,"checkpoint_bytes":estimate.checkpoint,"encoder_only_peak_bytes":admission::encoder_work(&self.facts.encoder_config,4096).map_err(admission_error)?.checked_add(self.facts.encoder_bytes).and_then(|n|n.checked_add(self.facts.largest_source_shard)).ok_or_else(||CandleError::Msg("encoder-only peak overflow".into()))?,"host_staging_peak_bytes":estimate.host_peak_bytes,"tensor_peak_bytes":estimate.peak(),"context_tokens":estimate.context_token_bound,"source_shard_bytes":self.facts.largest_source_shard,"encoder_resident_bytes":self.facts.encoder_bytes,"vae_resident_bytes":self.facts.vae_bytes,"trainable_elements":estimate.trainable_elements,"cache_bytes_persistent":estimate.cache_bytes}),
        )
    }
    pub fn set_memory_budget_override(&mut self, bytes: Option<u64>) {
        self.memory_budget_override = bytes;
    }
    fn budget(&self, req: &TrainingRequest) -> Result<u64> {
        // Only the explicitly selected CPU numerical oracle has no CUDA physical discovery.
        // A runtime override is a lower ceiling on a real device, never a VRAM substitute.
        let (physical, total) = match (&self.device, self.memory_budget_override) {
            // Explicit CPU numerical-reference domain; this is not physical GPU evidence.
            (Device::Cpu, Some(bytes)) => (admission::resolve_budget(Some(bytes), 0), bytes),
            _ => {
                let (discovered, total) =
                    admission::device_memory_budget(&self.device).map_err(admission_error)?;
                (
                    self.memory_budget_override
                        .map_or(discovered, |limit| discovered.min(limit)),
                    total,
                )
            }
        };
        gen_core::train::effective_memory_budget_with_fraction(
            physical,
            Some(total),
            req.config.memory_limit_bytes,
            req.config.memory_limit_fraction,
        )
        .map_err(Into::into)
    }
    fn basic(&self, req: &TrainingRequest) -> Result<()> {
        self.sources
            .assets(contract::preview_acceleration(self.variant, &req.config)?)?;
        validate_request(&self.descriptor, req, self.sources.config.num_layers)?;
        self.sources.ensure_unchanged()?;
        check_cancel(&req.cancel)
    }
    fn prepare(&self, req: &TrainingRequest) -> Result<Preparation> {
        let budget = self.budget(req)?;
        let minimal = self
            .facts
            .backbone_elements
            .checked_mul(2)
            .ok_or_else(|| CandleError::Msg("minimum backbone residency overflow".into()))?;
        if minimal > budget {
            return Err(CandleError::Unsupported(
                "frozen backbone alone exceeds the physical device/user cap".into(),
            ));
        }
        let available = contract::recovery::host::available_bytes()?;
        let host_budget = if self.device.is_cpu() {
            available.min(budget)
        } else {
            available
        };
        contract::recovery::admit_conditioning_preprocess(
            req,
            host_budget,
            self.facts.host_metadata_bytes,
        )?;
        let plan = contract::recovery::DataPlan::from_request_budget(req, host_budget)?;
        let mut shape = admission::EstimateRequest::from_request(req)
            .map_err(admission_error)?
            .with_plan(req, &plan)
            .map_err(admission_error)?;
        shape.reference_attention_supported = self.device.is_cpu() || self.device.is_cuda();
        shape.context_tokens = text_encoder::token_bound(&self.sources, req, host_budget)?;
        #[cfg(feature = "test-support")]
        let evaluation = self
            .test_probe
            .as_ref()
            .map(|probe| audit::Snapshot::new(req, probe.evaluation(), host_budget))
            .transpose()?;
        #[cfg(feature = "test-support")]
        if let Some(evaluation) = &evaluation {
            let tokens =
                text_encoder::token_bound(&self.sources, &evaluation.request, host_budget)?;
            let geometry = &evaluation.plan.entries[0];
            shape.context_tokens = shape.context_tokens.max(tokens);
            shape.evaluation_context_tokens = tokens;
            shape.evaluation_canvas = Some((u64::from(geometry.width), u64::from(geometry.height)));
            shape.audit_workspace_bytes =
                gen_core_testkit::moss_training_probe::AUDIT_WORKSPACE_BYTES;
            shape.decode_bytes = shape
                .decode_bytes
                .max(evaluation.plan.decode_buffer_bound()?);
            shape.dataset_metadata_bytes = shape
                .dataset_metadata_bytes
                .checked_add(contract::recovery::DataPlan::metadata_bound(
                    &evaluation.request,
                )?)
                .ok_or_else(|| CandleError::Msg("evaluation metadata overflow".into()))?;
        }
        let estimate = admission::estimate(&self.facts, &shape).map_err(admission_error)?;
        estimate.check_all(budget).map_err(admission_error)?;
        estimate
            .check_host(host_budget, self.device.is_cpu())
            .map_err(admission_error)?;
        recovery::validate_resume_plan(req, &self.sources.source_identity(self.variant), &plan)?;
        Ok(Preparation {
            plan,
            estimate,
            budget,
            host_budget,
            #[cfg(feature = "test-support")]
            evaluation,
        })
    }
}
impl Trainer for MossImageTrainer {
    fn descriptor(&self) -> &TrainerDescriptor {
        &self.descriptor
    }
    fn validate(&self, req: &TrainingRequest) -> gen_core::Result<()> {
        let policy = recovery::job_policy(self.descriptor.id, self.device.is_cuda(), req)?;
        candle_gen::train::policy::with_job_policy(policy, || {
            self.basic(req)?;
            self.prepare(req)?;
            Ok(())
        })
    }
    fn train(
        &mut self,
        req: &TrainingRequest,
        progress: &mut dyn FnMut(TrainingProgress),
    ) -> gen_core::Result<TrainingOutput> {
        let policy = recovery::job_policy(self.descriptor.id, self.device.is_cuda(), req)?;
        candle_gen::train::policy::with_job_policy(policy, || {
            let mut isolated_progress = |event| {
                candle_gen::train::policy::without_production_profile(|| progress(event));
            };
            self.train_scoped(req, &mut isolated_progress)
        })
    }
}
impl MossImageTrainer {
    fn train_scoped(
        &mut self,
        req: &TrainingRequest,
        progress: &mut dyn FnMut(TrainingProgress),
    ) -> gen_core::Result<TrainingOutput> {
        self.basic(req)?;
        let prepared = self.prepare(req)?;
        #[cfg(feature = "test-support")]
        let probe = self
            .test_probe
            .as_ref()
            .map(|p| p.begin(self.device.is_cpu()))
            .transpose()?;
        #[cfg(feature = "test-support")]
        if let Some(probe) = &probe {
            probe.bind_request(
                req,
                &prepared.plan,
                &self.sources.source_identity(self.variant),
            )?;
        }
        #[cfg(feature = "test-support")]
        let result = self.train_impl(req, progress, prepared, probe.clone());
        #[cfg(not(feature = "test-support"))]
        let result = self.train_impl(req, progress, prepared);
        // Drain the actual owned context even on cancellation/error, after run locals drop.
        let synchronized = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        );
        let result = match synchronized {
            Ok(()) => result,
            Err(error) => Err(error),
        };
        #[cfg(feature = "test-support")]
        if let Some(probe) = probe {
            probe.finish(result.as_ref().err().map(ToString::to_string))?;
        }
        result.map_err(Into::into)
    }
}

fn validate_request(
    d: &TrainerDescriptor,
    req: &TrainingRequest,
    layers: usize,
) -> gen_core::Result<()> {
    gen_core_train::validate_control_request(d, req)?;
    gen_core_train::validate_full_finetune_request(d, req)?;
    gen_core_train::validate_training_techniques(d, req)?;
    gen_core_train::validate_edit_request(d, req)?;
    let c = &req.config;
    if !req.file_name.ends_with(".safetensors") {
        return Err(gen_core::Error::Unsupported(
            "MOSS adapter output must use .safetensors".into(),
        ));
    }
    let refuse = |s: &str| gen_core::Error::Unsupported(format!("MOSS training: {s}"));
    if req.items.is_empty()
        || c.steps == 0
        || c.rank == 0
        || c.batch_size == 0
        || c.gradient_accumulation == 0
    {
        return Err(refuse(
            "requires dataset and positive steps/rank/batch/accumulation",
        ));
    }
    if !c.alpha.is_finite()
        || c.alpha <= 0.
        || !c.learning_rate.is_finite()
        || c.learning_rate <= 0.
        || !c.weight_decay.is_finite()
        || c.weight_decay < 0.
    {
        return Err(refuse(
            "alpha/lr must be finite positive and weight decay finite nonnegative",
        ));
    }
    if !TrainOptimizer::is_supported(&c.optimizer) {
        return Err(refuse(&format!("unsupported optimizer {}", c.optimizer)));
    }
    compute_dtype(c)?;
    if ![
        "",
        "default",
        contract::SAMPLER,
        "moss_stage3",
        "sigmoid",
        "linear",
        "uniform",
        "weighted",
        "shift",
    ]
    .contains(&c.timestep_type.as_str())
    {
        return Err(refuse(&format!(
            "unknown timestep policy {}",
            c.timestep_type
        )));
    }
    if ![
        "balanced",
        "none",
        "neutral",
        "high",
        "high_noise",
        "favor_high_noise",
        "low",
        "low_noise",
        "favor_low_noise",
    ]
    .contains(&c.timestep_bias.as_str())
    {
        return Err(refuse("unknown timestep bias"));
    }
    if !["mse", "l2", "mae", "l1"].contains(&c.loss_type.as_str()) {
        return Err(refuse("loss must be mse/l2 or mae/l1"));
    }
    if c.decompose_factor != -1 && c.decompose_factor <= 0 {
        return Err(refuse("LoKr decomposition must be -1 (auto) or positive"));
    }
    contract::caption_dropout(c)?;
    for (key, value) in &c.model_options {
        if key != "caption_dropout_rate"
            // Prodigy's d_coef (SW-7507), validated by `validate_training_techniques` above.
            && key != gen_core_train::MODEL_OPTION_PRODIGY_D_COEF
            && (key != "vae_posterior" || value.as_str() != Some(contract::POSTERIOR))
        {
            return Err(refuse(&format!(
                "unsupported model option {key}={value}; posterior is {}",
                contract::POSTERIOR
            )));
        }
    }
    if c.sample_every > 0
        && !c.sample_prompts.is_empty()
        && (c.sample_steps == 0 || !c.sample_guidance_scale.is_finite())
    {
        return Err(refuse(
            "preview requires positive steps and finite guidance",
        ));
    }
    if req.file_name.is_empty()
        || Path::new(&req.file_name)
            .file_name()
            .and_then(|s| s.to_str())
            != Some(req.file_name.as_str())
    {
        return Err(refuse("adapter filename must be a single filename"));
    }
    contract::target_paths(layers, &c.lora_target_modules)?;
    Ok(())
}
fn compute_dtype(c: &TrainingConfig) -> gen_core::Result<DType> {
    match c.train_dtype.to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => Ok(DType::BF16),
        "f32" | "float32" | "fp32" => Ok(DType::F32),
        _ => Err(gen_core::Error::Unsupported(
            "MOSS compute dtype must be bf16 or f32; both use FP32 adapter masters/residuals"
                .into(),
        )),
    }
}
fn sampler_name(c: &TrainingConfig) -> &str {
    match c.timestep_type.as_str() {
        "" | "default" | "moss_stage3" => contract::SAMPLER,
        s => s,
    }
}
fn sigma(c: &TrainingConfig, seed: u64) -> Result<f32> {
    let u = contract::unit_draw(seed);
    let mut s = if sampler_name(c) == contract::SAMPLER {
        contract::stage3_sigma(u)?
    } else {
        let normal =
            || -> Result<f32> { Ok(sample_noise(&[1], seed, &Device::Cpu)?.to_vec1::<f32>()?[0]) };
        let sigmoid = |z: f32| 1. / (1. + (-z).exp());
        match c.timestep_type.as_str() {
            "shift" => contract::shifted_sigma(u)?,
            "uniform" | "linear" => u as f32,
            "weighted" => (u as f32 + sigmoid(normal()?)) / 2.,
            _ => sigmoid(normal()?),
        }
        .clamp(0.001, 0.999)
    };
    match c.timestep_bias.as_str() {
        "high" | "high_noise" | "favor_high_noise" => s = s.sqrt(),
        "low" | "low_noise" | "favor_low_noise" => s *= s,
        _ => {}
    }
    Ok(s)
}
fn flow_batch(x0: &Tensor, noise: &Tensor, sigma: f32) -> Result<(Tensor, Tensor, f32)> {
    Ok((
        ((x0 * f64::from(1. - sigma))? + (noise * f64::from(sigma))?)?,
        noise.sub(x0)?,
        1000. * sigma,
    ))
}
#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn loss_grads(
    model: &Transformer,
    set: &LoraSet,
    c: &TrainingConfig,
    x0: &Tensor,
    context: &Tensor,
    noise: &Tensor,
    sigma: f32,
    mask: Option<&Tensor>,
    cancel: &CancelFlag,
) -> Result<(f32, GradStore)> {
    let (loss, grads, _) = loss_grads_with_residency(
        model,
        set,
        c,
        x0,
        context,
        noise,
        sigma,
        mask,
        gen_core_train::block_residency::ResolvedBlockResidency::Resident,
        cancel,
    )?;
    Ok((loss, grads))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn loss_grads_with_residency(
    model: &Transformer,
    set: &LoraSet,
    c: &TrainingConfig,
    x0: &Tensor,
    context: &Tensor,
    noise: &Tensor,
    sigma: f32,
    mask: Option<&Tensor>,
    residency: gen_core_train::block_residency::ResolvedBlockResidency,
    cancel: &CancelFlag,
) -> Result<(
    f32,
    GradStore,
    Option<candle_gen::train::block_swap::BlockSwapDiagnostics>,
)> {
    let (x, target, time) = flow_batch(x0, noise, sigma)?;
    let (loss, grads, diag) = model.loss_and_grads_with_residency(
        &x,
        time,
        context,
        &target,
        mask,
        matches!(c.loss_type.as_str(), "mae" | "l1"),
        c.gradient_checkpointing || residency.is_streamed(),
        residency,
        &set.vars,
        cancel,
    )?;
    // A mathematically zero gradient is valid (including zero-initialized LoRA A), but
    // a missing leaf means the graph was detached. Never silently publish a partial update.
    for (name, var) in set.named_vars() {
        if grads.get(var.as_tensor()).is_none() {
            return Err(CandleError::Msg(format!(
                "MOSS autograd omitted trainable factor {name}; no adapter update was performed"
            )));
        }
    }
    Ok((loss, grads, diag))
}
fn encode_entry(
    req: &TrainingRequest,
    geometry: &contract::recovery::EntryGeometry,
    plan: &contract::recovery::DataPlan,
    host_budget: u64,
    vae: &candle_gen_flux2::vae::Flux2Vae,
    device: &Device,
) -> Result<(Tensor, Option<Tensor>)> {
    check_cancel(&req.cancel)?;
    let source = plan.decode_rgb(geometry.item, host_budget)?;
    let pixels = if req.config.aspect_ratio_buckets.is_empty() {
        // Default path: the plan's aspect-preserving canvas (source box + non-square size).
        let canvas = gen_core_train::canvas::TrainingCanvas {
            crop: geometry.crop_box(),
            width: geometry.width,
            height: geometry.height,
        };
        canvas_image_tensor(&source, &canvas, device)?
    } else {
        let row = gen_core::AspectRatioBucket {
            width: geometry.width,
            height: geometry.height,
            repeats: 1,
        };
        let rgb = gen_core_train::aspect_ratio::resize_rgb(&source, row)?;
        Tensor::from_vec(
            rgb,
            (1, geometry.height as usize, geometry.width as usize, 3),
            &Device::Cpu,
        )?
        .permute((0, 3, 1, 2))?
        .affine(1. / 127.5, -1.)?
        .to_device(device)?
    };
    check_cancel(&req.cancel)?;
    let latent = vae.encode_packed(&pixels)?.detach();
    check_cancel(&req.cancel)?;
    crate::adapters::finite(&latent, "encoded training latent")?;
    let subject = plan.subject_mask(req, geometry.item, host_budget)?;
    let mask = prepared_subject_mask_weight(
        "MOSS",
        subject.as_ref(),
        |_, _| geometry.crop_box(),
        latent.dims(),
        device,
    )?;
    if req.config.subject_mask_loss.is_some() && mask.is_none() {
        return Err(CandleError::Msg(
            "MOSS configured subject mask was not produced".into(),
        ));
    }
    Ok((latent, mask))
}
fn caption(text: &str, trigger: Option<&str>) -> String {
    match trigger.filter(|t| !t.trim().is_empty()) {
        Some(t) if !text.contains(t) => format!("{t}, {text}"),
        _ => text.into(),
    }
}
#[cfg(test)]
pub(super) fn save(
    model: &Transformer,
    set: &LoraSet,
    variant: MossImageVariant,
    req: &TrainingRequest,
    path: &Path,
) -> Result<()> {
    save_with_source(model, set, variant, req, path, None)
}
fn save_with_source(
    model: &Transformer,
    set: &LoraSet,
    variant: MossImageVariant,
    req: &TrainingRequest,
    path: &Path,
    identity: Option<&contract::recovery::RunIdentity>,
) -> Result<()> {
    let c = &req.config;
    for (_, var) in set.named_vars() {
        crate::adapters::finite(var.as_tensor(), "saved factor")?;
    }
    // Validate derived products, not only their finite source factors, after the final update too.
    model.validate_residuals()?;
    let mut meta: HashMap<_, _> = contract::metadata(variant, sampler_name(c))
        .into_iter()
        .collect();
    if let Some(identity) = identity {
        meta.insert(
            "source_checkpoint_identity".into(),
            identity.source_checkpoint.clone(),
        );
        meta.insert(
            "dataset_fingerprint".into(),
            identity.dataset_fingerprint.clone(),
        );
        meta.insert(
            "effective_training_controls".into(),
            identity.effective_config.clone(),
        );
        meta.insert(
            "training_stream_version".into(),
            contract::recovery::STREAM_VERSION.into(),
        );
    }
    if !req.trigger_words.is_empty() {
        meta.insert(
            "triggerWords".into(),
            serde_json::to_string(&req.trigger_words)
                .map_err(|e| CandleError::Msg(e.to_string()))?,
        );
    }
    match set.kind {
        lora::AdapterKind::Lora => lora::save_lora_peft(set, "", &meta, path),
        lora::AdapterKind::Lokr => lora::save_lokr(set, &meta, path),
    }
}
fn token_count(latent: &Tensor) -> Result<u64> {
    let (batch, _, h, w) = latent.dims4()?;
    (batch as u64)
        .checked_mul(h as u64)
        .and_then(|n| n.checked_mul(w as u64))
        .filter(|n| *n > 0)
        .ok_or_else(|| CandleError::Msg("MOSS token count overflow/empty grid".into()))
}
/// Image-token weighting spans the entire optimizer window, including variable bucket areas,
/// all batch items, and the final incomplete accumulation window.
#[derive(Default)]
struct GradientWindow {
    gradients: Option<GradStore>,
    tokens: u64,
}
impl GradientWindow {
    fn add(
        &mut self,
        mut gradients: GradStore,
        vars: &[candle_gen::candle_core::Var],
        tokens: u64,
    ) -> Result<()> {
        if tokens == 0 {
            return Err(CandleError::Msg(
                "MOSS cannot accumulate an empty token grid".into(),
            ));
        }
        self.tokens = self
            .tokens
            .checked_add(tokens)
            .ok_or_else(|| CandleError::Msg("MOSS accumulation token overflow".into()))?;
        scale_grads(&mut gradients, vars, tokens as f64)?;
        accumulate_grads(&mut self.gradients, gradients, vars)
    }
    fn take(&mut self, vars: &[candle_gen::candle_core::Var]) -> Result<GradStore> {
        if self.tokens == 0 {
            return Err(CandleError::Msg(
                "MOSS cannot normalize an empty optimizer window".into(),
            ));
        }
        let mut gradients = self
            .gradients
            .take()
            .ok_or_else(|| CandleError::Msg("MOSS missing accumulation gradients".into()))?;
        scale_grads(&mut gradients, vars, 1. / self.tokens as f64)?;
        self.tokens = 0;
        Ok(gradients)
    }
}
impl MossImageTrainer {
    fn train_impl(
        &mut self,
        req: &TrainingRequest,
        progress: &mut dyn FnMut(TrainingProgress),
        prepared: Preparation,
        #[cfg(feature = "test-support")] probe: Option<RunProbe>,
    ) -> Result<TrainingOutput> {
        let c = &req.config;

        let plan = prepared.plan;
        let estimate = prepared.estimate;
        let budget = prepared.budget;
        let host_budget = prepared.host_budget;
        #[cfg(feature = "test-support")]
        if let Some(probe) = &probe {
            probe.update(|r| r.context_bound = estimate.context_token_bound)?;
        }
        self.sources.ensure_unchanged()?;
        check_cancel(&req.cancel)?;
        progress(TrainingProgress::Preparing);
        progress(TrainingProgress::LoadingModel);
        estimate
            .check(admission::Phase::Load, budget)
            .map_err(admission_error)?;
        let (encoder, vae) = admitted_load(&estimate, budget, || {
            Ok((
                self.sources.text_cancellable(&self.device, &req.cancel)?,
                self.sources
                    .training_vae_cancellable(&self.device, &req.cancel)?,
            ))
        })?;
        estimate
            .check(admission::Phase::Cache, budget)
            .map_err(admission_error)?;

        #[cfg(feature = "test-support")]
        let te_before = if probe.is_some() {
            Some(audit::digest(
                encoder
                    .frozen_training_tensors()
                    .map_err(|e| CandleError::Msg(e.to_string()))?,
                &req.cancel,
            )?)
        } else {
            None
        };
        #[cfg(feature = "test-support")]
        let vae_before = if probe.is_some() {
            Some(audit::digest(vae.frozen_training_tensors(), &req.cancel)?)
        } else {
            None
        };
        #[cfg(feature = "test-support")]
        let evaluation = probe
            .as_ref()
            .map(|p| {
                audit::prepare(
                    &self.sources,
                    prepared
                        .evaluation
                        .as_ref()
                        .expect("admitted heldout snapshot"),
                    p,
                    &encoder,
                    &vae,
                    &self.device,
                    host_budget,
                )
            })
            .transpose()?;
        let fingerprint = contract::recovery::effective_identity(
            req,
            &self.sources.source_identity(self.variant),
            &plan,
        )?;
        let mut cache = Vec::with_capacity(plan.entries.len());
        let mut contexts = Vec::with_capacity(req.items.len());
        for (index, item) in req.items.iter().enumerate() {
            check_cancel(&req.cancel)?;
            progress(TrainingProgress::Caching {
                current: index as u32 + 1,
                total: req.items.len() as u32,
            });
            contexts.push(if c.cache_text_embeddings {
                Some(
                    text_encoder::strings(
                        &self.sources,
                        &encoder,
                        &[caption(&item.caption, c.trigger_word.as_deref())],
                        4096,
                        &self.device,
                        &req.cancel,
                    )?
                    .rows
                    .remove(0)
                    .detach(),
                )
            } else {
                None
            });
            for geometry in plan
                .entries
                .iter()
                .filter(|geometry| geometry.item == contexts.len() - 1)
            {
                check_cancel(&req.cancel)?;
                self.sources.ensure_unchanged()?;
                estimate
                    .check(admission::Phase::Cache, budget)
                    .map_err(admission_error)?;
                cache.push(if c.cache_latents {
                    Some(encode_entry(
                        req,
                        geometry,
                        &plan,
                        host_budget,
                        &vae,
                        &self.device,
                    )?)
                } else {
                    None
                });
            }
        }
        let mut previews = Vec::new();
        if c.sample_every > 0 {
            for prompt in c.sample_prompts.iter().take(4) {
                previews.push((
                    prompt.clone(),
                    text_encoder::strings(
                        &self.sources,
                        &encoder,
                        std::slice::from_ref(prompt),
                        4096,
                        &self.device,
                        &req.cancel,
                    )?
                    .rows
                    .remove(0)
                    .detach(),
                ));
            }
        }
        let negative = if previews.is_empty() && contract::caption_dropout(c)? == 0.0 {
            None
        } else {
            Some(
                text_encoder::strings(
                    &self.sources,
                    &encoder,
                    &[String::new()],
                    4096,
                    &self.device,
                    &req.cancel,
                )?
                .rows
                .remove(0)
                .detach(),
            )
        };
        #[cfg(feature = "test-support")]
        if let Some(probe) = &probe {
            probe.frozen(
                "text_encoder",
                te_before.as_ref().expect("observed encoder"),
                &audit::digest(
                    encoder
                        .frozen_training_tensors()
                        .map_err(|e| CandleError::Msg(e.to_string()))?,
                    &req.cancel,
                )?,
            )?;
            probe.frozen(
                "vae",
                vae_before.as_ref().expect("observed VAE"),
                &audit::digest(vae.frozen_training_tensors(), &req.cancel)?,
            )?;
            for context in contexts
                .iter()
                .flatten()
                .chain(previews.iter().map(|(_, c)| c))
                .chain(negative.iter())
            {
                let tokens = context.dim(1)? as u64;
                probe.update(|r| r.actual_context_max = r.actual_context_max.max(tokens))?;
            }
        }
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        )?;
        let encoder = if c.cache_text_embeddings {
            None
        } else {
            Some(encoder)
        };
        let vae = if c.cache_latents && previews.is_empty() {
            None
        } else {
            Some(vae)
        };
        estimate
            .check(admission::Phase::Cast, budget)
            .map_err(admission_error)?;
        let weights = load_weights_cancellable(
            &self.sources.assets(MossImageAcceleration::Off)?,
            MossImageAssetRole::Transformer,
            &self.device,
            compute_dtype(c)?,
            &[""],
            &req.cancel,
        )?;
        let mut transformer =
            Transformer::load(&weights, Geometry::from(&self.sources.config), None)?;
        #[cfg(feature = "test-support")]
        let frozen_base = if probe.is_some() {
            Some(audit::base_handles(&weights)?)
        } else {
            None
        };
        #[cfg(feature = "test-support")]
        let base_before = frozen_base
            .as_ref()
            .map(|values| audit::digest(values.iter().cloned(), &req.cancel))
            .transpose()?;
        drop(weights);
        estimate
            .check(admission::Phase::Backward, budget)
            .map_err(admission_error)?;
        let set = transformer.training_adapter(c)?;
        let mut opt = candle_gen::train::flow_match::optimizer_from_config(c, set.vars.clone())?;
        let stem = checkpoint::file_stem(&req.file_name);
        let (mut start, mut update) = (0, 0);
        let mut window = GradientWindow::default();
        let mut final_loss = 0.;
        if c.resume {
            estimate
                .check(admission::Phase::Checkpoint, budget)
                .map_err(admission_error)?;
            let (state, pending) =
                recovery::load_complete(req, stem, &plan, &fingerprint, &mut opt, &set)?;
            start = state.step;
            update = state.update;
            final_loss = state.final_loss;
            window = pending;
            transformer.validate_residuals()?;
        }
        let preparation_inputs = plan
            .entries
            .iter()
            .filter_map(|entry| {
                contexts[entry.item].as_ref().map(|context| {
                    (
                        context,
                        entry.height as usize / 16,
                        entry.width as usize / 16,
                    )
                })
            })
            .collect::<Vec<_>>();
        let preparation_bytes = transformer.training_preparation_bytes(&preparation_inputs);
        let preparation_peak = estimate
            .backward
            .max(estimate.preview)
            .saturating_add(preparation_bytes);
        if preparation_peak > budget {
            return Err(CandleError::Msg(format!("MOSS frozen preparation needs {preparation_peak} device bytes including {preparation_bytes} retained cache bytes, budget {budget}")));
        }
        transformer.prepare_training(&preparation_inputs)?;
        let non_block_step_bytes = estimate
            .backward
            .saturating_sub(transformer.resident_bytes())
            .saturating_add(preparation_bytes);
        let residency_plan =
            transformer.block_residency_plan(c, non_block_step_bytes, Some(budget))?;
        let residency = residency_plan.residency;
        if residency.is_streamed() {
            transformer.offload_blocks_to_host()?;
        }
        let (updates, warmup) =
            schedule_updates(c.steps, c.gradient_accumulation, c.lr_warmup_steps);

        #[cfg(feature = "test-support")]
        if let Some(probe) = &probe {
            if let Some(target) = probe.run_start_export_target()? {
                estimate
                    .check(admission::Phase::Checkpoint, budget)
                    .map_err(admission_error)?;
                estimate
                    .check_host(host_budget, self.device.is_cpu())
                    .map_err(admission_error)?;
                save_with_source(
                    &transformer,
                    &set,
                    self.variant,
                    req,
                    &target,
                    Some(&fingerprint),
                )?;
                probe.record_run_start_export(&target, start, update, self.variant)?;
            }
            let factors = audit::factors(&set, &req.cancel)?;
            let loss =
                evaluation
                    .as_ref()
                    .expect("heldout prepared")
                    .loss(&transformer, &set, req)?;
            let observation = evaluation
                .as_ref()
                .expect("heldout prepared")
                .observation(loss, &req.cancel)?;
            probe.update(|r| {
                r.factor_before = factors;
                r.evaluation_before = Some(loss);
                r.prepared_evaluation
                    .get_or_insert_with(Default::default)
                    .before = Some(observation);
            })?;
        }
        for step in start + 1..=c.steps {
            check_cancel(&req.cancel)?;
            plan.verify_inputs()?;
            estimate
                .check(admission::Phase::Backward, budget)
                .map_err(admission_error)?;
            candle_gen::train::profile::cohort_begin_step(&self.device)?;
            let mut batch_loss = 0.;
            let mut batch_tokens = 0u64;
            let draw = plan.batch(step - 1)?;
            for (offset, &entry_index) in draw.entries.iter().enumerate() {
                let geometry = &plan.entries[entry_index];
                let uncached;
                let (latent, mask) = if let Some(cached) = &cache[entry_index] {
                    (&cached.0, cached.1.as_ref())
                } else {
                    uncached = encode_entry(
                        req,
                        geometry,
                        &plan,
                        host_budget,
                        vae.as_ref().expect("uncached latents retain VAE"),
                        &self.device,
                    )?;
                    (&uncached.0, uncached.1.as_ref())
                };
                let index = draw
                    .sample_cursor
                    .checked_add(offset as u64)
                    .ok_or_else(|| CandleError::Msg("MOSS sample draw overflow".into()))?;
                let seed = c.seed.wrapping_add(index.wrapping_mul(2).wrapping_add(1));
                let fresh_context;
                let context = if contract::drop_caption(c, index)? {
                    negative
                        .as_ref()
                        .expect("caption dropout conditioning cached")
                } else if let Some(context) = &contexts[geometry.item] {
                    context
                } else {
                    let item = &req.items[geometry.item];
                    fresh_context = text_encoder::strings(
                        &self.sources,
                        encoder.as_ref().expect("uncached text retains encoder"),
                        &[caption(&item.caption, c.trigger_word.as_deref())],
                        4096,
                        &self.device,
                        &req.cancel,
                    )?
                    .rows
                    .remove(0)
                    .detach();
                    &fresh_context
                };
                let noise = sample_noise(latent.dims(), seed, &self.device)?;
                let (loss, grads, _) = loss_grads_with_residency(
                    &transformer,
                    &set,
                    c,
                    latent,
                    context,
                    &noise,
                    sigma(c, seed ^ 0xd1b54a32d192ed03)?,
                    mask,
                    residency,
                    &req.cancel,
                )?;
                #[cfg(feature = "test-support")]
                if let Some(probe) = &probe {
                    audit::gradients(probe, &grads, &set)?;
                    let tokens = context.dim(1)? as u64;
                    probe.update(|r| r.actual_context_max = r.actual_context_max.max(tokens))?;
                }
                #[cfg(feature = "test-support")]
                if let (Some(probe), Some(mask)) = (&probe, mask) {
                    audit::mask(probe, mask, latent)?;
                }
                let tokens = token_count(latent)?;
                window.add(grads, &set.vars, tokens)?;
                batch_tokens = batch_tokens
                    .checked_add(tokens)
                    .ok_or_else(|| CandleError::Msg("MOSS batch token overflow".into()))?;
                batch_loss += loss * tokens as f32;
            }
            final_loss = batch_loss / batch_tokens as f32;
            if step % c.gradient_accumulation == 0 || step == c.steps {
                let mut grads = window.take(&set.vars)?;
                opt.set_lr_scaled(lr_multiplier(c.lr_scheduler, update, updates, warmup));
                candle_gen::train::profile::cohort_before_update(&grads, &set.vars)?;
                lora::adapter_optimizer_step(&mut opt, &mut grads, &set, c, update, c.seed)?;
                candle_gen::train::profile::cohort_after_update();
                transformer.validate_residuals()?;
                update += 1;
            }
            #[cfg(feature = "test-support")]
            if let Some(probe) = &probe {
                probe.update(|r| r.microsteps.push(step))?;
            }
            candle_gen::train::profile::cohort_end_step(
                &self.device,
                final_loss,
                &set.vars,
                "moss-image",
            )?;
            progress(TrainingProgress::Training {
                step,
                total: c.steps,
                loss: final_loss,
            });
            if c.save_every > 0 && step % c.save_every == 0 && step != c.steps {
                estimate
                    .check(admission::Phase::Checkpoint, budget)
                    .map_err(admission_error)?;
                std::fs::create_dir_all(&req.output_dir)
                    .map_err(|e| CandleError::Msg(e.to_string()))?;
                save_with_source(
                    &transformer,
                    &set,
                    self.variant,
                    req,
                    &req.output_dir
                        .join(checkpoint::checkpoint_filename(stem, step)),
                    Some(&fingerprint),
                )?;
                let state = contract::recovery::RunState::after_step(
                    req,
                    &plan,
                    &fingerprint,
                    step,
                    update,
                    window.tokens,
                    final_loss,
                )?;
                recovery::save_complete(req, stem, &state, &opt, &set, &window)?;
                #[cfg(feature = "test-support")]
                if let Some(probe) = &probe {
                    probe.record_checkpoint(
                        &contract::recovery::resume_bundle_path(
                            &req.output_dir,
                            &req.file_name,
                            step,
                        )?,
                        &req.output_dir
                            .join(checkpoint::checkpoint_filename(stem, step)),
                    )?;
                }
                progress(TrainingProgress::Checkpoint { step });
            }
            if c.sample_every > 0 && step % c.sample_every == 0 && !previews.is_empty() {
                estimate
                    .check(admission::Phase::Preview, budget)
                    .map_err(admission_error)?;
                if residency.is_streamed() {
                    transformer.restore_blocks_to_device()?;
                }
                let mode = contract::preview_acceleration(self.variant, c)?;
                let dmd = if mode != MossImageAcceleration::Off {
                    let assets = self.sources.assets(mode)?;
                    let read = |role| {
                        load_weights_cancellable(
                            &assets,
                            role,
                            &self.device,
                            DType::F32,
                            &[""],
                            &req.cancel,
                        )
                    };
                    let adapter = read(MossImageAssetRole::DmdLora)?;
                    let replacements = read(MossImageAssetRole::DmdTime)?;
                    let dataspace = read(MossImageAssetRole::DmdDataspace)?;
                    Some((
                        transformer.dmd_preview(&adapter, &replacements)?,
                        (
                            dataspace.require("latent_mix.Q")?,
                            crate::loader::tensor_f32(&dataspace.require("step_codes")?)?,
                        ),
                    ))
                } else {
                    None
                };
                for (index, (prompt, context)) in previews.iter().enumerate() {
                    let edge = candle_gen::train::dataset::bucket_resolution(c.resolution);
                    let (request, resolved) = contract::preview_request(
                        self.variant,
                        c,
                        prompt,
                        (edge, edge),
                        c.seed.wrapping_add(index as u64),
                        &req.cancel,
                    )?;
                    let positive = Conditioning {
                        rows: vec![context.clone()],
                        receipts: vec![],
                    };
                    let negative = if resolved.acceleration == MossImageAcceleration::Off {
                        Some(Conditioning {
                            rows: vec![negative
                                .as_ref()
                                .expect("preview conditioning cached")
                                .clone()],
                            receipts: vec![],
                        })
                    } else {
                        None
                    };
                    transformer.freeze_residuals(true);
                    let preview =
                        candle_gen::train::policy::without_production_profile(|| -> Result<_> {
                            let sampled = crate::pipeline::sample_graph(
                                dmd.as_ref().map(|value| &value.0).unwrap_or(&transformer),
                                dmd.as_ref().map(|value| &value.1),
                                &request,
                                &resolved,
                                MossImageAdvancedInputs::default(),
                                &positive,
                                negative.as_ref(),
                                &mut |_| {},
                            )?;
                            let mut images = crate::pipeline::decode(
                                vae.as_ref().expect("preview retains VAE"),
                                &sampled.latents,
                                &request,
                                None,
                                &mut |_| {},
                            )?;
                            Ok(images.remove(0))
                        });
                    transformer.freeze_residuals(false);
                    progress(TrainingProgress::Sample {
                        step,
                        index: index as u32 + 1,
                        total: previews.len() as u32,
                        prompt: prompt.clone(),
                        image: preview?,
                    });
                }
                if residency.is_streamed() {
                    transformer.offload_blocks_to_host()?;
                }
            }
        }

        #[cfg(feature = "test-support")]
        if let Some(probe) = &probe {
            let loss =
                evaluation
                    .as_ref()
                    .expect("heldout prepared")
                    .loss(&transformer, &set, req)?;
            let factors = audit::factors(&set, &req.cancel)?;
            let observation = evaluation
                .as_ref()
                .expect("heldout prepared")
                .observation(loss, &req.cancel)?;
            probe.update(|r| {
                r.factor_after = factors;
                r.evaluation_after = Some(loss);
                r.prepared_evaluation
                    .get_or_insert_with(Default::default)
                    .after = Some(observation);
            })?;
            probe.frozen(
                "backbone",
                base_before.as_ref().expect("observed backbone"),
                &audit::digest(
                    frozen_base
                        .as_ref()
                        .expect("observed backbone")
                        .iter()
                        .cloned(),
                    &req.cancel,
                )?,
            )?;
            if let Some(encoder) = &encoder {
                probe.frozen(
                    "text_encoder",
                    te_before.as_ref().expect("observed encoder"),
                    &audit::digest(
                        encoder
                            .frozen_training_tensors()
                            .map_err(|e| CandleError::Msg(e.to_string()))?,
                        &req.cancel,
                    )?,
                )?;
            }
            if let Some(vae) = &vae {
                probe.frozen(
                    "vae",
                    vae_before.as_ref().expect("observed VAE"),
                    &audit::digest(vae.frozen_training_tensors(), &req.cancel)?,
                )?;
            }
        }
        check_cancel(&req.cancel)?;
        self.sources.ensure_unchanged()?;
        plan.verify_inputs()?;
        estimate
            .check(admission::Phase::Checkpoint, budget)
            .map_err(admission_error)?;
        progress(TrainingProgress::Saving);
        std::fs::create_dir_all(&req.output_dir).map_err(|e| CandleError::Msg(e.to_string()))?;
        let path = req.output_dir.join(&req.file_name);
        save_with_source(
            &transformer,
            &set,
            self.variant,
            req,
            &path,
            Some(&fingerprint),
        )?;
        if c.save_every > 0 || c.resume {
            let state = contract::recovery::RunState::after_step(
                req,
                &plan,
                &fingerprint,
                c.steps,
                update,
                window.tokens,
                final_loss,
            )?;
            recovery::save_complete(req, stem, &state, &opt, &set, &window)?;
            #[cfg(feature = "test-support")]
            if let Some(probe) = &probe {
                probe.record_checkpoint(
                    &contract::recovery::resume_bundle_path(
                        &req.output_dir,
                        &req.file_name,
                        c.steps,
                    )?,
                    &path,
                )?;
            }
        }
        #[cfg(feature = "test-support")]
        if let Some(probe) = &probe {
            probe.record_final_export(&path)?;
        }
        Ok(TrainingOutput {
            adapter_path: path,
            steps: c.steps,
            final_loss,
        })
    }
}
#[cfg(test)]
mod control_tests {
    use super::*;
    #[test]
    fn unmeasured_moss_descriptors_keep_current_policy_without_device_construction() {
        use candle_gen::train::policy::TrainingProfile;
        let temp = tempfile::tempdir().unwrap();
        let mut req = TrainingRequest {
            items: Vec::new(),
            config: TrainingConfig::default(),
            output_dir: temp.path().into(),
            file_name: "adapter.safetensors".into(),
            trigger_words: Vec::new(),
            cancel: CancelFlag::new(),
        };
        // Exercise the native entry resolver: Core's selected arm alone does
        // not include the measured workload/mode guard.
        req.config.resolution = 512;
        for variant in [MossImageVariant::Base, MossImageVariant::Sft] {
            for cuda in [false, true] {
                let policy = recovery::job_policy(descriptor(variant).id, cuda, &req).unwrap();
                assert_eq!(policy.profile(), TrainingProfile::Current);
            }
        }
        req.config.resolution = 256;
        for variant in [MossImageVariant::Base, MossImageVariant::Sft] {
            for cuda in [false, true] {
                let policy = recovery::job_policy(descriptor(variant).id, cuda, &req).unwrap();
                let expected = if variant == MossImageVariant::Base && cuda {
                    TrainingProfile::WithoutE1
                } else {
                    TrainingProfile::Current
                };
                assert_eq!(policy.profile(), expected);
                // A real native resume requires a sealed bundle. Header/profile
                // compatibility is separately covered by recovery metadata tests.
                req.config.resume = true;
                assert!(recovery::job_policy(descriptor(variant).id, cuda, &req).is_err());
                req.config.resume = false;
            }
        }
    }

    #[test]
    fn admission_refuses_before_the_real_eager_loading_closure() {
        use std::cell::Cell;
        let (facts, shape) = admission::tests::tiny();
        let estimate = admission::estimate(&facts, &shape).unwrap();
        let called = Cell::new(false);
        let result = admitted_load(&estimate, estimate.peak() - 1, || {
            called.set(true);
            Ok(())
        });
        assert!(matches!(result, Err(CandleError::Unsupported(_))));
        assert!(!called.get());
        admitted_load(&estimate, estimate.peak(), || {
            called.set(true);
            Ok(())
        })
        .unwrap();
        assert!(called.get());
    }
    fn request() -> TrainingRequest {
        TrainingRequest {
            items: vec![gen_core::TrainingItem::captioned(
                "not-loaded.png".into(),
                "subject".into(),
            )],
            config: TrainingConfig {
                train_dtype: "f32".into(),
                steps: 3,
                rank: 2,
                alpha: 0.375,
                batch_size: 2,
                gradient_accumulation: 2,
                ..Default::default()
            },
            output_dir: "unused".into(),
            file_name: "adapter.safetensors".into(),
            trigger_words: vec![],
            cancel: CancelFlag::new(),
        }
    }
    #[test]
    fn controls_are_preserved_or_actionably_refused_not_defaulted() {
        let mut req = request();
        let layers = MossImageConfig::default().num_layers;
        for variant in [MossImageVariant::Base, MossImageVariant::Sft] {
            let descriptor = descriptor(variant);
            for dtype in ["f32", "fp32", "float32", "bf16", "bfloat16"] {
                req.config.train_dtype = dtype.into();
                validate_request(&descriptor, &req, layers).unwrap();
                assert_eq!(
                    compute_dtype(&req.config).unwrap(),
                    if dtype.starts_with('b') {
                        DType::BF16
                    } else {
                        DType::F32
                    }
                );
            }
            for policy in [
                contract::SAMPLER,
                "uniform",
                "linear",
                "sigmoid",
                "weighted",
            ] {
                req.config.timestep_type = policy.into();
                validate_request(&descriptor, &req, layers).unwrap();
                let a = sigma(&req.config, 73).unwrap();
                assert_eq!(a, sigma(&req.config, 73).unwrap());
                assert!(a.is_finite() && (0.0..=1.0).contains(&a));
            }
            req.config.train_dtype = "fp16".into();
            assert!(validate_request(&descriptor, &req, layers).is_err());
            req.config.train_dtype = "f32".into();
            req.config.lora_target_modules = vec!["q".into(), "typo".into()];
            assert!(validate_request(&descriptor, &req, layers).is_err());
            req.config.lora_target_modules.clear();
            req.config
                .model_options
                .insert("unrecognized".into(), serde_json::json!(true));
            assert!(validate_request(&descriptor, &req, layers).is_err());
            req.config.model_options.clear();
            req.config.model_options.insert(
                "vae_posterior".into(),
                serde_json::json!(contract::POSTERIOR),
            );
            validate_request(&descriptor, &req, layers).unwrap();
            // SW-7507: Prodigy's d_coef is a MOSS option, refused off Prodigy or out of domain.
            req.config.optimizer = "prodigyopt".into();
            req.config
                .model_options
                .insert("optimizerDCoef".into(), serde_json::json!(0.5));
            validate_request(&descriptor, &req, layers).unwrap();
            req.config
                .model_options
                .insert("optimizerDCoef".into(), serde_json::json!(0));
            assert!(validate_request(&descriptor, &req, layers).is_err());
            req.config
                .model_options
                .insert("optimizerDCoef".into(), serde_json::json!(0.5));
            req.config.optimizer = "adamw".into();
            assert!(validate_request(&descriptor, &req, layers).is_err());
            req.config.model_options.remove("optimizerDCoef");
            for value in [0., f32::NAN, f32::INFINITY] {
                req.config.alpha = value;
                assert!(validate_request(&descriptor, &req, layers).is_err());
            }
            req.config.alpha = 0.375;
            req.config.optimizer = "unknown".into();
            assert!(validate_request(&descriptor, &req, layers).is_err());
            req.config.optimizer = "adamw".into();
            req.config.timestep_type = "wrong".into();
            assert!(validate_request(&descriptor, &req, layers).is_err());
            req.config.timestep_type = contract::SAMPLER.into();
        }
    }
    #[test]
    fn target_validation_uses_selected_layer_geometry_without_loading() {
        for variant in [MossImageVariant::Base, MossImageVariant::Sft] {
            let descriptor = descriptor(variant);
            for layers in [1, MossImageConfig::default().num_layers] {
                let mut req = request();
                req.config.lora_target_modules = vec![format!("layers.{}.proj.q", layers - 1)];
                validate_request(&descriptor, &req, layers).unwrap();
                for invalid in ["typo".into(), format!("layers.{layers}.proj.q")] {
                    req.config.lora_target_modules = vec!["q".into(), invalid];
                    assert!(matches!(
                        validate_request(&descriptor, &req, layers),
                        Err(gen_core::Error::Unsupported(message))
                            if message.contains("matches no transformer projection")
                    ));
                }
            }
        }
    }
    #[test]
    fn objective_uses_raw_velocity_and_thousand_sigma() {
        let x = Tensor::from_vec(vec![2f32, -3.], (1, 2, 1, 1), &Device::Cpu).unwrap();
        let n = Tensor::from_vec(vec![4f32, 5.], (1, 2, 1, 1), &Device::Cpu).unwrap();
        let (sample, target, time) = flow_batch(&x, &n, 0.25).unwrap();
        assert_eq!(crate::loader::tensor_f32(&sample).unwrap(), [2.5, -1.]);
        assert_eq!(crate::loader::tensor_f32(&target).unwrap(), [2., 8.]);
        assert_eq!(time, 250.);
    }
    #[test]
    fn token_denominator_counts_bucket_area_and_batch() {
        assert_eq!(
            token_count(&Tensor::zeros((2, 4, 3, 5), DType::F32, &Device::Cpu).unwrap()).unwrap(),
            30
        );
        let variable = candle_gen::candle_core::Var::zeros((1,), DType::F32, &Device::Cpu).unwrap();
        let vars = vec![variable.clone()];
        let mut window = GradientWindow::default();
        let gradients = |value: f32| {
            let mut store = GradStore::default();
            store.insert(
                variable.as_tensor(),
                Tensor::new(&[value], &Device::Cpu).unwrap(),
            );
            store
        };
        // Different bucket areas in one batch/window must not become equal-weight images.
        window.add(gradients(3.), &vars, 2).unwrap();
        window.add(gradients(11.), &vars, 6).unwrap();
        let averaged = window.take(&vars).unwrap();
        assert_eq!(
            averaged
                .get(variable.as_tensor())
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            [9.]
        );
        assert_eq!(window.tokens, 0);
        assert!(window.take(&vars).is_err());
        // The final incomplete window uses its own denominator, not the configured accumulation.
        window.add(gradients(7.), &vars, 3).unwrap();
        assert_eq!(
            window
                .take(&vars)
                .unwrap()
                .get(variable.as_tensor())
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            [7.]
        );
    }

    fn tiny_moss_geometry() -> Geometry {
        Geometry {
            dim: 32,
            ffn: 48,
            heads: 2,
            layers: 2,
            text: 16,
            freq: 16,
            channels: 8,
        }
    }

    fn tiny_moss_transformer(g: Geometry) -> Transformer {
        use candle_gen::weights::Weights;
        let mut map = HashMap::new();
        let mut seed = 0x51a7_3c91_u64;
        let mut next_tensor = |dims: &[usize]| {
            let n: usize = dims.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = ((seed >> 33) as f32) / (u32::MAX as f32);
                    (u - 0.5) * 0.2
                })
                .collect();
            Tensor::from_vec(data, dims, &Device::Cpu).unwrap()
        };
        let add_norm = |map: &mut HashMap<String, Tensor>, name: String, d: usize| {
            map.insert(
                format!("{name}.weight"),
                Tensor::ones(d, DType::F32, &Device::Cpu).unwrap(),
            );
        };
        let mut add_lin = |map: &mut HashMap<String, Tensor>,
                           name: String,
                           inp: usize,
                           out: usize,
                           bias: bool| {
            map.insert(format!("{name}.weight"), next_tensor(&[out, inp]));
            if bias {
                map.insert(format!("{name}.bias"), next_tensor(&[out]));
            }
        };
        add_lin(&mut map, "video_embedder".into(), g.channels, g.dim, true);
        add_lin(&mut map, "text_embedder.proj".into(), g.text, g.dim, true);
        for i in 0..2 {
            let p = format!("text_embedder.blocks.{i}");
            add_norm(&mut map, format!("{p}.norm1"), g.dim);
            add_norm(&mut map, format!("{p}.norm2"), g.dim);
            add_norm(&mut map, format!("{p}.q_norm"), g.dim / g.heads);
            add_norm(&mut map, format!("{p}.k_norm"), g.dim / g.heads);
            add_lin(&mut map, format!("{p}.qkv"), g.dim, 3 * g.dim, true);
            add_lin(&mut map, format!("{p}.proj"), g.dim, g.dim, true);
            add_lin(&mut map, format!("{p}.ffn_gate"), g.dim, g.ffn, true);
            add_lin(&mut map, format!("{p}.ffn_up"), g.dim, g.ffn, true);
            add_lin(&mut map, format!("{p}.ffn_down"), g.ffn, g.dim, true);
        }
        add_lin(&mut map, "time_embedding.0".into(), g.freq, g.dim, true);
        add_lin(&mut map, "time_embedding.2".into(), g.dim, g.dim, true);
        add_lin(
            &mut map,
            "shared_block_modulation".into(),
            g.dim,
            6 * g.dim,
            true,
        );
        add_lin(
            &mut map,
            "video_head_modulation".into(),
            g.dim,
            2 * g.dim,
            true,
        );
        for i in 0..g.layers {
            let p = format!("layers.{i}");
            add_norm(&mut map, format!("{p}.norm1"), g.dim);
            add_norm(&mut map, format!("{p}.norm2"), g.dim);
            add_norm(&mut map, format!("{p}.q_norm"), g.dim / g.heads);
            add_norm(&mut map, format!("{p}.k_norm"), g.dim / g.heads);
            add_lin(&mut map, format!("{p}.proj.q"), g.dim, g.dim, false);
            add_lin(&mut map, format!("{p}.proj.k"), g.dim, g.dim, false);
            add_lin(&mut map, format!("{p}.proj.v"), g.dim, g.dim, false);
            add_lin(&mut map, format!("{p}.proj.o"), g.dim, g.dim, false);
            add_lin(
                &mut map,
                format!("{p}.proj.ffn_up_gate"),
                g.dim,
                2 * g.ffn,
                false,
            );
            add_lin(&mut map, format!("{p}.proj.ffn_down"), g.ffn, g.dim, false);
        }
        add_norm(&mut map, "final_norm_video".into(), g.dim);
        add_lin(
            &mut map,
            "final_linear_video".into(),
            g.dim,
            g.channels,
            false,
        );
        let w = Weights::from_map(map);
        Transformer::load(&w, g, None).unwrap()
    }

    #[test]
    fn block_residency_planner_accounts_for_moss_image_1_block_plus_trunk() {
        use candle_gen::gen_core::TrainerBlockResidency;
        use gen_core_train::block_residency::ResolvedBlockResidency;

        let g = tiny_moss_geometry();
        let model = tiny_moss_transformer(g);
        let trunk = model.trunk_weight_bytes();
        assert!(trunk > 0);

        let mut cfg = TrainingConfig {
            gradient_checkpointing: true,
            block_residency: TrainerBlockResidency::Auto,
            ..Default::default()
        };
        let resident = model
            .block_residency_plan(&cfg, 1024, Some(100_000_000))
            .unwrap();
        assert_eq!(resident.residency, ResolvedBlockResidency::Resident);
        assert_eq!(resident.window_blocks, g.layers);

        let tight = resident.resident_estimated_device_bytes.saturating_sub(1);
        let auto_streamed = model.block_residency_plan(&cfg, 1024, Some(tight)).unwrap();
        assert_eq!(
            auto_streamed.residency,
            ResolvedBlockResidency::Streamed1Block
        );
        assert_eq!(auto_streamed.window_blocks, 1);
        assert_eq!(
            auto_streamed.peak_device_weight_bytes,
            trunk + auto_streamed.max_block_weight_bytes
        );

        cfg.model_options.insert(
            gen_core_train::block_residency::MODEL_OPTION_OPTIMIZED_COMPOSITION.into(),
            serde_json::Value::Bool(true),
        );
        let opt_streamed = model
            .block_residency_plan(&cfg, 1024, Some(100_000_000))
            .unwrap();
        assert_eq!(
            opt_streamed.residency,
            ResolvedBlockResidency::Streamed1Block
        );
        assert_eq!(
            opt_streamed.peak_device_weight_bytes,
            trunk + opt_streamed.max_block_weight_bytes
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn streamed_1_block_matches_resident_checkpointed_grads() {
        use gen_core_train::block_residency::ResolvedBlockResidency;

        let g = tiny_moss_geometry();
        let cfg = TrainingConfig {
            rank: 4,
            alpha: 4.0,
            seed: 42,
            gradient_checkpointing: true,
            lora_target_modules: vec!["q".into(), "o".into(), "ffn_down".into()],
            ..Default::default()
        };
        let cancel = CancelFlag::new();
        let mut resident = tiny_moss_transformer(g);
        let set_res = resident.training_adapter(&cfg).unwrap();
        let mut streamed = tiny_moss_transformer(g);
        let set_str = streamed.training_adapter(&cfg).unwrap();
        streamed.offload_blocks_to_host().unwrap();

        let x0 = Tensor::randn(0f32, 0.5, (1, g.channels, 2, 2), &Device::Cpu).unwrap();
        let noise = Tensor::randn(0f32, 0.5, (1, g.channels, 2, 2), &Device::Cpu).unwrap();
        let context = Tensor::randn(0f32, 0.5, (1, 3, g.text), &Device::Cpu).unwrap();

        let (loss_res, grads_res, diag_res) = loss_grads_with_residency(
            &resident,
            &set_res,
            &cfg,
            &x0,
            &context,
            &noise,
            0.35,
            None,
            ResolvedBlockResidency::Resident,
            &cancel,
        )
        .unwrap();
        assert!(diag_res.is_none());

        let (loss_str, grads_str, diag_str) = loss_grads_with_residency(
            &streamed,
            &set_str,
            &cfg,
            &x0,
            &context,
            &noise,
            0.35,
            None,
            ResolvedBlockResidency::Streamed1Block,
            &cancel,
        )
        .unwrap();
        let diag = diag_str.expect("streamed diagnostics");
        assert_eq!(diag.peak_live_blocks, 1);
        assert_eq!(diag.block_stages, 2 * g.layers);
        assert_eq!(diag.teardown_syncs, 1);
        assert!(
            (loss_res - loss_str).abs() <= 1e-5,
            "loss mismatch: resident={loss_res} streamed={loss_str}"
        );
        for ((name, var_r), (_, var_s)) in
            set_res.named_vars().into_iter().zip(set_str.named_vars())
        {
            let gr = grads_res
                .get(var_r.as_tensor())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let gs = grads_str
                .get(var_s.as_tensor())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let max_diff = gr
                .iter()
                .zip(&gs)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_diff <= 1e-5,
                "grad mismatch for {name}: max_diff={max_diff}"
            );
        }
        #[cfg(feature = "model-inference-proof")]
        eprintln!(
            "MODEL_INFERENCE_BODY_COMPLETED training::control_tests::streamed_1_block_matches_resident_checkpointed_grads"
        );
    }
}
