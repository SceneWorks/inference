//! Native Dev LoRA training over the same VAE, Qwen taps and split-QKV DiT as the renderer.

use std::collections::HashMap;
use std::path::Path;

use candle_gen::candle_core::{backprop::GradStore, DType, Device, Tensor};
use candle_gen::codecs::AutoencoderKl2d;
use candle_gen::exec_policy::CandleExecPolicy;
use candle_gen::gen_core::exec_policy::ExecPolicy;
use candle_gen::gen_core::{
    self,
    train::{
        Trainer, TrainerDescriptor, TrainingConfig, TrainingOutput, TrainingProgress,
        TrainingReport, TrainingRequest,
    },
    AdapterKind, AdapterSpec, Conditioning, GenerationMemory, GenerationOutput, GenerationRequest,
    Generator, Image, LoadSpec, Precision, WeightsSource,
};
use candle_gen::quant::AdaptLinear;
use candle_gen::train::{
    checkpoint::{
        checkpoint_filename, file_stem, find_latest_resume, load_resume_with_state,
        save_resume_with_state, ResumeMeta,
    },
    dataset::decode_rgb_oriented,
    flow_match::{
        create_output_dir, device_training_budget_bytes, item_major_schedule, request_fingerprint,
        sample_noise, sample_seed,
    },
    lora::{build_adapt_peft_lora_targets, AdaptLoraHost, LoraSet},
    optim::{accumulate_grads, clip_grad_norm, scale_grads, TrainOptimizer},
    schedule::{lr_multiplier, schedule_updates},
};
use candle_gen::{CandleError, Result};
use gen_core_family::ideogram_4_6::{
    self as dev_contract,
    adapters::{self, Factor},
    reference_position_ids,
};
use gen_core_train::ideogram_4_6::{
    initial_a_std, prepare_bf16_base, trainer_descriptor, training_step, validate_request,
    TrainingMode, TrainingPlan, TRAINER_ID,
};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

use crate::config::Ideogram4DitConfig;
use crate::memory_strategy::{
    dev_weights::{selected_tier, ComponentFiles, DevTier, DevWeights},
    IdeogramLoadReceipt,
};
use crate::pipeline::{self, dev};
use crate::transformer::Ideogram4Transformer;

fn error(detail: impl std::fmt::Display) -> CandleError {
    CandleError::Msg(format!("{TRAINER_ID} trainer: {detail}"))
}

fn validate_resume_cursor(resume: ResumeMeta, file_step: u32, cfg: &TrainingConfig) -> Result<()> {
    let accum = cfg.gradient_accumulation;
    if resume.step == 0
        || resume.step != file_step
        || resume.step > cfg.steps
        || (resume.step != cfg.steps && !resume.step.is_multiple_of(accum))
        || resume.update_idx != resume.step.div_ceil(accum)
    {
        return Err(error(format!(
            "invalid resume cursor at step {} with {} optimizer updates (checkpoint step {file_step})",
            resume.step, resume.update_idx
        )));
    }
    Ok(())
}

pub struct Ideogram46Trainer {
    descriptor: TrainerDescriptor,
    spec: LoadSpec,
    device: Device,
    receipt: IdeogramLoadReceipt,
}

fn descriptor() -> TrainerDescriptor {
    trainer_descriptor("candle")
}

candle_gen::register_trainer! {
    pub(crate) const TRAINER_REGISTRATION = descriptor => load_trainer
}

pub fn load_trainer(spec: &LoadSpec) -> Result<Box<dyn Trainer>> {
    Ok(Box::new(Ideogram46Trainer::load(spec)?))
}

impl Ideogram46Trainer {
    pub fn load(spec: &LoadSpec) -> Result<Self> {
        let WeightsSource::Dir(_) = &spec.weights else {
            return Err(error("requires the official BF16 snapshot directory"));
        };
        if spec.precision != Precision::Bf16
            || spec.allow_quantized_base
            || selected_tier(spec)? != DevTier::Bf16
            || !spec.adapters.is_empty()
            || spec.control.is_some()
            || !spec.extra_controls.is_empty()
            || spec.ip_adapter.is_some()
            || spec.pid.is_some()
        {
            return Err(error("requires the frozen BF16 base without overlays"));
        }
        let mut prepared = spec.clone();
        prepare_bf16_base(&mut prepared)?;
        let receipt = IdeogramLoadReceipt::capture(TRAINER_ID, &prepared)?;
        let device = candle_gen::default_device()?;
        Ok(Self {
            descriptor: descriptor(),
            spec: prepared,
            device,
            receipt,
        })
    }

    fn weights(&self) -> Result<&DevWeights> {
        self.receipt
            .dev
            .as_ref()
            .ok_or_else(|| error("requires a sealed Dev weight selection"))
    }

    fn plan(&self, req: &TrainingRequest) -> Result<TrainingPlan> {
        let plan = validate_request("candle", req)?;
        dev_contract::validate_output_size(req.config.resolution, req.config.resolution)?;
        if req.file_name.is_empty()
            || !req.file_name.ends_with(".safetensors")
            || Path::new(&req.file_name)
                .file_name()
                .and_then(|s| s.to_str())
                != Some(req.file_name.as_str())
        {
            return Err(error("adapter output must be one .safetensors file name"));
        }
        if req.config.training_adapter.is_some() {
            return Err(error("the Dev training recipe requires the unadapted base"));
        }
        Ok(plan)
    }
}

struct CachedExample {
    text: Tensor,
    reference: Option<Tensor>,
    reference_positions: Vec<[i32; 3]>,
    target: Option<Tensor>,
}

fn read_rgb(path: &Path) -> Result<Image> {
    let image = decode_rgb_oriented(path)?;
    Ok(Image {
        width: image.width(),
        height: image.height(),
        pixels: image.into_raw(),
    })
}

fn target_latent(
    vae: &AutoencoderKl2d,
    path: &Path,
    edge: u32,
    device: &Device,
    cancel: &gen_core::CancelFlag,
) -> Result<Tensor> {
    candle_gen::check_cancel(cancel)?;
    let image = decode_rgb_oriented(path)?;
    let pixels = gen_core::imageops::resize_bilinear_u8(
        image.as_raw(),
        image.height() as usize,
        image.width() as usize,
        edge as usize,
        edge as usize,
    )?;
    let values = pixels
        .into_iter()
        .map(|value| (value / 255.0 - 0.5) / 0.5)
        .collect::<Vec<_>>();
    let input = Tensor::from_vec(values, (1, edge as usize, edge as usize, 3), device)?
        .permute((0, 3, 1, 2))?
        .contiguous()?;
    dev::encode_training_target(vae, &input, cancel)
}

fn reference_request(
    prompt: &str,
    reference: Image,
    edge: u32,
    cancel: &gen_core::CancelFlag,
) -> GenerationRequest {
    GenerationRequest {
        prompt: prompt.to_owned(),
        width: edge,
        height: edge,
        conditioning: vec![Conditioning::Reference {
            image: reference,
            strength: None,
        }],
        cancel: cancel.clone(),
        memory: Some(GenerationMemory {
            stage_residency: true,
            ..Default::default()
        }),
        ..Default::default()
    }
}

struct TargetHost<'a> {
    dit: &'a mut Ideogram4Transformer,
    targets: &'a [adapters::Target],
}

impl AdaptLoraHost for TargetHost<'_> {
    fn visit_adapt_lora_mut(
        &mut self,
        visitor: &mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        let mut applied = 0;
        self.dit.visit_adaptable_mut(&mut |path, linear| {
            if let Some(target) = self.targets.iter().find(|target| target.path == path) {
                if linear.base_shape() != (target.output, target.input)
                    || linear.is_quantized()
                    || linear
                        .dense_base()
                        .is_none_or(|base| base.weight_dtype() != DType::BF16)
                {
                    candle_gen::candle_core::bail!("unmatched BF16 training projection {path}");
                }
                visitor(path, linear)
                    .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))?;
                applied += 1;
            }
            Ok(())
        })?;
        if applied != self.targets.len() {
            return Err(error(format!(
                "found {applied} split projections for {} selected targets",
                self.targets.len()
            )));
        }
        Ok(())
    }
}

fn save_adapter(
    file: &Path,
    plan: &TrainingPlan,
    set: &LoraSet,
    ema: &HashMap<String, Tensor>,
) -> Result<()> {
    let factors = set.named_vars().into_iter().collect::<HashMap<_, _>>();
    adapters::save_adapter(
        file,
        plan.mode,
        set.rank,
        set.alpha,
        &plan.targets,
        |path, factor: Factor| {
            let key = format!("{path}.{}.weight", factor.key());
            let tensor = ema
                .get(&key)
                .or_else(|| factors.get(&key).map(|var| var.as_tensor()))
                .ok_or_else(|| gen_core::Error::Msg(format!("missing trainable factor {key}")))?;
            let values = tensor
                .to_device(&Device::Cpu)
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| gen_core::Error::Msg(e.to_string()))?;
            Ok((
                tensor.dims().to_vec(),
                values.into_iter().flat_map(f32::to_le_bytes).collect(),
            ))
        },
    )?;
    Ok(())
}

fn update_ema(ema: &mut HashMap<String, Tensor>, set: &LoraSet, decay: Option<f32>) -> Result<()> {
    let Some(decay) = decay else {
        return Ok(());
    };
    for (name, var) in set.named_vars() {
        let live = var.as_tensor().detach();
        let shadow = if let Some(previous) = ema.get(&name) {
            let previous = previous.to_device(live.device())?;
            ((&previous * f64::from(decay))? + (&live * (1.0 - f64::from(decay)))?)?
        } else {
            live.copy()?
        };
        ema.insert(name, shadow);
    }
    Ok(())
}

impl Ideogram46Trainer {
    fn cache(
        &self,
        req: &TrainingRequest,
        plan: &TrainingPlan,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> Result<(Vec<CachedExample>, Tensor, Option<AutoencoderKl2d>)> {
        let device = &self.device;
        let cfg = &req.config;
        let tokenizer = self
            .receipt
            .read_dev_tokenizer(|path| pipeline::build_tokenizer_file(path).map_err(Into::into))?;
        let text = dev::load_text(self.weights()?, device)?;
        let empty_tokens = dev::tokenize_dev(&tokenizer, "", false)?;
        plan.recipe.conditioning_padding(empty_tokens.len(), 0)?;
        let empty =
            dev::encode_training_text(&text, &empty_tokens, device)?.to_device(&Device::Cpu)?;
        let mut entries = Vec::with_capacity(req.items.len());
        for item in &req.items {
            candle_gen::check_cancel(&req.cancel)?;
            let ids = dev::tokenize_dev(&tokenizer, &item.caption, item.is_edit_pair())?;
            plan.recipe.conditioning_padding(ids.len(), 0)?;
            let encoded =
                dev::encode_training_text(&text, &ids, device)?.to_device(&Device::Cpu)?;
            entries.push(CachedExample {
                text: encoded,
                reference: None,
                reference_positions: Vec::new(),
                target: None,
            });
        }
        crate::synchronized_release(text, || {
            ExecPolicy::synchronize(&CandleExecPolicy::new(device.clone()))
        })?;

        let vae = dev::load_vae(self.weights()?, device, true, false)?;
        for (index, (item, entry)) in req.items.iter().zip(&mut entries).enumerate() {
            candle_gen::check_cancel(&req.cancel)?;
            if let Some(path) = item.reference_image_paths.first() {
                let request =
                    reference_request(&item.caption, read_rgb(path)?, cfg.resolution, &req.cancel);
                let geometry = dev_contract::plan_request(&request)?;
                entry.reference_positions =
                    reference_position_ids(&geometry.references, entry.text.dim(1)?);
                plan.recipe
                    .conditioning_padding(entry.text.dim(1)?, entry.reference_positions.len())?;
                entry.reference = Some(
                    dev::encode_references(&vae, &geometry, &request, device)?
                        .to_device(&Device::Cpu)?,
                );
            }
            if cfg.cache_latents {
                entry.target = Some(
                    target_latent(&vae, &item.image_path, cfg.resolution, device, &req.cancel)?
                        .to_device(&Device::Cpu)?,
                );
            }
            on_progress(TrainingProgress::Caching {
                current: (index + 1) as u32,
                total: req.items.len() as u32,
            });
        }
        let live_vae = if cfg.cache_latents {
            crate::synchronized_release(vae, || {
                ExecPolicy::synchronize(&CandleExecPolicy::new(device.clone()))
            })?;
            None
        } else {
            Some(vae)
        };
        Ok((entries, empty, live_vae))
    }

    fn admit(&self, cfg: &TrainingConfig, plan: &TrainingPlan) -> Result<()> {
        let shapes = Ideogram4DitConfig::v4();
        let rows = u64::from(cfg.resolution / dev_contract::OUTPUT_GRID)
            .pow(2)
            .saturating_add(plan.recipe.max_sequence_length as u64);
        let factor_elements = plan
            .targets
            .iter()
            .map(|p| (p.input + p.output) as u64)
            .sum::<u64>()
            .saturating_mul(u64::from(cfg.rank));
        // Raw factors, two AdamW moments, gradients, their accumulation and EMA. Blocks
        // either retain just their input boundaries or all forward activations.
        let factor_bytes = factor_elements.saturating_mul(if plan.recipe.ema_decay.is_some() {
            24
        } else {
            20
        });
        let hidden_bytes = rows.saturating_mul(shapes.emb_dim as u64).saturating_mul(2);
        let activation_bytes = hidden_bytes.saturating_mul(if cfg.gradient_checkpointing {
            shapes.num_layers as u64 + 48
        } else {
            48 * shapes.num_layers as u64
        });
        let weights = self.weights()?;
        let component_bytes = |files: &ComponentFiles| {
            files
                .lexical_paths()
                .into_iter()
                .try_fold(0_u64, |total, path| {
                    let file = weights.expected.get(&path).ok_or_else(|| {
                        error(format!(
                            "selected file {} is missing its pinned size",
                            path.display()
                        ))
                    })?;
                    Ok::<_, CandleError>(total.saturating_add(file.bytes))
                })
        };
        let dit_bytes = component_bytes(&weights.transformer)?;
        let vae_bytes = if cfg.cache_latents {
            0
        } else {
            component_bytes(&weights.vae)?
        };
        let estimate = dit_bytes
            .saturating_add(vae_bytes)
            .saturating_add(activation_bytes)
            .saturating_add(factor_bytes);
        candle_gen::train::flow_match::check_preparation_memory(
            TRAINER_ID,
            estimate,
            0,
            device_training_budget_bytes(&self.device, TRAINER_ID),
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn micro_step(
    dit: &Ideogram4Transformer,
    set: &LoraSet,
    plan: &TrainingPlan,
    cfg: &TrainingConfig,
    example: &CachedExample,
    empty_text: &Tensor,
    clean: &Tensor,
    seed: u64,
    cancel: &gen_core::CancelFlag,
) -> Result<(f32, GradStore)> {
    let device = dit.device();
    let mut rng = StdRng::seed_from_u64(seed);
    let draw: f32 = StandardNormal.sample(&mut rng);
    let schedule = training_step(&plan.recipe, cfg.resolution, cfg.resolution, draw)?;
    let choice = plan.recipe.conditioning(rng.random::<f32>())?;
    let (text, reference) = choice.select(&example.text, empty_text, example.reference.as_ref());
    let text = text.to_device(&device)?;
    let reference = reference.map(|r| r.to_device(&device)).transpose()?;
    let positions = if reference.is_some() {
        example.reference_positions.as_slice()
    } else {
        &[]
    };
    let clean = clean.to_device(&device)?;
    let noise = sample_noise(clean.dims(), rng.random(), &device)?;
    let noisy =
        ((&clean * f64::from(schedule.model_time()))? + (&noise * f64::from(schedule.sigma))?)?;
    let target = (clean - noise)?;
    dev::training_step(
        dit,
        &text,
        reference.as_ref(),
        positions,
        cfg.resolution,
        &noisy,
        schedule.model_time(),
        &target,
        &set.vars,
        cfg.gradient_checkpointing,
        cancel,
    )
}

fn restore_ema(
    ema: &mut HashMap<String, Tensor>,
    set: &LoraSet,
    enabled: bool,
    device: &Device,
) -> Result<()> {
    let vars = set.named_vars();
    if !enabled && ema.is_empty() {
        return Ok(());
    }
    if !enabled || vars.len() != ema.len() {
        return Err(error(
            "resume checkpoint EMA surface differs from this recipe",
        ));
    }
    for (name, var) in vars {
        let shadow = ema
            .get_mut(&name)
            .ok_or_else(|| error(format!("missing EMA shadow {name}")))?;
        if shadow.dims() != var.dims() || shadow.dtype() != DType::F32 {
            return Err(error(format!("invalid EMA shadow {name}")));
        }
        *shadow = shadow.to_device(device)?;
    }
    Ok(())
}

struct OptimizerState {
    optimizer: TrainOptimizer,
    accumulated: Option<GradStore>,
    pending: u32,
    update: u32,
    total_updates: u32,
    warmup_updates: u32,
    ema: HashMap<String, Tensor>,
}

impl OptimizerState {
    fn step(&mut self, set: &LoraSet, cfg: &TrainingConfig, plan: &TrainingPlan) -> Result<()> {
        let Some(mut grads) = self.accumulated.take() else {
            return Ok(());
        };
        scale_grads(&mut grads, &set.vars, 1.0 / f64::from(self.pending))?;
        let norm = clip_grad_norm(&mut grads, &set.vars, f64::from(plan.recipe.max_grad_norm))?;
        if !norm.is_finite() {
            return Err(error("non-finite gradient norm"));
        }
        self.optimizer.set_lr_scaled(lr_multiplier(
            cfg.lr_scheduler,
            self.update,
            self.total_updates,
            self.warmup_updates,
        ));
        self.optimizer.step(&grads)?;
        self.pending = 0;
        self.update += 1;
        update_ema(
            &mut self.ema,
            set,
            plan.recipe.ema_for_update(u64::from(self.update)),
        )?;
        Ok(())
    }
}

impl Ideogram46Trainer {
    fn preview_renderer(&self, checkpoint: &Path) -> Result<Box<dyn Generator>> {
        // Compose an ephemeral, sealed adapter with the trainer's admitted base snapshot.
        let mut preview = LoadSpec::new(self.spec.weights.clone())
            .with_resolved_route(TRAINER_ID)
            .with_adapters(vec![AdapterSpec::new(
                checkpoint.to_path_buf(),
                1.0,
                AdapterKind::Lora,
            )]);
        preview.prepare_file_sources()?;
        let spec = self.spec.reconfigured_adapters_from(&preview)?;
        Ok(crate::load_dev(&spec)?)
    }

    fn render_preview(
        renderer: &dyn Generator,
        req: &TrainingRequest,
        plan: &TrainingPlan,
        prompt: &str,
        seed: u64,
    ) -> Result<Image> {
        let mut request = if plan.mode == TrainingMode::Edit {
            reference_request(
                prompt,
                read_rgb(&req.items[0].reference_image_paths[0])?,
                req.config.resolution,
                &req.cancel,
            )
        } else {
            GenerationRequest {
                prompt: prompt.to_owned(),
                width: req.config.resolution,
                height: req.config.resolution,
                cancel: req.cancel.clone(),
                ..Default::default()
            }
        };
        request.seed = Some(seed);
        request.steps = Some(req.config.sample_steps.max(1));
        request.guidance = Some(req.config.sample_guidance_scale);
        request.memory = None;
        match renderer.generate(&request, &mut |_| {})? {
            GenerationOutput::Images(mut images) if images.len() == 1 => Ok(images.remove(0)),
            _ => Err(error("registered Dev route returned no preview image")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_previews(
        &self,
        req: &TrainingRequest,
        plan: &TrainingPlan,
        set: &LoraSet,
        step: u32,
        on_progress: &mut dyn FnMut(TrainingProgress),
        warnings: &mut Vec<gen_core::GenerationWarning>,
    ) -> Result<()> {
        // Durable temporary directory keeps a preview's file pinned through the renderer and
        // removes it on any exit without replacing a user's published adapter.
        let temp = tempfile::tempdir_in(&req.output_dir).map_err(error)?;
        let checkpoint = temp.path().join("preview.safetensors");
        save_adapter(&checkpoint, plan, set, &HashMap::new())?;
        let prompts = &req.config.sample_prompts[..req.config.sample_prompts.len().min(4)];
        let renderer = match self.preview_renderer(&checkpoint) {
            Ok(renderer) => renderer,
            Err(err) => {
                if !req.cancel.is_cancelled() {
                    for index in 0..prompts.len() {
                        warnings.push(gen_core::train::preview_sample_failed(
                            step,
                            index as u32 + 1,
                            &err,
                        ));
                    }
                }
                return Ok(());
            }
        };
        for (index, prompt) in prompts.iter().enumerate() {
            if req.cancel.is_cancelled() {
                break;
            }
            let seed = sample_seed(req.config.seed, step, index);
            match Self::render_preview(renderer.as_ref(), req, plan, prompt, seed) {
                Ok(image) => on_progress(TrainingProgress::Sample {
                    step,
                    index: index as u32 + 1,
                    total: prompts.len() as u32,
                    prompt: prompt.clone(),
                    image,
                }),
                Err(_) if req.cancel.is_cancelled() => break,
                Err(e) => warnings.push(gen_core::train::preview_sample_failed(
                    step,
                    index as u32 + 1,
                    &e,
                )),
            }
        }
        crate::synchronized_release(renderer, || {
            ExecPolicy::synchronize(&CandleExecPolicy::new(self.device.clone()))
        })?;
        Ok(())
    }

    fn train_inner(
        &self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
        warnings: &mut Vec<gen_core::GenerationWarning>,
    ) -> Result<TrainingOutput> {
        candle_gen::check_cancel(&req.cancel)?;
        self.receipt.ensure_unchanged()?;
        let plan = self.plan(req)?;
        let cfg = &req.config;
        on_progress(TrainingProgress::Preparing);
        let stem = file_stem(&req.file_name);
        let resume_checkpoint = if cfg.resume {
            let checkpoint = find_latest_resume(&req.output_dir, stem).ok_or_else(|| {
                error(format!(
                    "no resume checkpoint for {stem:?} in {}",
                    req.output_dir.display()
                ))
            })?;
            Some(checkpoint)
        } else {
            None
        };
        self.admit(cfg, &plan)?;
        // The shared checkpoint binds the input files, training config and optimizer. Include
        // the Dev trajectory settings that differ from the generic sampler's config surface.
        let fingerprint = format!(
            "{TRAINER_ID}/v1;{};{};{};{:?}",
            request_fingerprint(req)?,
            self.receipt.route.revision,
            cfg.batch_size,
            plan.recipe,
        );
        on_progress(TrainingProgress::LoadingModel);
        let (cache, empty, mut live_vae) = self.cache(req, &plan, on_progress)?;
        candle_gen::check_cancel(&req.cancel)?;
        let mut dit = dev::load_transformer(
            self.weights()?,
            &self.device,
            &[],
            GenerationMemory::default(),
        )?;
        let set = build_adapt_peft_lora_targets(
            &mut TargetHost {
                dit: &mut dit,
                targets: &plan.targets,
            },
            &[],
            cfg.rank,
            cfg.alpha,
            cfg.seed,
            &self.device,
            initial_a_std(cfg.rank)?,
        )?;
        let (total_updates, warmup_updates) =
            schedule_updates(cfg.steps, cfg.gradient_accumulation, cfg.lr_warmup_steps);
        let mut state = OptimizerState {
            optimizer: TrainOptimizer::adamw_with_hyperparameters(
                set.vars.clone(),
                cfg.learning_rate,
                cfg.weight_decay,
                plan.recipe.adam_beta1,
                plan.recipe.adam_beta2,
                plan.recipe.adam_epsilon,
            )?,
            accumulated: None,
            pending: 0,
            update: 0,
            total_updates,
            warmup_updates,
            ema: HashMap::new(),
        };
        let mut steps_run = 0;
        let mut last_loss = 0.0;
        if let Some((path, file_step)) = resume_checkpoint {
            let (resume, mut ema) =
                load_resume_with_state(&path, &mut state.optimizer, &set, cfg, &fingerprint)?;
            validate_resume_cursor(resume, file_step, cfg)?;
            // The scalar is training-report state, not a factor or an EMA weight.
            last_loss = ema
                .remove("last_loss")
                .ok_or_else(|| error("resume checkpoint is missing the last loss"))?
                .to_scalar::<f32>()?;
            if !last_loss.is_finite() {
                return Err(error("resume checkpoint has a non-finite last loss"));
            }
            restore_ema(
                &mut ema,
                &set,
                plan.recipe.ema_decay.is_some(),
                &self.device,
            )?;
            state.ema = ema;
            state.update = resume.update_idx;
            steps_run = resume.step;
        }

        let schedule =
            item_major_schedule(TRAINER_ID, cache.len(), &cfg.training_buckets(), cfg.seed)?;
        let mut resume_due = false;
        let mut checkpoint_step = steps_run;
        'train: for step in steps_run.saturating_add(1)..=cfg.steps {
            let mut gradient = None;
            let mut loss = 0.0;
            for lane in 0..cfg.batch_size {
                if req.cancel.is_cancelled() {
                    break 'train;
                }
                let ordinal = (step as usize - 1) * cfg.batch_size as usize + lane as usize;
                let index = schedule.cache_index(ordinal);
                let example = &cache[index];
                let uncached = if example.target.is_none() {
                    let vae = live_vae
                        .as_ref()
                        .ok_or_else(|| error("missing uncached target encoder"))?;
                    match target_latent(
                        vae,
                        &req.items[index].image_path,
                        cfg.resolution,
                        &self.device,
                        &req.cancel,
                    ) {
                        Ok(latent) => Some(latent),
                        Err(_) if req.cancel.is_cancelled() => break 'train,
                        Err(e) => return Err(e),
                    }
                } else {
                    None
                };
                let clean = example
                    .target
                    .as_ref()
                    .or(uncached.as_ref())
                    .ok_or_else(|| error("missing target latent"))?;
                let seed = sample_seed(cfg.seed, step, lane as usize);
                let (sample_loss, grads) = match micro_step(
                    &dit,
                    &set,
                    &plan,
                    cfg,
                    example,
                    &empty,
                    clean,
                    seed,
                    &req.cancel,
                ) {
                    Ok(result) => result,
                    Err(_) if req.cancel.is_cancelled() => break 'train,
                    Err(e) => return Err(e),
                };
                if !sample_loss.is_finite() {
                    return Err(error(format!(
                        "non-finite loss at step {step}, item {}",
                        index + 1
                    )));
                }
                accumulate_grads(&mut gradient, grads, &set.vars)?;
                loss += sample_loss;
            }
            let mut gradient = gradient.ok_or_else(|| error("empty training microbatch"))?;
            if cfg.alpha != 0.0
                && !set
                    .vars
                    .iter()
                    .any(|var| gradient.get(var.as_tensor()).is_some())
            {
                return Err(error(format!(
                    "no trainable projection received a gradient at step {step}"
                )));
            }
            scale_grads(&mut gradient, &set.vars, 1.0 / f64::from(cfg.batch_size))?;
            accumulate_grads(&mut state.accumulated, gradient, &set.vars)?;
            state.pending += 1;
            if state.pending == cfg.gradient_accumulation || step == cfg.steps {
                state.step(&set, cfg, &plan)?;
            }
            steps_run = step;
            last_loss = loss / cfg.batch_size as f32;
            on_progress(TrainingProgress::Training {
                step,
                total: cfg.steps,
                loss: last_loss,
            });
            if cfg.save_every > 0 && step.is_multiple_of(cfg.save_every) && step < cfg.steps {
                resume_due = true;
                if state.pending != 0 {
                    create_output_dir(&req.output_dir)?;
                    save_adapter(
                        &req.output_dir.join(checkpoint_filename(stem, step)),
                        &plan,
                        &set,
                        &HashMap::new(),
                    )?;
                    on_progress(TrainingProgress::Checkpoint { step });
                }
            }
            if state.pending == 0 && (resume_due || step == cfg.steps) {
                save_state(req, &plan, &set, &state, steps_run, last_loss, &fingerprint)?;
                checkpoint_step = steps_run;
                on_progress(TrainingProgress::Checkpoint { step: steps_run });
                resume_due = false;
            }
            if cfg.sample_every > 0
                && step.is_multiple_of(cfg.sample_every)
                && !cfg.sample_prompts.is_empty()
                && !req.cancel.is_cancelled()
            {
                // Reuse the production route while its weights have the device to themselves.
                // The factor handles and optimizer state remain resident for exact continuation.
                crate::synchronized_release((dit, live_vae.take()), || {
                    ExecPolicy::synchronize(&CandleExecPolicy::new(self.device.clone()))
                })?;
                create_output_dir(&req.output_dir)?;
                self.sample_previews(req, &plan, &set, step, on_progress, warnings)?;
                if step == cfg.steps || req.cancel.is_cancelled() {
                    break;
                }
                self.receipt.ensure_unchanged()?;
                dit = dev::load_transformer(
                    self.weights()?,
                    &self.device,
                    &[],
                    GenerationMemory::default(),
                )?;
                set.reattach_peft_lora(&mut TargetHost {
                    dit: &mut dit,
                    targets: &plan.targets,
                })?;
                if !cfg.cache_latents {
                    live_vae = Some(dev::load_vae(self.weights()?, &self.device, true, false)?);
                }
            }
        }

        if steps_run == 0 {
            return Err(CandleError::Canceled);
        }
        if state.pending == 0 && steps_run > checkpoint_step {
            save_state(req, &plan, &set, &state, steps_run, last_loss, &fingerprint)?;
            on_progress(TrainingProgress::Checkpoint { step: steps_run });
        }
        // Publish any fully computed microbatches after a cancel. The resume cursor stays
        // at the last scheduled update, because this shortened window is not replayable
        // as an uninterrupted continuation.
        state.step(&set, cfg, &plan)?;
        on_progress(TrainingProgress::Saving);
        create_output_dir(&req.output_dir)?;
        let adapter_path =
            std::path::absolute(req.output_dir.join(&req.file_name)).map_err(error)?;
        save_adapter(&adapter_path, &plan, &set, &HashMap::new())?;
        if !state.ema.is_empty() {
            let ema_dir = req.output_dir.join("ema");
            create_output_dir(&ema_dir)?;
            save_adapter(&ema_dir.join(&req.file_name), &plan, &set, &state.ema)?;
        }
        Ok(TrainingOutput {
            adapter_path,
            steps: steps_run,
            final_loss: last_loss,
        })
    }
}

fn save_state(
    req: &TrainingRequest,
    plan: &TrainingPlan,
    set: &LoraSet,
    state: &OptimizerState,
    step: u32,
    loss: f32,
    fingerprint: &str,
) -> Result<()> {
    let stem = file_stem(&req.file_name);
    let file = checkpoint_filename(stem, step);
    create_output_dir(&req.output_dir)?;
    save_adapter(&req.output_dir.join(&file), plan, set, &HashMap::new())?;
    if !state.ema.is_empty() {
        let ema_dir = req.output_dir.join("ema");
        create_output_dir(&ema_dir)?;
        save_adapter(&ema_dir.join(file), plan, set, &state.ema)?;
    }
    let mut extra = state.ema.clone();
    extra.insert("last_loss".into(), Tensor::new(loss, &Device::Cpu)?);
    save_resume_with_state(
        &req.output_dir,
        stem,
        step,
        state.update,
        &state.optimizer,
        set,
        &req.config,
        fingerprint,
        &extra,
    )?;
    Ok(())
}

impl Trainer for Ideogram46Trainer {
    fn descriptor(&self) -> &TrainerDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &TrainingRequest) -> gen_core::Result<()> {
        Ok(self.plan(req).map(|_| ())?)
    }

    fn train(
        &mut self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> gen_core::Result<TrainingOutput> {
        Ok(self.train_inner(req, on_progress, &mut Vec::new())?)
    }

    fn train_with_report(
        &mut self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> gen_core::Result<TrainingReport> {
        let mut warnings = Vec::new();
        let output = self.train_inner(req, on_progress, &mut warnings)?;
        Ok(TrainingReport { output, warnings })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_accepts_complete_updates_and_short_terminal_accumulation() {
        let cfg = TrainingConfig {
            steps: 5,
            gradient_accumulation: 3,
            ..Default::default()
        };
        let cursor = |step, update_idx| ResumeMeta { step, update_idx };
        assert!(validate_resume_cursor(cursor(3, 1), 3, &cfg).is_ok());
        assert!(validate_resume_cursor(cursor(5, 2), 5, &cfg).is_ok());
        assert!(validate_resume_cursor(cursor(2, 1), 2, &cfg).is_err());
        assert!(validate_resume_cursor(cursor(3, 1), 5, &cfg).is_err());
        assert!(validate_resume_cursor(cursor(5, 1), 5, &cfg).is_err());
        assert!(validate_resume_cursor(cursor(6, 2), 6, &cfg).is_err());
    }
}
