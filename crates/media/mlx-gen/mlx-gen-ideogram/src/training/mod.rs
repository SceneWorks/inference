//! Native Ideogram 4.6 Dev DreamBooth LoRA, for captioned images and instruction/reference pairs.
mod admission;
pub(crate) mod step;
use std::path::{Path, PathBuf};

use crate::{
    loader::{
        load_46_transformer_cancelable, load_46_vae_cancelable, load_text_encoder_cancelable,
        DevSnapshot,
    },
    pipeline::encode_prompt,
    Ideogram4Transformer,
};
use gen_core_family::ideogram_4_6::{self as family, adapters, format_prompt, Reference};
use mlx_gen::codecs::kl2d::AutoencoderKl2d;
use mlx_gen::gen_core::{
    self,
    train::{
        Trainer, TrainerDescriptor, TrainingConfig, TrainingOutput, TrainingProgress,
        TrainingReport, TrainingRequest,
    },
};
use mlx_gen::train::{
    checkpoint as ck,
    dataset::decode_image,
    ideogram_4_6 as contract,
    lora::{accumulate_grads, average_grads, build_lora_targets_with_std, LoraParams},
    trainer_loop::{
        self as loop_, CheckpointAt, LoopStart, PreviewLog, PreviewSink, TrainLoopFamily,
    },
    TrainOptimizer,
};
use mlx_gen::{
    CancelFlag, Error, GenerationOutput, GenerationRequest, Image, LoadSpec, Precision, Result,
};
use mlx_rs::{Array, Dtype};

pub fn descriptor() -> TrainerDescriptor {
    contract::trainer_descriptor("mlx")
}
pub fn load_trainer(spec: &LoadSpec) -> Result<Box<dyn Trainer>> {
    if spec.precision != Precision::Bf16
        || spec.quantize.is_some()
        || !crate::memory_strategy::clean_base(spec)
    {
        return Err(Error::Unsupported(
            "Dev training requires the frozen, dense BF16 base without overlays".into(),
        ));
    }
    let mut prepared = spec.clone();
    contract::prepare_bf16_base(&mut prepared)?;
    let snapshot = DevSnapshot::from_spec(&prepared)?;
    Ok(Box::new(DevTrainer {
        snapshot,
        desc: descriptor(),
    }))
}
mlx_gen::register_trainer! {pub(crate) const TRAINER_REGISTRATION = descriptor => load_trainer}

struct DevTrainer {
    snapshot: DevSnapshot,
    desc: TrainerDescriptor,
}
impl Trainer for DevTrainer {
    fn descriptor(&self) -> &TrainerDescriptor {
        &self.desc
    }
    fn validate(&self, req: &TrainingRequest) -> gen_core::Result<()> {
        contract::validate_request("mlx", req).map(|_| ())
    }
    fn train(
        &mut self,
        req: &TrainingRequest,
        on: &mut dyn FnMut(TrainingProgress),
    ) -> gen_core::Result<TrainingOutput> {
        self.train_with_report(req, on).map(|r| r.output)
    }
    fn train_with_report(
        &mut self,
        req: &TrainingRequest,
        on: &mut dyn FnMut(TrainingProgress),
    ) -> gen_core::Result<TrainingReport> {
        self.run(req, on).map_err(|error| {
            // MLX transforms carry only Exception, including the backward recompute callback.
            if req.cancel.is_cancelled() {
                gen_core::Error::Canceled
            } else {
                error.into()
            }
        })
    }
}

fn cropped_target(path: &Path, edge: u32) -> Result<Image> {
    let image = decode_image(path)?;
    if (image.width, image.height) == (edge, edge) {
        return Ok(image);
    }
    // The pinned trainer passes a (height,width) pair to torchvision Resize. Its subsequent
    // RandomCrop of the same dimensions is an identity.
    let rgb = gen_core::imageops::resize_bilinear_u8(
        &image.pixels,
        image.height as usize,
        image.width as usize,
        edge as usize,
        edge as usize,
    )?;
    Ok(Image {
        width: edge,
        height: edge,
        pixels: rgb.iter().map(|v| *v as u8).collect(),
    })
}

fn encode_target(vae: &AutoencoderKl2d, req: &TrainingRequest, index: usize) -> Result<Array> {
    let target = cropped_target(&req.items[index].image_path, req.config.resolution)?;
    let clean = crate::dev::encode_latent(vae, &target, false, &req.cancel)?;
    mlx_gen::exec_policy::materialize(&clean)?;
    Ok(clean)
}

impl DevTrainer {
    fn run(
        &self,
        req: &TrainingRequest,
        on: &mut dyn FnMut(TrainingProgress),
    ) -> Result<TrainingReport> {
        let plan = contract::validate_request("mlx", req)?;
        let cfg = &req.config;
        let check = || req.cancel.check_or(|| Error::Canceled);
        check()?;
        on(TrainingProgress::Preparing);
        let fingerprint = plan.mlx_resume_fingerprint(req)?;
        std::fs::create_dir_all(&req.output_dir)?;
        let stem = mlx_gen::train::output_stem(&req.file_name)?;
        let is_edit = plan.mode == adapters::TrainingMode::Edit;
        let tokenizer = self.snapshot.load_tokenizer()?;
        let tokenize = |prompt: &str, edit: bool| -> Result<Vec<i32>> {
            check()?;
            let ids = tokenizer.encode_ids(&format_prompt(prompt, edit), false)?;
            plan.recipe.conditioning_padding(ids.len(), 0)?;
            Ok(ids)
        };
        let empty_ids = tokenize("", false)?;
        let text_ids = req
            .items
            .iter()
            .map(|item| tokenize(&item.caption, is_edit))
            .collect::<Result<Vec<_>>>()?;
        let preview_ids = cfg
            .sample_prompts
            .iter()
            .take(if cfg.sample_every > 0 {
                loop_::SAMPLE_PROMPT_CAP
            } else {
                0
            })
            .map(|prompt| Ok((prompt.clone(), tokenize(prompt, is_edit)?)))
            .collect::<Result<Vec<_>>>()?;
        admission::check(
            &self.snapshot,
            req,
            &plan,
            &text_ids,
            &preview_ids,
            empty_ids.len(),
        )?;
        on(TrainingProgress::LoadingModel);
        let tower = load_text_encoder_cancelable(&self.snapshot.text, &req.cancel)?;
        let encode = |ids: &[i32]| -> Result<Array> {
            check()?;
            let embedded = encode_prompt(&tower, ids)?;
            mlx_gen::exec_policy::materialize(&embedded)?;
            Ok(embedded)
        };
        let empty = encode(&empty_ids)?;
        let texts = text_ids
            .iter()
            .map(|ids| encode(ids))
            .collect::<Result<Vec<_>>>()?;
        let previews = preview_ids
            .into_iter()
            .map(|(prompt, ids)| Ok((prompt, encode(&ids)?)))
            .collect::<Result<Vec<_>>>()?;
        drop(tower);
        check()?;
        let vae = load_46_vae_cancelable(&self.snapshot.vae, &req.cancel)?;
        let mut samples = Vec::with_capacity(req.items.len());
        for (i, (text, item)) in texts.into_iter().zip(&req.items).enumerate() {
            check()?;
            on(TrainingProgress::Caching {
                current: i as u32 + 1,
                total: req.items.len() as u32,
            });
            let (reference, ref_size) = match item.reference_image_paths.first() {
                Some(path) => {
                    let image = decode_image(path)?;
                    let reference = Reference::from_image(&image, 1)?;
                    let (w, h) = reference.size;
                    plan.recipe.conditioning_padding(
                        text.shape()[1] as usize,
                        (w / 32) as usize * (h / 32) as usize,
                    )?;
                    let pixels = reference.prepare()?;
                    let latent = crate::dev::encode_latent(&vae, &pixels, true, &req.cancel)?;
                    mlx_gen::exec_policy::materialize(&latent)?;
                    (Some(latent), Some((w, h)))
                }
                None => (None, None),
            };
            let clean = cfg
                .cache_latents
                .then(|| encode_target(&vae, req, i))
                .transpose()?;
            samples.push(step::Sample {
                clean,
                text,
                reference,
                ref_size,
            });
        }
        let uncached_vae = (!cfg.cache_latents).then_some(vae);
        check()?;
        let mut dit =
            load_46_transformer_cancelable(&self.snapshot.transformer, false, &req.cancel)?;
        let target_paths: Vec<_> = plan.targets.iter().map(|t| t.path.clone()).collect();
        let (.., params) = build_lora_targets_with_std(
            &mut dit,
            &target_paths,
            cfg.rank as i32,
            cfg.seed,
            contract::initial_a_std(cfg.rank)?,
        )?;
        let opt = loop_::adapter_optimizer(cfg)?;
        let mut start = LoopStart::fresh(opt, params);
        let mut shadow = None;
        if cfg.resume {
            let (path, _) = ck::find_latest_resume(&req.output_dir, stem).ok_or_else(|| {
                Error::Msg("Dev trainer resume requested without an optimizer checkpoint".into())
            })?;
            let (restored, meta) = ck::load_resume_with_identity(
                &path,
                &mut start.opt,
                ck::ResumeIdentity {
                    config: cfg,
                    request_fingerprint: &fingerprint,
                },
            )?;
            if restored.len() != start.params.len()
                || start.params.iter().any(|(k, v)| {
                    restored
                        .get(k)
                        .is_none_or(|p| p.shape() != v.shape() || p.dtype() != Dtype::Float32)
                })
            {
                return Err(Error::Msg(
                    "Dev training checkpoint has incompatible trainable factors".into(),
                ));
            }
            start.params = restored;
            start.start_step = meta.step;
            start.update_idx = meta.update_idx;
            if plan.recipe.ema_decay.is_some() {
                let saved = mlx_gen::safetensors_stream::SafetensorsStreamReader::open(
                    req.output_dir
                        .join("ema")
                        .join(ck::checkpoint_filename(stem, meta.step)),
                )?;
                shadow = Some(load_shadow(saved, &start.params)?);
            }
        }
        let slots = step::Slots::new(&plan.targets);
        let mut runner = Runner {
            dit,
            slots,
            samples,
            uncached_vae,
            epoch: None,
            order: Vec::new(),
            empty,
            previews,
            plan,
            shadow,
            req,
            snapshot: &self.snapshot,
            fingerprint,
        };
        let mut warnings = Vec::new();
        let output = loop_::run_train_loop(&mut runner, req, stem, start, on, &mut warnings)?;
        Ok(TrainingReport { output, warnings })
    }
}

fn load_shadow(
    mut reader: mlx_gen::safetensors_stream::SafetensorsStreamReader,
    params: &LoraParams,
) -> Result<LoraParams> {
    let mut map = LoraParams::new();
    for (name, expected) in params {
        let (stem, role) = name.rsplit_once('.').unwrap();
        let key = format!(
            "transformer.{stem}.{}.weight",
            if role == "lora_a" { "lora_A" } else { "lora_B" }
        );
        let array = reader.read_array(&key)?;
        if array.shape() != expected.shape() || array.dtype() != Dtype::Float32 {
            return Err(Error::Msg(format!("invalid EMA state for {stem}")));
        }
        map.insert(name.clone(), array);
    }
    Ok(map)
}

struct Runner<'a> {
    dit: Ideogram4Transformer,
    slots: step::Slots,
    samples: Vec<step::Sample>,
    uncached_vae: Option<AutoencoderKl2d>,
    epoch: Option<u64>,
    order: Vec<usize>,
    empty: Array,
    previews: Vec<(String, Array)>,
    plan: contract::TrainingPlan,
    shadow: Option<LoraParams>,
    req: &'a TrainingRequest,
    snapshot: &'a DevSnapshot,
    fingerprint: String,
}
impl Runner<'_> {
    fn write(&self, path: &Path, params: &LoraParams) -> Result<()> {
        let cfg = &self.req.config;
        adapters::save_adapter(
            path,
            self.plan.mode,
            cfg.rank,
            cfg.alpha,
            &self.plan.targets,
            |stem, factor| {
                let key = format!(
                    "{stem}.{}",
                    if factor == adapters::Factor::A {
                        "lora_a"
                    } else {
                        "lora_b"
                    }
                );
                let a = params
                    .get(key.as_str())
                    .ok_or_else(|| gen_core::Error::Msg(format!("missing {key}")))?;
                let a = mlx_gen::array::contiguous(a)?;
                mlx_gen::exec_policy::materialize(&a)?;
                Ok((
                    a.shape().iter().map(|&x| x as usize).collect(),
                    a.as_slice::<f32>()
                        .iter()
                        .flat_map(|n| n.to_le_bytes())
                        .collect(),
                ))
            },
        )?;
        Ok(())
    }
    fn write_both(&self, path: &Path, params: &LoraParams) -> Result<()> {
        self.write(path, params)?;
        if let Some(ema) = &self.shadow {
            let dir = self.req.output_dir.join("ema");
            std::fs::create_dir_all(&dir)?;
            self.write(
                &dir.join(
                    path.file_name()
                        .ok_or_else(|| Error::Msg("missing adapter filename".into()))?,
                ),
                ema,
            )?;
        }
        Ok(())
    }
}

impl TrainLoopFamily for Runner<'_> {
    fn micro_step(&mut self, step: u32, params: &LoraParams) -> Result<(f32, LoraParams)> {
        let cfg = &self.req.config;
        let mut gradients = None;
        let mut loss = 0.;
        let n = self.samples.len();
        for batch in 0..cfg.batch_size {
            self.req.cancel.check_or(|| Error::Canceled)?;
            let draw = (u64::from(step) - 1) * u64::from(cfg.batch_size) + u64::from(batch);
            let epoch = draw / n as u64;
            if self.epoch != Some(epoch) {
                self.order = (0..n).collect();
                gen_core::train::BucketSchedule::shuffle_items(
                    &mut self.order,
                    cfg.seed,
                    epoch,
                    0x4944454f,
                );
                self.epoch = Some(epoch);
            }
            let item = self.order[(draw % n as u64) as usize];
            let sample = &self.samples[item];
            let clean = match &sample.clean {
                Some(clean) => clean.clone(),
                None => encode_target(
                    self.uncached_vae
                        .as_ref()
                        .expect("uncached target needs VAE"),
                    self.req,
                    item,
                )?,
            };
            let seed = gen_core::train::splitmix64(cfg.seed ^ draw);
            let normal =
                mlx_rs::random::normal::<f32>(&[1], None, None, Some(&mlx_rs::random::key(seed)?))?
                    .item::<f32>();
            let uniform = ((gen_core::train::splitmix64(seed) >> 40) as f32) * (1.0 / 16777216.);
            let key = mlx_rs::random::key(seed ^ 0x4944454f4e4f4953)?;
            let (l, g) = step::loss_and_grads(
                &mut self.dit,
                &self.slots,
                params,
                &self.plan.recipe,
                cfg,
                step::Draw {
                    sample,
                    clean: &clean,
                    empty: &self.empty,
                    resolution: cfg.resolution,
                    normal,
                    uniform,
                    key,
                },
                &self.req.cancel,
            )?;
            loss += l;
            accumulate_grads(&mut gradients, g)?;
        }
        Ok((
            loss / cfg.batch_size as f32,
            average_grads(gradients.unwrap(), cfg.batch_size)?,
        ))
    }

    fn optimizer_update(
        &mut self,
        opt: &mut TrainOptimizer,
        params: &mut LoraParams,
        grads: &LoraParams,
        cfg: &TrainingConfig,
        idx: u32,
    ) -> Result<()> {
        let recipe = &self.plan.recipe;
        let TrainOptimizer::AdamW { opt: adam, .. } = opt else {
            return Err(Error::Msg("Dev training requires FP32 AdamW".into()));
        };
        let step = f64::from(idx) + 1.;
        let b1 = 1. - f64::from(recipe.adam_beta1).powf(step);
        let b2 = (1. - f64::from(recipe.adam_beta2).powf(step)).sqrt();
        // mlx-rs uses uncorrected moments. These coefficients implement PyTorch AdamW with its
        // epsilon after sqrt(v_hat) and decoupled decay at the original scheduled LR.
        adam.betas = (
            Array::from_f32(recipe.adam_beta1),
            Array::from_f32(recipe.adam_beta2),
        );
        let lr = adam.lr.clone();
        adam.lr = lr.multiply(Array::from_f32((b2 / b1) as f32))?;
        adam.weight_decay = Array::from_f32(cfg.weight_decay * (b1 / b2) as f32);
        adam.eps = Array::from_f32(recipe.adam_epsilon * b2 as f32);
        let clipped = mlx_gen::train::lora::clip_and_noise_grads_with_norm(
            grads,
            cfg,
            idx,
            cfg.seed,
            recipe.max_grad_norm,
        )?;
        opt.step(params, &clipped)?;
        mlx_gen::exec_policy::materialize_all(params.values())?;
        if let Some(decay) = recipe.ema_for_update(u64::from(idx) + 1) {
            match &mut self.shadow {
                None => {
                    self.shadow = Some(params.clone());
                }
                Some(shadow) => {
                    for (key, p) in params.iter() {
                        let old = &shadow[key];
                        let next = old
                            .multiply(Array::from_f32(decay))?
                            .add(p.multiply(Array::from_f32(1. - decay))?)?;
                        mlx_gen::exec_policy::materialize(&next)?;
                        shadow.insert(key.clone(), next);
                    }
                }
            }
        }
        Ok(())
    }

    fn save_checkpoint(&mut self, at: CheckpointAt<'_>) -> Result<()> {
        self.write_both(
            &at.output_dir
                .join(ck::checkpoint_filename(at.stem, at.step)),
            at.params,
        )?;
        // A mid-accumulation adapter is usable for rendering, but resuming its optimizer would
        // discard pending gradients. Only publish recovery bundles following an update.
        if at.step.is_multiple_of(at.accum) || at.step == self.req.config.steps {
            ck::save_resume_with_identity(
                at.output_dir,
                at.stem,
                at.step,
                at.update_idx,
                at.opt,
                at.params,
                ck::ResumeIdentity {
                    config: &self.req.config,
                    request_fingerprint: &self.fingerprint,
                },
            )?;
        }
        Ok(())
    }
    fn previews_enabled(&self) -> bool {
        !self.previews.is_empty()
    }
    fn render_previews(
        &mut self,
        step: u32,
        params: &LoraParams,
        sink: &mut PreviewSink<'_>,
    ) -> Result<()> {
        let cfg = &self.req.config;
        self.slots
            .install_all(&mut self.dit, params, cfg.alpha / cfg.rank as f32)?;
        let loaded;
        let vae = match &self.uncached_vae {
            Some(vae) => vae,
            None => {
                loaded = load_46_vae_cancelable(&self.snapshot.vae, &self.req.cancel)?;
                &loaded
            }
        };
        let log = PreviewLog {
            tag: "[ideogram]",
            trainer: contract::TRAINER_ID,
            what: "training preview",
            canceled_stops: true,
            report_failures: true,
        };
        loop_::render_preview_prompts(
            sink,
            step,
            cfg.seed,
            &self.req.cancel,
            &self.previews,
            |p| p.0.as_str(),
            &log,
            |(prompt, text), seed| {
                let mut req = GenerationRequest {
                    prompt: prompt.clone(),
                    width: cfg.resolution,
                    height: cfg.resolution,
                    steps: Some(cfg.sample_steps),
                    seed: Some(seed),
                    guidance: Some(cfg.sample_guidance_scale),
                    cancel: self.req.cancel.clone(),
                    ..Default::default()
                };
                if let Some(path) = self.req.items[0].reference_image_paths.first() {
                    req.conditioning.push(gen_core::Conditioning::Reference {
                        image: decode_image(path)?,
                        strength: None,
                    });
                }
                let plan = family::plan_request(&req)?;
                let GenerationOutput::Images(mut images) = crate::dev::render(
                    &self.dit,
                    vae,
                    &req,
                    &plan,
                    (
                        text,
                        (cfg.sample_guidance_scale > 1.).then_some(&self.empty),
                        None,
                    ),
                    Default::default(),
                    &mut |_| {},
                )?
                else {
                    return Err(Error::Msg("Dev preview returned no image".into()));
                };
                images
                    .pop()
                    .ok_or_else(|| Error::Msg("Dev preview returned no image".into()))
            },
        );
        Ok(())
    }
    fn save_final(&mut self, params: &LoraParams) -> Result<PathBuf> {
        let path = self.req.output_dir.join(&self.req.file_name);
        self.write_both(&path, params)?;
        Ok(path)
    }
}
