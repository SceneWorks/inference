//! Native training policy for ideogram-ai/Ideogram-4.6-dev. Based on the official wrapper
//! at 8d4685de and Diffusers' DreamBooth LoRA script at 7db8167b. Both backends implement
//! their tensor operations under this contract. Registration belongs to the device trainer.

use super::{
    NetworkType, OptimizerPrecision, TrainerDescriptor, TrainingConfig, TrainingRequest,
    TrainingTechniques,
};
use gen_core::{generator::Modality, Error, LoadSpec, Result, WeightsSource};
pub use gen_core_family::ideogram_4_6::adapters::{
    self, export_metadata, resolve_targets, Target, TrainingMode, FAMILY,
};
pub use gen_core_family::ideogram_4_6::MODEL_ID as TRAINER_ID;
use gen_core_family::{
    ideogram_4_6::{
        artifacts::{bind_bf16_file, BF16_SOURCE_REVISION, CONVERSION_SOURCE_FILES},
        MAX_TEXT_TOKENS, OUTPUT_GRID,
    },
    ideogram_scheduler::LogitNormalSchedule,
};
use serde::Deserialize;

pub const CAPTIONED_KERNEL: &str = "ideogram_4_6_dev_lora";
pub const EDIT_KERNEL: &str = "ideogram_4_6_dev_edit_lora";
pub const OPTIONS_KEY: &str = "ideogram_4_6_dev";

fn invalid(detail: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("{TRAINER_ID} trainer: {detail}"))
}

/// Seal the dense base consumed by the trainer and its adapter replay. Retain caller seals.
pub fn prepare_bf16_base(spec: &mut LoadSpec) -> Result<()> {
    if spec.prepared_file_pins().is_prepared() || spec.source_inventory().is_some() {
        return spec.validate_prepared_file_pins();
    }
    let WeightsSource::Dir(root) = &spec.weights else {
        return Err(invalid("requires the official BF16 snapshot directory"));
    };
    let paths = CONVERSION_SOURCE_FILES.iter().map(|file| file.path).chain([
        "tokenizer/tokenizer.json",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ]);
    let pins = paths
        .map(|path| bind_bf16_file(spec, root, path))
        .collect::<Result<Vec<_>>>()?;
    spec.prepare_with_file_pins(pins)
}

pub fn trainer_descriptor(backend: &'static str) -> TrainerDescriptor {
    TrainerDescriptor {
        id: TRAINER_ID,
        family: FAMILY,
        backend,
        modality: Modality::Image,
        supports_lora: true,
        supports_lokr: false,
        supports_control: false,
        supports_full_finetune: false,
        max_reference_images: 1,
        techniques: TrainingTechniques::NONE,
    }
}

/// The official single-device settings. Batch size and gradient accumulation remain the
/// requester's choice. Both frozen-base forward and adapter initialization retain their
/// source dtypes (BF16 base, Gaussian FP32 A with std 1/rank, zero FP32 B).
pub fn default_training_config() -> TrainingConfig {
    TrainingConfig {
        rank: 256,
        alpha: 256.0,
        learning_rate: 1e-5,
        steps: 2500,
        resolution: 1024,
        save_every: 500,
        gradient_checkpointing: true,
        cache_latents: true,
        ..TrainingConfig::default()
    }
}

/// PEFT's Gaussian initializer samples each independent FP32 A with this standard
/// deviation. All B factors start at zero (including each of the three Q/K/V projections).
pub fn initial_a_std(rank: u32) -> Result<f32> {
    if rank == 0 {
        return Err(invalid("LoRA initialization requires positive rank"));
    }
    Ok(1. / rank as f32)
}

/// Model-specific `TrainingConfig.model_options[OPTIONS_KEY]`. A disabled EMA is explicit null.
/// The run's actual LR, weight decay, and seed are the typed TrainingConfig values.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Recipe {
    pub logit_mean: f32,
    pub logit_std: f32,
    pub caption_dropout_prob: f32,
    pub max_sequence_length: usize,
    pub adam_beta1: f32,
    pub adam_beta2: f32,
    pub adam_epsilon: f32,
    pub max_grad_norm: f32,
    pub ema_decay: Option<f32>,
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            logit_mean: 1.0,
            logit_std: 1.0,
            caption_dropout_prob: 0.1,
            max_sequence_length: MAX_TEXT_TOKENS,
            adam_beta1: 0.9,
            adam_beta2: 0.95,
            adam_epsilon: 1e-15,
            max_grad_norm: 1.,
            ema_decay: Some(0.999),
        }
    }
}

impl Recipe {
    pub fn from_config(config: &TrainingConfig) -> Result<Self> {
        let mut recipe: Self = match config.model_options.get(OPTIONS_KEY) {
            None => Self::default(),
            Some(value) => {
                serde_json::from_value(value.clone()).map_err(|e| invalid(e.to_string()))?
            }
        };
        // The worker forwards the Studio caption-dropout field with its other advanced options.
        if let Some(value) = config.model_options.get("captionDropout") {
            let supplied = value
                .as_f64()
                .ok_or_else(|| invalid("captionDropout must be numeric"))?
                as f32;
            if config
                .model_options
                .get(OPTIONS_KEY)
                .and_then(|v| v.get("caption_dropout_prob"))
                .is_some()
                && recipe.caption_dropout_prob != supplied
            {
                return Err(invalid("conflicting caption dropout settings"));
            }
            recipe.caption_dropout_prob = supplied;
        }
        if !recipe.logit_mean.is_finite()
            || !recipe.logit_std.is_finite()
            || recipe.logit_std < 0.0
            || !(0.0..1.0).contains(&recipe.caption_dropout_prob)
            || recipe.max_sequence_length == 0
            || !(0.0..1.0).contains(&recipe.adam_beta1)
            || !(0.0..1.0).contains(&recipe.adam_beta2)
            || !recipe.adam_epsilon.is_finite()
            || recipe.adam_epsilon <= 0.0
            || !recipe.max_grad_norm.is_finite()
            || recipe.max_grad_norm < 0.
            || recipe
                .ema_decay
                .is_some_and(|decay| !(0.0..1.0).contains(&decay))
        {
            return Err(invalid(
                "invalid logit-normal, caption dropout, conditioning budget, AdamW, or EMA setting",
            ));
        }
        Ok(recipe)
    }

    /// Draw once per item. On Empty, select the full pre-encoded empty-prompt bundle at the
    /// same output grid (hidden states, position IDs, roles, segments) and zero reference rows.
    pub fn conditioning(&self, uniform_draw: f32) -> Result<Conditioning> {
        if !(0.0..1.0).contains(&uniform_draw) {
            return Err(invalid("expected dropout draw in [0,1)"));
        }
        Ok(if uniform_draw < self.caption_dropout_prob {
            Conditioning::Empty
        } else {
            Conditioning::Item
        })
    }

    /// The source left-pads its text + reference region to max_sequence_length. The output
    /// tokens follow it and never count towards this budget.
    pub fn conditioning_padding(
        &self,
        text_tokens: usize,
        reference_tokens: usize,
    ) -> Result<usize> {
        if text_tokens == 0 {
            return Err(invalid("expected encoded caption or encoded empty prompt"));
        }
        self.max_sequence_length
            .checked_sub(text_tokens)
            .and_then(|n| n.checked_sub(reference_tokens))
            .ok_or_else(|| {
                invalid(format!(
                    "{text_tokens} text + {reference_tokens} reference tokens exceed {}",
                    self.max_sequence_length
                ))
            })
    }

    /// The source initializes the first EMA shadow to the first updated parameters, then
    /// fixes both the minimum and maximum decay to the wrapper's value.
    pub fn ema_for_update(&self, one_based_update: u64) -> Option<f32> {
        self.ema_decay
            .map(|decay| if one_based_update <= 1 { 0.0 } else { decay })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Conditioning {
    Item,
    Empty,
}

impl Conditioning {
    /// Select one complete cached prompt/position/segment/role bundle and its reference stream
    /// together. Sparse packing omits an absent reference; dense packing supplies zero rows.
    pub fn select<'a, B, R>(
        self,
        item: &'a B,
        empty: &'a B,
        reference: Option<&'a R>,
    ) -> (&'a B, Option<&'a R>) {
        match self {
            Self::Item => (item, reference),
            Self::Empty => (empty, None),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainingStep {
    /// FP32 draw. For a low-precision latent, cast sigma to the latent dtype before mixing and
    /// computing 1-sigma, as in the pinned Diffusers loop.
    pub sigma: f32,
}

impl TrainingStep {
    pub fn model_time(self) -> f32 {
        1.0 - self.sigma
    }
    pub fn noisy_latent(self, clean: f32, noise: f32) -> f32 {
        self.model_time() * clean + self.sigma * noise
    }
}

pub fn training_step(
    recipe: &Recipe,
    width: u32,
    height: u32,
    standard_normal: f32,
) -> Result<TrainingStep> {
    if width == 0
        || height == 0
        || !standard_normal.is_finite()
        || !recipe.logit_mean.is_finite()
        || !recipe.logit_std.is_finite()
        || recipe.logit_std < 0.
    {
        return Err(invalid(
            "training step needs pixel geometry and a finite draw",
        ));
    }
    let schedule = LogitNormalSchedule::for_resolution(
        height,
        width,
        recipe.logit_mean.into(),
        recipe.logit_std.into(),
    );
    Ok(TrainingStep {
        sigma: schedule.training_sigma(standard_normal),
    })
}

/// Only generated rows participate. Device autograd applies this same residual over its output
/// suffix, taking the mean squared error in FP32. Shared flow helpers predicting noise-clean
/// must change the target sign for this DiT's raw output.
pub fn velocity_target(clean: f32, noise: f32) -> f32 {
    clean - noise
}

/// Slice a packed prediction at its generated suffix before computing the loss. A provider
/// with a sparse, unpadded conditioning stream passes its actual prefix length.
pub fn generated_rows(
    packed_rows: usize,
    conditioning_rows: usize,
    image_rows: usize,
) -> Result<std::ops::Range<usize>> {
    if image_rows == 0 || packed_rows.checked_sub(conditioning_rows) != Some(image_rows) {
        return Err(invalid(
            "packed prediction does not end with the generated image rows",
        ));
    }
    Ok(conditioning_rows..packed_rows)
}

/// FP32 reference for one item's generated prediction. The device graph reduces the same
/// entries for its differentiable loss. Prefix and padding rows must already be sliced away.
pub fn velocity_mean_squared_error(generated: &[f32], clean: &[f32], noise: &[f32]) -> Result<f32> {
    if generated.is_empty() || generated.len() != clean.len() || generated.len() != noise.len() {
        return Err(invalid(
            "expected equally sized nonempty generated, clean, and noise slices",
        ));
    }
    let sum: f32 = generated
        .iter()
        .zip(clean)
        .zip(noise)
        .map(|((&p, &x), &n)| {
            let err = p - velocity_target(x, n);
            err * err
        })
        .sum();
    Ok(sum / generated.len() as f32)
}

#[derive(Debug)]
pub struct TrainingPlan {
    pub mode: TrainingMode,
    pub recipe: Recipe,
    pub targets: Vec<Target>,
}

impl TrainingPlan {
    /// Bind the Dev trajectory to the dataset digest, keeping the existing Candle bundle format.
    pub fn resume_fingerprint(&self, req: &TrainingRequest, base_revision: &str) -> Result<String> {
        Ok(format!(
            "{TRAINER_ID}/v1;{};{base_revision};{};{:?}",
            super::resume::request_fingerprint(req)?,
            req.config.batch_size,
            self.recipe,
        ))
    }

    /// MLX restores Adam moments. Bind the rate and decay used for subsequent updates too.
    pub fn mlx_resume_fingerprint(&self, req: &TrainingRequest) -> Result<String> {
        Ok(format!(
            "{};learning_rate={:?};weight_decay={:?}",
            self.resume_fingerprint(req, BF16_SOURCE_REVISION)?,
            req.config.learning_rate,
            req.config.weight_decay,
        ))
    }
}

/// Validate the dataset, configuration, and trainable factor selection before loading any weights.
pub fn validate_request(backend: &'static str, req: &TrainingRequest) -> Result<TrainingPlan> {
    let desc = trainer_descriptor(backend);
    super::validate_control_request(&desc, req)?;
    super::validate_full_finetune_request(&desc, req)?;
    super::validate_training_techniques(&desc, req)?;
    super::validate_edit_request(&desc, req)?;
    super::refuse_reference_control_model_options(TRAINER_ID, req)?;
    if req.items.is_empty()
        || req
            .items
            .iter()
            .any(|item| item.caption.trim().is_empty() || item.control_image_path.is_some())
    {
        return Err(invalid(
            "every item requires a caption or edit instruction and an image, with no control input",
        ));
    }
    let cfg = &req.config;
    if cfg.network_type != NetworkType::Lora
        || !matches!(cfg.train_dtype.as_str(), "bf16" | "bfloat16")
        || !cfg.optimizer.eq_ignore_ascii_case("adamw")
        || !cfg.timestep_type.eq_ignore_ascii_case("sigmoid")
        || !cfg.timestep_bias.eq_ignore_ascii_case("balanced")
        || !cfg.loss_type.eq_ignore_ascii_case("mse")
        || super::optimizer_precision_from_config(cfg)? != OptimizerPrecision::Fp32
        || super::qlora_quantized_base_from_config(cfg)?
    {
        return Err(invalid(
            "expected BF16 frozen base, FP32 AdamW LoRA, balanced sigmoid timesteps and MSE",
        ));
    }
    if cfg.rank == 0
        || i32::try_from(cfg.rank).is_err()
        || !cfg.alpha.is_finite()
        || !cfg.learning_rate.is_finite()
        || cfg.learning_rate <= 0.0
        || !cfg.weight_decay.is_finite()
        || cfg.weight_decay < 0.0
        || cfg.steps == 0
        || cfg.batch_size == 0
        || cfg.gradient_accumulation == 0
    {
        return Err(invalid(
            "invalid rank, alpha, optimizer rate, decay, steps, or batch size",
        ));
    }
    let mode = if req.items[0].is_edit_pair() {
        TrainingMode::Edit
    } else {
        TrainingMode::Captioned
    };
    let grid = u64::from(cfg.resolution / OUTPUT_GRID);
    if cfg.resolution == 0
        || grid * grid + MAX_TEXT_TOKENS as u64 > i32::MAX as u64
        || !cfg.resolution.is_multiple_of(OUTPUT_GRID)
        || !cfg.aspect_ratio_buckets.is_empty()
    {
        return Err(invalid(format!(
            "training target requires square crops divisible by {OUTPUT_GRID}"
        )));
    }
    // The source reference has its own dimensions. Its encoded rows and text length are
    // checked by conditioning_padding during per-item preparation.
    let recipe = Recipe::from_config(cfg)?;
    let targets = resolve_targets(&cfg.lora_target_modules)?;
    Ok(TrainingPlan {
        mode,
        recipe,
        targets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::{CancelFlag, TrainingItem};

    fn request() -> TrainingRequest {
        TrainingRequest {
            items: vec![TrainingItem::captioned("image.png".into(), "Blue".into())],
            config: default_training_config(),
            output_dir: "out".into(),
            file_name: "a.safetensors".into(),
            trigger_words: vec![],
            cancel: CancelFlag::new(),
        }
    }

    #[test]
    fn mlx_resume_refuses_changes_to_the_dev_training_trajectory() {
        use crate::resume::{
            check_resume_fingerprints, training_config_fingerprint, REQUEST_FINGERPRINT_KEY,
            TRAINING_CONFIG_KEY,
        };
        let dir = tempfile::tempdir().unwrap();
        let mut req = request();
        req.items[0].image_path = dir.path().join("image.png");
        std::fs::write(&req.items[0].image_path, b"training input").unwrap();
        let fingerprint = |req: &TrainingRequest| {
            validate_request("mlx", req)
                .unwrap()
                .mlx_resume_fingerprint(req)
                .unwrap()
        };
        let metadata = [
            (
                TRAINING_CONFIG_KEY.to_owned(),
                training_config_fingerprint(&req.config),
            ),
            (REQUEST_FINGERPRINT_KEY.to_owned(), fingerprint(&req)),
        ]
        .into();
        check_resume_fingerprints(&metadata, &req.config, &fingerprint(&req)).unwrap();
        let original = req.config.clone();
        let rejects = |req: &TrainingRequest| {
            assert!(check_resume_fingerprints(&metadata, &req.config, &fingerprint(req)).is_err());
        };

        req.config.batch_size += 1;
        rejects(&req);

        req.config = original.clone();
        req.config.model_options.insert(
            OPTIONS_KEY.to_owned(),
            serde_json::json!({ "adam_beta2": 0.99, "ema_decay": null }),
        );
        rejects(&req);

        req.config = original.clone();
        req.config.learning_rate *= 2.;
        rejects(&req);

        req.config = original;
        req.config.weight_decay += 0.1;
        rejects(&req);
    }

    #[test]
    fn pinned_sigma_dropout_and_ema() {
        let recipe = Recipe::default();
        for (w, h, normal, expected) in [
            (512, 512, 0.0, 0.7310586),
            (1024, 768, -1.0, 0.6339746),
            (768, 1024, 0.0, 0.8248135),
            (1024, 768, 1.0, 0.9275269),
        ] {
            let step = training_step(&recipe, w, h, normal).unwrap();
            assert!((step.sigma - expected).abs() < 1e-7);
            assert_eq!(step.model_time(), 1.0 - step.sigma);
        }
        let cli = Recipe {
            logit_mean: 0.0,
            logit_std: 1.5,
            ..recipe
        };
        assert_eq!(training_step(&cli, 512, 512, 0.0).unwrap().sigma, 0.5);
        let selected = |draw| {
            recipe
                .conditioning(draw)
                .unwrap()
                .select(&[11, 12], &[0, 41], Some(&[21, 22]))
        };
        assert_eq!(selected(0.05), (&[0, 41], None));
        assert_eq!(selected(0.1), (&[11, 12], Some(&[21, 22])));
        assert_eq!(recipe.ema_for_update(1), Some(0.0));
        assert_eq!(recipe.ema_for_update(2), Some(0.999));
        assert!(recipe.conditioning_padding(1025, 1024).is_err());
        assert_eq!(recipe.conditioning_padding(1024, 1024).unwrap(), 0);
    }

    #[test]
    fn generated_only_fp32_velocity_matches_fixture() {
        let clean = [
            0., 0., 0., 1., 2., 2., 2., 1.5, 2., 2., 2., 2., 3., 3., 3., 2.,
        ];
        let noise = [
            1., -1., 0., 1., -1., 0., 1., -1., 1., -1., 0., 1., -1., 0., 1., -1.,
        ];
        let mut predicted = vec![1000.; 24];
        predicted.extend([
            -0.5, 0., 0., 2., 3.5, 1., 1., 4.5, 1.5, 2., 2., 3., 4.5, 2., 2., 5.,
        ]);
        let rows = generated_rows(5, 3, 2).unwrap();
        let generated_loss =
            velocity_mean_squared_error(&predicted[rows.start * 8..rows.end * 8], &clean, &noise)
                .unwrap();
        let small_residual_loss = velocity_mean_squared_error(&[1.0078125], &[0.], &[0.]).unwrap();
        assert_eq!(generated_loss, 1.3125);
        assert_eq!(small_residual_loss, 1.015686);
        assert!(generated_rows(5, 2, 2).is_err());
        assert_eq!(TrainingStep { sigma: 0.25 }.noisy_latent(1.5, -1.), 0.875);
    }

    #[test]
    fn validates_captioned_and_one_reference_before_load() {
        for backend in ["mlx", "candle"] {
            let mut req = request();
            let plan = validate_request(backend, &req).unwrap();
            assert_eq!(plan.mode, TrainingMode::Captioned);
            assert_eq!(plan.targets.len(), 238);
            req.items[0].reference_image_paths.push("ref.png".into());
            assert_eq!(
                validate_request(backend, &req).unwrap().mode,
                TrainingMode::Edit
            );
            req.items[0].reference_image_paths.push("ref2.png".into());
            assert!(validate_request(backend, &req).is_err());
            req.items[0].reference_image_paths.pop();
            req.items
                .push(TrainingItem::captioned("a".into(), "b".into()));
            assert!(validate_request(backend, &req).is_err());
            req.items.pop();
            // A paired target uses its own 16-pixel grid; the source reference is snapped
            // independently and charged to the conditioning budget after its dimensions are read.
            req.config.resolution = 2064;
            assert!(validate_request(backend, &req).is_ok());
            req.config.resolution = u32::MAX - 15;
            assert!(validate_request(backend, &req).is_err());
            req.config.resolution = 1033;
            assert!(validate_request(backend, &req).is_err());
            req.config.resolution = 1024;
            req.items[0].caption.clear();
            assert!(validate_request(backend, &req).is_err());
        }
    }
}
