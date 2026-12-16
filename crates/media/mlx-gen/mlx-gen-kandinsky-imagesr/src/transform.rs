//! `kandinsky_imagesr_2` — Kandinsky ImageSR 2.0 [`Transform`] on Apple MLX (SW-7278).
//!
//! Combines:
//! - strict local-path loading via [`gen_core_kandinsky_imagesr::ImageSrResources`],
//! - native MLX [`KandinskyImageSRBakedTransformer3DModel`],
//! - single-owner 16-channel FLUX [`mlx_gen::codecs::kl2d::AutoencoderKl2d`] (`scaling_factor = 0.3611`,
//!   `shift_factor = 0.0`, deterministic `encode_mean_nchw`),
//! - one-step rectified-flow latent correction (`corrected = lq - t * pred`) in FP32, and
//! - shared upstream host tiling, replicate padding, Keys bicubic upsampling, boundary-aware
//!   Hanning blending, progress, and cooperative cancellation via
//!   [`gen_core_kandinsky_imagesr::run_tiled_imagesr`].

use gen_core::exec_policy::ExecPolicy as _;
use gen_core::route::{
    AdapterSurface, ModelBinding, ProductLimits, ResidencyPhaseKind, ResidencyPhaseNode,
    ResidencySurface, RouteBindings, RouteDefaults, RouteRecord, RouteStructure,
    SeedAndBatchSemantics, SeedScheme, WeightPlanDeclaration, WeightSourceKind,
};
use gen_core::{CompletedTransform, Modality, SizeFloor, StepSupport};
use gen_core_kandinsky_imagesr::{
    completed_execution_identity, run_tiled_imagesr, ImageSrPlan, ImageSrResources,
    ModelIndexConfig, TransformerConfig, VaeConfig, DEFAULT_SCALE, FAMILY, MAX_OUTPUT_DIMENSION,
    MAX_SCALE, MODEL_ID,
};
use mlx_gen::array::scalar;
use mlx_gen::codecs::kl2d::{
    AutoencoderKl2d, Kl2dComputeDtype, Kl2dConfig, Kl2dKeyDialect, Kl2dOptionalLayer, NoopKl2dHooks,
};
use mlx_gen::weights::Weights;
use mlx_gen::{
    gen_core, AttentionPlan, CancelFlag, Error, Image, LoadSpec, Precision, Progress, Result,
    Transform, TransformCapabilities, TransformDescriptor, TransformRegistration, TransformRequest,
};
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_rs::ops::{add, clip, concatenate_axis, multiply, ones_dtype, subtract};
use mlx_rs::{Array, Dtype};

use crate::memory_strategy;
use crate::transformer::KandinskyImageSRBakedTransformer3DModel;

fn selected_device_kind() -> Option<&'static str> {
    let kind = mlx_rs::Stream::task_local_or_default()
        .get_device()
        .ok()?
        .get_type()
        .ok()?;
    Some(match kind {
        mlx_rs::DeviceType::Cpu => "mlx_cpu",
        mlx_rs::DeviceType::Gpu => "mlx_metal",
    })
}

fn compute_dtype(precision: Precision) -> Dtype {
    match precision {
        Precision::Fp32 => Dtype::Float32,
        Precision::Bf16 => Dtype::Bfloat16,
    }
}

fn vae_kl_config(vae: &VaeConfig, precision: Precision) -> Kl2dConfig {
    let mut kl_cfg = Kl2dConfig::kl2d_16ch(
        "kandinsky_imagesr_2_vae",
        vae.scaling_factor,
        vae.effective_shift_factor(),
    )
    .with_load_encoder(true)
    .with_load_decoder(true)
    .with_key_dialect(Kl2dKeyDialect::Diffusers)
    .with_quant_convs(Kl2dOptionalLayer::Disabled, Kl2dOptionalLayer::Disabled)
    .with_block_out_channels(vae.block_out_channels.iter().map(|&c| c as i32).collect())
    .with_layers_per_block(vae.layers_per_block)
    .with_norm(vae.norm_num_groups as i32, 1e-6)
    .with_latent_channels(vae.latent_channels as i32);
    kl_cfg.compute_dtype = match precision {
        Precision::Fp32 => Kl2dComputeDtype::ForceF32,
        // Keep BF16 weights and cast FP32 inputs (including FP32 corrected latents) to weight
        // dtype during encode/decode, promoting outputs back to Float32.
        Precision::Bf16 => Kl2dComputeDtype::WeightDtypeOutputF32,
    };
    kl_cfg
}

/// Identity + capabilities, constructible without weights.
pub fn descriptor() -> TransformDescriptor {
    TransformDescriptor {
        id: MODEL_ID,
        family: FAMILY,
        backend: "mlx",
        capabilities: TransformCapabilities {
            scale: true,
            min_edge: false,
            resolution: false,
            max_scale: MAX_SCALE,
            is_diffusion: false,
            supports_strength: false,
            mac_only: true,
            default_scale: DEFAULT_SCALE,
            input_budget: None,
            supports_color_fix: false,
        },
    }
}

/// Composed memory-route declaration for Kandinsky ImageSR 2.0 (`kandinsky_imagesr_2`).
pub fn route() -> RouteRecord {
    RouteRecord {
        route_id: MODEL_ID,
        family: FAMILY,
        backend: "mlx",
        modality: Modality::Image,
        mac_only: true,
        structure: RouteStructure {
            denoiser: ModelBinding::non_diffusion(MODEL_ID),
            adapters: AdapterSurface::unsupported(),
            residency: ResidencySurface {
                lifetime_graph: vec![ResidencyPhaseNode::new(
                    ResidencyPhaseKind::Upsample,
                    ["kandinsky_imagesr_2_transformer", "kandinsky_imagesr_2_vae"],
                    false,
                )],
                ..Default::default()
            },
            weight_plan: WeightPlanDeclaration {
                source_kind: WeightSourceKind::SnapshotDirectory,
                supported_quants: &[],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(memory_strategy::memory_contract_spec()),
            ..Default::default()
        },
        limits: ProductLimits {
            min_size: 1,
            max_size: MAX_OUTPUT_DIMENSION,
            size_floor: SizeFloor::RangeCheckedOnGrid { multiple: 1 },
            supported_steps: StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: SeedAndBatchSemantics {
            seed_scheme: SeedScheme::DeterministicSynthesis,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: RouteDefaults::default(),
        bindings: RouteBindings::default()
            .with_composed_memory_registration(memory_strategy::MEMORY_REGISTRATION)
            .with_memory_load_validation(memory_strategy::validate_load)
            .with_memory_runtime_facts(memory_strategy::runtime_facts)
            .with_memory_execution_registration(memory_strategy::MEMORY_EXECUTION_REGISTRATION),
    }
}

/// Loaded native MLX Kandinsky ImageSR 2.0 super-resolution transform.
pub struct KandinskyImageSR {
    descriptor: TransformDescriptor,
    model_index: ModelIndexConfig,
    transformer_config: TransformerConfig,
    vae_config: VaeConfig,
    transformer: KandinskyImageSRBakedTransformer3DModel,
    vae: AutoencoderKl2d,
    memory_strategy: gen_core::MemoryProviderContract,
    precision: Precision,
}

impl KandinskyImageSR {
    /// Load Kandinsky ImageSR 2.0 strictly from local paths in `spec` (zero network fetches).
    pub fn load(spec: &LoadSpec) -> Result<Self> {
        memory_strategy::validate_load(MODEL_ID, spec)?;
        let resources = ImageSrResources::from_spec(spec)?;

        let tx_dtype = compute_dtype(spec.precision);
        let tx_weights = Weights::from_file(&resources.transformer_weights_path)?;
        let transformer = KandinskyImageSRBakedTransformer3DModel::from_weights(
            &tx_weights,
            resources.transformer.clone(),
            resources.model_index.scale_factor,
            tx_dtype,
        )?;
        drop(tx_weights);

        let vae_weights = Weights::from_file(&resources.vae_weights_path)?;
        let kl_cfg = vae_kl_config(&resources.vae, spec.precision);
        let vae = AutoencoderKl2d::from_weights(&vae_weights, kl_cfg)?;
        drop(vae_weights);

        let policy = MlxExecPolicy::new();
        let vae_arrays = vae.arrays();
        policy.materialize_pending_loads(vae_arrays.iter().copied())?;
        policy.materialize_all(vae_arrays)?;

        let memory_strategy = memory_strategy::contract_for_resources(spec, &resources)?;
        Ok(Self {
            descriptor: descriptor(),
            model_index: resources.model_index,
            transformer_config: resources.transformer,
            vae_config: resources.vae,
            transformer,
            vae,
            memory_strategy,
            precision: spec.precision,
        })
    }

    /// The loaded route-derived memory-strategy contract.
    pub fn memory_strategy_contract(&self) -> &gen_core::MemoryProviderContract {
        &self.memory_strategy
    }

    /// Registered safety check bound to this instance's compute precision.
    pub fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        memory_strategy::loaded_safety_check(self.precision, &self.memory_strategy, context)
    }

    pub fn model_index(&self) -> &ModelIndexConfig {
        &self.model_index
    }

    pub fn transformer_config(&self) -> &TransformerConfig {
        &self.transformer_config
    }

    pub fn vae_config(&self) -> &VaeConfig {
        &self.vae_config
    }

    /// Validate and plan a request against the loaded bundle's configs.
    pub fn plan(&self, req: &TransformRequest) -> Result<ImageSrPlan> {
        Ok(ImageSrPlan::from_request(
            req,
            &self.model_index,
            &self.transformer_config,
        )?)
    }

    /// Run VAE encode -> baked DiT -> one-step correction -> VAE decode on one batch of NCHW tiles
    /// `[batch, 3, tile_size, tile_size]` in `[0.0, 1.0]`.
    fn infer_tiles_chunk(
        &self,
        tiles_nchw: &[f32],
        batch: usize,
        plan: &ImageSrPlan,
        attention_plan: AttentionPlan<'_>,
        cancel: &CancelFlag,
    ) -> Result<Vec<f32>> {
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let policy = MlxExecPolicy::new();
        let tile_size = plan.tile_size as i32;
        let b = batch as i32;

        // 1. Pixels [0, 1] -> [-1, 1] in VAE dtype -> deterministic mean * scaling_factor (shift=0).
        let pixels = Array::from_slice(tiles_nchw, &[b, 3, tile_size, tile_size]);
        let vae_in =
            subtract(&multiply(&pixels, scalar(2.0))?, scalar(1.0))?.as_dtype(self.vae.dtype())?;
        let lq = self
            .vae
            .encode_mean_nchw(&vae_in, false, &NoopKl2dHooks)?
            .as_dtype(Dtype::Float32)?;
        policy.materialize(&lq)?;
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }

        // 2. NCHW [B, 16, h, w] -> [B, 1, h, w, 16] (optionally visual_cond concat) in model dtype.
        let latent = lq.transpose_axes(&[0, 2, 3, 1])?.expand_dims(1)?;
        let hidden_states = if self.transformer_config.visual_cond {
            let lsh = latent.shape();
            let mask = ones_dtype(&[lsh[0], lsh[1], lsh[2], lsh[3], 1], latent.dtype())?;
            concatenate_axis(&[&latent, &latent, &mask], -1)?
        } else {
            latent
        };
        let hidden_states = hidden_states.as_dtype(self.transformer.compute_dtype())?;

        // 3. One-step baked transformer forward.
        let pred = self
            .transformer
            .forward(&hidden_states, plan.timestep_index, attention_plan)?;
        let pred_nchw = pred
            .squeeze_axes(&[1])?
            .transpose_axes(&[0, 3, 1, 2])?
            .as_dtype(Dtype::Float32)?;

        // 4. One-step rectified-flow correction in FP32: `corrected = lq - t * pred`.
        let corrected = subtract(&lq, &multiply(scalar(plan.timestep), &pred_nchw)?)?;
        policy.materialize(&corrected)?;
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }

        // 5. VAE decode (`AutoencoderKl2d::decode_nchw` divides by `scaling_factor`, `shift = 0.0`).
        // With `Kl2dComputeDtype::WeightDtypeOutputF32` under `Precision::Bf16`, `decode_nchw`
        // casts FP32 `corrected` to BF16, runs the decoder in BF16, and promotes outputs to FP32.
        let decoded = self
            .vae
            .decode_nchw(&corrected, &NoopKl2dHooks)?
            .as_dtype(Dtype::Float32)?;
        let out = multiply(
            &add(&clip(&decoded, (-1.0f32, 1.0f32))?, scalar(1.0))?,
            scalar(0.5),
        )?
        .as_dtype(Dtype::Float32)?;
        policy.materialize(&out)?;
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }

        let total = batch * 3 * (plan.tile_size as usize) * (plan.tile_size as usize);
        let flat = out.reshape(&[total as i32])?;
        policy.materialize(&flat)?;
        let host = flat.as_slice::<f32>().to_vec();
        mlx_rs::memory::clear_cache();
        Ok(host)
    }

    fn apply_impl(
        &self,
        req: &TransformRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Image, ImageSrPlan)> {
        let attention_plan = memory_strategy::resolve_attention_plan(req.memory, &req.cancel)?;
        let plan = self.plan(req)?;
        let image = run_tiled_imagesr(
            &req.image,
            &plan,
            &req.cancel,
            on_progress,
            |chunk_nchw, batch| {
                self.infer_tiles_chunk(chunk_nchw, batch, &plan, attention_plan, &req.cancel)
                    .map_err(gen_core::Error::from)
            },
        );
        mlx_rs::memory::clear_cache();
        Ok((image?, plan))
    }
}

impl Transform for KandinskyImageSR {
    fn descriptor(&self) -> &TransformDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &TransformRequest) -> gen_core::Result<()> {
        memory_strategy::resolve_attention_plan(req.memory, &req.cancel)
            .map_err(gen_core::Error::from)?;
        ImageSrPlan::from_request(req, &self.model_index, &self.transformer_config).map(|_| ())
    }

    fn apply(
        &self,
        req: &TransformRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<Image> {
        self.apply_impl(req, on_progress)
            .map(|(image, _)| image)
            .map_err(Into::into)
    }

    fn apply_with_execution_report(
        &self,
        req: &TransformRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<CompletedTransform> {
        let device_before = selected_device_kind();
        let (image, plan) = self.apply_impl(req, on_progress)?;
        let device_after = selected_device_kind();
        let device = (device_before == device_after)
            .then_some(device_after)
            .flatten();
        if req.cancel.is_cancelled() {
            return Err(gen_core::Error::Canceled);
        }
        let execution = completed_execution_identity(
            &plan,
            &image,
            self.descriptor.backend,
            concat!(
                env!("CARGO_PKG_NAME"),
                "@",
                env!("CARGO_PKG_VERSION"),
                ":imagesr-v1"
            ),
            serde_json::json!({
                "precision": format!("{:?}", self.precision),
                "baked_visual_modulation": self.transformer_config.baked_visual_modulation,
                "vae_scaling_factor": self.vae_config.scaling_factor,
                "vae_shift_factor": self.vae_config.effective_shift_factor(),
                "device": device,
            }),
        )?;
        CompletedTransform::new(image, execution, self.descriptor())
    }
}

/// Registry loader for the MLX Kandinsky ImageSR 2.0 transform.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Transform>> {
    Ok(Box::new(KandinskyImageSR::load(spec)?))
}

/// Transform registration consumed by [`crate::register_providers`].
pub(crate) const REGISTRATION: TransformRegistration = TransformRegistration { descriptor, load };

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::{Quant, WeightsSource};

    #[test]
    fn descriptor_declares_kandinsky_imagesr_2_surface() {
        let d = descriptor();
        assert_eq!(d.id, "kandinsky_imagesr_2");
        assert_eq!(d.family, "kandinsky_imagesr");
        assert_eq!(d.backend, "mlx");
        let c = &d.capabilities;
        assert!(c.scale && !c.min_edge && !c.resolution);
        assert_eq!(c.default_scale, 2.0);
        assert_eq!(c.max_scale, 4.0);
        assert!(!c.is_diffusion && !c.supports_strength && !c.supports_color_fix);
        assert!(c.mac_only);
        assert_eq!(c.input_budget, None);
    }

    #[test]
    fn load_refuses_unsupported_spec_knobs_before_touching_disk() {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/kandinsky-not-on-disk".into()));
        spec.quantize = Some(Quant::Q4);
        assert!(matches!(
            KandinskyImageSR::load(&spec),
            Err(Error::Unsupported(msg)) if msg.contains("quantize")
        ));

        let mut nvfp4 = LoadSpec::new(WeightsSource::Dir("/kandinsky-not-on-disk".into()));
        nvfp4.quantize = Some(Quant::Nvfp4);
        assert!(matches!(
            KandinskyImageSR::load(&nvfp4),
            Err(Error::Unsupported(msg)) if msg.contains("quantize")
        ));

        let mut with_te = LoadSpec::new(WeightsSource::Dir("/kandinsky-not-on-disk".into()));
        with_te.text_encoder = Some(WeightsSource::Dir("/te".into()));
        assert!(matches!(
            KandinskyImageSR::load(&with_te),
            Err(Error::Unsupported(msg)) if msg.contains("text_encoder")
        ));

        let missing = LoadSpec::new(WeightsSource::Dir("/kandinsky-not-on-disk".into()));
        assert!(KandinskyImageSR::load(&missing).is_err());
    }

    #[test]
    fn vae_kl_config_selects_weight_dtype_output_f32_for_bf16() {
        let vae_cfg = VaeConfig::from_json_str(
            r#"{
                "act_fn": "silu",
                "block_out_channels": [128, 256, 512, 512],
                "in_channels": 3,
                "out_channels": 3,
                "latent_channels": 16,
                "layers_per_block": 2,
                "norm_num_groups": 32,
                "scaling_factor": 0.3611,
                "shift_factor": 0.1159,
                "use_quant_conv": false,
                "use_post_quant_conv": false
            }"#,
        )
        .expect("valid Kandinsky ImageSR VAE config");

        let bf16 = vae_kl_config(&vae_cfg, Precision::Bf16);
        assert_eq!(bf16.compute_dtype, Kl2dComputeDtype::WeightDtypeOutputF32);
        assert_eq!(bf16.scaling_factor, 0.3611);
        assert_eq!(bf16.shift_factor, 0.0);
        assert_eq!(bf16.latent_channels, 16);

        let fp32 = vae_kl_config(&vae_cfg, Precision::Fp32);
        assert_eq!(fp32.compute_dtype, Kl2dComputeDtype::ForceF32);
    }
}
