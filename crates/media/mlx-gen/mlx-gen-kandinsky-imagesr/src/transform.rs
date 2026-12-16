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
    AutoencoderKl2d, Kl2dAttention, Kl2dComputeDtype, Kl2dConfig, Kl2dHooks, Kl2dKeyDialect,
    Kl2dOptionalLayer, Kl2dResnet,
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

fn load_vae_from_weights(
    mut vae_weights: Weights,
    vae_cfg: &VaeConfig,
    precision: Precision,
) -> Result<AutoencoderKl2d> {
    // Explicitly cast VAE weights to the selected compute dtype so an F32 VAE checkpoint loaded
    // under `Precision::Bf16` matches `memory_strategy::asset_facts_for` and Candle's BF16 load
    // instead of remaining F32 under `Kl2dComputeDtype::WeightDtypeOutputF32`.
    vae_weights.cast_all(compute_dtype(precision))?;
    let kl_cfg = vae_kl_config(vae_cfg, precision);
    AutoencoderKl2d::from_weights(&vae_weights, kl_cfg)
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

/// Evaluates each KL-2D VAE stage/resnet in-place, propagates the selected request
/// [`AttentionPlan`] into VAE mid-block attention, and releases Metal allocator cache across
/// spatial scale transitions so 1024x1024 encode/decode does not retain a multi-GiB lazy graph.
struct VaeStageEvalHooks<'a> {
    attention_plan: AttentionPlan<'a>,
}

impl VaeStageEvalHooks<'_> {
    fn eval_stage(build: &mut dyn FnMut() -> Result<Array>) -> Result<Array> {
        let out = build()?;
        MlxExecPolicy::new().materialize(&out)?;
        Ok(out)
    }

    fn eval_scale_transition(build: &mut dyn FnMut() -> Result<Array>) -> Result<Array> {
        let out = build()?;
        MlxExecPolicy::new().materialize(&out)?;
        mlx_rs::memory::clear_cache();
        Ok(out)
    }
}

impl Kl2dHooks for VaeStageEvalHooks<'_> {
    fn attention_plan(&self, _is_encoder: bool, _bounded: bool) -> AttentionPlan<'_> {
        self.attention_plan
    }
    fn run_decode_in(
        &self,
        _z: &Array,
        _conv_in_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        Self::eval_stage(build)
    }

    fn run_decode_out(
        &self,
        _x: &Array,
        _conv_out_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        Self::eval_stage(build)
    }

    fn run_encode_in(
        &self,
        _x: &Array,
        _conv_in_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        Self::eval_stage(build)
    }

    fn run_encode_out(
        &self,
        _body: &Array,
        _conv_out_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        Self::eval_stage(build)
    }

    fn run_resnet(
        &self,
        _is_encoder: bool,
        _resnet: &Kl2dResnet,
        _x: &Array,
        _evaluated: bool,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        Self::eval_stage(build)
    }

    fn run_attention(
        &self,
        _is_encoder: bool,
        _attn: &Kl2dAttention,
        _x: &Array,
        _plan: AttentionPlan<'_>,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        Self::eval_stage(build)
    }

    fn run_upsample(
        &self,
        _x: &Array,
        _cw: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        Self::eval_scale_transition(build)
    }

    fn run_downsample(
        &self,
        _x: &Array,
        _cw: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        Self::eval_scale_transition(build)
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
        let vae = load_vae_from_weights(vae_weights, &resources.vae, spec.precision)?;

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

    /// Run per-tile VAE encode -> batched baked DiT -> one-step correction -> per-tile VAE decode
    /// on one batch of NCHW tiles `[batch, 3, tile_size, tile_size]` in `[0.0, 1.0]`.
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
        let tile_elements = 3 * (plan.tile_size as usize) * (plan.tile_size as usize);
        if batch == 0 || tiles_nchw.len() != batch * tile_elements {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: invalid tile chunk length {} for batch={batch} tile_size={tile_size}",
                tiles_nchw.len()
            )));
        }

        let vae_hooks = VaeStageEvalHooks { attention_plan };

        // Stage 1: Per-tile VAE encode (`[1, 3, H, W]` -> `[1, 16, h, w]` F32) so pixel-space
        // allocator cache stays bounded at B=1 and is flushed before the DiT stage.
        let mut lq_tiles = Vec::with_capacity(batch);
        for i in 0..batch {
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            let tile_slice = &tiles_nchw[i * tile_elements..(i + 1) * tile_elements];
            let lq_one = {
                let pixels = Array::from_slice(tile_slice, &[1, 3, tile_size, tile_size]);
                let vae_in = subtract(&multiply(&pixels, scalar(2.0))?, scalar(1.0))?
                    .as_dtype(self.vae.dtype())?;
                let encoded = self
                    .vae
                    .encode_mean_nchw(&vae_in, false, &vae_hooks)?
                    .as_dtype(Dtype::Float32)?;
                policy.materialize(&encoded)?;
                encoded
            };
            mlx_rs::memory::clear_cache();
            lq_tiles.push(lq_one);
        }
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }

        let lq = if lq_tiles.len() == 1 {
            lq_tiles.pop().expect("non-empty batch")
        } else {
            let refs: Vec<&Array> = lq_tiles.iter().collect();
            let cat = concatenate_axis(&refs, 0)?;
            policy.materialize(&cat)?;
            drop(lq_tiles);
            mlx_rs::memory::clear_cache();
            cat
        };

        // Stage 2: Batched baked DiT forward + FP32 one-step rectified-flow correction.
        let corrected = {
            let latent = lq.transpose_axes(&[0, 2, 3, 1])?.expand_dims(1)?;
            let hidden_states = if self.transformer_config.visual_cond {
                let lsh = latent.shape();
                let mask = ones_dtype(&[lsh[0], lsh[1], lsh[2], lsh[3], 1], latent.dtype())?;
                concatenate_axis(&[&latent, &latent, &mask], -1)?
            } else {
                latent
            };
            let hidden_states = hidden_states.as_dtype(self.transformer.compute_dtype())?;
            policy.materialize(&hidden_states)?;

            let pred =
                self.transformer
                    .forward(&hidden_states, plan.timestep_index, attention_plan)?;
            drop(hidden_states);

            let pred_nchw = pred
                .squeeze_axes(&[1])?
                .transpose_axes(&[0, 3, 1, 2])?
                .as_dtype(Dtype::Float32)?;
            drop(pred);

            let corrected = subtract(&lq, &multiply(scalar(plan.timestep), &pred_nchw)?)?;
            policy.materialize(&corrected)?;
            drop(pred_nchw);
            drop(lq);
            corrected
        };
        mlx_rs::memory::clear_cache();
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }

        // Stage 3: Per-tile VAE decode (`[1, 16, h, w]` -> `[1, 3, H, W]` in `[0, 1]`) so
        // pixel-space decode cache never overlaps with DiT or other batch tiles.
        let mut host = Vec::with_capacity(batch * tile_elements);
        for i in 0..batch {
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            {
                let corr_one = if batch == 1 {
                    corrected.clone()
                } else {
                    mlx_layers::slice_axis(&corrected, 0, i as i32, 1)?
                };
                let decoded = self
                    .vae
                    .decode_nchw(&corr_one, &vae_hooks)?
                    .as_dtype(Dtype::Float32)?;
                let out = multiply(
                    &add(&clip(&decoded, (-1.0f32, 1.0f32))?, scalar(1.0))?,
                    scalar(0.5),
                )?
                .as_dtype(Dtype::Float32)?;
                let flat = out.reshape(&[tile_elements as i32])?;
                policy.materialize(&flat)?;
                host.extend_from_slice(flat.as_slice::<f32>());
            }
            mlx_rs::memory::clear_cache();
        }
        drop(corrected);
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

    #[test]
    fn bf16_load_downcasts_f32_vae_checkpoint_weights() {
        use std::collections::HashMap;

        let c: i32 = 4;
        let z: i32 = 16;
        let vae_cfg = VaeConfig::from_json_str(&format!(
            r#"{{
                "act_fn": "silu",
                "block_out_channels": [{c}, {c}, {c}, {c}],
                "in_channels": 3,
                "out_channels": 3,
                "latent_channels": {z},
                "layers_per_block": 1,
                "norm_num_groups": 2,
                "scaling_factor": 0.3611,
                "shift_factor": 0.1159,
                "use_quant_conv": false,
                "use_post_quant_conv": false
            }}"#
        ))
        .expect("valid synthetic VAE config");

        let mut tensors: HashMap<String, Array> = HashMap::new();
        let f32_zeros = |shape: &[i32]| Array::zeros::<f32>(shape).unwrap();
        let insert_resnet = |map: &mut HashMap<String, Array>, prefix: &str| {
            for k in ["norm1", "norm2"] {
                map.insert(format!("{prefix}.{k}.weight"), f32_zeros(&[c]));
                map.insert(format!("{prefix}.{k}.bias"), f32_zeros(&[c]));
            }
            for k in ["conv1", "conv2"] {
                map.insert(format!("{prefix}.{k}.weight"), f32_zeros(&[c, c, 3, 3]));
                map.insert(format!("{prefix}.{k}.bias"), f32_zeros(&[c]));
            }
        };
        let insert_attn = |map: &mut HashMap<String, Array>, prefix: &str| {
            map.insert(format!("{prefix}.group_norm.weight"), f32_zeros(&[c]));
            map.insert(format!("{prefix}.group_norm.bias"), f32_zeros(&[c]));
            for proj in ["to_q", "to_k", "to_v", "to_out.0"] {
                map.insert(format!("{prefix}.{proj}.weight"), f32_zeros(&[c, c]));
                map.insert(format!("{prefix}.{proj}.bias"), f32_zeros(&[c]));
            }
        };

        // Encoder (4 stages for 8x spatial downsample, all F32).
        tensors.insert("encoder.conv_in.weight".into(), f32_zeros(&[c, 3, 3, 3]));
        tensors.insert("encoder.conv_in.bias".into(), f32_zeros(&[c]));
        for i in 0..4 {
            insert_resnet(&mut tensors, &format!("encoder.down_blocks.{i}.resnets.0"));
            if i < 3 {
                tensors.insert(
                    format!("encoder.down_blocks.{i}.downsamplers.0.conv.weight"),
                    f32_zeros(&[c, c, 3, 3]),
                );
                tensors.insert(
                    format!("encoder.down_blocks.{i}.downsamplers.0.conv.bias"),
                    f32_zeros(&[c]),
                );
            }
        }
        insert_resnet(&mut tensors, "encoder.mid_block.resnets.0");
        insert_resnet(&mut tensors, "encoder.mid_block.resnets.1");
        insert_attn(&mut tensors, "encoder.mid_block.attentions.0");
        tensors.insert("encoder.conv_norm_out.weight".into(), f32_zeros(&[c]));
        tensors.insert("encoder.conv_norm_out.bias".into(), f32_zeros(&[c]));
        tensors.insert(
            "encoder.conv_out.weight".into(),
            f32_zeros(&[2 * z, c, 3, 3]),
        );
        tensors.insert("encoder.conv_out.bias".into(), f32_zeros(&[2 * z]));

        // Decoder (4 stages for 8x spatial upsample, all F32).
        tensors.insert("decoder.conv_in.weight".into(), f32_zeros(&[c, z, 3, 3]));
        tensors.insert("decoder.conv_in.bias".into(), f32_zeros(&[c]));
        insert_resnet(&mut tensors, "decoder.mid_block.resnets.0");
        insert_resnet(&mut tensors, "decoder.mid_block.resnets.1");
        insert_attn(&mut tensors, "decoder.mid_block.attentions.0");
        for i in 0..4 {
            insert_resnet(&mut tensors, &format!("decoder.up_blocks.{i}.resnets.0"));
            insert_resnet(&mut tensors, &format!("decoder.up_blocks.{i}.resnets.1"));
            if i < 3 {
                tensors.insert(
                    format!("decoder.up_blocks.{i}.upsamplers.0.conv.weight"),
                    f32_zeros(&[c, c, 3, 3]),
                );
                tensors.insert(
                    format!("decoder.up_blocks.{i}.upsamplers.0.conv.bias"),
                    f32_zeros(&[c]),
                );
            }
        }
        tensors.insert("decoder.conv_norm_out.weight".into(), f32_zeros(&[c]));
        tensors.insert("decoder.conv_norm_out.bias".into(), f32_zeros(&[c]));
        tensors.insert("decoder.conv_out.weight".into(), f32_zeros(&[3, c, 3, 3]));
        tensors.insert("decoder.conv_out.bias".into(), f32_zeros(&[3]));

        let vae_bf16 = load_vae_from_weights(
            Weights::from_map(tensors.clone()),
            &vae_cfg,
            Precision::Bf16,
        )
        .expect("F32 VAE checkpoint loads under Precision::Bf16");
        let bf16_arrays = vae_bf16.arrays();
        assert!(!bf16_arrays.is_empty());
        assert!(
            bf16_arrays.iter().all(|a| a.dtype() == Dtype::Bfloat16),
            "every loaded VAE weight must downcast to Bfloat16 under Precision::Bf16"
        );

        let vae_fp32 = load_vae_from_weights(Weights::from_map(tensors), &vae_cfg, Precision::Fp32)
            .expect("F32 VAE checkpoint loads under Precision::Fp32");
        assert!(
            vae_fp32
                .arrays()
                .iter()
                .all(|a| a.dtype() == Dtype::Float32),
            "every loaded VAE weight must remain Float32 under Precision::Fp32"
        );
    }

    #[test]
    fn vae_hooks_propagate_selected_attention_plan() {
        let cancel = CancelFlag::new();
        let constrained = memory_strategy::resolve_attention_plan(
            Some(gen_core::GenerationMemory {
                chunk_attention: true,
                ..Default::default()
            }),
            &cancel,
        )
        .expect("chunk_attention resolves");
        let hooks = VaeStageEvalHooks {
            attention_plan: constrained,
        };
        assert_eq!(
            Kl2dHooks::attention_plan(&hooks, true, false).budget,
            constrained.budget
        );
        assert_eq!(
            Kl2dHooks::attention_plan(&hooks, false, false).budget,
            constrained.budget
        );
    }
}
