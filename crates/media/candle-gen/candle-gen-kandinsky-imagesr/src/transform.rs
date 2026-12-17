//! `kandinsky_imagesr_2` — Kandinsky ImageSR 2.0 [`Transform`] provider on Candle (`SW-7279`).
//!
//! Combines:
//! - [`ImageSrResources`] & [`ImageSrPlan`] & [`run_tiled_imagesr`] from `sceneworks-gen-core-kandinsky-imagesr`,
//! - [`KandinskyImageSRBakedTransformer3DModel`] (50-block baked 3D DiT),
//! - the single-owner FLUX.1 16-channel [`AutoencoderKl2d`] (`scaling_factor = 0.3611`,
//!   `shift_factor = 0.0`, deterministic `encode_mean_nchw` + `decode_nchw`),
//! - one-step flow correction in F32 (`corrected = lq - timestep * pred`).

use candle_gen::attention::{attention_budget_from_usize, AttentionPlan, ATTN_SCORES_BUDGET};
use candle_gen::candle_core::{DType, Device, Tensor, D};
use candle_gen::codecs::kl2d::{
    AutoencoderKl2d, Kl2dComputeDtype, Kl2dConfig, Kl2dHooks, Kl2dKeyDialect, Kl2dOptionalLayer,
};
use candle_gen::gen_core::exec_policy::{ExecPolicy, MemoryScope};
use candle_gen::gen_core::{
    self, CancelFlag, CompletedTransform, Image, LoadSpec, MemoryProviderContract,
    MemoryRunContext, MemorySafetyDecision, Precision, Progress, Transform, TransformCapabilities,
    TransformDescriptor, TransformRegistration, TransformRequest,
};
use candle_gen::loader::mmap_var_builder;
use candle_gen::{CandleError as Error, Result};
use candle_layers::exec_policy::CandleExecPolicy;
use gen_core_kandinsky_imagesr::{
    completed_execution_identity, run_tiled_imagesr, ImageSrPlan, ImageSrResources, DEFAULT_SCALE,
    FAMILY, MAX_SCALE, MODEL_ID,
};

use crate::transformer::KandinskyImageSRBakedTransformer3DModel;

/// Identity and capabilities of `kandinsky_imagesr_2`, constructible without loading weights.
pub fn descriptor() -> TransformDescriptor {
    TransformDescriptor {
        id: MODEL_ID,
        family: FAMILY,
        backend: "candle",
        capabilities: TransformCapabilities {
            scale: true,
            min_edge: false,
            resolution: false,
            max_scale: MAX_SCALE,
            is_diffusion: false,
            supports_strength: false,
            mac_only: false,
            default_scale: DEFAULT_SCALE,
            input_budget: None,
            supports_color_fix: false,
        },
    }
}

/// Requested compute dtype for GPU execution (`Precision::Bf16` default, `Precision::Fp32` explicit).
pub fn compute_dtype(spec: &LoadSpec) -> DType {
    match spec.precision {
        Precision::Bf16 => DType::BF16,
        Precision::Fp32 => DType::F32,
    }
}

/// Effective compute dtype on `device`: Candle's CPU backend does not implement BF16 GEMM/Conv2d,
/// so CPU loads always materialize in `F32` while CUDA/Metal honor [`compute_dtype`].
pub fn compute_dtype_on(spec: &LoadSpec, device: &Device) -> DType {
    if device.is_cpu() {
        DType::F32
    } else {
        compute_dtype(spec)
    }
}

/// Refuse unsupported [`LoadSpec`] slots upfront before touching disk or memory contracts.
pub(crate) fn refuse_unsupported_spec(spec: &LoadSpec) -> Result<()> {
    if spec.quantize.is_some() {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: LoadSpec::quantize is not supported by Candle Kandinsky ImageSR 2.0"
        )));
    }
    gen_core_kandinsky_imagesr::reject_unsupported_load_slots(spec)?;
    Ok(())
}

/// Propagates the request's resolved attention score-element budget into both VAE encode and
/// decode passes (`AutoencoderKl2d` mid-block self-attention) so `GenerationMemory::chunk_attention`
/// constrains the VAE as well as the transformer.
#[derive(Clone, Copy, Debug)]
struct BudgetKl2dHooks {
    attention_budget: usize,
}

impl BudgetKl2dHooks {
    fn for_request(attention_budget: Option<usize>) -> Self {
        Self {
            attention_budget: attention_budget.unwrap_or(ATTN_SCORES_BUDGET),
        }
    }
}

impl Kl2dHooks for BudgetKl2dHooks {
    fn attention_budget(&self) -> usize {
        self.attention_budget
    }
}

/// Loaded native Candle Kandinsky ImageSR 2.0 super-resolution transform.
pub struct KandinskyImageSr {
    descriptor: TransformDescriptor,
    resources: ImageSrResources,
    transformer: KandinskyImageSRBakedTransformer3DModel,
    vae: AutoencoderKl2d,
    device: Device,
    compute_dtype: DType,
    vae_dtype: DType,
    spec: LoadSpec,
    memory_strategy: MemoryProviderContract,
}

impl KandinskyImageSr {
    /// Load Kandinsky ImageSR 2.0 onto the build's default device ([`candle_gen::default_device`]).
    pub fn load(spec: &LoadSpec) -> Result<Self> {
        Self::load_on(spec, &candle_gen::default_device()?)
    }

    /// Load Kandinsky ImageSR 2.0 from local paths in `spec` onto an explicit `device` (zero
    /// network access).
    pub fn load_on(spec: &LoadSpec, device: &Device) -> Result<Self> {
        refuse_unsupported_spec(spec)?;
        let memory_strategy = crate::memory_strategy::contract(spec)?;
        let resources = ImageSrResources::from_spec(spec)?;
        if !resources.vae.mid_block_add_attention {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: VAE mid_block_add_attention=false is not supported"
            )));
        }

        let compute_dtype = compute_dtype_on(spec, device);
        let vae_dtype = compute_dtype;

        let transformer = KandinskyImageSRBakedTransformer3DModel::from_file(
            &resources.transformer_weights_path,
            &resources.transformer,
            resources.model_index.scale_factor,
            compute_dtype,
            device,
        )?;

        let vae_vb = mmap_var_builder(
            std::slice::from_ref(&resources.vae_weights_path),
            vae_dtype,
            device,
        )?;
        let vae_cfg = Kl2dConfig::kl2d_16ch(
            "kandinsky_imagesr_2_vae",
            f64::from(resources.vae.scaling_factor),
            f64::from(resources.vae.effective_shift_factor()),
        )
        .with_load_encoder(true)
        .with_load_decoder(true)
        .with_block_out_channels(resources.vae.block_out_channels.clone())
        .with_layers_per_block(resources.vae.layers_per_block)
        .with_norm(resources.vae.norm_num_groups, 1e-6)
        .with_key_dialect(Kl2dKeyDialect::Diffusers)
        .with_quant_convs(Kl2dOptionalLayer::Disabled, Kl2dOptionalLayer::Disabled)
        .with_compute_dtype(Kl2dComputeDtype::Native)
        .with_cast_input_to_weight_dtype(true);
        let vae = AutoencoderKl2d::from_var_builder(&vae_vb, vae_cfg)?;

        Ok(Self {
            descriptor: descriptor(),
            resources,
            transformer,
            vae,
            device: device.clone(),
            compute_dtype,
            vae_dtype,
            spec: spec.clone(),
            memory_strategy,
        })
    }

    /// Construct from pre-built components (used by synthetic/tiny-model tests without touching
    /// real-weight snapshots).
    pub fn from_parts(
        resources: ImageSrResources,
        transformer: KandinskyImageSRBakedTransformer3DModel,
        vae: AutoencoderKl2d,
        spec: LoadSpec,
        memory_strategy: MemoryProviderContract,
    ) -> Self {
        let device = transformer.device().clone();
        let compute_dtype = transformer.compute_dtype();
        let vae_dtype = vae.dtype();
        Self {
            descriptor: descriptor(),
            resources,
            transformer,
            vae,
            device,
            compute_dtype,
            vae_dtype,
            spec,
            memory_strategy,
        }
    }

    pub fn resources(&self) -> &ImageSrResources {
        &self.resources
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn compute_dtype(&self) -> DType {
        self.compute_dtype
    }

    pub fn vae_dtype(&self) -> DType {
        self.vae_dtype
    }

    pub fn memory_strategy_contract(&self) -> &MemoryProviderContract {
        &self.memory_strategy
    }

    pub fn memory_strategy_safety_check(&self, context: &MemoryRunContext) -> MemorySafetyDecision {
        crate::memory_strategy::safety_check(&self.spec, &self.memory_strategy, context)
    }

    /// Validate and plan `req` against the loaded bundle configs.
    pub fn plan(&self, req: &TransformRequest) -> Result<ImageSrPlan> {
        Ok(ImageSrPlan::from_request(
            req,
            &self.resources.model_index,
            &self.resources.transformer,
        )?)
    }

    /// Run one batched tile pass:
    /// `pixels [B, 3, tile, tile]` in `[0, 1]` -> VAE `encode_mean_nchw` -> baked 3D transformer
    /// -> one-step flow correction `corrected = lq - t * pred` (F32) -> VAE `decode_nchw`
    /// -> `[B, 3, tile, tile]` F32 in `[0, 1]`.
    pub fn infer_tile_batch(
        &self,
        tiles_nchw: &[f32],
        batch: usize,
        plan: &ImageSrPlan,
        attention_budget: Option<usize>,
        cancel: &CancelFlag,
    ) -> Result<Vec<f32>> {
        let tile = plan.tile_size as usize;
        let pixels = Tensor::from_slice(tiles_nchw, (batch, 3, tile, tile), &self.device)?;

        let vae_hooks = BudgetKl2dHooks::for_request(attention_budget);

        // 1. Encode `[0, 1]` -> `[-1, 1]` in VAE weight dtype -> deterministic posterior mean
        //    multiplied by `scaling_factor` (with `shift_factor = 0.0`).
        let vae_in = pixels.affine(2.0, -1.0)?.to_dtype(self.vae_dtype)?;
        let lq = self
            .vae
            .encode_mean_nchw(&vae_in, &vae_hooks)?
            .to_dtype(DType::F32)?;

        // 2. Reshape `[B, C, H, W]` -> `[B, 1, H, W, C]` (plus optional visual_cond concat).
        let (_, _, lat_h, lat_w) = lq.dims4()?;
        let latent = lq.permute((0, 2, 3, 1))?.unsqueeze(1)?.contiguous()?;
        let hidden_states = if self.resources.transformer.visual_cond {
            let mask = Tensor::ones((batch, 1, lat_h, lat_w, 1), DType::F32, &self.device)?;
            Tensor::cat(&[&latent, &latent, &mask], D::Minus1)?
        } else {
            latent
        };

        // 3. Baked 3D transformer forward.
        let attention_plan =
            AttentionPlan::from(attention_budget_from_usize(vae_hooks.attention_budget()))
                .with_cancel(cancel);
        let pred = self.transformer.forward(
            &hidden_states,
            plan.timestep_index,
            attention_plan,
            cancel,
        )?;

        // 4. One-step flow correction in F32: `corrected = lq - timestep * pred`.
        let pred_nchw = pred
            .squeeze(1)?
            .permute((0, 3, 1, 2))?
            .contiguous()?
            .to_dtype(DType::F32)?;
        let corrected = (lq - (pred_nchw * f64::from(plan.timestep))?)?;

        // 5. Decode via single-owner `AutoencoderKl2d::decode_nchw` (divides by `scaling_factor`
        //    once, casts to VAE weight dtype) and map `[-1, 1]` -> `[0, 1]`.
        let decoded = self.vae.decode_nchw(&corrected, &vae_hooks)?;
        let out = decoded
            .to_dtype(DType::F32)?
            .clamp(-1.0f32, 1.0f32)?
            .affine(0.5, 0.5)?;

        Ok(out
            .flatten_all()?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?)
    }

    fn apply_impl(
        &self,
        req: &TransformRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Image, ImageSrPlan)> {
        let attention_budget = crate::memory_strategy::request_attention_budget(req.memory)?;
        let plan = self.plan(req)?;
        let exec_policy = CandleExecPolicy::with_scope_sync(self.device.clone());
        let image = exec_policy.memory_scope(MemoryScope::Request, || {
            let img = run_tiled_imagesr(
                &req.image,
                &plan,
                &req.cancel,
                on_progress,
                |tiles_nchw, batch| {
                    self.infer_tile_batch(tiles_nchw, batch, &plan, attention_budget, &req.cancel)
                        .map_err(Into::into)
                },
            )?;
            Ok(img)
        })?;
        Ok((image, plan))
    }
}

impl Transform for KandinskyImageSr {
    fn descriptor(&self) -> &TransformDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &TransformRequest) -> gen_core::Result<()> {
        crate::memory_strategy::request_attention_budget(req.memory)?;
        ImageSrPlan::from_request(
            req,
            &self.resources.model_index,
            &self.resources.transformer,
        )
        .map(|_| ())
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
        let (image, plan) = self.apply_impl(req, on_progress)?;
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
                ":kandinsky-imagesr-v1"
            ),
            serde_json::json!({
                "compute_dtype": format!("{:?}", self.compute_dtype),
                "vae_dtype": format!("{:?}", self.vae_dtype),
                "device": format!("{:?}", self.device),
                "baked_visual_modulation": self.resources.transformer.baked_visual_modulation,
                "quantize": "none",
                "load_shape": format!("{:?}", self.spec.load_shape),
            }),
        )?;
        CompletedTransform::new(image, execution, self.descriptor())
    }
}

/// Registry transform loader.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Transform>> {
    Ok(Box::new(KandinskyImageSr::load(spec)?))
}

pub(crate) const REGISTRATION: TransformRegistration = TransformRegistration { descriptor, load };

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{KandinskyImageSrOptions, Quant, TargetSize, WeightsSource};
    use gen_core_kandinsky_imagesr::{ModelIndexConfig, TransformerConfig};

    #[test]
    fn descriptor_declares_release_surface() {
        let d = descriptor();
        assert_eq!(d.id, "kandinsky_imagesr_2");
        assert_eq!(d.family, "kandinsky_imagesr");
        assert_eq!(d.backend, "candle");
        let c = &d.capabilities;
        assert!(c.scale && !c.min_edge && !c.resolution && !c.mac_only);
        assert_eq!(c.default_scale, 2.0);
        assert_eq!(c.max_scale, 4.0);
        assert!(!c.is_diffusion && !c.supports_strength && !c.supports_color_fix);
        assert!(c.input_budget.is_none());
    }

    #[test]
    fn unsupported_spec_fields_are_typed_refusals() {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/__kandinsky_missing__".into()));
        spec.quantize = Some(Quant::Q4);
        match KandinskyImageSr::load_on(&spec, &Device::Cpu) {
            Err(Error::Unsupported(m)) => assert!(m.contains("quantize"), "{m}"),
            other => panic!("expected typed refusal, got {:?}", other.err()),
        }

        let mut te_spec = LoadSpec::new(WeightsSource::Dir("/__kandinsky_missing__".into()));
        te_spec.text_encoder = Some(WeightsSource::Dir("/__te__".into()));
        match KandinskyImageSr::load_on(&te_spec, &Device::Cpu) {
            Err(Error::Unsupported(m)) => assert!(m.contains("text_encoder"), "{m}"),
            other => panic!("expected typed refusal, got {:?}", other.err()),
        }
    }

    #[test]
    fn invalid_transform_requests_are_rejected_without_weights() {
        let model_index = ModelIndexConfig::from_json_str(
            r#"{
                "upscale_factors": [1, 2, 4],
                "one_step_t_by_factor": {"1": 0.05, "2": 0.15, "4": 0.244},
                "tile_size": 1024,
                "overlap": 0.25,
                "scale_factor": [1.0, 1.0, 1.0]
            }"#,
        )
        .unwrap();
        let transformer = TransformerConfig::from_json_str(
            r#"{
                "attention_type": "regular",
                "axes_dims": [32, 48, 48],
                "baked_latent_size": 128,
                "baked_timesteps": [0.05, 0.15, 0.244],
                "ff_dim": 10240,
                "in_visual_dim": 16,
                "model_dim": 2560,
                "num_visual_blocks": 50,
                "out_visual_dim": 16,
                "patch_size": [1, 2, 2],
                "time_dim": 512,
                "visual_cond": false,
                "baked_visual_modulation": true
            }"#,
        )
        .unwrap();

        let base_img = Image {
            width: 16,
            height: 16,
            pixels: vec![128u8; 16 * 16 * 3],
        };

        // Scale 3.0 unsupported
        let bad_scale = TransformRequest {
            image: base_img.clone(),
            target: TargetSize::Scale(3.0),
            ..Default::default()
        };
        assert!(ImageSrPlan::from_request(&bad_scale, &model_index, &transformer).is_err());

        // Mutually exclusive creativity + one_step_t
        let both = TransformRequest {
            image: base_img.clone(),
            target: TargetSize::Scale(2.0),
            kandinsky_imagesr: Some(KandinskyImageSrOptions {
                creativity: Some(4),
                one_step_t: Some(0.15),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(ImageSrPlan::from_request(&both, &model_index, &transformer).is_err());

        // Creativity out of range
        let bad_creativity = TransformRequest {
            image: base_img.clone(),
            target: TargetSize::Scale(2.0),
            kandinsky_imagesr: Some(KandinskyImageSrOptions {
                creativity: Some(9),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(ImageSrPlan::from_request(&bad_creativity, &model_index, &transformer).is_err());

        // Unbaked raw timestep
        let bad_t = TransformRequest {
            image: base_img,
            target: TargetSize::Scale(2.0),
            kandinsky_imagesr: Some(KandinskyImageSrOptions {
                one_step_t: Some(0.1234),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(ImageSrPlan::from_request(&bad_t, &model_index, &transformer).is_err());
    }

    #[test]
    fn vae_hooks_propagate_selected_attention_budget() {
        let constrained = BudgetKl2dHooks::for_request(Some(
            crate::memory_strategy::ATTENTION_CHUNK_SIZE as usize,
        ));
        assert_eq!(
            Kl2dHooks::attention_budget(&constrained),
            crate::memory_strategy::ATTENTION_CHUNK_SIZE as usize
        );

        let default = BudgetKl2dHooks::for_request(None);
        assert_eq!(Kl2dHooks::attention_budget(&default), ATTN_SCORES_BUDGET);
    }
}
