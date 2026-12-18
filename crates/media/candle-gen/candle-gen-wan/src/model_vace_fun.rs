//! Candle `wan2_2_vace_fun_14b`: two complete VACE experts over the shared z16 VAE/UMT5 control
//! path. `transformer/` is the high-noise expert, `transformer_2/` the low-noise expert; the scheduler
//! crosses once at `0.875 * 1000`, preserving its multistep history across the swap.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::runtime::{select_expert_adapters, ExpertAdapterOrder};
use candle_gen::gen_core::{
    self, AdapterSpec, Conditioning, ConditioningKind, GenerationOutput, GenerationRequest,
    Generator, Image, LoadPhase, LoadSpec, Modality, ModelDescriptor, MoeExpert, OffloadPolicy,
    PerComponentBytes, Progress, WeightsSource,
};
use candle_gen::{CandleError, Result as CResult};

use crate::config::{
    TextEncoderConfig, Vae16Config, WanVaceConfig, DEFAULT_FPS_VACE, DEFAULT_STEPS_14B,
    MAX_AREA_14B, NEGATIVE_FALLBACK, SIZE_MULTIPLE_14B, T2V_14B_FLOW_SHIFT, T2V_14B_GUIDANCE_HIGH,
    T2V_14B_GUIDANCE_LOW, VAE16_STRIDE_TEMPORAL,
};
use crate::pipeline::{create_noise, frames_to_images, preprocess_ti2v_image};
use crate::rope::WanRope;
use crate::scheduler::{FlowScheduler, Sampler};
use crate::text_encoder::Umt5Encoder;
use crate::vace::{
    build_vace_control, crossing_index, denoise_vace_slice, prepare_masks, prepare_video_latents,
    vace_control_scales, WanVaceTransformer,
};
use crate::vace_fun_tier::VaceFunTierPaths;
use crate::vae16::WanVae16;
use crate::wan14b::staged_expert_swap_cancelable;

pub const MODEL_ID_VACE_FUN: &str = "wan2_2_vace_fun_14b";
pub type ProviderVae = WanVae16;

/// Resolve the VACE-Fun route's load-bearing z16 VAE geometry.
pub fn vae_tiling(provider_id: &str) -> Option<candle_gen::gen_core::tiling::VaeTiling> {
    (provider_id == MODEL_ID_VACE_FUN).then_some(ProviderVae::VAE_TILING)
}

const DIT_DTYPE: DType = DType::BF16;
const ENC_DTYPE: DType = DType::BF16;
const VAE_DTYPE: DType = DType::F32;
const Z_DIM: usize = 16;
const VAE_T: usize = VAE16_STRIDE_TEMPORAL as usize;
const BOUNDARY: f64 = 0.875;
const NUM_TRAIN_TIMESTEPS: f64 = 1000.0;

fn expert_schedule_crossing(steps: usize, sampler: Sampler, shift: f64) -> gen_core::Result<usize> {
    if !shift.is_finite() || shift <= 0.0 {
        return Err(gen_core::Error::Msg(format!(
            "{MODEL_ID_VACE_FUN}: scheduler_shift must be finite and positive (got {shift})"
        )));
    }
    let scheduler = FlowScheduler::new(sampler, steps, shift);
    let timesteps = (0..steps)
        .map(|step| scheduler.timestep(step))
        .collect::<Vec<_>>();
    if timesteps.iter().any(|timestep| !timestep.is_finite())
        || timesteps.windows(2).any(|pair| pair[0] < pair[1])
    {
        return Err(gen_core::Error::Msg(format!(
            "{MODEL_ID_VACE_FUN}: schedule must contain finite, monotonically decreasing timesteps"
        )));
    }
    let crossing = crossing_index(&timesteps, BOUNDARY * NUM_TRAIN_TIMESTEPS);
    if crossing == 0 || crossing == steps {
        return Err(gen_core::Error::Msg(format!(
            "{MODEL_ID_VACE_FUN}: schedule did not cross boundary {BOUNDARY} exactly once \
             (crossing {crossing}/{steps})"
        )));
    }
    Ok(crossing)
}

#[derive(Clone)]
struct SharedComponents {
    te: Arc<Umt5Encoder>,
    vae: Arc<ProviderVae>,
    tok: Arc<gen_core_tokenizer::TextTokenizer>,
}

#[derive(Clone)]
struct ExpertComponents {
    high: Arc<WanVaceTransformer>,
    low: Arc<WanVaceTransformer>,
}

fn selected_adapters(adapters: &[AdapterSpec], expert: MoeExpert) -> Vec<AdapterSpec> {
    select_expert_adapters(adapters, expert, ExpertAdapterOrder::Request)
        .map(|(_, spec)| spec.clone())
        .collect()
}

struct Pipeline {
    root: PathBuf,
    tier: Option<VaceFunTierPaths>,
    device: Device,
    text_cfg: TextEncoderConfig,
    vae_cfg: Vae16Config,
    vace_cfg: WanVaceConfig,
    adapters: Vec<AdapterSpec>,
}

impl Pipeline {
    fn new(
        root: &Path,
        device: &Device,
        adapters: Vec<AdapterSpec>,
        tier: Option<VaceFunTierPaths>,
    ) -> Self {
        Self {
            root: root.to_path_buf(),
            tier,
            device: device.clone(),
            text_cfg: TextEncoderConfig::umt5_xxl(),
            vae_cfg: Vae16Config::wan21(),
            vace_cfg: WanVaceConfig::vace_14b(),
            adapters,
        }
    }

    fn component_vb(&self, sub: &str, dtype: DType) -> CResult<VarBuilder<'static>> {
        if let Some(tier) = &self.tier {
            if matches!(sub, "transformer" | "transformer_2") {
                return tier.component_vb(sub, dtype, &self.device);
            }
            return crate::text_encode::component_vb(
                self.shared_root(),
                sub,
                dtype,
                &self.device,
                MODEL_ID_VACE_FUN,
                "Wan2.2 VACE-Fun A14B split packed tier",
            );
        }
        crate::text_encode::component_vb(
            &self.root,
            sub,
            dtype,
            &self.device,
            MODEL_ID_VACE_FUN,
            "Wan2.2 VACE-Fun A14B dual-expert diffusers",
        )
    }

    /// The snapshot root that owns the dense shared components. A hosted split tier carries only
    /// the two packed experts; its text encoder, VAE, and tokenizer are siblings at this root.
    fn shared_root(&self) -> &Path {
        self.tier
            .as_ref()
            .map(VaceFunTierPaths::shared_root)
            .unwrap_or(&self.root)
    }

    fn build_tokenizer(&self) -> CResult<gen_core_tokenizer::TextTokenizer> {
        crate::text_encode::build_umt5_tokenizer(
            self.shared_root(),
            &self.text_cfg,
            MODEL_ID_VACE_FUN,
        )
    }

    fn load_shared(
        &self,
        cancel: &candle_gen::gen_core::runtime::CancelFlag,
    ) -> CResult<SharedComponents> {
        let device = self.device.clone();
        let guard = candle_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(move || {
            let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(device),
            );
        });
        cancel.check_or(|| CandleError::Canceled)?;
        let te = Umt5Encoder::new(
            &self.text_cfg,
            self.component_vb("text_encoder", ENC_DTYPE)?,
        )?;
        cancel.check_or(|| CandleError::Canceled)?;
        let vae = WanVae16::new_with_encoder(&self.vae_cfg, self.component_vb("vae", VAE_DTYPE)?)?;
        cancel.check_or(|| CandleError::Canceled)?;
        let tok = self.build_tokenizer()?;
        cancel.check_or(|| CandleError::Canceled)?;
        guard.commit();
        Ok(SharedComponents {
            te: Arc::new(te),
            vae: Arc::new(vae),
            tok: Arc::new(tok),
        })
    }

    fn load_decode_vae(
        &self,
        cancel: &candle_gen::gen_core::runtime::CancelFlag,
    ) -> CResult<WanVae16> {
        cancel.check_or(|| CandleError::Canceled)?;
        let vae = WanVae16::new(&self.vae_cfg, self.component_vb("vae", VAE_DTYPE)?)?;
        cancel.check_or(|| CandleError::Canceled)?;
        Ok(vae)
    }

    fn build_expert(
        &self,
        expert: MoeExpert,
        block_window: Option<usize>,
        cancel: &candle_gen::gen_core::runtime::CancelFlag,
    ) -> CResult<WanVaceTransformer> {
        if block_window.is_some() && !self.adapters.is_empty() {
            return Err(CandleError::Unsupported(format!(
                "{MODEL_ID_VACE_FUN}: bounded transformer residency does not support runtime adapters"
            )));
        }
        let device = self.device.clone();
        let guard = candle_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(move || {
            let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(device),
            );
        });
        cancel.check_or(|| CandleError::Canceled)?;
        let sub = match expert {
            MoeExpert::High => "transformer",
            MoeExpert::Low => "transformer_2",
        };
        let (source, selected_tier) = match &self.tier {
            Some(tier) => (tier.expert_source(sub)?, Some(tier.bits())),
            None => (WeightsSource::Dir(self.root.join(sub)), None),
        };
        let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
        crate::weight_plan::compile_component_weight_plan(
            &crate::weight_plan::wan_vace_fun_expert_load_plan(sub, self.vace_cfg.base.num_layers),
            sub,
            &source,
            selected_tier,
            None,
            cancel,
            &mut hooks,
        )?;
        cancel.check_or(|| CandleError::Canceled)?;
        let adapters = selected_adapters(&self.adapters, expert);
        let vb = self.component_vb(sub, DIT_DTYPE)?;
        cancel.check_or(|| CandleError::Canceled)?;
        // A stored GGML block tier (SW-7285) is packed exactly like the affine triple.
        let packed = vb.contains_tensor("blocks.0.attn1.to_q.scales")
            || candle_gen::quant::stored_ggml::stored_ggml_vb(&vb, "blocks.0.attn1.to_q")?
                .is_some();
        if packed && !adapters.is_empty() {
            return Err(CandleError::Msg(format!(
                "{MODEL_ID_VACE_FUN}: adapters on a packed VACE-Fun tier are not implemented; \
                 refusing to materialize dense weights for the {expert:?} expert"
            )));
        }
        if adapters.is_empty() {
            let dit = if let Some(window) = block_window {
                WanVaceTransformer::new_deferred(&self.vace_cfg, vb, window, cancel.clone())?
            } else {
                WanVaceTransformer::new(&self.vace_cfg, vb)?
            };
            cancel.check_or(|| CandleError::Canceled)?;
            guard.commit();
            return Ok(dit);
        }
        let files = candle_gen::sorted_safetensors(&self.root.join(sub), MODEL_ID_VACE_FUN)?;
        cancel.check_or(|| CandleError::Canceled)?;
        let vb = crate::adapters::fold_checkpoint(vb, &files, &adapters)?;
        cancel.check_or(|| CandleError::Canceled)?;
        let dit = WanVaceTransformer::new(&self.vace_cfg, vb)?;
        cancel.check_or(|| CandleError::Canceled)?;
        guard.commit();
        Ok(dit)
    }

    fn load_experts(
        &self,
        cancel: &candle_gen::gen_core::runtime::CancelFlag,
    ) -> CResult<ExpertComponents> {
        let device = self.device.clone();
        let guard = candle_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(move || {
            let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(device),
            );
        });
        cancel.check_or(|| CandleError::Canceled)?;
        let high = Arc::new(self.build_expert(MoeExpert::High, None, cancel)?);
        cancel.check_or(|| CandleError::Canceled)?;
        let low = Arc::new(self.build_expert(MoeExpert::Low, None, cancel)?);
        cancel.check_or(|| CandleError::Canceled)?;
        guard.commit();
        Ok(ExpertComponents { high, low })
    }

    fn encode_text(&self, shared: &SharedComponents, prompt: &str) -> CResult<Tensor> {
        crate::text_encode::umt5_encode_padded(
            &shared.tok,
            &self.text_cfg,
            &shared.te,
            prompt,
            &self.device,
            ENC_DTYPE,
            MODEL_ID_VACE_FUN,
        )
    }

    fn preprocess_clip(&self, frames: &[Image], width: u32, height: u32) -> CResult<Tensor> {
        if frames.is_empty() {
            return Err(CandleError::Msg(
                "wan VACE-Fun control clip has no frames".into(),
            ));
        }
        let frames = frames
            .iter()
            .map(|image| preprocess_ti2v_image(image, width, height, &self.device))
            .collect::<CResult<Vec<_>>>()?;
        Ok(Tensor::cat(&frames.iter().collect::<Vec<_>>(), 2)?)
    }

    fn prepare(
        &self,
        req: &GenerationRequest,
        nag: Option<&gen_core::NagConfig>,
        shared: &SharedComponents,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<Prepared> {
        let clip = req
            .control_clip()
            .ok_or_else(|| CandleError::Msg("wan VACE-Fun requires a ControlClip".into()))?;
        let width = req.width;
        let height = req.height;
        let video = self.preprocess_clip(clip.frames, width, height)?;
        let mask = ((self.preprocess_clip(clip.mask, width, height)? + 1.0)? * 0.5)?;
        let references = req
            .conditioning
            .iter()
            .filter_map(|conditioning| match conditioning {
                Conditioning::Reference { image, .. } => Some(image),
                _ => None,
            })
            .map(|image| preprocess_ti2v_image(image, width, height, &self.device))
            .collect::<CResult<Vec<_>>>()?;
        let num_ref = references.len();
        let video_latents = prepare_video_latents(&shared.vae, &video, &mask, &references)?;
        let mask_latents = prepare_masks(&mask, self.vace_cfg.base.patch.1, num_ref)?;
        let control = build_vace_control(&video_latents, &mask_latents)?;
        let (_, _, t, h, w) = control.dims5()?;
        if let Some((persistent, transient, shape, dtype)) =
            crate::sc20686_observer::campaign_evidence(|| {
                (
                    (control.elem_count() as u64)
                        .saturating_mul(control.dtype().size_in_bytes() as u64),
                    (mask_latents.elem_count() as u64)
                        .saturating_mul(mask_latents.dtype().size_in_bytes() as u64),
                    format!("{:?};{:?}", control.dims(), mask_latents.dims()),
                    format!("{:?}", control.dtype()),
                )
            })
        {
            crate::sc20686_observer::observe_tensor(
                "prefill-peak",
                "vace-control-prepared",
                persistent,
                transient,
                0,
                shape,
                dtype,
                "control-mask",
                "applied",
            );
        }
        let (pt, ph, pw) = self.vace_cfg.base.patch;
        let (cos, sin) =
            WanRope::new(&self.vace_cfg.base).cos_sin(t / pt, h / ph, w / pw, &self.device)?;
        let (pos, neg, raw_nag, guidance_low, guidance_high) =
            candle_gen::gen_core::with_prompt_encoding(
                on_progress,
                || -> std::result::Result<_, candle_gen::CandleError> {
                    let pos = self.encode_text(shared, &req.prompt)?;
                    // VACE-Fun inherits the Wan2.2 T2V-A14B MoE defaults: low/high CFG 3/4. A scalar request
                    // override applies to both experts, matching mlx-gen-wan.
                    let (guidance_low, guidance_high) = match req.guidance {
                        Some(guidance) => (guidance as f64, guidance as f64),
                        None => (T2V_14B_GUIDANCE_LOW as f64, T2V_14B_GUIDANCE_HIGH as f64),
                    };
                    let neg = if guidance_low > 1.0 || guidance_high > 1.0 {
                        Some(self.encode_text(
                            shared,
                            req.negative_prompt.as_deref().unwrap_or(NEGATIVE_FALLBACK),
                        )?)
                    } else {
                        None
                    };
                    let raw_nag = nag
                        .map(|config| {
                            Ok::<_, CandleError>((
                                self.encode_text(shared, &config.negative_prompt)?,
                                config.clone(),
                            ))
                        })
                        .transpose()?;
                    Ok((pos, neg, raw_nag, guidance_low, guidance_high))
                },
            )?;
        let steps = req.steps.unwrap_or(DEFAULT_STEPS_14B) as usize;
        let shift = req
            .scheduler_shift
            .map(f64::from)
            .unwrap_or(T2V_14B_FLOW_SHIFT);
        let sampler = Sampler::parse(req.sampler.as_deref());
        let seed = req.seed.unwrap_or_else(gen_core::default_seed);
        let latents = create_noise(seed, Z_DIM, t, h, w, &self.device)?;
        Ok(Prepared {
            control,
            // VACE exposes one conditioning scale for the whole hint stack. Multiplying it by the
            // requested masking strength weights the mask/video control without thresholding a soft
            // mask away in `prepare_video_latents`. Resolved by the shared `vace.rs` seam so this
            // route and the single-expert one cannot drift; pinned by
            // `render_binds_scales_to_the_shared_resolver`.
            scales: vace_control_scales(req, self.vace_cfg.vace_layers.len()),
            pos,
            neg,
            nag: raw_nag,
            cos,
            sin,
            latents,
            guidance_low,
            guidance_high,
            steps,
            shift,
            sampler,
            num_ref,
            fps: req.fps.unwrap_or(DEFAULT_FPS_VACE),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn use_expert(
        &self,
        expert: &WanVaceTransformer,
        prepared: &mut Prepared,
        driver_state: &mut candle_gen::driver::DriverRunState,
        range: std::ops::Range<usize>,
        phase: usize,
        guidance: f64,
        cancel: &candle_gen::gen_core::runtime::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<()> {
        let pos = expert.embed_text(&prepared.pos)?;
        let neg = prepared
            .neg
            .as_ref()
            .map(|negative| expert.embed_text(negative))
            .transpose()?;
        // NAG: this expert's own projection of the negative prompt, so the expert that runs a step
        // always reads its own negative keys (SW-7522).
        let nag = prepared
            .nag
            .as_ref()
            .map(|(raw, config)| Ok::<_, CandleError>((expert.embed_text(raw)?, config.clone())))
            .transpose()?;
        let total = prepared.steps as u32;
        let mut on_step = |step: usize| {
            on_progress(Progress::Step {
                current: step as u32,
                total,
            })
        };
        denoise_vace_slice(
            expert,
            &prepared.control,
            &prepared.scales,
            prepared.sampler,
            prepared.steps,
            prepared.shift,
            guidance,
            &pos,
            neg.as_ref(),
            crate::model_vace::vace_nag(
                nag.as_ref().map(|(negative, _)| negative),
                nag.as_ref().map(|(_, config)| config),
                prepared.num_ref,
            ),
            &mut prepared.latents,
            range,
            phase,
            &prepared.cos,
            &prepared.sin,
            driver_state,
            cancel,
            &mut on_step,
        )
    }

    fn finish(
        &self,
        prepared: Prepared,
        vae: &WanVae16,
        cancel: &candle_gen::gen_core::runtime::CancelFlag,
        decode_cap: Option<u32>,
    ) -> CResult<(Vec<Image>, u32)> {
        let t = prepared.latents.dim(2)?;
        let latents = if prepared.num_ref > 0 {
            prepared
                .latents
                .narrow(2, prepared.num_ref, t - prepared.num_ref)?
        } else {
            prepared.latents
        };
        let decoded = vae.decode_budgeted_with_cancel_and_tile_cap(&latents, cancel, decode_cap)?;
        Ok((frames_to_images(&decoded)?, prepared.fps))
    }
}

struct Prepared {
    control: Tensor,
    scales: Vec<f32>,
    pos: Tensor,
    neg: Option<Tensor>,
    /// Raw UMT5 context of the NAG negative prompt and its controls (SW-7522); each expert projects
    /// it through its own text embedder.
    nag: Option<(Tensor, gen_core::NagConfig)>,
    cos: Tensor,
    sin: Tensor,
    latents: Tensor,
    guidance_low: f64,
    guidance_high: f64,
    steps: usize,
    shift: f64,
    sampler: Sampler,
    num_ref: usize,
    fps: u32,
}

pub struct WanVaceFunGenerator {
    descriptor: ModelDescriptor,
    root: PathBuf,
    device: Device,
    adapters: Vec<AdapterSpec>,
    offload: OffloadPolicy,
    tier: Option<VaceFunTierPaths>,
    shared: Mutex<Option<SharedComponents>>,
    experts: Mutex<Option<ExpertComponents>>,
    i2v_memory: Option<crate::i2v_memory_strategy::PreparedWanI2vMemory>,
}

impl WanVaceFunGenerator {
    fn shared(
        &self,
        pipeline: &Pipeline,
        cancel: &candle_gen::gen_core::runtime::CancelFlag,
    ) -> gen_core::Result<SharedComponents> {
        Ok(candle_gen::cached(&self.shared, || {
            pipeline.load_shared(cancel)
        })?)
    }

    fn experts(
        &self,
        pipeline: &Pipeline,
        cancel: &candle_gen::gen_core::runtime::CancelFlag,
    ) -> gen_core::Result<ExpertComponents> {
        Ok(candle_gen::cached(&self.experts, || {
            pipeline.load_experts(cancel)
        })?)
    }

    /// The VACE-Fun request contract, shared by [`Generator::validate`], the generate path and the
    /// NAG workspace price.
    fn validate_request(
        descriptor: &ModelDescriptor,
        req: &GenerationRequest,
    ) -> gen_core::Result<()> {
        descriptor
            .capabilities
            .validate_request(MODEL_ID_VACE_FUN, req)?;
        descriptor.capabilities.resolve_nag(req)?;
        if req.prompt.trim().is_empty() || req.steps == Some(0) {
            return Err(gen_core::Error::Msg(
                "wan VACE-Fun requires a prompt and at least one step".into(),
            ));
        }
        let steps = req.steps.unwrap_or(DEFAULT_STEPS_14B) as usize;
        let shift = req
            .scheduler_shift
            .map(f64::from)
            .unwrap_or(T2V_14B_FLOW_SHIFT);
        expert_schedule_crossing(steps, Sampler::parse(req.sampler.as_deref()), shift)?;
        if !req.width.is_multiple_of(SIZE_MULTIPLE_14B)
            || !req.height.is_multiple_of(SIZE_MULTIPLE_14B)
        {
            return Err(gen_core::Error::Msg(format!(
                "wan VACE-Fun width/height must be multiples of {SIZE_MULTIPLE_14B}"
            )));
        }
        if req.width as usize * req.height as usize > MAX_AREA_14B {
            return Err(gen_core::Error::Msg(format!(
                "wan VACE-Fun geometry exceeds the {MAX_AREA_14B} px area cap"
            )));
        }
        let control_clip_count = req
            .conditioning
            .iter()
            .filter(|conditioning| matches!(conditioning, Conditioning::ControlClip { .. }))
            .count();
        if control_clip_count != 1 {
            return Err(gen_core::Error::Msg(
                "wan VACE-Fun requires exactly one ControlClip; additional clips cannot be applied"
                    .into(),
            ));
        }
        let clip = req
            .control_clip()
            .ok_or_else(|| gen_core::Error::Msg("wan VACE-Fun requires a ControlClip".into()))?;
        if !clip.masking_strength.is_finite() || !(0.0..=1.0).contains(&clip.masking_strength) {
            return Err(gen_core::Error::Msg(format!(
                "wan VACE-Fun masking_strength must be finite and in [0,1] (got {})",
                clip.masking_strength
            )));
        }
        if clip.start_frame != 0 {
            return Err(gen_core::Error::Unsupported(
                "wan VACE-Fun currently applies ControlClip only at start_frame=0".into(),
            ));
        }
        // `mode` is already realized in the worker-rasterized control mask; all replacement modes
        // therefore use the same VACE mask path here.
        if clip.frames.len() != clip.mask.len()
            || clip.frames.is_empty()
            || clip.frames.len() % VAE_T != 1
            || clip.frames.len() > crate::MAX_WAN_FRAMES
        {
            return Err(gen_core::Error::Msg(
                "wan VACE-Fun control and mask must have equal 1+4·k frame counts within the Wan limit"
                    .into(),
            ));
        }
        if req
            .frames
            .is_some_and(|frames| frames as usize != clip.frames.len())
        {
            return Err(gen_core::Error::Msg(
                "wan VACE-Fun req.frames must match the ControlClip length".into(),
            ));
        }
        if req.strength.is_some() {
            return Err(gen_core::Error::Unsupported(
                "wan VACE-Fun does not support top-level image strength".into(),
            ));
        }
        let mut references = 0usize;
        for conditioning in &req.conditioning {
            if let Conditioning::Reference { strength, .. } = conditioning {
                if strength.is_some() {
                    return Err(gen_core::Error::Unsupported(
                        "wan VACE-Fun does not support explicit Reference strength".into(),
                    ));
                }
                references += 1;
            }
        }
        let combined = crate::combined_conditioning_latents(clip.frames.len(), references)
            .ok_or_else(|| {
                gen_core::Error::Msg("wan VACE-Fun conditioning size overflow".into())
            })?;
        if combined > crate::MAX_WAN_CONDITIONING_LATENTS {
            return Err(gen_core::Error::Msg(
                "wan VACE-Fun combined control/reference latent budget exceeded".into(),
            ));
        }
        Ok(())
    }

    fn generate_inner(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        crate::sc20686_observer::observe("process-start", 0, 0, 0);
        Self::validate_request(&self.descriptor, req)?;
        if let Some(prepared) = &self.i2v_memory {
            crate::i2v_memory_strategy::validate_active_request(prepared, req)?;
        }
        let nag = self.descriptor.capabilities.resolve_nag(req)?;
        let frames = crate::model_vace::control_clip_frames(req)?;
        let (latent_frames, latent_height, latent_width) =
            crate::wan14b::latent_dims(frames, req.width, req.height);
        let reference_count = u32::try_from(
            req.conditioning
                .iter()
                .filter(|conditioning| matches!(conditioning, Conditioning::Reference { .. }))
                .count(),
        )
        .map_err(|_| gen_core::Error::Msg("too many reference images".into()))?;
        let _campaign = crate::sc20686_observer::activate_requested(
            &self.root,
            &req.cancel,
            MODEL_ID_VACE_FUN,
            1,
            frames,
            req.width,
            req.height,
            latent_frames as u32,
            latent_height as u32,
            latent_width as u32,
            &req.prompt,
            req.guidance,
            reference_count,
        )
        .map_err(|error| gen_core::Error::Msg(format!("campaign activation: {error}")))?;
        let effective_offload = crate::i2v_memory_strategy::selected_offload_policy(
            self.offload,
            self.i2v_memory.is_some(),
            req,
        );
        let decode_cap = crate::i2v_memory_strategy::selected_decode_cap(req)?;
        let attn_budget = crate::i2v_memory_strategy::selected_attention_budget(req)?;
        let block_window = crate::i2v_memory_strategy::selected_transformer_window(req)?;
        if block_window.is_some() && !self.adapters.is_empty() {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID_VACE_FUN}: bounded transformer residency does not support runtime adapters"
            )));
        }
        if effective_offload == OffloadPolicy::Sequential {
            let mut shared = candle_gen::lock_recover(&self.shared);
            let mut experts = candle_gen::lock_recover(&self.experts);
            if shared.is_some() || experts.is_some() {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
                .map_err(gen_core::Error::from)?;
                drop(experts.take());
                drop(shared.take());
            }
        }
        let pipeline = Pipeline::new(
            &self.root,
            &self.device,
            self.adapters.clone(),
            self.tier.clone(),
        );
        // Sequential follows Wan14B's staged residency: the heavy UMT5 + encoder VAE are local to
        // control preparation and drop before either expert loads. Resident keeps the shared cache.
        let (mut prepared, resident_shared) = match effective_offload {
            OffloadPolicy::Resident => {
                let shared = self.shared(&pipeline, &req.cancel)?;
                let prepared = pipeline.prepare(req, nag, &shared, on_progress)?;
                (prepared, Some(shared))
            }
            OffloadPolicy::Sequential => {
                let shared = pipeline.load_shared(&req.cancel)?;
                let prepared = pipeline.prepare(req, nag, &shared, on_progress)?;
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )?;
                drop(shared);
                (prepared, None)
            }
        };
        let crossing = expert_schedule_crossing(prepared.steps, prepared.sampler, prepared.shift)?;
        let mut driver_state = candle_gen::driver::DriverRunState::new();
        crate::transformer::with_dit_attn_scores_budget(
            attn_budget,
            || -> gen_core::Result<()> {
                match effective_offload {
                    OffloadPolicy::Resident => {
                        let experts = self.experts(&pipeline, &req.cancel)?;
                        let steps = prepared.steps;
                        let guidance_high = prepared.guidance_high;
                        let guidance_low = prepared.guidance_low;
                        pipeline.use_expert(
                            &experts.high,
                            &mut prepared,
                            &mut driver_state,
                            0..crossing,
                            0,
                            guidance_high,
                            &req.cancel,
                            on_progress,
                        )?;
                        pipeline.use_expert(
                            &experts.low,
                            &mut prepared,
                            &mut driver_state,
                            crossing..steps,
                            1,
                            guidance_low,
                            &req.cancel,
                            on_progress,
                        )?;
                    }
                    OffloadPolicy::Sequential => {
                        struct SwapState<'a> {
                            prepared: &'a mut Prepared,
                            driver_state: candle_gen::driver::DriverRunState,
                            on_progress: &'a mut dyn FnMut(Progress),
                        }
                        let steps = prepared.steps;
                        let mut state = SwapState {
                            prepared: &mut prepared,
                            driver_state,
                            on_progress: &mut *on_progress,
                        };
                        staged_expert_swap_cancelable(
                            crossing,
                            steps,
                            &req.cancel,
                            &mut state,
                            |state| {
                                req.cancel.check_or(|| CandleError::Canceled)?;
                                (state.on_progress)(Progress::Loading(LoadPhase::Renderer));
                                pipeline.build_expert(MoeExpert::High, block_window, &req.cancel)
                            },
                            |high, state| {
                                pipeline.use_expert(
                                    high,
                                    state.prepared,
                                    &mut state.driver_state,
                                    0..crossing,
                                    0,
                                    state.prepared.guidance_high,
                                    &req.cancel,
                                    state.on_progress,
                                )
                            },
                            |state| {
                                req.cancel.check_or(|| CandleError::Canceled)?;
                                (state.on_progress)(Progress::Loading(LoadPhase::Renderer));
                                pipeline.build_expert(MoeExpert::Low, block_window, &req.cancel)
                            },
                            |low, state| {
                                pipeline.use_expert(
                                    low,
                                    state.prepared,
                                    &mut state.driver_state,
                                    crossing..steps,
                                    1,
                                    state.prepared.guidance_low,
                                    &req.cancel,
                                    state.on_progress,
                                )
                            },
                            || {
                                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                                    &candle_gen::exec_policy::CandleExecPolicy::new(
                                        self.device.clone(),
                                    ),
                                )
                            },
                        )?;
                    }
                }
                Ok(())
            },
        )?;
        let vae = match resident_shared {
            Some(shared) => shared.vae,
            None => {
                on_progress(Progress::Loading(LoadPhase::Renderer));
                Arc::new(pipeline.load_decode_vae(&req.cancel)?)
            }
        };
        on_progress(Progress::Decoding);
        let (frames, fps) = match pipeline.finish(prepared, &vae, &req.cancel, decode_cap) {
            Ok(result) => result,
            Err(error) => {
                crate::sc20686_observer::observe_cancelled();
                return Err(error.into());
            }
        };
        crate::sc20686_observer::observe("post-run-release", 0, 0, 0);
        Ok(GenerationOutput::Video {
            frames,
            fps,
            audio: None,
        })
    }
}

/// The two expert loaders merge selected adapters but retain no byte-bound installation receipt.
fn capture_vace_fun_execution<G: Generator + ?Sized>(
    generator: &G,
    req: &GenerationRequest,
    on_progress: &mut dyn FnMut(Progress),
    selected_adapter_count: usize,
) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
    candle_gen::execution::capture_with(generator, req, on_progress, || {
        candle_gen::execution::unobserved_adapters(
            selected_adapter_count,
            "candle-gen-wan VACE-Fun",
        );
    })
}

impl Generator for WanVaceFunGenerator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        Self::validate_request(&self.descriptor, req)
    }

    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        crate::model_vace::vace_nag_workspace_bytes(&self.descriptor, req, Self::validate_request)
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
        report.nag = crate::nag_execution_report(
            &self.descriptor,
            req,
            req.steps.unwrap_or(DEFAULT_STEPS_14B),
        )?;
        Ok(report)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        capture_vace_fun_execution(self, req, on_progress, self.adapters.len())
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

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.i2v_memory.as_ref().map(|p| &p.contract)
    }
    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        self.i2v_memory.as_ref().map_or_else(
            || gen_core::MemorySafetyDecision::Reject {
                reason: "wan2_2_vace_fun_14b loaded route has no sealed memory contract".to_owned(),
            },
            |p| crate::i2v_memory_strategy::safety_check(p, context),
        )
    }
    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        self.i2v_memory.as_ref().map_or(Ok(None), |p| {
            crate::i2v_memory_strategy::prepare_execution(p, self.device.clone(), context)
        })
    }
}

/// Primary typed route declaration for Candle Wan2.2 VACE-Fun 14B (`REG-1`, `AP5`).
pub(crate) fn route() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID_VACE_FUN,
        family: "wan",
        backend: "candle",
        modality: Modality::Video,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("umt5_xxl", Some(512))],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![ConditioningKind::ControlClip, ConditioningKind::Reference],
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                modules: vec!["vace_fun_control"],
                module_specs: vec![crate::vace::wan_vace_module_spec()],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: vec!["uni_pc", "euler", "dpmpp_2m", "unipc", "dpmpp2m"],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("wan2_2_vace_fun_14b_moe")
                    .with_expert_switching()
                    .with_nag(gen_core_family::wan_nag::wan_vace_fun_nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("wan_z16_video_vae"),
                output_latent_space: Some(&candle_gen::gen_core::WAN_Z16_VIDEO_LATENT_SPACE),
                tiling_law: Some(&candle_gen::gen_core::WAN_VAE16_CAUSAL_TILING_LAW),
                ..Default::default()
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::FusedMerge,
            )
            .with_routing(
                gen_core::CanonicalAdapterRouting::new(
                    "wan-vace-fun-candle",
                    "transformer",
                    gen_core::adapter_routing::families::wan_diffusers_alias_table(),
                    true,
                )
                .with_expert_order(gen_core::ExpertAdapterOrder::SharedFirst),
            ),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["umt5_xxl"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["transformer", "transformer_2"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["wan_z16_video_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[],
                plan: Some(crate::weight_plan::wan_vace_fun_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(crate::i2v_memory_strategy::vace_fun_memory_contract_spec()),
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 16,
            max_size: 1280,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(DEFAULT_STEPS_14B),
            guidance: Some(T2V_14B_GUIDANCE_HIGH),
            sampler: Some("uni_pc"),
            shift: Some(T2V_14B_FLOW_SHIFT as f32),
            dimensions: Some((832, 480)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load)
            .with_footprint(component_footprint)
            .with_snapshot_architecture(crate::i2v_memory_strategy::a14b_snapshot_architecture)
            .with_memory_load_validation(crate::i2v_memory_strategy::a14b_validate_load)
            .with_memory_runtime_facts(crate::i2v_memory_strategy::a14b_runtime_facts),
    }
}

pub fn descriptor() -> ModelDescriptor {
    route().compute_descriptor()
}

/// Provider-owned inventory of the exact VACE-Fun component roots loaded by [`Pipeline`]. Both
/// complete transformer experts contribute to `dit`; missing component paths report no signal rather
/// than turning preflight accounting into an early load failure.
fn component_footprint(spec: &LoadSpec) -> gen_core::Result<PerComponentBytes> {
    PerComponentBytes::from_spec_subdirs(
        spec,
        &["text_encoder"],
        &["transformer", "transformer_2"],
        &["vae"],
    )
}

pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    let root = match &spec.weights {
        WeightsSource::Dir(root) => root.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(
                "wan2_2_vace_fun_14b expects a dual-expert snapshot directory".into(),
            ));
        }
    };
    let tier = VaceFunTierPaths::detect(&root)?;
    if let Some(tier) = &tier {
        // Preserve structural validation so malformed packed layouts fail deterministically;
        // a valid packed layout is still not an admitted public Candle artifact.
        tier.validate_requested_quant(spec.quantize)?;
        return Err(gen_core::Error::Unsupported(
            "wan2_2_vace_fun_14b Candle accepts only the sealed public raw dense bf16 snapshot; packed tiers are not a supported provider artifact".into(),
        ));
    }
    if spec.quantize.is_some() {
        return Err(gen_core::Error::Unsupported(
            "wan2_2_vace_fun_14b Candle accepts only the sealed public raw dense bf16 snapshot; quantized tiers are not supported".into(),
        ));
    }
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(
            "wan2_2_vace_fun_14b does not support ControlNet/IP-Adapter load overlays; pass VACE control as a per-request ControlClip".into(),
        ));
    }
    let device = candle_gen::default_device()?;
    let i2v_memory = if spec.resolved_route.as_deref() == Some(MODEL_ID_VACE_FUN)
        && spec.prepared_file_pins().is_prepared()
    {
        Some(crate::i2v_memory_strategy::prepare(
            spec,
            MODEL_ID_VACE_FUN,
        )?)
    } else {
        None
    };
    Ok(Box::new(WanVaceFunGenerator {
        descriptor: descriptor(),
        root,
        device,
        adapters: spec.adapters.clone(),
        offload: spec.offload_policy,
        tier,
        shared: Mutex::new(None),
        experts: Mutex::new(None),
        i2v_memory,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vace::weighted_control_scale;
    use candle_gen::gen_core::generator::ExecutionIdentity;
    use candle_gen::gen_core::Quant;
    use candle_gen::gen_core::{AdapterKind, ReplacementMode};
    use std::cell::{Cell, RefCell};

    struct ReportFixture(ModelDescriptor);

    impl Generator for ReportFixture {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.0
        }
        fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }
        fn generate(
            &self,
            _req: &GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            candle_gen::execution::rng_scheme("vace-fun-report-fixture");
            candle_gen::execution::draw("initial_noise", 7, 0);
            candle_gen::execution::without_schedule("fixture", "single-step", "flow");
            candle_gen::execution::policy("decoder", serde_json::json!("mock"));
            candle_gen::execution::runtime(&Device::Cpu, DType::F32);
            Ok(GenerationOutput::Video {
                frames: vec![Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0; 3],
                }],
                fps: 1,
                audio: None,
            })
        }
    }

    #[test]
    fn completed_vace_fun_report_refuses_unobserved_adapters() {
        let fixture = ReportFixture(descriptor());
        let req = GenerationRequest::default();
        let clean = capture_vace_fun_execution(&fixture, &req, &mut |_| {}, 0).unwrap();
        assert!(matches!(
            clean.execution,
            ExecutionIdentity::Resolved { .. }
        ));
        let adapted = capture_vace_fun_execution(&fixture, &req, &mut |_| {}, 1).unwrap();
        let ExecutionIdentity::Unavailable { reason } = adapted.execution else {
            panic!("an adapted VACE-Fun render needs an installation receipt")
        };
        assert_eq!(reason.code, "candle_execution_observation_incomplete");
        assert!(reason
            .missing_facts
            .iter()
            .any(|fact| fact.contains("selected adapter count 1")));
    }

    fn request() -> GenerationRequest {
        let image = Image {
            width: 64,
            height: 64,
            pixels: vec![0; 64 * 64 * 3],
        };
        GenerationRequest {
            prompt: "controlled motion".into(),
            width: 64,
            height: 64,
            conditioning: vec![Conditioning::ControlClip {
                frames: vec![image.clone(); 5],
                mask: vec![image; 5],
                masking_strength: 1.0,
                start_frame: 0,
                mode: ReplacementMode::default(),
            }],
            ..Default::default()
        }
    }

    /// SW-7522 (Codex finding 1): an active NAG request on VACE-Fun is priced at the clip the
    /// ControlClip drives: omitting `frames` prices exactly what `frames` = clip length prices (the
    /// shared default law refuses the omitted clip), a request `duration` changes nothing, inactive
    /// NAG costs nothing, and a request the route refuses (no clip, an off-grid canvas) is never
    /// priced. Pure arithmetic.
    #[test]
    fn vace_fun_nag_workspace_prices_the_control_clip() {
        let descriptor = descriptor();
        let nag_request = |frames: Option<u32>| GenerationRequest {
            count: 1,
            frames,
            guidance: Some(1.0),
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry, distorted".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..request()
        };
        let price = |req: &GenerationRequest| {
            crate::model_vace::vace_nag_workspace_bytes(
                &descriptor,
                req,
                WanVaceFunGenerator::validate_request,
            )
        };

        let omitted = price(&nag_request(None)).expect("an omitted clip is priced");
        assert!(omitted.is_some_and(|bytes| bytes > 0));
        let explicit = nag_request(Some(5));
        assert_eq!(omitted, price(&explicit).unwrap());
        assert_eq!(
            omitted,
            gen_core::nag_request_workspace_bytes(
                &descriptor.capabilities,
                &explicit,
                gen_core::NagRequestShape::of(&explicit),
            )
            .unwrap()
        );
        let generator = crate::provider_registry()
            .unwrap()
            .load(
                MODEL_ID_VACE_FUN,
                &LoadSpec::new(WeightsSource::Dir("/nonexistent".into())),
            )
            .expect("VACE-Fun registration is lazy");
        assert_eq!(
            generator
                .request_nag_workspace_bytes(&nag_request(None))
                .unwrap(),
            omitted,
            "the generator's override prices through the route's own resolver"
        );
        assert!(gen_core::nag_request_workspace_bytes(
            &descriptor.capabilities,
            &nag_request(None),
            gen_core::NagRequestShape::of(&nag_request(None)),
        )
        .is_err());

        let mut timed = nag_request(None);
        timed.duration = Some(1.0);
        assert_eq!(price(&timed).unwrap(), omitted);

        for off in crate::tests::inactive_nag_requests(&nag_request(None)) {
            assert_eq!(price(&off).unwrap(), None);
        }

        let mut no_clip = nag_request(None);
        no_clip.conditioning.clear();
        assert!(!matches!(price(&no_clip), Ok(Some(_))));
        let mut off_grid = nag_request(None);
        (off_grid.width, off_grid.height) = (70, 70);
        assert!(!matches!(price(&off_grid), Ok(Some(_))));
    }

    #[test]
    fn descriptor_and_registry_pin_dual_expert_surface() {
        let descriptor = descriptor();
        assert_eq!(descriptor.id, MODEL_ID_VACE_FUN);
        assert!(descriptor.capabilities.supports_lora);
        assert!(descriptor.capabilities.supports_lokr);
        assert!(descriptor.capabilities.supports_sequential_offload);
        assert!(descriptor
            .capabilities
            .accepts(ConditioningKind::ControlClip));
        let generator = crate::provider_registry()
            .unwrap()
            .load(
                MODEL_ID_VACE_FUN,
                &LoadSpec::new(WeightsSource::Dir("/nonexistent".into())),
            )
            .expect("VACE-Fun registration is lazy");
        assert!(generator.validate(&request()).is_ok());
    }

    #[test]
    fn split_tier_loads_tokenizer_from_the_shared_parent_root() {
        let snapshot = tempfile::tempdir().unwrap();
        let tier_root = snapshot.path().join("q8");
        std::fs::create_dir(&tier_root).unwrap();
        for component in ["text_encoder", "vae", "tokenizer"] {
            std::fs::create_dir(snapshot.path().join(component)).unwrap();
        }
        // The tier directory deliberately has no tokenizer/: hosted split tiers keep this file at
        // the parent snapshot alongside the dense TE/VAE components.
        std::fs::write(
            snapshot.path().join("tokenizer/tokenizer.json"),
            r#"{
  "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
  "normalizer": null, "pre_tokenizer": { "type": "Whitespace" },
  "post_processor": null, "decoder": null,
  "model": { "type": "WordLevel", "vocab": { "<unk>": 0 }, "unk_token": "<unk>" }
}"#,
        )
        .unwrap();
        let tier = VaceFunTierPaths::test_paths(
            tier_root.clone(),
            snapshot.path().to_path_buf(),
            Quant::Q8,
        );
        let pipeline = Pipeline::new(&tier_root, &Device::Cpu, Vec::new(), Some(tier));
        assert_eq!(pipeline.shared_root(), snapshot.path());
        assert!(pipeline.build_tokenizer().is_ok());
    }

    #[test]
    fn component_footprint_counts_shared_and_both_expert_roots() {
        use std::fs::{self, File};

        let root = tempfile::tempdir().unwrap();
        for (component, bytes) in [
            ("text_encoder", 1_000),
            ("transformer", 2_000),
            ("transformer_2", 3_000),
            ("vae", 4_000),
        ] {
            let dir = root.path().join(component);
            fs::create_dir(&dir).unwrap();
            File::create(dir.join("model.safetensors"))
                .unwrap()
                .set_len(bytes)
                .unwrap();
        }
        let spec = LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf()));
        assert_eq!(
            component_footprint(&spec).unwrap(),
            PerComponentBytes {
                text_encoder: 1_000,
                dit: 5_000,
                vae: 4_000,
            }
        );

        let missing = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(missing.path().to_path_buf()));
        assert_eq!(
            component_footprint(&spec).unwrap(),
            PerComponentBytes::default()
        );
    }

    #[test]
    fn validation_applies_or_rejects_every_vace_fun_conditioning_field_preflight() {
        let generator = crate::provider_registry()
            .unwrap()
            .load(
                MODEL_ID_VACE_FUN,
                &LoadSpec::new(WeightsSource::Dir("/nonexistent".into())),
            )
            .unwrap();

        let mut weighted = request();
        if let Conditioning::ControlClip {
            masking_strength, ..
        } = &mut weighted.conditioning[0]
        {
            *masking_strength = 0.4;
        }
        assert!(generator.validate(&weighted).is_ok());
        assert!((weighted_control_scale(Some(0.5), 0.4) - 0.2).abs() < f32::EPSILON);

        for invalid_strength in [-0.01, 1.01, f32::NAN] {
            let mut invalid = request();
            if let Conditioning::ControlClip {
                masking_strength, ..
            } = &mut invalid.conditioning[0]
            {
                *masking_strength = invalid_strength;
            }
            assert!(generator.validate(&invalid).is_err());
        }

        let mut duplicate = request();
        duplicate
            .conditioning
            .push(duplicate.conditioning[0].clone());
        assert!(generator.validate(&duplicate).is_err());

        let mut offset = request();
        if let Conditioning::ControlClip { start_frame, .. } = &mut offset.conditioning[0] {
            *start_frame = 1;
        }
        assert!(generator.validate(&offset).is_err());

        let mut full_person_mode = request();
        if let Conditioning::ControlClip { mode, .. } = &mut full_person_mode.conditioning[0] {
            *mode = gen_core::ReplacementMode::FullPersonKeepOutfit;
        }
        assert!(generator.validate(&full_person_mode).is_ok());

        let mut weighted_reference = request();
        weighted_reference
            .conditioning
            .push(Conditioning::Reference {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![0; 64 * 64 * 3],
                },
                strength: Some(0.5),
            });
        assert!(generator.validate(&weighted_reference).is_err());
        assert!(generator
            .validate(&GenerationRequest {
                strength: Some(0.5),
                ..request()
            })
            .is_err());

        for shift in [0.0, f32::NAN, f32::INFINITY] {
            let invalid = GenerationRequest {
                scheduler_shift: Some(shift),
                ..request()
            };
            assert!(generator.validate(&invalid).is_err());
        }
        assert!(generator
            .validate(&GenerationRequest {
                steps: Some(1),
                ..request()
            })
            .is_err());
    }

    #[test]
    fn adapters_route_shared_and_expert_specific_without_silent_drop() {
        let shared = AdapterSpec::new("shared.safetensors".into(), 1.0, AdapterKind::Lora);
        let high = AdapterSpec::new("high.safetensors".into(), 1.0, AdapterKind::Lokr)
            .with_moe_expert(MoeExpert::High);
        let low = AdapterSpec::new("low.safetensors".into(), 1.0, AdapterKind::Lora)
            .with_moe_expert(MoeExpert::Low);
        let adapters = [high.clone(), shared.clone(), low.clone()];
        assert_eq!(
            selected_adapters(&adapters, MoeExpert::High),
            [high, shared.clone()]
        );
        assert_eq!(selected_adapters(&adapters, MoeExpert::Low), [shared, low]);
    }

    struct LiveExperts {
        live: Cell<usize>,
        peak: Cell<usize>,
        events: RefCell<Vec<&'static str>>,
    }

    impl LiveExperts {
        fn new() -> Self {
            Self {
                live: Cell::new(0),
                peak: Cell::new(0),
                events: RefCell::new(Vec::new()),
            }
        }
    }

    struct ExpertWitness<'a> {
        live: &'a LiveExperts,
        drop_event: &'static str,
    }

    impl<'a> ExpertWitness<'a> {
        fn new(live: &'a LiveExperts, load: &'static str, drop_event: &'static str) -> Self {
            live.live.set(live.live.get() + 1);
            live.peak.set(live.peak.get().max(live.live.get()));
            live.events.borrow_mut().push(load);
            Self { live, drop_event }
        }
    }

    impl Drop for ExpertWitness<'_> {
        fn drop(&mut self) {
            self.live.live.set(self.live.live.get() - 1);
            self.live.events.borrow_mut().push(self.drop_event);
        }
    }

    #[test]
    fn sequential_vace_fun_never_co_resides_experts() {
        let live = LiveExperts::new();
        crate::wan14b::staged_expert_swap(
            2,
            5,
            &mut (),
            |_| Ok(ExpertWitness::new(&live, "load-high", "drop-high")),
            |_, _| Ok(()),
            |_| Ok(ExpertWitness::new(&live, "load-low", "drop-low")),
            |_, _| Ok(()),
            || Ok(()),
        )
        .unwrap();
        assert_eq!(live.peak.get(), 1);
        assert_eq!(
            *live.events.borrow(),
            ["load-high", "drop-high", "load-low", "drop-low"]
        );
    }

    #[test]
    fn sequential_vace_fun_cancels_mid_expert_swap_and_recovers_on_next_request() {
        let live = LiveExperts::new();
        let cancel = candle_gen::gen_core::runtime::CancelFlag::new();
        let err = staged_expert_swap_cancelable(
            2,
            5,
            &cancel,
            &mut (),
            |_| Ok(ExpertWitness::new(&live, "load-high", "drop-high")),
            |_, _| Ok(()),
            |_| {
                let _partial = ExpertWitness::new(&live, "partial-low", "drop-partial-low");
                cancel.cancel();
                Err::<ExpertWitness<'_>, _>(CandleError::Canceled)
            },
            |_, _| panic!("use_low must not run after cancelled swap"),
            || Ok(()),
        )
        .unwrap_err();
        assert!(matches!(err, CandleError::Canceled));
        assert_eq!(live.live.get(), 0);
        assert_eq!(live.peak.get(), 1);

        let fresh = candle_gen::gen_core::runtime::CancelFlag::new();
        staged_expert_swap_cancelable(
            2,
            5,
            &fresh,
            &mut (),
            |_| Ok(ExpertWitness::new(&live, "load-high-2", "drop-high-2")),
            |_, _| Ok(()),
            |_| Ok(ExpertWitness::new(&live, "load-low-2", "drop-low-2")),
            |_, _| Ok(()),
            || Ok(()),
        )
        .expect("subsequent VACE-Fun request after cancelled swap must succeed");
        assert_eq!(live.live.get(), 0);
        assert_eq!(live.peak.get(), 1);
    }

    #[test]
    fn default_moe_contract_matches_wan22_vace_fun() {
        assert_eq!(BOUNDARY, 0.875);
        assert_eq!(DEFAULT_STEPS_14B, 40);
        assert_eq!(T2V_14B_FLOW_SHIFT, 12.0);
        assert_eq!((T2V_14B_GUIDANCE_LOW, T2V_14B_GUIDANCE_HIGH), (3.0, 4.0));
        let scheduler = FlowScheduler::new(
            Sampler::parse(None),
            DEFAULT_STEPS_14B as usize,
            T2V_14B_FLOW_SHIFT,
        );
        let timesteps = (0..DEFAULT_STEPS_14B as usize)
            .map(|step| scheduler.timestep(step))
            .collect::<Vec<_>>();
        let crossing = crossing_index(&timesteps, BOUNDARY * NUM_TRAIN_TIMESTEPS);
        assert!(crossing > 0 && crossing < timesteps.len());
        assert!(timesteps[..crossing].iter().all(|&t| t >= 875.0));
        assert!(timesteps[crossing..].iter().all(|&t| t < 875.0));
    }

    #[test]
    fn quantized_load_fails_closed_before_any_weight_or_adapter_load() {
        assert!(descriptor().capabilities.supported_quants.is_empty());
        assert!(descriptor().capabilities.supports_sequential_offload);
        let spec = LoadSpec::new(WeightsSource::Dir("/snapshot".into())).with_quant(Quant::Q8);
        assert!(matches!(
            load(&spec).err().expect("quantized load must fail"),
            gen_core::Error::Unsupported(_)
        ));
    }

    #[test]
    fn load_time_control_overlays_fail_closed_before_any_weight_or_adapter_load() {
        let spec = LoadSpec::new(WeightsSource::Dir("/snapshot".into()))
            .with_control(WeightsSource::Dir("/controlnet".into()));
        assert!(matches!(
            load(&spec)
                .err()
                .expect("load-time control overlay must fail"),
            gen_core::Error::Unsupported(_)
        ));
    }

    /// Tier 0 refusal-before-payload test (`SW-6993`, `WGT-1`, `WGT-5`): Candle VACE-Fun expert
    /// load runs declarative `WeightPlan` header preflight before `component_vb` mmaps any tensor
    /// payload, failing closed on missing VACE keys and dialect mismatches while honoring
    /// `CancelFlag`.
    #[test]
    fn vace_fun_expert_preflight_refuses_missing_keys_and_dialect_mismatch_while_honoring_cancel() {
        let dir = tempfile::tempdir().unwrap();
        let high_dir = dir.path().join("transformer");
        std::fs::create_dir_all(&high_dir).unwrap();
        let mut tensors = std::collections::HashMap::new();
        tensors.insert(
            "patch_embedding.weight".to_owned(),
            Tensor::zeros((64, 64), DType::BF16, &Device::Cpu).unwrap(), // 8 KiB payload
        );
        candle_gen::candle_core::safetensors::save(
            &tensors,
            high_dir.join("diffusion_pytorch_model.safetensors"),
        )
        .unwrap();

        let pipe = Pipeline::new(dir.path(), &Device::Cpu, Vec::new(), None);

        let saw_loading = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let max_bytes_read = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let observed_loading = saw_loading.clone();
        let observed_bytes = max_bytes_read.clone();
        let _observer = gen_core::LoadActivityObserver::new(move |ev| {
            if let Some(activity) = ev {
                if activity.phase == gen_core::LoadActivityPhase::Loading {
                    observed_loading.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                observed_bytes.fetch_max(activity.bytes_read, std::sync::atomic::Ordering::SeqCst);
            }
        });

        let cancel = candle_gen::gen_core::runtime::CancelFlag::new();
        let err = pipe
            .build_expert(MoeExpert::High, None, &cancel)
            .err()
            .expect("missing VACE keys must fail closed before payload load");
        assert!(
            err.to_string().contains("vace_patch_embedding.weight"),
            "expected missing VACE key refusal, got {err}"
        );
        assert!(
            !saw_loading.load(std::sync::atomic::Ordering::SeqCst),
            "preflight refusal must happen before entering LoadActivityPhase::Loading"
        );
        assert!(
            max_bytes_read.load(std::sync::atomic::Ordering::SeqCst) < 1024,
            "preflight refusal must only read the safetensors header, not the 8 KiB payload"
        );

        // Dialect mismatch (.gguf) fails closed before any payload load.
        let wrong_file = dir.path().join("expert.gguf");
        std::fs::write(&wrong_file, b"GGUF\x03\x00\x00\x00").unwrap();
        let mut hooks = gen_core::weight_plan::RecordingLifecycleHooks::new();
        let err_dialect = crate::weight_plan::compile_component_weight_plan(
            &crate::weight_plan::wan_vace_fun_expert_load_plan("transformer", 40),
            "transformer",
            &WeightsSource::File(wrong_file),
            None,
            None,
            &cancel,
            &mut hooks,
        )
        .unwrap_err();
        assert!(
            err_dialect.to_string().contains("dialect") || err_dialect.to_string().contains("gguf"),
            "expected dialect refusal, got {err_dialect}"
        );

        // Pre-set CancelFlag aborts immediately with CandleError::Canceled.
        let cancelled = candle_gen::gen_core::runtime::CancelFlag::new();
        cancelled.cancel();
        let err_cancel = pipe
            .build_expert(MoeExpert::High, None, &cancelled)
            .err()
            .expect("cancelled VACE-Fun expert load must abort");
        assert!(
            matches!(err_cancel, CandleError::Canceled),
            "expected Canceled, got {err_cancel}"
        );
    }
}
