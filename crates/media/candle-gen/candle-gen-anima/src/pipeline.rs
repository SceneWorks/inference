//! The end-to-end Anima txt2img pipeline — the candle transcription of `mlx-gen-anima`'s
//! `pipeline.rs`: prompt → (Qwen3 encode → mask-multiply → conditioner) → DiT denoise (flow-match) →
//! VAE decode → image.

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::sampling::TimestepConvention;
use candle_gen::gen_core::{runtime::CancelFlag, Image, PreviewSink, Progress, WeightsSource};
use candle_gen::{CandleError, Result};
use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::config::{Variant, LATENT_TEMPORAL_AXIS, SIGMA_SHIFT, VAE_CHANNELS, VAE_COMPRESSION};
use crate::loader::{AnimaComponents, AnimaConditioningComponents, AnimaRenderComponents};

/// Anima's default flow solver: the recommended **ER-SDE-3** (`er_sde`, sc-10519), matching the MLX
/// lane. The workspace `gen-core` is pinned to `441ecec` (mlx-gen PR #673's CI-green head), which
/// carries the `ErSde` solver in the curated menu — so this is a real curated sampler, not a silent
/// fallback. A request `sampler` overrides it; any curated flow solver (euler, dpmpp_2m, …) is valid.
pub const DEFAULT_SAMPLER: &str = "er_sde";

/// The Anima sigma schedule: `linspace(1.0, 1/N, N)` (**NOT** the diffusers default) time-shifted by
/// the static `shift=3.0` (`3σ / (1 + 2σ)`), with the trailing terminal `0.0`. Length `N + 1`, descending.
pub fn anima_sigmas(steps: usize) -> Vec<f32> {
    candle_gen::gen_core::sampling::anima_sigmas(steps)
}

/// Seeded initial latent noise `[1, 16, 1, H/8, W/8]` (f32 standard normal, CPU-drawn for launch
/// portability — sc-3673), the 5-D Cosmos latent, moved to `device`.
fn create_noise(seed: u64, width: u32, height: u32, device: &Device) -> Result<Tensor> {
    let lat_h = (height / VAE_COMPRESSION) as usize;
    let lat_w = (width / VAE_COMPRESSION) as usize;
    let n = VAE_CHANNELS * lat_h * lat_w;
    let mut rng = StdRng::seed_from_u64(candle_gen::execution::seed("anima/pipeline", seed));
    let data = candle_gen::seeded_normal_vec(&mut rng, n);
    Ok(
        Tensor::from_vec(data, (1, VAE_CHANNELS, 1, lat_h, lat_w), &Device::Cpu)?
            .to_device(device)?,
    )
}

/// Per-generation options.
pub struct GenOptions {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub guidance: f32,
    pub seed: u64,
    /// Curated sampler name; `None` ⇒ [`DEFAULT_SAMPLER`].
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    pub scheduler_shift: Option<f32>,
    /// The caller's live per-step latent preview sink (epic 16948, sc-16953), carried here rather
    /// than as a further positional argument to [`AnimaPipeline::generate`] so the hook is built
    /// next to the sampler call it feeds and the two cannot drift apart.
    ///
    /// [`PreviewSink::default`] is inert and costs one branch per denoise evaluation — see
    /// [`crate::preview`] for what the hook is allowed to see.
    pub preview: PreviewSink,
}

/// The assembled Anima pipeline.
pub struct AnimaPipeline {
    unobserved_adapter_count: usize,
    components: AnimaComponents,
    device: Device,
    variant: Variant,
}

fn checked_variant(loaded: Variant, requested: Variant) -> Result<Variant> {
    if loaded != requested {
        return Err(CandleError::Msg(format!(
            "anima pipeline loaded {} weights but generation requested {}",
            loaded.id(),
            requested.id()
        )));
    }
    Ok(loaded)
}

impl AnimaPipeline {
    pub fn from_source(
        source: &WeightsSource,
        variant: Variant,
        device: &Device,
        adapters: &[candle_gen::gen_core::AdapterSpec],
    ) -> Result<Self> {
        Ok(Self {
            unobserved_adapter_count: adapters.len(),
            components: AnimaComponents::load(source, variant, device, adapters)?,
            device: device.clone(),
            variant,
        })
    }

    pub fn components(&self) -> &AnimaComponents {
        &self.components
    }

    /// Encode a prompt to the DiT's `encoder_hidden_states` `[1, 512, 1024]`: Qwen3 `last_hidden_state`
    /// → **mask-multiply** (VERIFIED trap) → `AnimaTextConditioner`.
    pub fn encode_prompt(&self, prompt: &str) -> Result<Tensor> {
        encode_prompt_components(&self.components, &self.device, prompt)
    }

    /// Render from already-materialized conditioning.  This is the shared tail for resident and
    /// staged residency; retaining it in one function pins identical seed, sigma schedule, CFG,
    /// preview, and decode behavior across both paths.
    pub fn render_encoded(
        render: &impl RenderComponents,
        device: &Device,
        cond: Tensor,
        uncond: Option<Tensor>,
        opts: &GenOptions,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        render_encoded_components(render, device, cond, uncond, opts, cancel, on_progress)
    }

    /// Render a planned batch of images from already-materialized conditioning under [`RenderRun`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_encoded_planned(
        render: &impl RenderComponents,
        device: &Device,
        run: &candle_gen::gen_core::RenderRun<'_, '_>,
        cond: &Tensor,
        uncond: Option<&Tensor>,
        nag: Option<&crate::AnimaNag>,
        decode_tiling: Option<&candle_gen::gen_core::tiling::TilingConfig>,
        attn_scores_budget: Option<usize>,
        preview_sink: &PreviewSink,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        render_encoded_components_planned(
            render,
            device,
            run,
            cond,
            uncond,
            nag,
            decode_tiling,
            attn_scores_budget,
            preview_sink,
            cancel,
            on_progress,
        )
    }

    /// Encode with the conditioning-only staged phase.
    pub fn encode_staged(
        conditioning: &AnimaConditioningComponents,
        device: &Device,
        prompt: &str,
    ) -> Result<Tensor> {
        encode_prompt_components(conditioning, device, prompt)
    }

    /// Generate one image. `negative` is used only when `variant.uses_cfg()`.
    #[allow(clippy::too_many_arguments)]
    ///
    /// Complete this standalone route with observations from this same attempt.
    pub fn generate_with_execution_report(
        &self,
        prompt: &str,
        negative: &str,
        variant: Variant,
        opts: &GenOptions,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let variant =
            checked_variant(self.variant, variant).map_err(candle_gen::gen_core::Error::from)?;
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        candle_gen::execution::capture_direct(&crate::descriptor_for(variant), cancel, || {
            candle_gen::execution::unobserved_adapters(
                self.unobserved_adapter_count,
                "AnimaPipeline",
            );
            candle_gen::execution::policy("direct_route", "anima/pipeline/generate".into());
            let image = self
                .generate(
                    prompt,
                    negative,
                    variant,
                    opts,
                    cancel,
                    &mut report_progress,
                )
                .map_err(candle_gen::gen_core::Error::from)?;
            Ok(candle_gen::gen_core::GenerationOutput::Images(vec![image]))
        })
    }

    pub fn generate(
        &self,
        prompt: &str,
        negative: &str,
        variant: Variant,
        opts: &GenOptions,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let variant = checked_variant(self.variant, variant)?;
        let cond = self.encode_prompt(prompt)?;
        let uncond = if variant.uses_cfg() && opts.guidance != 1.0 {
            Some(self.encode_prompt(negative)?)
        } else {
            None
        };

        Self::render_encoded(
            &self.components,
            &self.device,
            cond,
            uncond,
            opts,
            cancel,
            on_progress,
        )
    }
}

#[cfg(test)]
mod variant_tests {
    use super::{checked_variant, Variant};

    #[test]
    fn loaded_weights_cannot_be_reported_or_run_as_another_variant() {
        assert_eq!(
            checked_variant(Variant::Base, Variant::Base).unwrap(),
            Variant::Base
        );
        let error = checked_variant(Variant::Base, Variant::Turbo).unwrap_err();
        assert!(error.to_string().contains("anima_base"));
        assert!(error.to_string().contains("anima_turbo"));
    }
}

trait ConditioningComponents {
    fn conditioner(&self) -> &crate::conditioner::AnimaTextConditioner;
    fn text_encoder(&self) -> &crate::text_encoder::AnimaQwen3;
    fn tokenizers(&self) -> &crate::tokenizer::AnimaTokenizers;
    fn dtype(&self) -> DType;
}

pub trait RenderComponents {
    fn dit(&self) -> &crate::transformer::CosmosDiT;
    fn vae(&self) -> &crate::vae::QwenVae;
    fn dtype(&self) -> DType;
}

impl RenderComponents for AnimaComponents {
    fn dit(&self) -> &crate::transformer::CosmosDiT {
        &self.dit
    }
    fn vae(&self) -> &crate::vae::QwenVae {
        &self.vae
    }
    fn dtype(&self) -> DType {
        self.dtype
    }
}

impl RenderComponents for AnimaRenderComponents {
    fn dit(&self) -> &crate::transformer::CosmosDiT {
        &self.dit
    }
    fn vae(&self) -> &crate::vae::QwenVae {
        &self.vae
    }
    fn dtype(&self) -> DType {
        self.dtype
    }
}

impl ConditioningComponents for AnimaComponents {
    fn conditioner(&self) -> &crate::conditioner::AnimaTextConditioner {
        &self.conditioner
    }
    fn text_encoder(&self) -> &crate::text_encoder::AnimaQwen3 {
        &self.text_encoder
    }
    fn tokenizers(&self) -> &crate::tokenizer::AnimaTokenizers {
        &self.tokenizers
    }
    fn dtype(&self) -> DType {
        self.dtype
    }
}

impl ConditioningComponents for AnimaConditioningComponents {
    fn conditioner(&self) -> &crate::conditioner::AnimaTextConditioner {
        &self.conditioner
    }
    fn text_encoder(&self) -> &crate::text_encoder::AnimaQwen3 {
        &self.text_encoder
    }
    fn tokenizers(&self) -> &crate::tokenizer::AnimaTokenizers {
        &self.tokenizers
    }
    fn dtype(&self) -> DType {
        self.dtype
    }
}

/// Observe the loaded component's compute dtype at the operation that consumes it. The flow
/// sampler integrates f32 latents, which cannot attest the text encoder, conditioner, or DiT math.
fn observe_component_compute(component: &str, device: &Device, dtype: DType) {
    candle_gen::execution::runtime(device, dtype);
    candle_gen::execution::policy(
        &format!("anima/{component}_compute"),
        serde_json::json!({
            "device": format!("{:?}", device.location()),
            "dtype": format!("{dtype:?}"),
        }),
    );
}

fn encode_prompt_components(
    c: &impl ConditioningComponents,
    device: &Device,
    prompt: &str,
) -> Result<Tensor> {
    let dtype = c.dtype();
    let (qwen_ids, qwen_mask) = c.tokenizers().encode_qwen(prompt)?;
    let s = qwen_ids.len();
    let ids_u32: Vec<u32> = qwen_ids.iter().map(|&i| i as u32).collect();
    let input_ids = Tensor::from_vec(ids_u32, (1, s), device)?;
    observe_component_compute("text_encoder", device, dtype);
    let source = c.text_encoder().forward(&input_ids, dtype)?; // [1, S, 1024]

    // Multiply the Qwen states by the attention mask BEFORE the conditioner (zeros padded/uncond
    // tokens) — the flagged trap. Batch-1 real prompts have an all-ones mask (no-op); the empty
    // uncond prompt's single token (mask 0) is zeroed so the conditioner cross-attn contributes 0.
    let mask_f: Vec<f32> = qwen_mask.iter().map(|&m| m as f32).collect();
    let mask = Tensor::from_vec(mask_f, (1, s, 1), device)?.to_dtype(dtype)?;
    let source = source.broadcast_mul(&mask)?;

    let t5_ids = c.tokenizers().encode_t5(prompt)?;
    let st = t5_ids.len();
    let t5_u32: Vec<u32> = t5_ids.iter().map(|&i| i as u32).collect();
    let target_ids = Tensor::from_vec(t5_u32, (1, st), device)?;
    observe_component_compute("conditioner", device, dtype);
    c.conditioner().forward(&source, &target_ids, dtype)
}

pub(crate) fn resolved_sigmas(
    variant: Variant,
    req: &candle_gen::gen_core::GenerationRequest,
) -> candle_gen::gen_core::Result<Vec<f32>> {
    let steps = req.steps.unwrap_or(variant.default_steps()).max(1) as usize;
    let native = anima_sigmas(steps);
    candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        SIGMA_SHIFT.ln(),
        steps,
        &native,
    )
    .map_err(|error| candle_gen::gen_core::Error::Msg(error.to_string()))
}

#[allow(clippy::too_many_arguments)]
fn denoise_image(
    dit: &crate::transformer::CosmosDiT,
    device: &Device,
    dtype: DType,
    cond: &Tensor,
    uncond: Option<&Tensor>,
    nag: Option<&crate::AnimaNag>,
    guidance: f64,
    sampler: Option<&str>,
    sigmas: &[f32],
    spans: &[std::ops::Range<usize>],
    run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
    noise: Tensor,
    phase0_w: u32,
    phase0_h: u32,
    full_w: u32,
    full_h: u32,
    seed: u64,
    attn_scores_budget: Option<usize>,
    preview_sink: &PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Tensor> {
    let phase0_dims = noise.dims().to_vec();
    let phase0_rope = dit.prepare_rope(&noise)?;
    let phase1_rope = if (phase0_w, phase0_h) != (full_w, full_h) {
        let dummy = Tensor::zeros(
            (
                1,
                VAE_CHANNELS,
                1,
                (full_h / VAE_COMPRESSION) as usize,
                (full_w / VAE_COMPRESSION) as usize,
            ),
            DType::F32,
            device,
        )?;
        Some(dit.prepare_rope(&dummy)?)
    } else {
        None
    };
    let predict = |x: &Tensor, sigma: f32| -> Result<Tensor> {
        let s = Tensor::from_vec(vec![sigma], (1,), device)?;
        observe_component_compute("dit", device, dtype);
        let rope = if x.dims() == phase0_dims.as_slice() {
            &phase0_rope
        } else {
            phase1_rope.as_ref().unwrap_or(&phase0_rope)
        };
        let v_cond = dit.forward_prepared_with_memory_nag(
            x,
            &s,
            cond,
            dtype,
            rope,
            attn_scores_budget,
            cancel,
            nag,
        )?;
        let v = match uncond {
            Some(u) => {
                let v_u = dit.forward_prepared_with_memory(
                    x,
                    &s,
                    u,
                    dtype,
                    rope,
                    attn_scores_budget,
                    cancel,
                )?;
                (&v_u + ((v_cond - &v_u)? * guidance)?)?
            }
            None => v_cond,
        };
        Ok(v.to_dtype(DType::F32)?)
    };
    let preview = crate::preview::hook(preview_sink);
    candle_gen::run_flow_sampler_spans(
        sampler,
        TimestepConvention::Sigma,
        sigmas,
        spans,
        run,
        false,
        noise,
        seed,
        cancel,
        on_progress,
        Some(&preview),
        predict,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_encoded_components_planned(
    render: &impl RenderComponents,
    device: &Device,
    run: &candle_gen::gen_core::RenderRun<'_, '_>,
    cond: &Tensor,
    uncond: Option<&Tensor>,
    nag: Option<&crate::AnimaNag>,
    decode_tiling: Option<&candle_gen::gen_core::tiling::TilingConfig>,
    attn_scores_budget: Option<usize>,
    preview_sink: &PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    let dtype = render.dtype();
    let sigmas = run.plan().denoise_sigmas();
    let spans = run.plan().denoise_spans();
    let guidance = run.plan().guidance() as f64;
    candle_gen::execution::policy("anima/pipeline/guidance", format!("{guidance:?}").into());
    let sampler = Some(run.plan().sampler());
    let (phase0_w, phase0_h) = run.plan().phase_output_size(0);
    let (full_w, full_h) = run.plan().output_size();
    let dit = render.dit();

    run.images_with_denoise_phases(
        on_progress,
        |seed| create_noise(seed, phase0_w, phase0_h, device),
        |seed, noise, on_progress| {
            denoise_image(
                dit,
                device,
                dtype,
                cond,
                uncond,
                nag,
                guidance,
                sampler,
                sigmas,
                &spans,
                Some(run),
                noise,
                phase0_w,
                phase0_h,
                full_w,
                full_h,
                seed,
                attn_scores_budget,
                preview_sink,
                cancel,
                on_progress,
            )
        },
        |_seed, latent, on_progress| {
            on_progress(Progress::Decoding);
            let latent_nchw = latent.squeeze(LATENT_TEMPORAL_AXIS)?;
            let decoded = match decode_tiling {
                Some(tiling) => candle_gen::LatentDecoder::decode_tiled(
                    render.vae(),
                    &latent_nchw,
                    tiling,
                    Some(cancel),
                )?,
                None => render.vae().decode(&latent_nchw)?,
            };
            to_image(&decoded)
        },
    )
}

fn render_encoded_components(
    render: &impl RenderComponents,
    device: &Device,
    cond: Tensor,
    uncond: Option<Tensor>,
    opts: &GenOptions,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Image> {
    let dtype = render.dtype();
    let native = anima_sigmas(opts.steps);
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        opts.scheduler.as_deref(),
        opts.scheduler_shift,
        SIGMA_SHIFT.ln(),
        opts.steps,
        &native,
    )?;
    let noise = create_noise(opts.seed, opts.width, opts.height, device)?;
    let guidance = opts.guidance as f64;
    candle_gen::execution::policy("anima/pipeline/guidance", format!("{guidance:?}").into());
    let sampler = opts.sampler.as_deref().or(Some(DEFAULT_SAMPLER));
    let span = 0..sigmas.len().saturating_sub(1);
    let latent = denoise_image(
        render.dit(),
        device,
        dtype,
        &cond,
        uncond.as_ref(),
        None,
        guidance,
        sampler,
        &sigmas,
        std::slice::from_ref(&span),
        None,
        noise,
        opts.width,
        opts.height,
        opts.width,
        opts.height,
        opts.seed,
        None,
        &opts.preview,
        cancel,
        on_progress,
    )?;

    on_progress(Progress::Decoding);
    let latent_nchw = latent.squeeze(LATENT_TEMPORAL_AXIS)?;
    let decoded = render.vae().decode(&latent_nchw)?;
    to_image(&decoded)
}

/// `[1, 3, H, W]` in `[-1, 1]` → an 8-bit RGB [`Image`].
fn to_image(decoded: &candle_gen::candle_core::Tensor) -> Result<Image> {
    use candle_gen::candle_core::IndexOp;
    let scaled = ((decoded.clamp(-1f32, 1f32)? + 1.0)? * 127.5)?;
    let img = candle_gen::round_rgb8(&scaled)?;
    let img = img.i(0)?.to_device(&Device::Cpu)?;
    let (c, h, w) = img.dims3()?;
    if c != 3 {
        return Err(CandleError::Msg(format!(
            "anima: expected 3 channels, got {c}"
        )));
    }
    let pixels = img.permute((1, 2, 0))?.flatten_all()?.to_vec1::<u8>()?;
    Ok(Image {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn component_compute_observations_distinguish_model_dtype_from_f32_latents() {
        fn observed_policy(component_dtype: DType) -> serde_json::Value {
            let attempt = candle_gen::execution::Attempt::begin();
            candle_gen::execution::rng_scheme("anima-test-seeded-noise");
            candle_gen::execution::draw("anima/pipeline", 9, 0);
            candle_gen::execution::schedule("euler", &[1.0, 0.0], "Flow");
            candle_gen::execution::runtime(&Device::Cpu, DType::F32);
            for component in ["text_encoder", "conditioner", "dit"] {
                observe_component_compute(component, &Device::Cpu, component_dtype);
            }
            let output = candle_gen::gen_core::GenerationOutput::Images(vec![Image {
                width: 1,
                height: 1,
                pixels: vec![0; 3],
            }]);
            let candle_gen::gen_core::generator::ExecutionIdentity::Resolved { identity } =
                attempt.finish_image(&crate::descriptor_base(), &output)
            else {
                panic!("component observations should complete the weights-free report");
            };
            let candle_gen::gen_core::generator::ExecutionFact::Resolved { value } =
                identity.quality_policy
            else {
                panic!("quality policy should be resolved");
            };
            value
        }

        let f32 = observed_policy(DType::F32);
        let bf16 = observed_policy(DType::BF16);
        for component in ["text_encoder", "conditioner", "dit"] {
            let key = format!("anima/{component}_compute");
            assert_eq!(f32["operations"][&key][0]["value"]["dtype"], "F32");
            assert_eq!(bf16["operations"][&key][0]["value"]["dtype"], "BF16");
        }
        assert_eq!(bf16["compute"][0]["dtype"], "F32");
        assert_eq!(bf16["compute"][1]["dtype"], "BF16");
        assert_ne!(f32, bf16);
    }

    #[test]
    fn sigma_schedule_linspace_shift3() {
        // N=10 ⇒ linspace(1.0, 0.1, 10) time-shifted by 3.0, trailing 0.0. Length 11.
        let s = anima_sigmas(10);
        assert_eq!(s.len(), 11);
        assert!((s[0] - 1.0).abs() < 1e-6, "s0={}", s[0]);
        assert!((s[1] - (2.7 / 2.8)).abs() < 1e-5, "s1={}", s[1]);
        assert!((s[9] - 0.25).abs() < 1e-5, "s9={}", s[9]);
        assert_eq!(s[10], 0.0);
        for w in s.windows(2) {
            assert!(w[0] > w[1], "not descending: {} !> {}", w[0], w[1]);
        }
    }

    #[test]
    fn sigma_schedule_turbo_10_and_base_30_lengths() {
        assert_eq!(anima_sigmas(10).len(), 11);
        assert_eq!(anima_sigmas(30).len(), 31);
        assert_eq!(anima_sigmas(1), vec![1.0, 0.0]); // shift(1.0)=1.0
    }
}
