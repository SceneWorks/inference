//! Ideogram 4.6 Dev conditioning and phase residency. The text encoder, transformer trunk, Euler
//! driver, image codec, noise, previews, and execution collector are shared with the older routes.

use candle_gen::codecs::{
    AutoencoderKl2d, Kl2dAttentionOp, Kl2dAttentionVariant, Kl2dComputeDtype, Kl2dConfig,
    Kl2dHooks, Kl2dKeyDialect,
};
use candle_gen::gen_core::tiling::TilingConfig;
use candle_llm::core_llm::ComputePrecision;
use gen_core_family::ideogram_4_6::{
    format_prompt, reference_latent_norm, reference_position_ids, validate_text_tokens, Plan,
    DEFAULT_STEPS as DEV_STEPS, LATENT_SCALE, LATENT_SHIFT, QWEN3_VL_ACTIVATION_LAYERS,
    REFERENCE_PATCH_SIZE,
};

use super::*;
use crate::loader::{DEV_TEXT, DEV_VAE};
use crate::memory_strategy::dev_weights::{DevTier, DevWeights};

pub(crate) const DRIVER_ID: &str = "candle_ideogram_euler_4_6_dev";

pub(crate) struct DevComponents {
    text: Ideogram4TextEncoder,
    vae: AutoencoderKl2d,
    transformer: Ideogram4Transformer,
}

pub(crate) fn load_resident(
    weights: &DevWeights,
    device: &Device,
    adapters: &[AdapterSpec],
) -> CResult<DevComponents> {
    Ok(DevComponents {
        text: load_text(weights, device)?,
        vae: load_vae(weights, device, true, true)?,
        transformer: load_transformer(weights, device, adapters, Default::default())?,
    })
}

pub(crate) fn load_text(weights: &DevWeights, device: &Device) -> CResult<Ideogram4TextEncoder> {
    let text = &weights.text_encoder;
    text.read_verified(|| {
        Ok(Ideogram4TextEncoder::load(
            &Ideogram4TextEncoderConfig::qwen3_vl_8b(),
            &QWEN3_VL_ACTIVATION_LAYERS,
            DEV_TEXT.var_builder_for_paths(
                &text.dir,
                &text.canonical_paths(),
                text.config.as_ref(),
                device,
                weights.tier.dialect(),
            )?,
            ComputePrecision::BF16,
        )?)
    })
}

pub(crate) fn load_vae(
    weights: &DevWeights,
    device: &Device,
    encoder: bool,
    decoder: bool,
) -> CResult<AutoencoderKl2d> {
    let mut cfg = Kl2dConfig::flux2(encoder, candle_gen_flux2::vae::BLOCK_OUT)
        .with_load_decoder(decoder)
        .with_compute_dtype(Kl2dComputeDtype::Native)
        .with_latent_space(None);
    cfg.patchify_2x2 = false;
    cfg.batch_norm_stats = false;
    if weights.tier == DevTier::ConvRot {
        cfg = cfg
            .with_key_dialect(Kl2dKeyDialect::BflNative)
            .with_attention_op(Kl2dAttentionOp::Conv1x1)
            .with_attention_variant(Kl2dAttentionVariant::BflFlat);
    }
    let vae = &weights.vae;
    vae.read_verified(|| {
        // The final upsample at 4096² has 2^32 elements, beyond Candle's CUDA launch count.
        AutoencoderKl2d::from_var_builder_with_bounded_cuda_decoder(
            &DEV_VAE.var_builder_for_paths(
                &vae.dir,
                &vae.canonical_paths(),
                vae.config.as_ref(),
                device,
                None,
            )?,
            cfg,
        )
    })
}

pub(crate) fn load_transformer(
    weights: &DevWeights,
    device: &Device,
    adapters: &[AdapterSpec],
    memory: gen_core::GenerationMemory,
) -> CResult<Ideogram4Transformer> {
    let dit = Ideogram4DitConfig::v4();
    let transformer = &weights.transformer;
    transformer.read_verified(|| {
        let weights = crate::loader::Weights::from_dev_files(
            &transformer.canonical_paths(),
            device,
            DIT_DTYPE,
            weights.tier.dialect(),
        )?;
        if memory.stream_transformer_blocks {
            let window = memory
                .transformer_window_size
                .unwrap_or(crate::memory_strategy::TRANSFORMER_WINDOW_SIZE);
            return Ok(Ideogram4Transformer::load_streamed_variant(
                weights,
                &dit,
                window as usize,
                None,
                adapters,
                true,
            )?);
        }
        let mut transformer = Ideogram4Transformer::load_resident(&weights, &dit, true)?;
        crate::adapters_dev::install(
            adapters,
            device,
            |_| true,
            |visitor| transformer.visit_adaptable_mut(visitor),
        )?;
        Ok(transformer)
    })
}

pub(crate) fn tokenize_dev(
    tokenizer: &TextTokenizer,
    prompt: &str,
    has_references: bool,
) -> CResult<Vec<i32>> {
    let ids = tokenizer
        .encode_ids(&format_prompt(prompt, has_references), false)
        .map_err(|error| CandleError::Msg(format!("Ideogram 4.6 Dev tokenizer: {error}")))?;
    validate_text_tokens(ids.len())?;
    Ok(ids)
}

#[derive(Clone, Copy)]
pub(crate) struct PromptTokens<'a> {
    pub(crate) prompt: &'a [i32],
    pub(crate) empty: Option<&'a [i32]>,
    /// The framed NAG negative caption (SW-7519).
    pub(crate) negative: Option<&'a [i32]>,
}

/// Encoded captions of one Dev request.
pub(crate) struct DevText {
    text: Tensor,
    /// The empty caption of the CFG unconditional pass.
    empty: Option<Tensor>,
    /// The NAG negative caption, packed after the image rows.
    negative: Option<Tensor>,
}

fn encode_text(
    te: &Ideogram4TextEncoder,
    tokens: PromptTokens<'_>,
    device: &Device,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> CResult<DevText> {
    candle_gen::gen_core::with_prompt_encoding(on_progress, || {
        let text = encode_prompt_ids(te, tokens.prompt, device)?;
        let encode_extra = |ids: Option<&[i32]>| {
            ids.map(|ids| {
                candle_gen::check_cancel(cancel)?;
                encode_prompt_ids(te, ids, device)
            })
            .transpose()
        };
        Ok(DevText {
            text,
            empty: encode_extra(tokens.empty)?,
            negative: encode_extra(tokens.negative)?,
        })
    })
}

fn attention_score_budget(memory: gen_core::GenerationMemory) -> usize {
    if memory.chunk_attention {
        memory
            .attention_chunk_size
            .unwrap_or(crate::memory_strategy::ATTENTION_CHUNK_SIZE) as usize
    } else {
        candle_gen::ATTN_SCORES_BUDGET
    }
}

struct VaeAttentionBudget(usize);

impl Kl2dHooks for VaeAttentionBudget {
    fn attention_budget(&self) -> usize {
        self.0
    }
}

fn reference_encode_tile_edge(width: u32, height: u32, stage_residency: bool) -> Option<usize> {
    // At 2048², one dense F32 GroupNorm temporary in the width-128 input stage is already 2 GiB.
    // Above that area, staged encoding computes global statistics one group at a time and applies
    // them to halo tiles. The VAE's mid attention still sees the whole reference.
    let area = u64::from(width) * u64::from(height);
    (stage_residency && area > 2048 * 2048)
        .then_some(crate::memory_strategy::DECODE_TILE_EDGE as usize)
}

pub(crate) fn encode_references(
    vae: &AutoencoderKl2d,
    plan: &Plan<'_>,
    req: &GenerationRequest,
    device: &Device,
) -> CResult<Tensor> {
    let memory = req.memory.unwrap_or_default();
    let hooks = VaeAttentionBudget(attention_score_budget(memory));
    let (shift, scale) = reference_latent_norm();
    let patch = REFERENCE_PATCH_SIZE;
    let dims = (1, 1, patch * patch * crate::config::LATENT_CHANNELS);
    let shift = Tensor::from_slice(&shift, dims, device)?;
    let scale = Tensor::from_slice(&scale, dims, device)?;
    let mut packed_references = Vec::with_capacity(plan.references.len());
    for reference in &plan.references {
        candle_gen::check_cancel(&req.cancel)?;
        let image = reference.prepare()?;
        let height = image.height as usize;
        let width = image.width as usize;
        let pixels = image
            .pixels
            .iter()
            .map(|&pixel| f32::from(pixel) / 127.5 - 1.0)
            .collect::<Vec<_>>();
        let nchw = Tensor::from_vec(pixels, (1, height, width, 3), device)?
            .permute((0, 3, 1, 2))?
            .contiguous()?
            .to_dtype(DType::BF16)?;
        let tile_edge =
            reference_encode_tile_edge(image.width, image.height, memory.stage_residency);
        let z = if let Some(tile_edge) = tile_edge {
            candle_gen::execution::policy(
                "ideogram_4_6_reference_vae_tiling",
                serde_json::json!({
                    "width": image.width,
                    "height": image.height,
                    "tile_edge": tile_edge,
                }),
            );
            vae.encode_moments_nchw_tiled(&nchw, tile_edge, Some(&req.cancel), &hooks)?
                .narrow(1, 0, crate::config::LATENT_CHANNELS)?
                .contiguous()?
        } else {
            vae.encode_mean_unpacked_nchw(&nchw, &hooks)?
        };
        crate::observe_component_precision("vae_encoder", z.device(), z.dtype());
        let z = pack_reference(&z.to_dtype(DType::F32)?, patch)?;
        packed_references.push(z.broadcast_sub(&shift)?.broadcast_div(&scale)?);
    }
    Ok(Tensor::cat(&packed_references, 1)?)
}

fn pack_reference(latent: &Tensor, patch: usize) -> candle_gen::candle_core::Result<Tensor> {
    let (batch, channels, height, width) = latent.dims4()?;
    let (grid_h, grid_w) = (height / patch, width / patch);
    latent
        .reshape((batch, channels, grid_h, patch, grid_w, patch))?
        .permute((0, 2, 4, 3, 5, 1))?
        .contiguous()?
        .reshape((batch, grid_h * grid_w, patch * patch * channels))
}

/// Frozen posterior-mode target, normalized in the same patch/channel order as Dev decoding.
pub(crate) fn encode_training_target(
    vae: &AutoencoderKl2d,
    pixels: &Tensor,
    cancel: &CancelFlag,
) -> CResult<Tensor> {
    let (_, _, height, width) = pixels.dims4()?;
    let hooks = VaeAttentionBudget(candle_gen::ATTN_SCORES_BUDGET);
    let pixels = pixels.to_dtype(DType::BF16)?;
    let mean = if let Some(edge) = reference_encode_tile_edge(width as u32, height as u32, true) {
        vae.encode_moments_nchw_tiled(&pixels, edge, Some(cancel), &hooks)?
            .narrow(1, 0, crate::config::LATENT_CHANNELS)?
            .contiguous()?
    } else {
        vae.encode_mean_unpacked_nchw(&pixels, &hooks)?
    };
    let packed = pack_reference(&mean.to_dtype(DType::F32)?, 2)?;
    let (scale, shift) = latent_stats(pixels.device())?;
    Ok(packed.broadcast_sub(&shift)?.broadcast_div(&scale)?)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn training_step(
    transformer: &Ideogram4Transformer,
    text: &Tensor,
    references: Option<&Tensor>,
    reference_positions: &[[i32; 3]],
    edge: u32,
    noisy: &Tensor,
    model_time: f32,
    target: &Tensor,
    vars: &[candle_gen::candle_core::Var],
    checkpointed: bool,
    cancel: &CancelFlag,
) -> CResult<(f32, candle_gen::candle_core::backprop::GradStore)> {
    let grid = (edge / PATCH_AE) as usize;
    let num_text = text.dim(1)?;
    let num_cond = num_text + reference_positions.len();
    let device = noisy.device();
    // All retained rows share segment 1. The source's segment -1 left padding cannot
    // participate in their attention or the generated-row loss, so omit it entirely.
    let packing = Packing::with_references(num_text, reference_positions, grid, grid);
    let positions = Tensor::from_vec(packing.position_ids, (1, num_cond + grid * grid, 3), device)?;
    let padding = Tensor::zeros((1, num_cond, noisy.dim(2)?), noisy.dtype(), device)?;
    let x = Tensor::cat(&[&padding, noisy], 1)?;
    let time = Tensor::from_slice(&[model_time], 1, device)?;
    transformer.training_loss_and_grads(
        &x,
        &time,
        text,
        references,
        &packing.indicator,
        &packing.segment_ids,
        &positions,
        target,
        vars,
        checkpointed,
        cancel,
    )
}

pub(crate) fn encode_training_text(
    text: &Ideogram4TextEncoder,
    ids: &[i32],
    device: &Device,
) -> CResult<Tensor> {
    encode_prompt_ids(text, ids, device)
}

struct DevDenoiseConditioning {
    /// Every caption row: the caption, then a NAG negative caption.
    text: Tensor,
    positions: Tensor,
    host: HostConditioningIdentity,
    prepared: PreparedConditioning,
    padding: Tensor,
    /// Latent padding of the NAG negative caption rows after the image.
    suffix: Tensor,
    prefix: usize,
}

impl DevDenoiseConditioning {
    /// `[text, references, image]`, followed by the `negative` caption when NAG is active.
    fn prepare(
        transformer: &Ideogram4Transformer,
        text: &Tensor,
        negative: Option<&Tensor>,
        references: Option<&Tensor>,
        reference_positions: &[[i32; 3]],
        grid: (usize, usize),
        latent: &Tensor,
    ) -> CResult<Self> {
        let (_, text_len, _) = text.dims3()?;
        let negative_len = negative.map_or(Ok(0), |negative| negative.dim(1))?;
        let prefix = text_len + reference_positions.len();
        let packing = Packing::with_negative_text(
            text_len,
            reference_positions,
            grid.0,
            grid.1,
            negative_len,
        );
        let device = latent.device();
        let positions = Tensor::from_vec(
            packing.position_ids,
            (1, prefix + grid.0 * grid.1 + negative_len, 3),
            device,
        )?;
        let host = HostConditioningIdentity::new(&packing.indicator, &packing.segment_ids);
        let padding = Tensor::zeros((1, prefix, latent.dim(2)?), latent.dtype(), device)?;
        let suffix = Tensor::zeros((1, negative_len, latent.dim(2)?), latent.dtype(), device)?;
        let input = Tensor::cat(&[&padding, latent, &suffix], 1)?;
        let text = match negative {
            Some(negative) => Tensor::cat(&[text, negative], 1)?,
            None => text.clone(),
        };
        let prepared = transformer.prepare_conditioning(
            &input,
            &text,
            references,
            &packing.indicator,
            &packing.segment_ids,
            &positions,
            host,
        )?;
        Ok(Self {
            text,
            positions,
            host,
            prepared,
            padding,
            suffix,
            prefix,
        })
    }
}

fn denoise_dev(
    transformer: &Ideogram4Transformer,
    text: &DevText,
    references: Option<&Tensor>,
    plan: &Plan<'_>,
    req: &GenerationRequest,
    seed: u64,
    on_progress: &mut dyn FnMut(Progress),
) -> CResult<Tensor> {
    let (width, height) = plan.generation_size;
    let grid_h = (height / PATCH_AE) as usize;
    let grid_w = (width / PATCH_AE) as usize;
    let num_img = grid_h * grid_w;
    let device = text.text.device();
    let reference_positions = reference_position_ids(&plan.references, text.text.dim(1)?);
    let z = create_noise(seed, num_img, Ideogram4DitConfig::v4().in_channels, device)?;
    // NAG (SW-7519): the negative caption joins the conditional sequence; CFG is off.
    let nag = req.active_nag().zip(text.negative.as_ref());
    let positive = DevDenoiseConditioning::prepare(
        transformer,
        &text.text,
        nag.map(|(_, negative)| negative),
        references,
        &reference_positions,
        (grid_h, grid_w),
        &z,
    )?;
    let nag_layout = nag
        .map(|(_, negative)| {
            crate::transformer::model::nag_layout(
                text.text.dim(1)?,
                reference_positions.len(),
                num_img,
                negative.dim(1)?,
            )
            .map_err(|error| CandleError::Msg(error.to_string()))
        })
        .transpose()?;
    let negative = text
        .empty
        .as_ref()
        .filter(|_| nag.is_none())
        .map(|text| {
            candle_gen::check_cancel(&req.cancel)?;
            DevDenoiseConditioning::prepare(
                transformer,
                text,
                None,
                None,
                &[],
                (grid_h, grid_w),
                &z,
            )
        })
        .transpose()?;

    let attention_budget = attention_score_budget(req.memory.unwrap_or_default());
    let steps = req.steps.unwrap_or(DEV_STEPS) as usize;
    let times = plan.sampling_times(steps);
    candle_gen::execution::schedule_f64(
        "ideogram-4.6-euler-logit-normal",
        &times
            .iter()
            .map(|&time| f64::from(time))
            .collect::<Vec<_>>(),
        "clean-fraction-velocity",
    );
    candle_gen::execution::runtime(z.device(), z.dtype());
    candle_gen::execution::policy("ideogram_attention_budget", attention_budget.into());
    let guidance = req.guidance.unwrap_or(1.0);
    candle_gen::execution::policy("ideogram/4.6/guidance", f64::from(guidance).into());
    let driver = IdeogramEulerDriver::from_sampling_times(
        DRIVER_ID,
        times,
        guidance,
        ProductionIdeogramForward {
            cond: transformer,
            llm_features: &positive.text,
            position_ids: &positive.positions,
            prepared_host: positive.host,
            prepared: &positive.prepared,
            neg: negative.as_ref().map(|negative| IdeogramNegativeForward {
                transformer,
                prepared: &negative.prepared,
                text: &negative.text,
                positions: &negative.positions,
                host: negative.host,
                padding: Some(&negative.padding),
            }),
            text_z_padding: &positive.padding,
            nag: nag.zip(nag_layout.as_ref()).map(|((config, _), layout)| {
                super::IdeogramNagForward {
                    attn: AttnNag { layout, config },
                    padding: &positive.suffix,
                }
            }),
            num_text: positive.prefix,
            num_img,
            attention_budget,
            device,
        },
    );
    let preview_counter = candle_gen::preview::PreviewCounter::with_steps(steps);
    let stats = latent_stats(device)?;
    let mut on_observe = |info: &DriverStepInfo, latent: &Tensor| -> gen_core::Result<()> {
        candle_gen::preview::emit_preview_at(
            &req.preview,
            &preview_counter,
            info.outer_step,
            || {
                crate::preview::project_packed_tokens_with_stats(
                    &stats.0, &stats.1, latent, grid_h, grid_w,
                )
            },
        );
        Ok(())
    };
    let mut hooks = StepHooks::new(on_progress);
    hooks.on_observe = Some(&mut on_observe);
    let mut state = DriverRunState::new();
    let out = run_candle_driver_slices(
        &driver,
        [SliceSpec {
            geometry: Some((width, height)),
            ..SliceSpec::full(steps)
        }],
        gen_core::BoundaryState::XSigma(z),
        steps,
        seed,
        &req.cancel,
        None,
        &mut state,
        &mut hooks,
        |_, out, _| Ok(out),
    )?;
    Ok(match out {
        gen_core::BoundaryState::XSigma(z)
        | gen_core::BoundaryState::CleanEstimate { latent: z, .. }
        | gen_core::BoundaryState::RouteSpecific { state: z, .. } => z,
    })
}

fn latent_stats(device: &Device) -> candle_gen::candle_core::Result<(Tensor, Tensor)> {
    Ok((
        Tensor::from_slice(&LATENT_SCALE, (1, 1, 128), device)?,
        Tensor::from_slice(&LATENT_SHIFT, (1, 1, 128), device)?,
    ))
}

fn decode_dev(
    vae: &AutoencoderKl2d,
    z: &Tensor,
    plan: &Plan<'_>,
    req: &GenerationRequest,
    on_progress: &mut dyn FnMut(Progress),
) -> CResult<Image> {
    candle_gen::check_cancel(&req.cancel)?;
    on_progress(Progress::Decoding);
    let (width, height) = plan.generation_size;
    let grid_h = (height / PATCH_AE) as usize;
    let grid_w = (width / PATCH_AE) as usize;
    let (std, mean) = latent_stats(z.device())?;
    let raw = raw_latent_with_stats(&std, &mean, z, grid_h, grid_w)?.to_dtype(DType::BF16)?;
    let memory = req.memory.unwrap_or_default();
    let hooks = VaeAttentionBudget(attention_score_budget(memory));
    let decoded = if memory.tile_vae_decode {
        let edge = memory
            .decode_tile_edge
            .unwrap_or(crate::memory_strategy::DECODE_TILE_EDGE);
        let overlap = memory
            .decode_overlap
            .unwrap_or(crate::memory_strategy::DECODE_OVERLAP);
        vae.decode_unpacked_nchw_tiled(
            &raw,
            &TilingConfig::spatial_only(edge as i32, overlap as i32),
            Some(&req.cancel),
            &hooks,
        )?
    } else {
        vae.decode_unpacked_nchw(&raw, &hooks)?
    };
    crate::observe_component_precision("vae", decoded.device(), decoded.dtype());
    let image = plan.finish(to_image(&decoded.to_dtype(DType::F32)?)?)?;
    candle_gen::check_cancel(&req.cancel)?;
    Ok(image)
}

pub(crate) fn render(
    components: &DevComponents,
    plan: &Plan<'_>,
    tokens: PromptTokens<'_>,
    req: &GenerationRequest,
    device: &Device,
    on_progress: &mut dyn FnMut(Progress),
) -> CResult<Vec<Image>> {
    candle_gen::check_cancel(&req.cancel)?;
    let text = encode_text(&components.text, tokens, device, &req.cancel, on_progress)?;
    let references = if plan.references.is_empty() {
        None
    } else {
        Some(encode_references(&components.vae, plan, req, device)?)
    };
    let base_seed = req.seed.unwrap_or_else(gen_core::default_seed);
    candle_gen::for_each_image_seed(base_seed, req.count, |seed| {
        candle_gen::check_cancel(&req.cancel)?;
        let latent = denoise_dev(
            &components.transformer,
            &text,
            references.as_ref(),
            plan,
            req,
            seed,
            on_progress,
        )?;
        decode_dev(&components.vae, &latent, plan, req, on_progress)
    })
}

pub(crate) fn render_staged(
    weights: &DevWeights,
    adapters: &[AdapterSpec],
    plan: &Plan<'_>,
    tokens: PromptTokens<'_>,
    req: &GenerationRequest,
    device: &Device,
    on_progress: &mut dyn FnMut(Progress),
) -> CResult<Vec<Image>> {
    candle_gen::check_cancel(&req.cancel)?;
    let text_phase = SynchronizedPhase::new(
        load_text(weights, device)?,
        device.clone(),
        "Ideogram 4.6 Dev text encoder",
    );
    let text = encode_text(&text_phase, tokens, device, &req.cancel, on_progress)?;
    text_phase.release()?;
    candle_gen::check_cancel(&req.cancel)?;
    let references = if plan.references.is_empty() {
        None
    } else {
        let encode_phase = SynchronizedPhase::new(
            load_vae(weights, device, true, false)?,
            device.clone(),
            "Ideogram 4.6 Dev reference encoder",
        );
        let references = encode_references(&encode_phase, plan, req, device)?;
        encode_phase.release()?;
        Some(references)
    };
    candle_gen::check_cancel(&req.cancel)?;
    let dit = SynchronizedPhase::new(
        load_transformer(weights, device, adapters, req.memory.unwrap_or_default())?,
        device.clone(),
        "Ideogram 4.6 Dev transformer",
    );
    let base_seed = req.seed.unwrap_or_else(gen_core::default_seed);
    let mut latents = Vec::with_capacity(req.count as usize);
    for index in 0..req.count {
        candle_gen::check_cancel(&req.cancel)?;
        let seed = base_seed.wrapping_add(u64::from(index));
        candle_gen::execution::draw("image_initial_noise", seed, index as usize);
        latents.push(denoise_dev(
            &dit,
            &text,
            references.as_ref(),
            plan,
            req,
            seed,
            on_progress,
        )?);
    }
    dit.release()?;
    drop((text, references));
    candle_gen::check_cancel(&req.cancel)?;
    let decode_phase = SynchronizedPhase::new(
        load_vae(weights, device, false, true)?,
        device.clone(),
        "Ideogram 4.6 Dev decoder",
    );
    let mut images = Vec::with_capacity(latents.len());
    for (output_index, latent) in latents.iter().enumerate() {
        candle_gen::execution::output_index(output_index);
        images.push(decode_dev(&decode_phase, latent, plan, req, on_progress)?);
    }
    decode_phase.release()?;
    candle_gen::check_cancel(&req.cancel)?;
    Ok(images)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vae_hooks_follow_the_same_attention_budget_as_the_transformer() {
        use crate::memory_strategy::ATTENTION_CHUNK_SIZE;
        use gen_core::GenerationMemory;

        for (memory, expected) in [
            (GenerationMemory::default(), candle_gen::ATTN_SCORES_BUDGET),
            (
                GenerationMemory {
                    attention_chunk_size: Some(ATTENTION_CHUNK_SIZE),
                    ..Default::default()
                },
                candle_gen::ATTN_SCORES_BUDGET,
            ),
            (
                GenerationMemory {
                    chunk_attention: true,
                    ..Default::default()
                },
                ATTENTION_CHUNK_SIZE as usize,
            ),
            (
                GenerationMemory {
                    chunk_attention: true,
                    attention_chunk_size: Some(ATTENTION_CHUNK_SIZE / 2),
                    tile_vae_decode: true,
                    ..Default::default()
                },
                ATTENTION_CHUNK_SIZE as usize / 2,
            ),
        ] {
            let hooks = VaeAttentionBudget(attention_score_budget(memory));
            assert_eq!(hooks.attention_budget(), expected);
            let budget =
                candle_gen::attention::attention_budget_from_usize(hooks.attention_budget());
            // The real-weight proof uses a 288×256 VAE canvas.
            let small = (288 * 256 / crate::config::AE_SCALE.pow(2)) as u64;
            assert_eq!(budget.query_block_rows(small, small), small);
        }

        let capped = VaeAttentionBudget(attention_score_budget(GenerationMemory {
            chunk_attention: true,
            ..Default::default()
        }));
        let budget = candle_gen::attention::attention_budget_from_usize(capped.attention_budget());
        let large = (4096 / crate::config::AE_SCALE).pow(2) as u64;
        assert_eq!(budget.query_block_rows(large, large), 256);
    }

    #[test]
    fn only_large_staged_references_use_spatial_encoding_tiles() {
        let tile_edge = crate::memory_strategy::DECODE_TILE_EDGE as usize;
        assert_eq!(reference_encode_tile_edge(288, 256, true), None);
        assert_eq!(reference_encode_tile_edge(2048, 2048, true), None);
        assert_eq!(reference_encode_tile_edge(4096, 4096, false), None);
        assert_eq!(
            reference_encode_tile_edge(4096, 4096, true),
            Some(tile_edge)
        );
        assert_eq!(
            reference_encode_tile_edge(8192, 2048, true),
            Some(tile_edge)
        );
    }

    #[test]
    fn references_pack_by_patch_row_then_column_then_channel() -> candle_gen::candle_core::Result<()>
    {
        // Two channels and two neighboring 4x4 tokens. Each pixel stores consecutive channel ids.
        let data = (0_u32..64).collect::<Vec<_>>();
        let latent = Tensor::from_vec(data, (1, 4, 8, 2), &Device::Cpu)?.permute((0, 3, 1, 2))?;
        let packed = pack_reference(&latent.contiguous()?, 4)?;
        assert_eq!(packed.dims(), &[1, 2, 32]);
        let expected: Vec<_> = (0..2)
            .flat_map(|patch_col| {
                (0..4).flat_map(move |row| {
                    let start = row * 16 + patch_col * 8;
                    start..start + 8
                })
            })
            .collect();
        assert_eq!(packed.flatten_all()?.to_vec1::<u32>()?, expected);
        Ok(())
    }
}
