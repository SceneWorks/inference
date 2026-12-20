//! Mochi 1's inverted linear-quadratic flow schedule, physical video geometry and Normalized
//! Attention Guidance declaration.
//!
//! # NAG (SW-7522)
//!
//! The AsymmDiT reads its T5 caption only through one joint attention per block: the visual tokens
//! and the caption tokens are projected per stream, then attend together. NAG carries the negative
//! caption as a second text span through the text stream (its modulation, projections, feed-forward
//! and residuals are token-wise, so the two captions never mix outside attention) and packs every
//! joint attention call as [`mochi_nag_layout`]:
//!
//! | Rows | Role |
//! |---|---|
//! | Generated video tokens | [`NagSpan::target`]: guided |
//! | Positive caption tokens | [`NagSpan::positive`]: attend the video and the positive caption |
//! | Negative caption tokens | [`NagSpan::negative`]: attend the video and the negative caption |
//!
//! Caption padding stays in the packed additive key mask (`-inf` on the padded keys of either
//! caption). The pooled caption summed into the timestep embedding is global conditioning and comes
//! from the positive caption only. Mochi's text stream has no RoPE, so no position shift is needed.
//! NAG replaces classifier-free guidance: CFG is off at `guidance == 1.0`.

use gen_core::nag::{NagLayout, NagSpan};
use gen_core::{
    render::video::{run_video_steps, VideoDenoisePhase, VideoStep},
    CancelFlag, Error, MemoryGeometry, NagCapability, NagVideoRows, NagWorkspace, Progress,
};
use std::path::Path;

pub const LATENT_CHANNELS: u32 = 12;
pub const MAX_SEQUENCE_LENGTH: usize = 256;
pub const TEXT_EMBED_DIM: usize = 4096;
pub const SIZE_MULTIPLE: u32 = 16;
pub const MOCHI_SHIFT: f32 = 1.0;
/// Diffusers `MochiPipeline` default `guidance_scale`, the route default of both providers.
pub const DEFAULT_GUIDANCE: f32 = 4.5;
/// Route default denoise steps of both providers.
pub const DEFAULT_STEPS: u32 = 64;
const DEFAULT_FRAMES: u32 = 19;

/// Choose the official BF16 VAE checkpoint before either native backend compiles or loads
/// its weight plan. The upstream directory also offers a complete FP32 checkpoint with
/// overlapping tensor names. Converted bundles with their own filenames retain their
/// existing directory-based loading path.
pub fn vae_weight_source(root: &Path) -> gen_core::WeightsSource {
    let directory = root.join("vae");
    for name in [
        "diffusion_pytorch_model.bf16.safetensors",
        "diffusion_pytorch_model.safetensors",
    ] {
        let file = directory.join(name);
        if file.is_file() {
            return gen_core::WeightsSource::File(file);
        }
    }
    gen_core::WeightsSource::Dir(directory)
}

/// AsymmDiT visual stream width (`24 heads x 128`).
const VISUAL_WIDTH: u32 = 3072;
/// AsymmDiT visual SwiGLU hidden width (`3072 * 4 * 2 / 3`).
const VISUAL_FF_WIDTH: u32 = 8192;
/// AsymmDiT caption stream width (`pooled_projection_dim`).
const CAPTION_WIDTH: u32 = 1536;

/// Extra activation geometry of NAG on the AsymmDiT: the 3072-wide visual stream with its 8192-wide
/// feed-forward, a negative caption row held as its raw T5 embedding, its mask and its 1536-wide
/// text-stream row, at most [`MAX_SEQUENCE_LENGTH`] caption tokens, f32 activations on both backends
/// and one token per 16 output pixels (8x VAE, 2x2 patch). It prices one frame of target rows;
/// [`MOCHI_NAG_VIDEO_ROWS`] multiplies them by the clip's latent frames.
pub const MOCHI_NAG_WORKSPACE: NagWorkspace = NagWorkspace {
    hidden_size: VISUAL_WIDTH,
    intermediate_size: VISUAL_FF_WIDTH,
    text_embedding_width: TEXT_EMBED_DIM as u32 + 1 + CAPTION_WIDTH,
    max_text_tokens: MAX_SEQUENCE_LENGTH as u32,
    max_edit_text_tokens: MAX_SEQUENCE_LENGTH as u32,
    activation_element_bytes: 4,
    image_patch_edge: SIZE_MULTIPLE,
};

/// The temporal row law of the AsymmDiT: the causal AsymmVAE encodes the first frame alone and then
/// six frames per latent frame, the DiT patch is one latent frame deep, and every forward carries the
/// whole clip.
pub const MOCHI_NAG_VIDEO_ROWS: NagVideoRows = NagVideoRows::new(6, 1);

/// NAG on Mochi 1, declared by the route of both providers: the request `guidance` is true
/// classifier-free guidance (route default [`DEFAULT_GUIDANCE`]), off at `1.0`.
pub const fn mochi_nag_capability() -> NagCapability {
    NagCapability::new(DEFAULT_GUIDANCE, 1.0)
        .with_workspace(MOCHI_NAG_WORKSPACE)
        .with_video_rows(MOCHI_NAG_VIDEO_ROWS)
}

/// The NAG receipt of a finished Mochi render on either backend: the controls `caps` resolves for
/// `req` and the executed denoise steps (every step runs the guided forward). `None` without an
/// active NAG.
pub fn nag_execution_report(
    caps: &gen_core::Capabilities,
    req: &gen_core::GenerationRequest,
) -> gen_core::Result<Option<gen_core::NagExecutionReport>> {
    let steps = req.steps.unwrap_or(DEFAULT_STEPS);
    Ok(caps
        .resolve_nag(req)?
        .filter(|_| steps > 0)
        .map(|config| config.execution_report(steps)))
}

/// The packed joint attention call of one AsymmDiT block under NAG: rows
/// `[video tokens, positive caption, negative caption]` are both the queries and the keys.
pub fn mochi_nag_layout(
    video_rows: usize,
    positive_text_rows: usize,
    negative_text_rows: usize,
) -> gen_core::Result<NagLayout> {
    NagLayout::joint([
        NagSpan::target(video_rows),
        NagSpan::positive(positive_text_rows),
        NagSpan::negative(negative_text_rows),
    ])
}

/// The clip length a Mochi render produces on either backend: the requested frames, else the
/// route default. Mochi never derives frames from `duration`. [`MochiVideo::new`] and
/// [`mochi_request_nag_workspace_bytes`] both read it, so admission prices the clip that runs.
pub fn resolved_frames(req: &gen_core::GenerationRequest) -> u32 {
    req.frames.unwrap_or(DEFAULT_FRAMES)
}

/// Extra live bytes an active NAG request adds on Mochi, on either backend, priced at the geometry
/// the provider renders: the request canvas (exact, since [`validate_request`] requires multiples
/// of [`SIZE_MULTIPLE`]) and the [`resolved_frames`] clip, so a request that omits `frames` prices
/// the default clip instead of being refused. `Ok(None)` without an active NAG; a request the
/// provider refuses returns that refusal.
pub fn mochi_request_nag_workspace_bytes(
    capabilities: &gen_core::Capabilities,
    req: &gen_core::GenerationRequest,
) -> gen_core::Result<Option<u64>> {
    if !capabilities
        .resolve_nag(req)?
        .is_some_and(|config| config.is_active())
    {
        return Ok(None);
    }
    validate_request(capabilities, req)?;
    gen_core::nag_request_workspace_bytes(
        capabilities,
        req,
        gen_core::NagRequestShape::of(req).with_frames(resolved_frames(req)),
    )
}

pub fn validate_request(
    caps: &gen_core::Capabilities,
    req: &gen_core::GenerationRequest,
) -> gen_core::Result<()> {
    if req.prompt.is_empty() {
        return Err(Error::Msg("mochi_1: prompt must not be empty".into()));
    }
    caps.validate_request("mochi_1", req)?;
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(Error::Msg(format!(
            "mochi_1: width/height must be divisible by {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    if let Some(frames) = req.frames {
        if frames % 6 != 1 {
            return Err(Error::Msg(format!(
                "mochi_1: num_frames must be 1 + 6·k (got {frames})"
            )));
        }
    }
    Ok(())
}

/// Compare the geometry compiled from the selected snapshot with the codec actually held by
/// the loaded provider. A warmed generator can retain older metadata from the same directory.
pub fn check_layout(
    plan: &gen_core::VideoRenderPlan,
    loaded: &gen_core::VideoPlanLayout,
) -> gen_core::Result<()> {
    if plan.layout() != loaded {
        return Err(Error::Unsupported(
            "Mochi codec geometry differs from admission".into(),
        ));
    }
    Ok(())
}

/// Candle's first temporal crop is a view, while MLX gathers the cropped frames.
#[derive(Clone, Copy)]
pub enum MochiDecoder {
    Candle,
    Mlx,
}

/// Request-owned Mochi trajectory and the actual spatial grid fed to its transformer.
pub struct MochiVideo {
    pub phase: VideoDenoisePhase<(), MochiEuler>,
    pub latent_width: u32,
    pub latent_height: u32,
    pub temporal_ratio: u32,
    pub spatial_ratio: u32,
}

impl MochiVideo {
    pub fn new(
        req: &gen_core::GenerationRequest,
        temporal_expansions: &[usize],
        spatial_expansions: &[usize],
        seed: u64,
    ) -> gen_core::Result<Self> {
        fn ratio(expansions: &[usize]) -> gen_core::Result<u32> {
            expansions.iter().try_fold(1u32, |n, &factor| {
                u32::try_from(factor)
                    .ok()
                    .filter(|&f| f > 0)
                    .and_then(|f| n.checked_mul(f))
                    .ok_or_else(|| Error::Unsupported("invalid Mochi codec expansion".into()))
            })
        }
        let temporal_ratio = ratio(temporal_expansions)?;
        let spatial_ratio = ratio(spatial_expansions)?;
        let latent_width = req.width / spatial_ratio;
        let latent_height = req.height / spatial_ratio;
        if latent_width == 0 || latent_height == 0 {
            return Err(Error::Unsupported("empty Mochi latent grid".into()));
        }
        let phase = phase(
            req.width,
            req.height,
            resolved_frames(req),
            temporal_ratio,
            req.steps.unwrap_or(DEFAULT_STEPS) as usize,
            MOCHI_SHIFT,
            seed,
        )?;
        Ok(Self {
            phase,
            latent_width,
            latent_height,
            temporal_ratio,
            spatial_ratio,
        })
    }

    /// The VAE expands every temporal node, then removes the first ratio − 1 physical frames.
    /// Its peak chunk includes those discarded frames even when the requested output is one frame.
    pub fn layout(
        &self,
        chunk_latent_frames: usize,
        decoder: MochiDecoder,
        domain: gen_core::MemoryBudgetDomain,
    ) -> gen_core::Result<gen_core::VideoPlanLayout> {
        let latent_frames = self.phase.latent_frames;
        let latent_bytes = [
            latent_frames,
            LATENT_CHANNELS,
            self.latent_height,
            self.latent_width,
            size_of::<f32>() as u32,
        ]
        .into_iter()
        .try_fold(1u64, |n, dim| n.checked_mul(u64::from(dim)))
        .ok_or_else(|| Error::Unsupported("Mochi latent byte count overflows".into()))?;
        let decoded_frames = latent_frames
            .checked_mul(self.temporal_ratio)
            .ok_or_else(|| Error::Unsupported("Mochi decoded frame count overflows".into()))?;
        let chunk = chunk_latent_frames.clamp(1, latent_frames as usize) as u32;
        let output = MemoryGeometry {
            width: self.latent_width * self.spatial_ratio,
            height: self.latent_height * self.spatial_ratio,
            frames: decoded_frames - (self.temporal_ratio - 1),
            ..self.phase.identity.geometry
        };
        let chunk_frames = chunk * self.temporal_ratio;
        let mut layout = gen_core::VideoPlanLayout::single(
            output,
            &self.phase,
            latent_bytes,
            decoded_frames,
            chunk_frames,
            vec![],
            domain,
        );
        // Both pipelines retain the two original f32 embeddings/masks and their [neg, pos]
        // concatenations. The batched DiT input is distinct from the current latent. From
        // the second step the original seeded latent is distinct from the current state too.
        let conditioning_bytes = 4 * MAX_SEQUENCE_LENGTH * (TEXT_EMBED_DIM + 1) * size_of::<f32>();
        let latent_copies = if self.phase.sigmas.len() > 2 { 3 } else { 2 };
        layout.phases[0].retained_bytes = latent_bytes
            .checked_mul(latent_copies)
            .and_then(|n| n.checked_add(conditioning_bytes as u64))
            .ok_or_else(|| Error::Unsupported("Mochi CFG byte count overflows".into()))?;
        // A returned frame has three channels. The VAE projects into f32 on both backends.
        let overflow = || Error::Unsupported("Mochi decoder byte count overflows".into());
        let rgb_frame = u64::from(output.width)
            .checked_mul(u64::from(output.height))
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(overflow)?;
        let f32_frame = rgb_frame
            .checked_mul(size_of::<f32>() as u64)
            .ok_or_else(overflow)?;
        let frames = u64::from(output.frames);
        let raw = u64::from(decoded_frames);
        let rgb = rgb_frame.checked_mul(frames).ok_or_else(overflow)?;
        let chunked = chunk < latent_frames;
        let (decoder_bytes, conversion) = match decoder {
            MochiDecoder::Candle => {
                // narrow() retains the entire first chunk, including its discarded prefix.
                // A multi-chunk cat allocates the cropped clip beside all raw chunk backings.
                let (live, returned) = if chunked {
                    (raw + frames, frames)
                } else {
                    (raw, raw)
                };
                let decoded = f32_frame.checked_mul(returned).ok_or_else(overflow)?;
                // to_uint8_frames keeps the source backing and three distinct f32 arrays
                // (the contiguous channel-last copy, half, and clipped) across round_rgb8.
                // The shared rounding calculation already includes scaled.
                let retained = rgb
                    .checked_mul(3 * size_of::<f32>() as u64)
                    .and_then(|n| n.checked_add(decoded))
                    .ok_or_else(overflow)?;
                let rounding = crate::candle_round_rgb8_live_bytes(rgb, retained)?;
                let stitched = f32_frame.checked_mul(live).ok_or_else(overflow)?;
                // render retains the f32 video and u8 frames tensor. to_vec1 creates a flat host
                // Vec that stays live as the individual Image.pixels buffers are copied.
                (
                    stitched.max(rounding),
                    gen_core::VideoOutputConversion {
                        device_bytes: decoded.checked_add(rgb).ok_or_else(overflow)?,
                        host_bytes: rgb,
                    },
                )
            }
            MochiDecoder::Mlx => {
                // take_axis gathers a new buffer while the first raw chunk is live. Later,
                // concatenate reads all evaluated cropped chunks into one distinct f32 clip.
                let kept_first = chunk_frames - (self.temporal_ratio - 1);
                let crop = u64::from(chunk_frames) + u64::from(kept_first);
                let live = if chunked { crop.max(2 * frames) } else { crop };
                // decode_to_frames releases the f32 handle before the final copy. The u8
                // frame tensor is already row-major: the reshape and host slice share its storage.
                (
                    f32_frame.checked_mul(live).ok_or_else(overflow)?,
                    gen_core::VideoOutputConversion {
                        device_bytes: rgb,
                        host_bytes: 0,
                    },
                )
            }
        };
        layout.phases[0].decoded_tensor_bytes = decoder_bytes;
        layout.output_conversion = conversion;
        Ok(layout)
    }
}

/// Genmo's linear-quadratic sigma schedule (`linear_quadratic_schedule`, `linear_steps = num_steps/2`).
///
/// Returns `num_steps` values in `[0, 1]`, descending (`sigma[0] = 1.0`). This is the **pre-inversion**
/// schedule; [`inverted_sigmas`] applies the `invert_sigmas` transform on top.
pub fn linear_quadratic_schedule(num_steps: usize, threshold_noise: f64) -> Vec<f64> {
    // With one interval the evaluation is at the initial node. The two-segment
    // formula has no linear segment here and divides by zero.
    if num_steps == 1 {
        return vec![1.0];
    }
    let n = num_steps as f64;
    let linear_steps = num_steps / 2;
    let ls = linear_steps as f64;

    // Linear segment: sigma_i = i·threshold / linear_steps for i in 0..linear_steps.
    let mut sched: Vec<f64> = (0..linear_steps)
        .map(|i| i as f64 * threshold_noise / ls)
        .collect();

    // Quadratic segment for i in linear_steps..num_steps.
    let threshold_noise_step_diff = ls - threshold_noise * n;
    let quadratic_steps = (num_steps - linear_steps) as f64;
    let quadratic_coef = threshold_noise_step_diff / (ls * quadratic_steps * quadratic_steps);
    let linear_coef = threshold_noise / ls
        - 2.0 * threshold_noise_step_diff / (quadratic_steps * quadratic_steps);
    let konst = quadratic_coef * (ls * ls);
    for i in linear_steps..num_steps {
        let i = i as f64;
        sched.push(quadratic_coef * i * i + linear_coef * i + konst);
    }

    // sigma_schedule = 1 − x.
    sched.iter().map(|x| 1.0 - x).collect()
}

/// Build in f64, shift and invert the rounded f32 nodes, then append the terminal one.
pub fn inverted_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let mut sigmas: Vec<_> = linear_quadratic_schedule(steps, 0.025)
        .into_iter()
        .map(|value| {
            let mut sigma = value as f32;
            if shift != 1.0 {
                sigma = shift * sigma / (1.0 + (shift - 1.0) * sigma);
            }
            1.0 - sigma
        })
        .collect();
    sigmas.push(1.0);
    sigmas
}

/// Native direct flow Euler. The model predicts velocity even at the first sigma of zero.
#[derive(Debug)]
pub struct MochiEuler;

impl MochiEuler {
    /// The callback predicts, integrates, and materializes its updated latent before
    /// reporting this step. Both backends use the same model coordinates and progress.
    pub fn run<E: From<Error>>(
        sigmas: &[f32],
        cancel: &CancelFlag,
        mut update: impl FnMut(VideoStep, f32) -> Result<(), E>,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<(), E> {
        run_video_steps(sigmas, cancel, |step| {
            update(step, Self::timestep(step.sigma))?;
            progress(Progress::Step {
                current: (step.index + 1) as u32,
                total: (sigmas.len() - 1) as u32,
            });
            Ok(())
        })
    }

    pub fn timestep(sigma: f32) -> f32 {
        sigma * 1000.0
    }

    /// Widen each node before subtraction as the native scheduler does. Candle consumes
    /// this f64 affine coefficient directly. MLX rounds it once for its f32 scalar.
    pub fn delta(step: VideoStep) -> f64 {
        f64::from(step.next_sigma) - f64::from(step.sigma)
    }
}

pub fn phase(
    width: u32,
    height: u32,
    frames: u32,
    temporal_ratio: u32,
    steps: usize,
    shift: f32,
    seed: u64,
) -> gen_core::Result<VideoDenoisePhase<(), MochiEuler>> {
    if frames == 0 || temporal_ratio == 0 {
        return Err(gen_core::Error::Unsupported(
            "invalid Mochi temporal geometry".into(),
        ));
    }
    Ok(VideoDenoisePhase::fixed(
        MemoryGeometry {
            width,
            height,
            batch: 1,
            frames,
            reference_count: 0,
        },
        1 + (frames - 1) / temporal_ratio,
        MochiEuler,
        inverted_sigmas(steps, shift),
        seed,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn official_vae_variant_prefers_bf16_and_keeps_converted_layouts() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("vae");
        std::fs::create_dir(&directory).unwrap();
        let bf16 = directory.join("diffusion_pytorch_model.bf16.safetensors");
        let fp32 = directory.join("diffusion_pytorch_model.safetensors");
        let converted = directory.join("model-00001-of-00002.safetensors");
        std::fs::write(&converted, b"converted shard").unwrap();
        assert_eq!(
            vae_weight_source(root.path()),
            gen_core::WeightsSource::Dir(directory.clone())
        );
        std::fs::write(&fp32, b"fp32 checkpoint").unwrap();
        assert_eq!(
            vae_weight_source(root.path()),
            gen_core::WeightsSource::File(fp32.clone())
        );
        std::fs::write(&bf16, b"bf16 checkpoint").unwrap();
        assert_eq!(
            vae_weight_source(root.path()),
            gen_core::WeightsSource::File(bf16.clone())
        );
        std::fs::remove_file(fp32).unwrap();
        assert_eq!(
            vae_weight_source(root.path()),
            gen_core::WeightsSource::File(bf16)
        );
    }

    #[test]
    fn video_layout_counts_f32_latents_and_raw_decode_before_the_first_crop() {
        let req = gen_core::GenerationRequest {
            width: 80,
            height: 48,
            frames: Some(1),
            ..Default::default()
        };
        for (frames, latent_frames, decoded_frames) in
            [(Some(1), 1, 6), (Some(7), 2, 12), (None, 4, 24)]
        {
            let req = gen_core::GenerationRequest {
                frames,
                ..req.clone()
            };
            let video = MochiVideo::new(&req, &[1, 2, 3], &[2, 2, 2], 37).unwrap();
            let layout = video
                .layout(
                    1,
                    MochiDecoder::Mlx,
                    gen_core::MemoryBudgetDomain::UnifiedMemory,
                )
                .unwrap();
            let phase = &layout.phases[0];
            assert_eq!(layout.output.frames, frames.unwrap_or(19));
            assert_eq!(layout.admission, video.phase.identity.geometry);
            assert_eq!(phase.latent_frames, latent_frames);
            assert_eq!(
                phase.latent_bytes,
                u64::from(latent_frames) * 12 * 10 * 6 * 4
            );
            assert_eq!(phase.decoded_frames, decoded_frames);
            assert_eq!(phase.decode_chunk_frames, 6);
            assert_eq!(phase.source, 0..layout.output.frames as usize);
            assert_eq!(phase.history_frames, 0);
            assert!(layout.references.is_empty());
        }
        assert!(MochiVideo::new(&req, &[0], &[8], 37).is_err());
        assert!(MochiVideo::new(&req, &[6], &[usize::MAX, 2], 37).is_err());
    }

    #[test]
    fn decoder_backings_and_output_staging_follow_the_backend_crop() {
        let frame_bytes = 80 * 48 * 3;
        for (frames, candle_live, candle_staging, mlx_live) in
            [(1, 61, 25, 7), (7, 287, 35, 14), (19, 779, 95, 38)]
        {
            let req = gen_core::GenerationRequest {
                width: 80,
                height: 48,
                frames: Some(frames),
                ..Default::default()
            };
            let video = MochiVideo::new(&req, &[1, 2, 3], &[2, 2, 2], 37).unwrap();
            let candle = video
                .layout(
                    1,
                    MochiDecoder::Candle,
                    gen_core::MemoryBudgetDomain::DeviceVram,
                )
                .unwrap();
            assert_eq!(
                candle.phases[0].decoded_tensor_bytes,
                candle_live * frame_bytes
            );
            assert_eq!(
                candle.output_conversion.device_bytes,
                candle_staging * frame_bytes
            );
            assert_eq!(
                candle.output_conversion.host_bytes,
                u64::from(frames) * frame_bytes
            );
            let mlx = video
                .layout(
                    1,
                    MochiDecoder::Mlx,
                    gen_core::MemoryBudgetDomain::UnifiedMemory,
                )
                .unwrap();
            assert_eq!(
                mlx.phases[0].decoded_tensor_bytes,
                mlx_live * frame_bytes * 4
            );
            assert_eq!(
                mlx.output_conversion.device_bytes,
                u64::from(frames) * frame_bytes
            );
            assert_eq!(mlx.output_conversion.host_bytes, 0);
        }
    }

    #[test]
    fn cfg_counts_both_prompt_backings_and_only_distinct_latents() {
        for (steps, copies) in [(1, 2), (2, 3)] {
            let req = gen_core::GenerationRequest {
                width: 80,
                height: 48,
                frames: Some(7),
                steps: Some(steps),
                ..Default::default()
            };
            let video = MochiVideo::new(&req, &[6], &[8], 4).unwrap();
            for backend in [MochiDecoder::Candle, MochiDecoder::Mlx] {
                let layout = video
                    .layout(1, backend, gen_core::MemoryBudgetDomain::UnifiedMemory)
                    .unwrap();
                let phase = &layout.phases[0];
                assert_eq!(phase.latent_bytes, 5_760);
                assert_eq!(phase.retained_bytes, 16_781_312 + copies * 5_760);
            }
        }
    }

    /// SW-7522: the shared capability is CFG-off NAG at `guidance == 1.0`, refuses PAG, bypasses at
    /// phi/alpha 0 and prices every latent frame of the clip.
    #[test]
    fn nag_capability_requires_cfg_off_and_prices_every_latent_frame() {
        use gen_core::{resolve_nag, NagConfig};
        let capability = mochi_nag_capability();
        assert_eq!(capability.default_guidance, DEFAULT_GUIDANCE);
        assert_eq!(capability.cfg_off_guidance, 1.0);
        assert!(MOCHI_NAG_WORKSPACE.is_valid());
        assert_eq!(capability.workspace, Some(MOCHI_NAG_WORKSPACE));
        assert_eq!(capability.video, Some(MOCHI_NAG_VIDEO_ROWS));
        let config = NagConfig {
            negative_prompt: "blurry, distorted".into(),
            ..Default::default()
        };
        let resolve =
            |guidance, pag| resolve_nag(Some(&capability), Some(&config), guidance, &[], pag);
        assert!(resolve(None, false).is_err(), "the route default runs CFG");
        assert!(resolve(Some(4.5), false).is_err());
        assert!(resolve(Some(1.0), false).unwrap().is_some());
        assert!(resolve(Some(1.0), true).is_err(), "NAG never runs with PAG");
        for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
            let off = NagConfig {
                phi,
                alpha,
                ..config.clone()
            };
            assert!(resolve_nag(Some(&capability), Some(&off), None, &[], false)
                .unwrap()
                .is_none());
        }
        // 848x480, 19 frames: 4 latent frames of 53 x 30 tokens.
        assert_eq!(MOCHI_NAG_VIDEO_ROWS.guided_token_frames(19), 4);
        let one_frame = MOCHI_NAG_WORKSPACE.frame_target_rows(848, 480);
        assert_eq!(one_frame, 53 * 30);
        assert_eq!(
            capability.incremental_workspace_bytes(848, 480, Some(19), 1, 256, 256, 0),
            Some(MOCHI_NAG_WORKSPACE.incremental_target_workspace_bytes(
                4 * one_frame,
                1,
                256,
                256,
                0
            ))
        );
        // A negative caption row holds at least its raw T5 row, its mask and its stream row.
        let one_row = MOCHI_NAG_WORKSPACE.incremental_workspace_bytes(64, 64, 1, 0, 1, 0)
            - MOCHI_NAG_WORKSPACE.incremental_workspace_bytes(64, 64, 1, 0, 0, 0);
        assert!(one_row >= (4096 + 1 + 1536) * 4);
    }

    /// The NAG-relevant slice of the Mochi route's capabilities (both providers declare the same).
    fn nag_capabilities() -> gen_core::Capabilities {
        gen_core::Capabilities {
            supports_negative_prompt: true,
            supports_guidance: true,
            supports_true_cfg: true,
            min_size: SIZE_MULTIPLE,
            max_size: 1280,
            max_count: 1,
            nag: Some(mochi_nag_capability()),
            ..Default::default()
        }
    }

    fn nag_request(frames: Option<u32>, phi: f32, alpha: f32) -> gen_core::GenerationRequest {
        gen_core::GenerationRequest {
            prompt: "a fox in the snow".into(),
            width: 848,
            height: 480,
            frames,
            count: 1,
            guidance: Some(1.0),
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry, distorted".into(),
                    phi,
                    alpha,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Codex review: a Mochi NAG request without `frames` renders the default clip, so it is
    /// priced at that clip instead of being refused by the shared video-route guard.
    #[test]
    fn nag_workspace_prices_the_default_clip_when_frames_are_omitted() {
        let caps = nag_capabilities();
        let omitted = mochi_request_nag_workspace_bytes(&caps, &nag_request(None, 4.0, 0.25))
            .expect("an omitted clip length prices the default clip")
            .expect("active NAG is priced");
        let explicit = mochi_request_nag_workspace_bytes(&caps, &nag_request(Some(19), 4.0, 0.25))
            .unwrap()
            .unwrap();
        assert_eq!(resolved_frames(&nag_request(None, 4.0, 0.25)), 19);
        assert_eq!(omitted, explicit);
        // The same law the capability declares: 848x480, 19 frames, no references, both captions
        // at the 256-token cap.
        assert_eq!(
            Some(explicit),
            mochi_nag_capability().incremental_workspace_bytes(848, 480, Some(19), 1, 256, 256, 0)
        );
    }

    #[test]
    fn nag_workspace_grows_with_the_clip_and_ignores_duration() {
        let caps = nag_capabilities();
        let price = |req: &gen_core::GenerationRequest| {
            mochi_request_nag_workspace_bytes(&caps, req)
                .unwrap()
                .unwrap()
        };
        let base = nag_request(Some(19), 4.0, 0.25);
        assert!(price(&nag_request(Some(25), 4.0, 0.25)) > price(&base));
        // Mochi never derives its clip from `duration`: an omitted clip stays the default.
        for frames in [None, Some(19)] {
            let timed = gen_core::GenerationRequest {
                duration: Some(10.0),
                fps: Some(30),
                ..nag_request(frames, 4.0, 0.25)
            };
            assert_eq!(price(&timed), price(&base));
        }
    }

    #[test]
    fn nag_workspace_returns_the_provider_refusal_and_none_when_inactive() {
        let caps = nag_capabilities();
        let refused = mochi_request_nag_workspace_bytes(&caps, &nag_request(Some(20), 4.0, 0.25))
            .expect_err("20 frames is not 1 + 6k");
        assert!(
            refused.to_string().contains("num_frames must be 1 + 6"),
            "{refused}"
        );
        // Inactive NAG costs nothing and short-circuits before the provider's own validation.
        for (frames, phi, alpha) in [(None, 0.0, 0.25), (None, 4.0, 0.0), (Some(20), 0.0, 0.25)] {
            assert_eq!(
                mochi_request_nag_workspace_bytes(&caps, &nag_request(frames, phi, alpha)).unwrap(),
                None
            );
        }
        let mut absent = nag_request(None, 4.0, 0.25);
        absent.features.nag = None;
        assert_eq!(
            mochi_request_nag_workspace_bytes(&caps, &absent).unwrap(),
            None
        );
    }

    /// SW-7522: only the video rows are guided; each caption attends the video and only itself.
    #[test]
    fn nag_layout_guides_only_video_rows() {
        use gen_core::nag::{NagBranch, NagOutput};
        let layout = mochi_nag_layout(12, 5, 3).unwrap();
        assert_eq!((layout.query_rows(), layout.key_rows()), (20, 20));
        assert_eq!(layout.target_rows(), 12);
        assert_eq!(layout.query_ranges(NagBranch::Positive), vec![0..17]);
        assert_eq!(
            layout.query_ranges(NagBranch::Negative),
            vec![0..12, 17..20]
        );
        assert_eq!(layout.key_ranges(NagBranch::Positive), vec![0..17]);
        assert_eq!(layout.key_ranges(NagBranch::Negative), vec![0..12, 17..20]);
        assert_eq!(
            layout.outputs(),
            vec![
                (NagOutput::Guided, 0..12),
                (NagOutput::Positive, 12..17),
                (NagOutput::Negative, 17..20),
            ]
        );
        assert!(mochi_nag_layout(0, 5, 3).is_err(), "nothing to guide");
        assert!(mochi_nag_layout(12, 5, 0).is_err(), "no negative caption");
    }

    #[derive(Debug, PartialEq)]
    enum Event {
        Update(usize, u32, u32, u32, u32),
        Progress(u32, u32),
    }

    #[test]
    fn inverted_flow_zero_step_and_post_update_progress_match_native_trace() {
        let phase = phase(64, 48, 19, 6, 2, 1.0, 37).unwrap();
        assert_eq!(phase.identity.geometry.frames, 19);
        assert_eq!(phase.latent_frames, 4);
        assert_eq!(phase.seed, 37);
        let expected = [
            Event::Update(0, 0, 0x3ccc_ccc0, 0, 0x3f8c_cccc),
            Event::Progress(1, 2),
            Event::Update(1, 0x3ccc_ccc0, 0x3f80_0000, 0x41c7_fff4, 0xbf59_999c),
            Event::Progress(2, 2),
        ];
        for cancel_after_first in [false, true] {
            let cancel = CancelFlag::new();
            let mut x = 1.0f32;
            let events = RefCell::new(Vec::new());
            let result = MochiEuler::run(
                &phase.sigmas,
                &cancel,
                |step, t| {
                    let velocity = [4.0, -2.0][step.index];
                    x += velocity * MochiEuler::delta(step) as f32;
                    events.borrow_mut().push(Event::Update(
                        step.index,
                        step.sigma.to_bits(),
                        step.next_sigma.to_bits(),
                        t.to_bits(),
                        x.to_bits(),
                    ));
                    Ok::<_, Error>(())
                },
                &mut |progress| {
                    let Progress::Step { current, total } = progress else {
                        panic!("unexpected progress")
                    };
                    events.borrow_mut().push(Event::Progress(current, total));
                    if cancel_after_first && current == 1 {
                        cancel.cancel();
                    }
                },
            );
            if cancel_after_first {
                assert!(matches!(result, Err(Error::Canceled)));
                assert_eq!(events.into_inner(), expected[..2]);
            } else {
                result.unwrap();
                assert_eq!(events.into_inner(), expected);
            }
        }
    }

    #[test]
    fn single_step_runs_one_full_velocity_update_at_model_time_zero() {
        let phase = phase(64, 48, 7, 6, 1, 1.0, 0).unwrap();
        phase.validate().unwrap();
        assert_eq!(phase.sigmas, [0.0, 1.0]);
        let mut latent = 1.0f32;
        let mut progress = Vec::new();
        MochiEuler::run(
            &phase.sigmas,
            &CancelFlag::new(),
            |step, t| {
                assert_eq!((step.index, t), (0, 0.0));
                latent += 4.5 * MochiEuler::delta(step) as f32;
                Ok::<_, Error>(())
            },
            &mut |p| match p {
                Progress::Step { current, total } => progress.push((current, total)),
                _ => panic!("unexpected progress"),
            },
        )
        .unwrap();
        assert_eq!(latent, 5.5);
        assert_eq!(progress, [(1, 1)]);
    }

    #[test]
    fn shifted_odd_length_schedule_preserves_f32_nodes() {
        let sigmas = inverted_sigmas(5, 1.5);
        assert_eq!(
            sigmas.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            [
                0,
                0x3c09_1a80,
                0x3c89_ae00,
                0x3dcb_0238,
                0x3ebc_a1ac,
                0x3f80_0000
            ],
        );
    }
}
