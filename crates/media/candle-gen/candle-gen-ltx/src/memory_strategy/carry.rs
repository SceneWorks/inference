//! Request-level CUDA/host sizing for LTX-2.3 continuation on the ordinary two-stage pipeline.

use std::path::Path;

use candle_gen::candle_core::Device;
use candle_gen::gen_core::ltx_continuity::LtxCarryGeometry;
use candle_gen::gen_core::{self, AdapterSpec, Error, GenerationRequest, MemoryBudget, Result};
use gen_core_ltx::ltx_continuity::LtxCarryPlan;
use gen_core_ltx::{
    LtxConditioningProfile, LtxModelFamily, LtxRenderPlan, LtxRenderPlanInput, LtxVariant,
    MemoryBudgetDomainKey,
};

use crate::{config, memory_strategy_2_5::TransformerExecution, tier, Pipeline};

pub(crate) const MODE: &str = "ltx23_continuity";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CarryDemand {
    pub(crate) device_peak: u64,
    pub(crate) host_peak: u64,
    pub(crate) device_increment: u64,
}

impl CarryDemand {
    pub(crate) fn check(
        self,
        host_available: u64,
        device_budget: MemoryBudget,
        ordinary_peak: u64,
    ) -> Result<u64> {
        let peak = self
            .device_peak
            .max(ordinary_peak.saturating_add(self.device_increment));
        if self.host_peak > host_available {
            return Err(Error::Unsupported(format!(
                "{}: continuity requires an estimated {} host bytes, with {} available",
                config::MODEL_ID,
                self.host_peak,
                host_available
            )));
        }
        if !device_budget.fits(peak) {
            return Err(Error::Unsupported(format!(
                "{}: continuity requires an estimated {} device bytes, with {} available",
                config::MODEL_ID,
                peak,
                device_budget.effective_bytes()
            )));
        }
        Ok(peak)
    }
}

fn asset_bytes(path: &Path) -> Result<u64> {
    Ok(std::fs::metadata(path)?.len())
}

fn weights_bytes(files: impl IntoIterator<Item = std::path::PathBuf>) -> Result<u64> {
    files.into_iter().try_fold(0u64, |total, path| {
        Ok(total.saturating_add(asset_bytes(&path)?))
    })
}

fn host_available() -> Result<u64> {
    gen_core::core_llm::available_host_memory_bytes().ok_or_else(|| {
        Error::Unsupported("ltx: continuity could not read live host memory availability".into())
    })
}

pub(crate) fn check_admitted(
    demand: CarryDemand,
    budget: MemoryBudget,
    ordinary_peak: u64,
) -> Result<u64> {
    demand.check(host_available()?, budget, ordinary_peak)
}

pub(crate) fn check_live(demand: CarryDemand, device: &Device) -> Result<()> {
    let host = host_available()?;
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        let cuda = device
            .as_cuda_device()
            .map_err(candle_gen::CandleError::from)?;
        cuda.cuda_stream()
            .context()
            .bind_to_thread()
            .map_err(|error| Error::Msg(error.to_string()))?;
        let (free, total) = candle_gen::cuda_mempool::mem_info().ok_or_else(|| {
            Error::Unsupported(
                "ltx: continuity could not read live CUDA memory availability".into(),
            )
        })?;
        demand.check(
            host,
            MemoryBudget {
                total_bytes: total,
                committed_bytes: total.saturating_sub(free),
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            0,
        )?;
        return Ok(());
    }
    let _ = device;
    // CPU and Metal share the host budget for these allocations.
    demand.check(
        host,
        MemoryBudget {
            total_bytes: host.saturating_sub(demand.host_peak),
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        0,
    )?;
    Ok(())
}

#[derive(Default)]
struct Assets {
    text: u64,
    denoiser: u64,
    spatial_upsampler: u64,
    video_encoder: u64,
    video_decoder: u64,
    audio_codecs: u64,
    packed: bool,
}

fn streamed_dit_bytes(path: &Path, full_bytes: u64, window: Option<u32>) -> Result<u64> {
    let Some(window) = window else {
        return Ok(full_bytes);
    };
    let mut blocks = [0u64; 48];
    let mut other = 0u64;
    for tensor in gen_core::safetensors_path_tensor_headers(path)? {
        let block = tensor
            .name
            .strip_prefix("model.diffusion_model.")
            .unwrap_or(&tensor.name)
            .strip_prefix("transformer_blocks.")
            .and_then(|name| name.split_once('.'))
            .and_then(|(index, _)| index.parse::<usize>().ok())
            .and_then(|index| blocks.get_mut(index));
        match block {
            Some(bytes) => *bytes = bytes.saturating_add(tensor.data_bytes),
            None => other = other.saturating_add(tensor.data_bytes),
        }
    }
    let window = (window as usize).clamp(1, blocks.len());
    let largest = blocks
        .windows(window)
        .map(|span| span.iter().sum::<u64>())
        .max()
        .unwrap_or(0);
    Ok(other.saturating_add(largest))
}

fn phase_assets(
    pipe: &Pipeline,
    conditioned: bool,
    audio: bool,
    execution: TransformerExecution,
) -> Result<Assets> {
    let tier = tier::TierPaths::detect(&pipe.root, pipe.gemma_override.as_deref());
    if let Some(paths) = tier {
        let get = |name: &str| asset_bytes(&paths.tier_dir.join(name));
        let dit_path = paths.tier_dir.join("transformer.safetensors");
        let upsampler = if pipe.upsampler_override.is_some() {
            pipe.upsampler_file()?
        } else {
            paths.upsampler_file()?
        };
        let audio_codecs = if audio {
            let (audio, vocoder) = paths.audio_files()?;
            asset_bytes(&audio)?
                .saturating_add(asset_bytes(&vocoder)?)
                .saturating_mul(2)
        } else {
            0
        };
        return Ok(Assets {
            text: weights_bytes(Pipeline::safetensors_in(&paths.gemma_dir)?)?
                .saturating_add(get("connector.safetensors")?),
            denoiser: streamed_dit_bytes(
                &dit_path,
                asset_bytes(&dit_path)?,
                execution.transformer_window_size,
            )?,
            spatial_upsampler: asset_bytes(&upsampler)?.saturating_mul(2),
            video_encoder: if conditioned {
                get("vae_encoder.safetensors")?.saturating_mul(2)
            } else {
                0
            },
            video_decoder: get("vae_decoder.safetensors")?.saturating_mul(2),
            audio_codecs,
            packed: true,
        });
    }

    let checkpoint = pipe.ltx_checkpoint()?;
    let mut assets = Assets {
        text: weights_bytes(Pipeline::safetensors_in(&pipe.gemma_dir()?)?)?,
        spatial_upsampler: asset_bytes(&pipe.upsampler_file()?)?.saturating_mul(2),
        ..Default::default()
    };
    let mut blocks = [0u64; 48];
    for tensor in gen_core::safetensors_path_tensor_headers(&checkpoint)? {
        let name = tensor.name.as_str();
        let bytes = tensor.data_bytes;
        let (phase, bytes) = if name.starts_with("audio_vae.") || name.starts_with("vocoder.") {
            if !audio {
                continue;
            }
            (&mut assets.audio_codecs, bytes.saturating_mul(2))
        } else if name.starts_with("vae.encoder.") {
            if !conditioned {
                continue;
            }
            (&mut assets.video_encoder, bytes.saturating_mul(2))
        } else if name.starts_with("vae.") {
            (&mut assets.video_decoder, bytes.saturating_mul(2))
        } else if name.contains("embeddings_connector.")
            || name.contains("text_embedding_projection.")
        {
            (&mut assets.text, bytes)
        } else {
            let block = execution
                .transformer_window_size
                .and_then(|_| {
                    name.strip_prefix("model.diffusion_model.transformer_blocks.")?
                        .split_once('.')?
                        .0
                        .parse::<usize>()
                        .ok()
                })
                .and_then(|index| blocks.get_mut(index));
            (block.unwrap_or(&mut assets.denoiser), bytes)
        };
        *phase = phase.saturating_add(bytes);
    }
    if let Some(window) = execution.transformer_window_size {
        let window = (window as usize).clamp(1, blocks.len());
        let largest = blocks
            .windows(window)
            .map(|span| span.iter().sum::<u64>())
            .max()
            .unwrap_or(0);
        assets.denoiser = assets.denoiser.saturating_add(largest);
    }
    Ok(assets)
}

pub(crate) fn price(
    pipe: &Pipeline,
    req: &GenerationRequest,
    carry: &LtxCarryPlan,
    execution: TransformerExecution,
    staged: bool,
    decode_cap: Option<(u32, u32)>,
    adapters: &[AdapterSpec],
) -> Result<CarryDemand> {
    let allowance = carry.memory()?;
    let audio_samples = carry
        .audio_enabled()
        .then(|| carry.output_audio_samples(48_000))
        .transpose()?;
    price_phases(
        pipe,
        req,
        PhaseGeometry {
            geometry: carry.geometry(),
            audio_samples,
            extra_host_bytes: allowance.host_bytes,
            extra_device_bytes: allowance.device_bytes,
            host_output_in_extra: false,
        },
        execution,
        staged,
        decode_cap,
        adapters,
    )
}

pub(crate) struct PhaseGeometry {
    pub(crate) geometry: LtxCarryGeometry,
    pub(crate) audio_samples: Option<u64>,
    pub(crate) extra_host_bytes: u64,
    pub(crate) extra_device_bytes: u64,
    pub(crate) host_output_in_extra: bool,
}

pub(crate) fn price_phases(
    pipe: &Pipeline,
    req: &GenerationRequest,
    phase: PhaseGeometry,
    execution: TransformerExecution,
    staged: bool,
    decode_cap: Option<(u32, u32)>,
    adapters: &[AdapterSpec],
) -> Result<CarryDemand> {
    let g = phase.geometry;
    let assets = phase_assets(
        pipe,
        !req.conditioning.is_empty(),
        phase.audio_samples.is_some(),
        execution,
    )?;
    let mut baseline = LtxRenderPlanInput::from_generation_request(
        LtxModelFamily::Ltx23,
        LtxVariant::Distilled,
        MemoryBudgetDomainKey::DeviceVram,
        req,
        g.frames as u32,
        g.fps as f32,
        false,
    );
    let adapters =
        weights_bytes(adapters.iter().map(|adapter| adapter.path.clone()))?.saturating_mul(2);
    // The spatial upsampler is loaded beside the denoiser and stays resident during
    // both native steps and the learned transition. Charge its weights once throughout.
    baseline.footprint.av_dit_trunk_bytes = assets
        .denoiser
        .saturating_add(assets.spatial_upsampler)
        .saturating_add(adapters);
    baseline.footprint.spatial_upsampler_weights_bytes = 0;
    let mut max_guide_frames = 0u64;
    if let LtxConditioningProfile::InContextClips { clip_tokens, .. } = &mut baseline.conditioning {
        let clips = req.video_clips();
        let rows = clips
            .iter()
            .map(|clip| clip.frames.len())
            .chain(req.control_clip().map(|clip| clip.frames.len()))
            .map(|frames| {
                max_guide_frames = max_guide_frames.max(frames as u64);
                (frames - 1) / config::TEMPORAL_SCALE + 1
            })
            .sum::<usize>();
        *clip_tokens = rows * (g.width as usize / 64) * (g.height as usize / 64);
    }
    let render = LtxRenderPlan::build(baseline)?;
    let ordinary = render.memory;
    // LtxRenderPlan prices the ordinary joint denoiser. The extra live branch
    // workspace belongs to that phase, even for direct callers without an
    // externally priced memory execution.
    let nag_workspace = if req.active_nag().is_some() {
        crate::ltx_nag_workspace_bytes(
            &crate::descriptor().capabilities,
            LtxModelFamily::Ltx23,
            crate::dev_sampler::TransformerVariant::Distilled,
            false,
            req,
        )?
        .unwrap_or(0)
    } else {
        0
    };
    let pixels = u64::from(g.width) * u64::from(g.height);
    let rgb = pixels * g.frames as u64 * 3;
    let audio_samples = phase.audio_samples.unwrap_or(0);
    // Existing stereo BigVGAN decode retains whole causal waveforms and residual work
    // buffers. Bound the latter conservatively at 128 FP32 values per output sample/channel.
    let audio_work = audio_samples.saturating_mul(128 * 4 * 2);
    let decode =
        crate::vae::auto_tiling_budgeted_ltx(g.height as i32, g.width as i32, g.frames as i32)
            .map_err(candle_gen::CandleError::from)?;
    let edge = decode_cap
        .map(|(edge, _)| edge)
        .or_else(|| decode.as_ref()?.spatial.map(|tile| tile.tile_px as u32))
        .unwrap_or(g.width.max(g.height));
    let tile_frames = decode
        .as_ref()
        .and_then(|tile| tile.temporal)
        .map_or(g.frames as u32, |tile| tile.tile_frames as u32);
    let video_work = crate::vae::conservative_video_decode_memory_profile(
        g.width.min(edge),
        g.height.min(edge),
        tile_frames.min(g.frames as u32),
    )
    .ok_or_else(|| Error::Unsupported("ltx: invalid continuity decode working set".into()))?
    .working_set_bytes();
    // LTX's text encoder retains hidden states for feature aggregation. Image/clip
    // encoding is after those states have been dropped, with the staged TE released.
    let text_work = 2 * u64::from(config::TEXT_MAX_LENGTH as u32) * 3840 * 50 * 2;
    let encoder_work = pixels
        .saturating_mul(max_guide_frames.max(1))
        .saturating_mul(3 * 4);
    let conditioning = assets
        .text
        .saturating_add(text_work)
        .max(assets.video_encoder.saturating_add(encoder_work));
    let decoded_work = rgb
        .saturating_mul(4)
        .saturating_add(video_work.max(audio_work));
    let decode = assets
        .video_decoder
        .saturating_add(assets.audio_codecs)
        .saturating_add(decoded_work);
    let denoise = ordinary
        .primary_request_peak_bytes
        .saturating_add(nag_workspace)
        .saturating_add(phase.extra_device_bytes)
        .saturating_add(2 * config::LATENT_CHANNELS as u64 * 4);
    let device_peak = if staged {
        conditioning.max(denoise).max(decode)
    } else {
        // At resident decode all ordinary weights are retained, including Gemma and
        // both VAE halves when requested. Only scratch areas are phase-disjoint.
        assets
            .text
            .saturating_add(assets.video_encoder)
            .saturating_add(denoise)
            .saturating_add(assets.video_decoder)
            .saturating_add(assets.audio_codecs)
            .saturating_add(text_work.max(encoder_work).max(decoded_work))
    };
    let host_output = if phase.host_output_in_extra {
        0
    } else {
        rgb.saturating_add(audio_samples.saturating_mul(2 * 4))
    };
    let host_peak = ordinary
        .host_ram_peak_bytes
        .saturating_add(phase.extra_host_bytes)
        .saturating_add(host_output)
        .saturating_add(adapters);
    Ok(CarryDemand {
        device_peak,
        host_peak,
        // The caller's ordinary peak already includes NAG. Add only carry and
        // the soundtrack chain absent from the existing packed calibrated route.
        device_increment: phase.extra_device_bytes.saturating_add(if assets.packed {
            assets.audio_codecs.saturating_add(audio_work)
        } else {
            0
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget(available: u64) -> MemoryBudget {
        MemoryBudget {
            total_bytes: available + 30,
            committed_bytes: 20,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 10,
        }
    }

    #[test]
    fn native_carry_requires_headroom_above_an_admitted_ordinary_peak() {
        let demand = CarryDemand {
            device_peak: 94,
            host_peak: 20,
            device_increment: 7,
        };
        assert_eq!(demand.check(20, budget(100), 93).unwrap(), 100);
        assert!(demand.check(20, budget(99), 93).is_err());
        assert!(demand.check(19, budget(100), 93).is_err());
        assert_eq!(demand.check(20, budget(94), 0).unwrap(), 94);
        assert!(demand.check(20, budget(93), 0).is_err());
    }

    fn packed_phase_fixture() -> (tempfile::TempDir, Pipeline) {
        let root = tempfile::tempdir().unwrap();
        let tier = root.path().join("q4");
        let gemma = root.path().join("gemma");
        std::fs::create_dir(&tier).unwrap();
        std::fs::create_dir(&gemma).unwrap();
        std::fs::write(gemma.join("model.safetensors"), [0; 16]).unwrap();
        std::fs::write(tier.join("quantize_config.json"), b"{}").unwrap();
        for (name, bytes) in [
            ("transformer.safetensors", 128),
            ("connector.safetensors", 32),
            ("vae_encoder.safetensors", 16),
            ("vae_decoder.safetensors", 24),
            ("audio_vae.safetensors", 32),
            ("vocoder.safetensors", 64),
            ("upsampler.safetensors", 16),
        ] {
            std::fs::File::create(tier.join(name))
                .unwrap()
                .set_len(bytes)
                .unwrap();
        }
        let pipe = Pipeline::load(&tier, &Device::Cpu, Some(gemma), None);
        (root, pipe)
    }

    #[test]
    fn packed_soundtrack_codecs_are_priced_only_for_audible_carry() {
        let (_root, pipe) = packed_phase_fixture();
        let muted = phase_assets(&pipe, false, false, TransformerExecution::default()).unwrap();
        let audible = phase_assets(&pipe, true, true, TransformerExecution::default()).unwrap();
        assert_eq!(muted.audio_codecs, 0);
        assert_eq!(audible.audio_codecs, 2 * (32 + 64));
        assert_eq!(
            (audible.text, audible.denoiser, audible.video_decoder),
            (48, 128, 48)
        );
        assert_eq!(audible.video_encoder, 32);
        assert_eq!(muted.video_encoder, 0);
    }

    #[test]
    fn carry_native_peak_prices_active_nag_without_charging_ordinary_admission_twice() {
        use gen_core::ltx_continuity::{LtxCarryCapture, LtxCarrySink, LtxContinuity};

        let (_root, pipe) = packed_phase_fixture();
        let geometry = LtxCarryGeometry {
            width: 384,
            height: 256,
            frames: 65,
            fps: 24,
        };
        let mut request = GenerationRequest {
            prompt: "A boat at dawn".into(),
            width: geometry.width,
            height: geometry.height,
            frames: Some(geometry.frames as u32),
            fps: Some(geometry.fps),
            ..Default::default()
        };
        request.extensions.ltx_mut().continuity = Some(LtxContinuity {
            capture: Some(LtxCarryCapture {
                tail_frames: 17,
                head_frames: None,
                sink: LtxCarrySink::new(|_| panic!("admission cannot publish")),
            }),
            ..Default::default()
        });
        let estimate = |request: &GenerationRequest, staged: bool| {
            let plan = LtxCarryPlan::build(
                request,
                LtxModelFamily::Ltx23,
                LtxVariant::Distilled,
                geometry,
            )
            .unwrap()
            .unwrap();
            price(
                &pipe,
                request,
                &plan,
                TransformerExecution::default(),
                staged,
                None,
                &[],
            )
            .unwrap()
        };

        let mut off = request.clone();
        off.features.nag = Some(gen_core::NagConfig {
            negative_prompt: "blur".into(),
            phi: 0.0,
            tau: 2.5,
            alpha: 0.25,
        });
        let mut guided = off.clone();
        guided.features.nag.as_mut().unwrap().phi = 4.0;
        let nag = crate::ltx_nag_workspace_bytes(
            &crate::descriptor().capabilities,
            LtxModelFamily::Ltx23,
            crate::dev_sampler::TransformerVariant::Distilled,
            false,
            &guided,
        )
        .unwrap()
        .expect("active NAG has a workspace");
        assert!(nag > 0);

        for staged in [false, true] {
            let before = estimate(&request, staged);
            assert_eq!(estimate(&off, staged), before);
            let active = estimate(&guided, staged);
            assert_eq!(active.host_peak, before.host_peak);
            assert_eq!(active.device_increment, before.device_increment);
            if staged {
                // A disjoint text or decode phase may still dominate the live peak.
                assert!(
                    (before.device_peak..=before.device_peak + nag).contains(&active.device_peak)
                );
            } else {
                assert_eq!(active.device_peak, before.device_peak + nag);
                assert!(before
                    .check(u64::MAX, budget(before.device_peak), 0)
                    .is_ok());
                assert!(active
                    .check(u64::MAX, budget(before.device_peak), 0)
                    .is_err());

                // An ordinary admission that already includes NAG pays the carry
                // increment exactly once, even when its estimate is the higher bound.
                let caller_peak = before.device_peak - before.device_increment + nag + 1;
                let exact = caller_peak + active.device_increment;
                assert_eq!(
                    active.check(u64::MAX, budget(exact), caller_peak).unwrap(),
                    exact
                );
                assert!(active
                    .check(u64::MAX, budget(exact - 1), caller_peak)
                    .is_err());
            }
        }
    }
}
