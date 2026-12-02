//! Bernini Candle request-scoped memory contract.
//!
//! The CUDA provider has a real tiled Wan z16 VAE decode seam, so Resident and
//! BoundedDecode are declared. Older unconditional phase staging is not a
//! request-selected StagedResidency lever, so that rung remains Missing. Bernini has no Candle
//! deferred transformer loader or attention-chunking seam; those rungs remain
//! Missing rather than inheriting the MLX claims. Production calibration is
//! intentionally absent until the Windows/CUDA real-weight campaign exists.

use candle_gen::candle_core::Device;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use candle_gen::gen_core::weightsmeta::{Dtype, SafetensorsTensorHeader};
use candle_gen::gen_core::{
    self, Conditioning, GenerationRequest, LoadShape, LoadSpec, MemoryAssetFacts,
    MemoryCalibrationIdentity, MemoryComponentKind, MemoryComponentResidency,
    MemoryContractSurfaceSelector, MemoryContractSurfaceTier, MemoryFormulaVariable,
    MemoryNumericTier, MemoryProviderContract, MemoryRequestScope, MemoryResidentComponent,
    MemoryRunContext, MemorySafetyDecision, MemoryStrategy, MemoryStrategySupport, OffloadPolicy,
    ResidentRequestMemory, RouteAttentionMemorySpec, RouteBlockStackMemorySpec,
    RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule,
    RouteCudaCapabilityMode, RouteCudaWindowMaterialization, RouteFormulaEnvelopeMode,
    RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, WeightsSource,
};
use candle_gen::gen_core::{MemoryBehaviorFixture, MemoryBehaviorRoute, MemoryMode};
use candle_gen::{CandleError, Result as CandleResult};

use crate::config::Defaults;
use candle_gen_wan::config::{DEFAULT_FRAMES_14B, MAX_AREA_14B, SIZE_MULTIPLE_14B};
use sha2::{Digest, Sha256};

pub const DECODE_OVERLAP: u32 = 64;
// Keep the provider's bounded-decode domain in lockstep with the merged Wan z16 implementation.
pub const DECODE_TILE_EDGES: &[u32] = &[512, 448, 384, 320, 256, 192];
const PACK_GROUP_SIZE: usize = 64;
const STATIC_CALIBRATION: &str = "bernini-candle-registry-rv2v-v2";
pub const ADVERTISED_GEOMETRIES: &[(u32, u32)] =
    &[(848, 480), (480, 848), (1280, 720), (720, 1280)];
const ADVERTISED_STILL_GEOMETRIES: &[(u32, u32)] = &[
    (512, 512),
    (768, 768),
    (1024, 1024),
    (1280, 720),
    (720, 1280),
];
/// Content-independent memory-evidence identity and request-only byte-seal domains.
pub const R2V_REFERENCE_RECEIPT_DOMAIN: &str = "bernini-r2v-references-v2";
pub const R2V_REFERENCE_SEAL_DOMAIN: &str = "bernini-r2v-request-seal-v1";
pub const MV2V_RECEIPT_DOMAIN: &str = "bernini-mv2v-clips-v1";
pub const MV2V_SEAL_DOMAIN: &str = "bernini-mv2v-request-seal-v1";
pub const ADS2V_RECEIPT_DOMAIN: &str = "bernini-ads2v-sources-v1";
pub const ADS2V_SEAL_DOMAIN: &str = "bernini-ads2v-request-seal-v1";
pub const ADAPTER_RECEIPT_AXIS_DOMAIN: &str = "bernini-adapter-receipt-v1";

fn is_reference_receipt_axis(axis: &str) -> bool {
    axis.strip_prefix(R2V_REFERENCE_RECEIPT_DOMAIN)
        .is_some_and(|suffix| suffix.starts_with(":backend-candle:source-preprocess-"))
}

fn is_mv2v_receipt_axis(axis: &str) -> bool {
    axis.strip_prefix(MV2V_RECEIPT_DOMAIN)
        .is_some_and(|suffix| suffix.starts_with(":backend-candle:source-preprocess-"))
}

fn is_ads2v_receipt_axis(axis: &str) -> bool {
    axis.strip_prefix(ADS2V_RECEIPT_DOMAIN)
        .is_some_and(|suffix| suffix.starts_with(":backend-candle:source-preprocess-"))
}

fn reference_receipt_has_video(axis: &str) -> bool {
    axis.split_once(':')
        .is_some_and(|(_, suffix)| suffix.contains(":video-1:"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SourcePreprocess {
    RendererOutput,
    FullVae,
}

fn source_preprocess(provider_id: &str) -> gen_core::Result<SourcePreprocess> {
    match provider_id {
        crate::pipeline::MODEL_ID => Ok(SourcePreprocess::RendererOutput),
        crate::bernini::MODEL_ID => Ok(SourcePreprocess::FullVae),
        _ => Err(gen_core::Error::Unsupported(format!(
            "unknown Bernini provider {provider_id}"
        ))),
    }
}

fn source_preprocess_axis(provider_id: &str) -> gen_core::Result<&'static str> {
    match source_preprocess(provider_id)? {
        SourcePreprocess::RendererOutput => Ok("source-preprocess-renderer-output-v1"),
        SourcePreprocess::FullVae => Ok("source-preprocess-full-vae624-v1"),
    }
}

fn round_half_even(value: f64) -> i64 {
    let floor = value.floor();
    let fraction = value - floor;
    if fraction < 0.5 {
        floor as i64
    } else if fraction > 0.5 || (floor as i64) % 2 != 0 {
        floor as i64 + 1
    } else {
        floor as i64
    }
}

fn source_vae_dims(provider_id: &str, width: u32, height: u32) -> gen_core::Result<(u32, u32)> {
    if source_preprocess(provider_id)? == SourcePreprocess::RendererOutput {
        return Ok((width, height));
    }
    let (width, height) = (f64::from(width), f64::from(height));
    let mut scale = (624.0 / width.max(height))
        .min(1.0)
        .max(1.0 / width.min(height));
    let divisible =
        |value: f64| 16_i64.max(round_half_even(round_half_even(value) as f64 / 16.0) * 16);
    let mut effective = (divisible(width * scale), divisible(height * scale));
    if effective.0.max(effective.1) > 624 {
        scale = 624.0 / effective.0.max(effective.1) as f64;
        effective = (
            divisible(effective.0 as f64 * scale),
            divisible(effective.1 as f64 * scale),
        );
    }
    Ok((effective.0 as u32, effective.1 as u32))
}

fn image_source_vae_dims(
    provider_id: &str,
    output_width: u32,
    output_height: u32,
    image_width: u32,
    image_height: u32,
) -> gen_core::Result<(u32, u32)> {
    match source_preprocess(provider_id)? {
        SourcePreprocess::RendererOutput => {
            source_vae_dims(provider_id, output_width, output_height)
        }
        SourcePreprocess::FullVae => source_vae_dims(provider_id, image_width, image_height),
    }
}

fn rv2v_receipt_matches_context(provider_id: &str, axis: &str, context: &MemoryRunContext) -> bool {
    let Ok((vae_width, vae_height)) =
        source_vae_dims(provider_id, context.geometry.width, context.geometry.height)
    else {
        return false;
    };
    let Ok(video_tokens) =
        packed_source_tokens(context.geometry.frames as usize, vae_width, vae_height)
    else {
        return false;
    };
    let latent_frames = (context.geometry.frames - 1)
        / u32::try_from(crate::VAE_TILING.temporal_scale).unwrap_or(u32::MAX)
        + 1;
    let video_marker = format!(
        "video-1:frames-{};native-{}x{};vae-{}x{}x{};tokens-{video_tokens}",
        context.geometry.frames,
        context.geometry.width,
        context.geometry.height,
        latent_frames,
        vae_width / 8,
        vae_height / 8,
    );
    let Some((declared_total, token_surface)) = axis
        .split_once(":packed-source-tokens-")
        .and_then(|(_, suffix)| suffix.split_once(':'))
    else {
        return false;
    };
    let Ok(declared_total) = declared_total.parse::<u64>() else {
        return false;
    };
    let tokens: Vec<_> = token_surface
        .split(";tokens-")
        .skip(1)
        .filter_map(|suffix| {
            suffix
                .chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
                .parse::<u64>()
                .ok()
        })
        .collect();
    axis.contains(source_preprocess_axis(provider_id).unwrap_or_default())
        && axis.matches("video-1:").count() == 1
        && axis.contains(&video_marker)
        && tokens.len() == context.geometry.reference_count as usize
        && tokens
            .iter()
            .try_fold(0_u64, |sum, token| sum.checked_add(*token))
            == Some(declared_total)
}

fn packed_source_tokens(frames: usize, width: u32, height: u32) -> gen_core::Result<u64> {
    let temporal_scale = u64::try_from(crate::VAE_TILING.temporal_scale)
        .map_err(|_| gen_core::Error::Unsupported("Bernini temporal scale is invalid".into()))?;
    let spatial_patch_stride = u64::try_from(crate::VAE_TILING.spatial_scale)
        .map_err(|_| gen_core::Error::Unsupported("Bernini spatial scale is invalid".into()))?
        .checked_mul(2)
        .ok_or_else(|| {
            gen_core::Error::Unsupported("Bernini source-token stride overflow".into())
        })?;
    let frames = u64::try_from(frames)
        .map_err(|_| gen_core::Error::Unsupported("Bernini source frame count overflow".into()))?;
    let latent_frames = if crate::VAE_TILING.causal_temporal {
        frames.saturating_sub(1) / temporal_scale + 1
    } else {
        frames.div_ceil(temporal_scale)
    };
    if u64::from(width) % spatial_patch_stride != 0 || u64::from(height) % spatial_patch_stride != 0
    {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini source geometry {width}x{height} does not land on the exact VAE/DiT token grid"
        )));
    }
    latent_frames
        .checked_mul(u64::from(width) / spatial_patch_stride)
        .and_then(|tokens| tokens.checked_mul(u64::from(height) / spatial_patch_stride))
        .ok_or_else(|| {
            gen_core::Error::Unsupported("Bernini packed source-token count overflow".into())
        })
}

fn mv2v_clips(request: &GenerationRequest) -> gen_core::Result<Vec<gen_core::VideoClipRef<'_>>> {
    if request.video_mode.as_deref() != Some("mv2v")
        || request.image_reference_count() != 0
        || !(2..=8).contains(&request.video_clips().len())
    {
        return Err(gen_core::Error::Unsupported(
            "Bernini Candle mv2v requires exactly 2-8 VideoClips, no images, and video_mode=mv2v"
                .into(),
        ));
    }
    let clips = request
        .conditioning
        .iter()
        .map(|conditioning| match conditioning {
            Conditioning::VideoClip {
                frames,
                frame_idx,
                strength,
            } => Ok(gen_core::VideoClipRef {
                frames,
                frame_idx: *frame_idx,
                strength: *strength,
            }),
            _ => Err(gen_core::Error::Unsupported(
                "Bernini Candle mv2v requires an ordered VideoClip-only carrier".into(),
            )),
        })
        .collect::<gen_core::Result<Vec<_>>>()?;
    let expected_pixels = u64::from(request.width)
        .checked_mul(u64::from(request.height))
        .and_then(|pixels| pixels.checked_mul(3))
        .and_then(|pixels| usize::try_from(pixels).ok())
        .ok_or_else(|| {
            gen_core::Error::Unsupported("Bernini Candle mv2v clip geometry overflow".into())
        })?;
    for (clip_index, clip) in clips.iter().enumerate() {
        if clip.frame_idx != 0
            || clip.strength.to_bits() != 1.0_f32.to_bits()
            || Some(clip.frames.len()) != request.frames.map(|frames| frames as usize)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "Bernini Candle mv2v clip {clip_index} must be normalized full-length at frame 0 with strength 1"
            )));
        }
        for (frame_index, frame) in clip.frames.iter().enumerate() {
            if frame.width != request.width
                || frame.height != request.height
                || frame.pixels.len() != expected_pixels
            {
                return Err(gen_core::Error::Unsupported(format!(
                    "Bernini Candle mv2v clip {clip_index} frame {frame_index} is not exact output-sized RGB8"
                )));
            }
        }
    }
    Ok(clips)
}

fn mv2v_source_ids(count: usize) -> Vec<String> {
    if count <= 5 {
        return (1..=count).map(|id| id.to_string()).collect();
    }
    (0..count)
        .map(|index| {
            let id = 1.0 + 4.0 * index as f64 / (count - 1) as f64;
            if id.fract() == 0.0 {
                format!("{id:.0}")
            } else {
                format!("{id:.6}")
            }
        })
        .collect()
}

fn ads2v_source_ids(count: usize) -> Vec<String> {
    debug_assert!((3..=10).contains(&count));
    if count <= 3 {
        return (1..=count).map(|id| id.to_string()).collect();
    }
    (0..count)
        .map(|index| {
            let id = 1.0 + 2.0 * index as f64 / (count - 1) as f64;
            if id.fract() == 0.0 {
                format!("{id:.0}")
            } else {
                format!("{id:.6}")
            }
        })
        .collect()
}

pub fn ads2v_source_receipt(
    provider_id: &str,
    request: &GenerationRequest,
) -> gen_core::Result<String> {
    let [Conditioning::VideoClip {
        frames: source_frames,
        frame_idx: source_index,
        strength: source_strength,
    }, Conditioning::VideoClip {
        frames: reference_frames,
        frame_idx: reference_index,
        strength: reference_strength,
    }, Conditioning::MultiReference { images }] = request.conditioning.as_slice()
    else {
        return Err(gen_core::Error::Unsupported("Bernini Candle ads2v requires [source VideoClip, reference VideoClip, MultiReference 1-8 ordered images]".into()));
    };
    if request.video_mode.as_deref() != Some("ads2v") || !(1..=8).contains(&images.len()) {
        return Err(gen_core::Error::Unsupported(
            "Bernini Candle ads2v requires video_mode=ads2v and 1-8 flattened ordered images"
                .into(),
        ));
    }
    let expected_pixels = u64::from(request.width)
        .checked_mul(u64::from(request.height))
        .and_then(|pixels| pixels.checked_mul(3))
        .and_then(|pixels| usize::try_from(pixels).ok())
        .ok_or_else(|| {
            gen_core::Error::Unsupported("Bernini Candle ads2v clip geometry overflow".into())
        })?;
    let expected_frames = request.frames.map(|frames| frames as usize);
    let clips = [
        (
            "source-video",
            gen_core::VideoClipRef {
                frames: source_frames,
                frame_idx: *source_index,
                strength: *source_strength,
            },
        ),
        (
            "reference-video",
            gen_core::VideoClipRef {
                frames: reference_frames,
                frame_idx: *reference_index,
                strength: *reference_strength,
            },
        ),
    ];
    let preprocess_axis = source_preprocess_axis(provider_id)?;
    let (clip_vae_width, clip_vae_height) =
        source_vae_dims(provider_id, request.width, request.height)?;
    let mut seal = Sha256::new();
    seal.update(ADS2V_SEAL_DOMAIN.as_bytes());
    let mut total_tokens = 0_u64;
    let mut entries = Vec::with_capacity(images.len() + 2);
    for (role, clip) in clips {
        if clip.frame_idx != 0
            || clip.strength.to_bits() != 1.0_f32.to_bits()
            || Some(clip.frames.len()) != expected_frames
        {
            return Err(gen_core::Error::Unsupported(format!("Bernini Candle ads2v {role} clip must be normalized full-length at frame 0 with strength 1")));
        }
        seal.update(role.as_bytes());
        seal.update(clip.frame_idx.to_le_bytes());
        seal.update(clip.strength.to_bits().to_le_bytes());
        for (frame_index, frame) in clip.frames.iter().enumerate() {
            if frame.width != request.width
                || frame.height != request.height
                || frame.pixels.len() != expected_pixels
            {
                return Err(gen_core::Error::Unsupported(format!("Bernini Candle ads2v {role} clip frame {frame_index} is not exact output-sized RGB8")));
            }
            seal.update((frame_index as u32).to_le_bytes());
            seal.update(frame.width.to_le_bytes());
            seal.update(frame.height.to_le_bytes());
            seal.update(&frame.pixels);
        }
        let tokens = packed_source_tokens(clip.frames.len(), clip_vae_width, clip_vae_height)?;
        total_tokens = total_tokens.checked_add(tokens).ok_or_else(|| {
            gen_core::Error::Unsupported(
                "Bernini Candle ads2v packed source-token count overflow".into(),
            )
        })?;
        entries.push(format!(
            "{role}:frames-{};native-{}x{};vae-{}x{}x{};tokens-{tokens}",
            clip.frames.len(),
            request.width,
            request.height,
            (clip.frames.len() - 1) / 4 + 1,
            clip_vae_width / 8,
            clip_vae_height / 8
        ));
    }
    for (index, image) in images.iter().enumerate() {
        let expected = u64::from(image.width)
            .checked_mul(u64::from(image.height))
            .and_then(|pixels| pixels.checked_mul(3))
            .and_then(|pixels| usize::try_from(pixels).ok())
            .ok_or_else(|| {
                gen_core::Error::Unsupported("Bernini Candle ads2v image geometry overflow".into())
            })?;
        if image.pixels.len() != expected {
            return Err(gen_core::Error::Unsupported(format!(
                "Bernini Candle ads2v image {index} has malformed RGB8 bytes"
            )));
        }
        seal.update((index as u32).to_le_bytes());
        seal.update(image.width.to_le_bytes());
        seal.update(image.height.to_le_bytes());
        seal.update(&image.pixels);
        let (vit_h, vit_w) = crate::vit_preprocess::smart_resize(
            i64::from(image.height),
            i64::from(image.width),
            crate::vit_preprocess::FACTOR,
            3136,
            50176,
        );
        let (vae_width, vae_height) = image_source_vae_dims(
            provider_id,
            request.width,
            request.height,
            image.width,
            image.height,
        )?;
        let tokens = packed_source_tokens(1, vae_width, vae_height)?;
        total_tokens = total_tokens.checked_add(tokens).ok_or_else(|| {
            gen_core::Error::Unsupported(
                "Bernini Candle ads2v packed source-token count overflow".into(),
            )
        })?;
        entries.push(format!(
            "image-{}:native-{}x{};vit-{}x{};vae-{}x{};tokens-{tokens}",
            index + 1,
            image.width,
            image.height,
            vit_w,
            vit_h,
            vae_width,
            vae_height
        ));
    }
    let count = images.len() + 2;
    Ok(format!("{ADS2V_RECEIPT_DOMAIN}:backend-candle:{preprocess_axis}:count-{count}:packed-source-tokens-{total_tokens}:source-ids-{}:{}+{ADS2V_SEAL_DOMAIN}-{:x}", ads2v_source_ids(count).join(","), entries.join("|"), seal.finalize()))
}

pub fn mv2v_clip_receipt(
    provider_id: &str,
    request: &GenerationRequest,
) -> gen_core::Result<String> {
    let clips = mv2v_clips(request)?;
    let preprocess_axis = source_preprocess_axis(provider_id)?;
    let (vae_width, vae_height) = source_vae_dims(provider_id, request.width, request.height)?;
    let mut seal = Sha256::new();
    seal.update(MV2V_SEAL_DOMAIN.as_bytes());
    let mut total_tokens = 0_u64;
    let mut entries = Vec::with_capacity(clips.len());
    for (clip_index, clip) in clips.iter().enumerate() {
        seal.update((clip_index as u32).to_le_bytes());
        seal.update(clip.frame_idx.to_le_bytes());
        seal.update(clip.strength.to_bits().to_le_bytes());
        for (frame_index, frame) in clip.frames.iter().enumerate() {
            seal.update((frame_index as u32).to_le_bytes());
            seal.update(frame.width.to_le_bytes());
            seal.update(frame.height.to_le_bytes());
            seal.update(&frame.pixels);
        }
        let tokens = packed_source_tokens(clip.frames.len(), vae_width, vae_height)?;
        total_tokens = total_tokens.checked_add(tokens).ok_or_else(|| {
            gen_core::Error::Unsupported(
                "Bernini Candle mv2v combined source-token count overflow".into(),
            )
        })?;
        entries.push(format!(
            "video-{}:frames-{};native-{}x{};vae-{}x{}x{};tokens-{tokens}",
            clip_index + 1,
            clip.frames.len(),
            request.width,
            request.height,
            (clip.frames.len() - 1) / 4 + 1,
            vae_width / 8,
            vae_height / 8,
        ));
    }
    Ok(format!(
        "{MV2V_RECEIPT_DOMAIN}:backend-candle:{preprocess_axis}:count-{}:packed-source-tokens-{total_tokens}:source-ids-{}:{}+{MV2V_SEAL_DOMAIN}-{:x}",
        clips.len(), mv2v_source_ids(clips.len()).join(","), entries.join("|"), seal.finalize()
    ))
}

/// Opaque overlay-axis projection of the complete load receipt retained on the contract. The full
/// receipt remains inspectable on `MemoryResidentComponent`; the request identity carries its hash
/// because shared safety deliberately forbids structured key/value data in an overlay axis.
pub fn adapter_receipt_axis(contract: &MemoryProviderContract) -> Option<String> {
    contract
        .resident_components()
        .iter()
        .find(|component| component.kind == MemoryComponentKind::AdapterStack)
        .map(|component| {
            let mut digest = Sha256::new();
            digest.update(ADAPTER_RECEIPT_AXIS_DOMAIN.as_bytes());
            digest.update(component.id.as_bytes());
            format!("{ADAPTER_RECEIPT_AXIS_DOMAIN}-{:x}", digest.finalize())
        })
}

fn r2v_sources(
    request: &GenerationRequest,
) -> gen_core::Result<(Option<gen_core::VideoClipRef<'_>>, &[gen_core::Image])> {
    let (clip, images) = match request.conditioning.as_slice() {
        [Conditioning::MultiReference { images }] => (None, images.as_slice()),
        [
            Conditioning::VideoClip {
                frames,
                frame_idx,
                strength,
            },
            Conditioning::MultiReference { images },
        ] => (
            Some(gen_core::VideoClipRef {
                frames,
                frame_idx: *frame_idx,
                strength: *strength,
            }),
            images.as_slice(),
        ),
        _ => {
            return Err(gen_core::Error::Unsupported(
                "Bernini Candle reference memory requires one MultiReference, optionally preceded by exactly one VideoClip"
                    .into(),
            ))
        }
    };
    if !(1..=8).contains(&images.len()) {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini Candle r2v requires 1-8 flattened images, got {}",
            images.len()
        )));
    }
    if let Some(clip) = clip {
        if clip.frame_idx != 0
            || clip.strength.to_bits() != 1.0_f32.to_bits()
            || Some(clip.frames.len()) != request.frames.map(|frames| frames as usize)
        {
            return Err(gen_core::Error::Unsupported(
                "Bernini Candle rv2v requires one normalized full-length VideoClip at frame 0 with strength 1"
                    .into(),
            ));
        }
        for (index, frame) in clip.frames.iter().enumerate() {
            let expected_pixels = u64::from(request.width)
                .checked_mul(u64::from(request.height))
                .and_then(|pixels| pixels.checked_mul(3))
                .and_then(|pixels| usize::try_from(pixels).ok())
                .ok_or_else(|| {
                    gen_core::Error::Unsupported("Bernini rv2v clip geometry overflow".into())
                })?;
            if frame.width != request.width
                || frame.height != request.height
                || frame.pixels.len() != expected_pixels
            {
                return Err(gen_core::Error::Unsupported(format!(
                    "Bernini rv2v clip frame {index} is not exact output-sized RGB8"
                )));
            }
        }
    }
    Ok((clip, images))
}

/// Bind content-independent memory shapes separately from the request-only ordered byte seal.
pub fn r2v_reference_receipt(
    provider_id: &str,
    request: &GenerationRequest,
) -> gen_core::Result<String> {
    let (clip, images) = r2v_sources(request)?;
    let preprocess_axis = source_preprocess_axis(provider_id)?;
    let has_video = clip.is_some();
    let mut request_seal = Sha256::new();
    request_seal.update(R2V_REFERENCE_SEAL_DOMAIN.as_bytes());
    let mut entries = Vec::with_capacity(images.len() + usize::from(clip.is_some()));
    let mut packed_tokens = 0_u64;
    if let Some(clip) = clip {
        request_seal.update(b"video-1");
        request_seal.update(clip.frame_idx.to_le_bytes());
        request_seal.update(clip.strength.to_bits().to_le_bytes());
        for (index, frame) in clip.frames.iter().enumerate() {
            request_seal.update((index as u32).to_le_bytes());
            request_seal.update(frame.width.to_le_bytes());
            request_seal.update(frame.height.to_le_bytes());
            request_seal.update(&frame.pixels);
        }
        let (vae_width, vae_height) = source_vae_dims(provider_id, request.width, request.height)?;
        let tokens = packed_source_tokens(clip.frames.len(), vae_width, vae_height)?;
        packed_tokens = packed_tokens.checked_add(tokens).ok_or_else(|| {
            gen_core::Error::Unsupported("Bernini combined source-token count overflow".into())
        })?;
        let latent_frames = (clip.frames.len() - 1)
            / usize::try_from(crate::VAE_TILING.temporal_scale).map_err(|_| {
                gen_core::Error::Unsupported("Bernini temporal scale is invalid".into())
            })?
            + 1;
        entries.push(format!(
            "video-1:frames-{};native-{}x{};vae-{}x{}x{};tokens-{tokens}",
            clip.frames.len(),
            request.width,
            request.height,
            latent_frames,
            vae_width / 8,
            vae_height / 8
        ));
    }
    for (index, image) in images.iter().enumerate() {
        let expected_pixels = u64::from(image.width)
            .checked_mul(u64::from(image.height))
            .and_then(|pixels| pixels.checked_mul(3))
            .and_then(|pixels| usize::try_from(pixels).ok())
            .ok_or_else(|| gen_core::Error::Unsupported("Bernini r2v image overflow".into()))?;
        if image.pixels.len() != expected_pixels {
            return Err(gen_core::Error::Unsupported(format!(
                "Bernini r2v reference {index} has {} RGB bytes, expected {expected_pixels}",
                image.pixels.len()
            )));
        }
        let (vit_h, vit_w) = crate::vit_preprocess::smart_resize(
            i64::from(image.height),
            i64::from(image.width),
            crate::vit_preprocess::FACTOR,
            3136,
            50176,
        );
        request_seal.update(image.width.to_le_bytes());
        request_seal.update(image.height.to_le_bytes());
        request_seal.update(&image.pixels);
        let (vae_width, vae_height) = image_source_vae_dims(
            provider_id,
            request.width,
            request.height,
            image.width,
            image.height,
        )?;
        if has_video {
            let tokens = packed_source_tokens(1, vae_width, vae_height)?;
            packed_tokens = packed_tokens.checked_add(tokens).ok_or_else(|| {
                gen_core::Error::Unsupported("Bernini combined source-token count overflow".into())
            })?;
            entries.push(format!(
                "{index}:native-{}x{};vit-{}x{};vae-{}x{};tokens-{tokens}",
                image.width, image.height, vit_w, vit_h, vae_width, vae_height
            ));
        } else {
            entries.push(format!(
                "{index}:native-{}x{};vit-{}x{};vae-{}x{}",
                image.width, image.height, vit_w, vit_h, vae_width, vae_height
            ));
        }
    }
    let packed_surface = has_video.then(|| format!("packed-source-tokens-{packed_tokens}:"));
    Ok(format!(
        "{R2V_REFERENCE_RECEIPT_DOMAIN}:backend-candle:{preprocess_axis}:count-{}:{}{}+{R2V_REFERENCE_SEAL_DOMAIN}-{:x}",
        images.len(),
        packed_surface.as_deref().unwrap_or_default(),
        entries.join("|"),
        request_seal.finalize()
    ))
}

fn receipt_count(axis: &str) -> Option<u32> {
    axis.strip_prefix(R2V_REFERENCE_RECEIPT_DOMAIN)?
        .split_once(":count-")?
        .1
        .split_once(':')?
        .0
        .parse()
        .ok()
}

fn reference_receipt_from_overlay(overlay: Option<&str>) -> Option<String> {
    let axes = overlay?.split('+').collect::<Vec<_>>();
    let evidence = axes
        .iter()
        .copied()
        .filter(|axis| is_reference_receipt_axis(axis))
        .collect::<Vec<_>>();
    let seals = axes
        .iter()
        .copied()
        .filter(|axis| axis.starts_with(R2V_REFERENCE_SEAL_DOMAIN))
        .collect::<Vec<_>>();
    (evidence.len() == 1 && seals.len() == 1).then(|| format!("{}+{}", evidence[0], seals[0]))
}
fn source_receipt_from_overlay(overlay: Option<&str>) -> Option<String> {
    let axes = overlay?.split('+').collect::<Vec<_>>();
    let evidence = axes
        .iter()
        .copied()
        .filter(|axis| {
            is_reference_receipt_axis(axis)
                || is_mv2v_receipt_axis(axis)
                || is_ads2v_receipt_axis(axis)
        })
        .collect::<Vec<_>>();
    let seals = axes
        .iter()
        .copied()
        .filter(|axis| {
            axis.starts_with(R2V_REFERENCE_SEAL_DOMAIN)
                || axis.starts_with(MV2V_SEAL_DOMAIN)
                || axis.starts_with(ADS2V_SEAL_DOMAIN)
        })
        .collect::<Vec<_>>();
    (evidence.len() == 1 && seals.len() == 1).then(|| format!("{}+{}", evidence[0], seals[0]))
}

fn tier(spec: &LoadSpec) -> MemoryNumericTier {
    MemoryNumericTier {
        precision: spec.precision,
        quant: spec.quantize,
        component_precision_floors: &[],
    }
}

fn validate_geometry(width: u32, height: u32) -> gen_core::Result<()> {
    if ADVERTISED_GEOMETRIES.contains(&(width, height)) {
        Ok(())
    } else {
        Err(gen_core::Error::Unsupported(format!(
            "Bernini memory evidence requires one of the advertised geometries {ADVERTISED_GEOMETRIES:?}, got {width}x{height}"
        )))
    }
}

fn known_provider(provider_id: &str) -> gen_core::Result<()> {
    [crate::pipeline::MODEL_ID, crate::bernini::MODEL_ID]
        .contains(&provider_id)
        .then_some(())
        .ok_or_else(|| {
            gen_core::Error::Unsupported(format!("unknown Bernini provider {provider_id}"))
        })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ComponentPacking {
    Dense,
    Q4,
    Q8,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ComponentReceipt {
    resident_bytes: u64,
    projections: BTreeMap<String, (usize, usize)>,
}

fn nested_safetensors(path: &Path, depth: usize) -> gen_core::Result<Option<PathBuf>> {
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let child = entry.path();
        if entry.file_type()?.is_dir() {
            if let Some(found) = nested_safetensors(&child, depth + 1)? {
                return Ok(Some(found));
            }
        } else if depth > 0 && child.extension().is_some_and(|ext| ext == "safetensors") {
            return Ok(Some(child));
        }
    }
    Ok(None)
}

fn tensor_elements(component: &str, tensor: &SafetensorsTensorHeader) -> gen_core::Result<u64> {
    let elements = tensor.shape.iter().try_fold(1_u64, |total, &dimension| {
        total
            .checked_mul(u64::try_from(dimension).map_err(|_| {
                gen_core::Error::Msg(format!(
                    "Bernini {component} tensor {} has an unrepresentable dimension",
                    tensor.name
                ))
            })?)
            .ok_or_else(|| {
                gen_core::Error::Msg(format!(
                    "Bernini {component} tensor {} element count overflow",
                    tensor.name
                ))
            })
    })?;
    let stored = elements
        .checked_mul(tensor.dtype.size() as u64)
        .ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "Bernini {component} tensor {} stored byte count overflow",
                tensor.name
            ))
        })?;
    if stored != tensor.data_bytes {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini {component} tensor {} declares {} bytes but its dtype/shape require {stored}",
            tensor.name, tensor.data_bytes
        )));
    }
    Ok(elements)
}

/// Inspect exactly the direct safetensors shards `component_vb` opens, with later shards winning
/// duplicate keys. The generic weightsmeta directory helper is recursive and is therefore not
/// load-exact for this provider.
fn component_headers(
    root: &Path,
    component: &str,
) -> gen_core::Result<BTreeMap<String, SafetensorsTensorHeader>> {
    let path = root.join(component);
    if let Some(foreign) = nested_safetensors(&path, 0)? {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini {component} contains nested foreign safetensors {}; only direct component files are loadable evidence",
            foreign.display()
        )));
    }
    let direct_files = candle_gen::sorted_safetensors(&path, component).map_err(|error| {
        gen_core::Error::Unsupported(format!(
            "Bernini {component} direct artifacts at {} are not loadable: {error}",
            path.display()
        ))
    })?;
    let mut tensors = BTreeMap::new();
    for file in direct_files {
        let headers =
            gen_core::weightsmeta::safetensors_path_tensor_headers(&file).map_err(|error| {
                gen_core::Error::Unsupported(format!(
                    "Bernini {component} direct artifact {} is not safetensors: {error}",
                    file.display()
                ))
            })?;
        for tensor in headers {
            tensor_elements(component, &tensor)?;
            tensors.insert(tensor.name.clone(), tensor);
        }
    }
    if tensors.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini {component} direct safetensors contain no tensors"
        )));
    }
    Ok(tensors)
}

fn packed_bits(
    component: &str,
    base: &str,
    weight: &SafetensorsTensorHeader,
    scales: &SafetensorsTensorHeader,
) -> gen_core::Result<ComponentPacking> {
    let [_, packed_columns] = weight.shape.as_slice() else {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini {component} packed {base}.weight must be rank-2 U32 codes"
        )));
    };
    let [_, scale_columns] = scales.shape.as_slice() else {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini {component} packed {base}.scales must be rank-2"
        )));
    };
    let input = scale_columns.checked_mul(PACK_GROUP_SIZE).ok_or_else(|| {
        gen_core::Error::Msg(format!(
            "Bernini {component} packed {base} input width overflow"
        ))
    })?;
    let encoded = packed_columns.checked_mul(32).ok_or_else(|| {
        gen_core::Error::Msg(format!(
            "Bernini {component} packed {base} code width overflow"
        ))
    })?;
    if input == 0 || !encoded.is_multiple_of(input) {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini {component} packed {base} has inconsistent U32/scales geometry"
        )));
    }
    match encoded / input {
        4 => Ok(ComponentPacking::Q4),
        8 => Ok(ComponentPacking::Q8),
        bits => Err(gen_core::Error::Unsupported(format!(
            "Bernini {component} packed {base} encodes unsupported Q{bits}"
        ))),
    }
}

/// Project one direct component into the bytes the loader actually retains. Dense source tensors
/// are cast to the component's load dtype. Affine U32/scales/biases triples are validated at group
/// 64, derive their tier from geometry, and are priced as the GGML Q4_1/Q8_0 tensors Candle builds;
/// the transient safetensors payload is never charged as resident memory.
fn component_receipt(
    root: &Path,
    component: &str,
    expected: ComponentPacking,
    float_bytes: u64,
) -> gen_core::Result<ComponentReceipt> {
    let tensors = component_headers(root, component)?;

    let mut packed_bases = BTreeSet::new();
    let mut derived_packing = None;
    let mut resident_bytes = 0_u64;
    let mut projections = BTreeMap::new();
    for scales in tensors
        .values()
        .filter(|tensor| tensor.name.ends_with(".scales"))
    {
        let base = scales.name.trim_end_matches(".scales");
        let weight = tensors.get(&format!("{base}.weight")).ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "Bernini {component} has orphan packed scales {}",
                scales.name
            ))
        })?;
        let biases = tensors.get(&format!("{base}.biases")).ok_or_else(|| {
            gen_core::Error::Unsupported(format!("Bernini {component} packed {base} has no biases"))
        })?;
        if weight.dtype != Dtype::U32
            || !matches!(scales.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32)
            || !matches!(biases.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "Bernini {component} packed {base} requires U32 codes and F16/BF16/F32 scales/biases"
            )));
        }
        let packing = packed_bits(component, base, weight, scales)?;
        if derived_packing
            .replace(packing)
            .is_some_and(|prior| prior != packing)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "Bernini {component} mixes Q4 and Q8 packed geometry"
            )));
        }
        let projected = candle_gen::quant::mlx_packed_qtensor_resident_bytes(
            weight,
            scales,
            biases,
            PACK_GROUP_SIZE,
        )?;
        resident_bytes = resident_bytes.checked_add(projected).ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "Bernini {component} packed resident byte total overflow"
            ))
        })?;
        let [output, scale_columns] = scales.shape.as_slice() else {
            unreachable!("packed_bits validated rank")
        };
        projections.insert(base.to_owned(), (*output, scale_columns * PACK_GROUP_SIZE));
        packed_bases.insert(base.to_owned());
    }
    for tensor in tensors.values() {
        if tensor.name.ends_with(".scales") || tensor.name.ends_with(".biases") {
            let base = tensor
                .name
                .trim_end_matches(".scales")
                .trim_end_matches(".biases");
            if !packed_bases.contains(base) {
                return Err(gen_core::Error::Unsupported(format!(
                    "Bernini {component} has an orphan packed leaf {}",
                    tensor.name
                )));
            }
            continue;
        }
        if let Some(base) = tensor.name.strip_suffix(".weight") {
            if packed_bases.contains(base) {
                continue;
            }
        }
        if !tensor.is_float() {
            return Err(gen_core::Error::Unsupported(format!(
                "Bernini {component} ordinary tensor {} must use floating storage; only validated packed weights may be U32",
                tensor.name
            )));
        }
        let projected = tensor_elements(component, tensor)?
            .checked_mul(float_bytes)
            .ok_or_else(|| {
                gen_core::Error::Msg(format!(
                    "Bernini {component} tensor {} projected byte count overflow",
                    tensor.name
                ))
            })?;
        resident_bytes = resident_bytes.checked_add(projected).ok_or_else(|| {
            gen_core::Error::Msg(format!("Bernini {component} resident byte total overflow"))
        })?;
        if let [output, input] = tensor.shape.as_slice() {
            if tensor.name.ends_with(".weight") {
                projections.insert(
                    tensor.name.trim_end_matches(".weight").to_owned(),
                    (*output, *input),
                );
            }
        }
    }
    let actual = derived_packing.unwrap_or(ComponentPacking::Dense);
    let marker = quant_marker(root, component)?;
    if marker != derived_packing {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini {component} quantize_config disagrees with direct tensor geometry: marker={marker:?}, actual={derived_packing:?}"
        )));
    }
    if actual != expected {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini {component} loads as {actual:?}, crossed requested tier {expected:?}"
        )));
    }
    if resident_bytes == 0 {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini {component} has zero projected resident bytes"
        )));
    }
    Ok(ComponentReceipt {
        resident_bytes,
        projections,
    })
}

fn quant_marker(root: &Path, component: &str) -> gen_core::Result<Option<ComponentPacking>> {
    let path = root.join(component).join("quantize_config.json");
    if !path.is_file() {
        return Ok(None);
    }
    let value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path)?).map_err(|error| {
            gen_core::Error::Unsupported(format!(
                "{}: invalid quant marker: {error}",
                path.display()
            ))
        })?;
    let bits = value
        .get("bits")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            gen_core::Error::Unsupported(format!("{}: quant marker has no bits", path.display()))
        })?;
    let group = value
        .get("quantization")
        .and_then(|quantization| quantization.get("group_size"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(PACK_GROUP_SIZE as u64);
    if group != PACK_GROUP_SIZE as u64 {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: quant marker group size {group} disagrees with loader group {PACK_GROUP_SIZE}",
            path.display()
        )));
    }
    match bits {
        4 => Ok(Some(ComponentPacking::Q4)),
        8 => Ok(Some(ComponentPacking::Q8)),
        _ => Err(gen_core::Error::Unsupported(format!(
            "{}: quant marker bits {bits} must be 4 or 8",
            path.display()
        ))),
    }
}

fn expected_packing(spec: &LoadSpec) -> gen_core::Result<ComponentPacking> {
    match spec.quantize {
        None => Ok(ComponentPacking::Dense),
        Some(gen_core::Quant::Q4) => Ok(ComponentPacking::Q4),
        Some(gen_core::Quant::Q8) => Ok(ComponentPacking::Q8),
        Some(other) => Err(gen_core::Error::Unsupported(format!(
            "Bernini Candle memory contract does not recognize quant tier {other:?}"
        ))),
    }
}

#[derive(Clone, Debug, PartialEq)]
struct AdapterLoadReceipt {
    canonical_path: PathBuf,
    digest: [u8; 32],
    kind: gen_core::AdapterKind,
    scale_bits: u32,
    pass_scale_bits: Option<Vec<u32>>,
    expert: Option<gen_core::MoeExpert>,
    artifact_bytes: u64,
    applied_f32_bytes: u64,
}

impl AdapterLoadReceipt {
    fn identity(&self) -> String {
        let path_hex = gen_core::snapshot_inventory::hex_lower(
            self.canonical_path.to_string_lossy().as_bytes(),
        );
        let pass_scales = self.pass_scale_bits.as_ref().map_or_else(
            || "none".to_owned(),
            |bits| {
                bits.iter()
                    .map(|bits| format!("{bits:08x}"))
                    .collect::<Vec<_>>()
                    .join("/")
            },
        );
        format!(
            "artifact=safetensors;path_hex={path_hex};digest=sha256:{};kind={:?};scale_bits={:08x};pass_scale_bits={pass_scales};expert={:?};artifact_bytes={};applied_f32_bytes={};stable=true",
            gen_core::snapshot_inventory::hex_lower(&self.digest),
            self.kind,
            self.scale_bits,
            self.expert,
            self.artifact_bytes,
            self.applied_f32_bytes
        )
    }
}

fn read_adapter_receipt(
    adapter: &gen_core::AdapterSpec,
    projection_sets: &[&BTreeMap<String, (usize, usize)>],
) -> gen_core::Result<AdapterLoadReceipt> {
    if adapter
        .path
        .extension()
        .is_none_or(|extension| extension != "safetensors")
    {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini adapter {} is not a safetensors artifact",
            adapter.path.display()
        )));
    }
    let canonical_path = std::fs::canonicalize(&adapter.path).map_err(|error| {
        gen_core::Error::Unsupported(format!(
            "Bernini adapter {} cannot be resolved exactly: {error}",
            adapter.path.display()
        ))
    })?;
    // Stream the artifact through SHA-256 once with a fixed buffer (sc-27292): no whole-file buffer,
    // so admission/pricing no longer holds 2x the adapter in host RAM.
    let before = std::fs::metadata(&canonical_path)?;
    let opened = File::open(&canonical_path)?.metadata()?;
    let (digest, hashed_bytes) =
        gen_core::snapshot_inventory::sha256_file_counted(&canonical_path)?;
    let after = std::fs::metadata(&canonical_path)?;
    if hashed_bytes == 0
        || before.len() != opened.len()
        || opened.len() != after.len()
        || before.modified().ok() != after.modified().ok()
        || hashed_bytes != after.len()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini adapter {} changed while its load receipt was read",
            canonical_path.display()
        )));
    }
    // Structural validation from the capped header alone: every tensor's payload must be in-bounds,
    // contiguous and fully owned, which is what a full `SafeTensors::deserialize` established.
    gen_core::safetensors_file_tensor_locations(&canonical_path).map_err(|error| {
        gen_core::Error::Unsupported(format!(
            "Bernini adapter {} is not loadable safetensors: {error}",
            canonical_path.display()
        ))
    })?;
    let applied_f32_bytes = projection_sets
        .iter()
        .try_fold(0_u64, |total, projections| {
            let bytes = candle_gen_wan::adapters::applied_factor_f32_bytes(adapter, projections)
                .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?;
            total.checked_add(bytes).ok_or_else(|| {
                gen_core::Error::Msg("Bernini adapter retained F32 bytes overflow".into())
            })
        })?;
    if gen_core::snapshot_inventory::sha256_file_counted(&canonical_path)? != (digest, hashed_bytes)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini adapter {} changed during its post-read stability check",
            canonical_path.display()
        )));
    }
    if !adapter.scale.is_finite()
        || adapter
            .pass_scales
            .as_ref()
            .is_some_and(|scales| scales.iter().any(|scale| !scale.is_finite()))
    {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini adapter {} has non-finite scale evidence",
            canonical_path.display()
        )));
    }
    Ok(AdapterLoadReceipt {
        canonical_path,
        digest,
        kind: adapter.kind,
        scale_bits: adapter.scale.to_bits(),
        pass_scale_bits: adapter
            .pass_scales
            .as_ref()
            .map(|scales| scales.iter().map(|scale| scale.to_bits()).collect()),
        expert: adapter.moe_expert,
        artifact_bytes: hashed_bytes,
        applied_f32_bytes,
    })
}

fn adapter_identity(
    spec: &LoadSpec,
    packing: ComponentPacking,
    high_projections: &BTreeMap<String, (usize, usize)>,
    low_projections: &BTreeMap<String, (usize, usize)>,
) -> gen_core::Result<(u64, String)> {
    if spec.adapters.is_empty() {
        return Ok((0, String::new()));
    }
    let mut total = 0_u64;
    let mut identities = Vec::with_capacity(spec.adapters.len());
    for adapter in &spec.adapters {
        let projection_sets = match (packing, adapter.moe_expert) {
            (ComponentPacking::Dense, _) => Vec::new(),
            (_, None) => vec![high_projections, low_projections],
            (_, Some(gen_core::MoeExpert::High)) => vec![high_projections],
            (_, Some(gen_core::MoeExpert::Low)) => vec![low_projections],
        };
        let receipt = read_adapter_receipt(adapter, &projection_sets)?;
        // Dense adapters are folded into each expert's base map and leave no independent resident
        // allocation. Packed tiers keep an additive residual alive; shared adapters are installed
        // on both loaded experts, while an expert-targeted one is installed once.
        if packing != ComponentPacking::Dense {
            total = total
                .checked_add(receipt.applied_f32_bytes)
                .ok_or_else(|| {
                    gen_core::Error::Msg("Bernini adapter resident bytes overflow".into())
                })?;
        }
        identities.push(receipt.identity());
    }
    Ok((total, format!("adapters:[{}]", identities.join(","))))
}

const BERNINI_SURFACE_SELECTORS: &[MemoryContractSurfaceSelector] = &[
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q4,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q4,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q8,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q8,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
];
const BERNINI_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const BERNINI_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::FrameCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::DecodeTileArea,
];

/// Route-level memory-contract specification shared by `bernini_renderer` and `bernini`.
pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Custom(BERNINI_SURFACE_SELECTORS),
        backend: RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: RouteCudaCapabilityMode::Disabled,
            host_to_device_block_materialization: RouteCudaCapabilityMode::Disabled,
            window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: RouteStagedResidencyMode::Unsupported,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: BERNINI_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Missing,
        block_stack: RouteBlockStackMemorySpec::Unsupported,
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: BERNINI_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: true,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(STATIC_CALIBRATION),
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: true,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::AllowOptional,
            allow_extra_controls: true,
            allow_ip_adapter: RouteOverlayDirRule::AllowAny,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

/// Activation dtype the Bernini denoiser computes in. `components.rs`'s `COMPONENT_PLAN` pins both
/// A14B experts (`transformer` and `transformer_2`) to `DType::BF16`, so this is the real
/// activation width rather than a memory-model literal. (The UMT5 encoder and the z16 VAE are
/// pinned F32 there; the transformer is what the phase envelope's activation term describes.)
const ACTIVATION_DTYPE: candle_gen::candle_core::DType = candle_gen::candle_core::DType::BF16;

/// Snapshot-read architecture axes for the Bernini routes (epic SC-22657, E2).
///
/// Bernini's loader does **not** parse a `transformer/config.json`: `components.rs` hardcodes
/// [`candle_gen_wan::config::TransformerConfig::t2v_14b`] and
/// [`candle_gen_wan::config::Vae16Config::wan21`], so those Rust structs — not a JSON file the
/// loader ignores — are the honest source for every geometry axis. They are read through
/// `architecture_facts::declared`, which keeps the same no-zero rule the JSON readers apply.
///
/// `patch` is the `(temporal, height, width)` triple `(1, 2, 2)`; the published `patch_size` axis is
/// the **spatial** entry, so `patch.1` is what is declared.
///
/// Bernini is a **video** model, so `vae_temporal_scale` is a real axis here: the z16 VAE
/// compresses time by [`candle_gen_wan::config::VAE16_STRIDE_TEMPORAL`] (latent
/// `T = (frames - 1) / 4 + 1`).
///
/// The snapshot root still gates the whole function. The geometry is compiled in, but a
/// weights-free contract has resolved no pipeline at all, and claiming a shape for a surface with
/// no snapshot behind it would make the registry's placeholder look like read evidence.
fn architecture_facts_from_snapshot(
    _provider_id: &str,
    _root: &Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;
    use candle_gen_wan::config::{
        TransformerConfig, Vae16Config, VAE16_STRIDE_SPATIAL, VAE16_STRIDE_TEMPORAL,
    };

    let dit = TransformerConfig::t2v_14b();
    let vae = Vae16Config::wan21();
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::declared(dit.num_heads),
        head_dim: af::declared(dit.head_dim),
        transformer_blocks: af::declared(dit.num_layers),
        patch_size: af::declared(dit.patch.1),
        latent_channels: af::declared(vae.z_dim),
        vae_spatial_scale: af::declared(VAE16_STRIDE_SPATIAL as usize),
        vae_temporal_scale: af::declared(VAE16_STRIDE_TEMPORAL as usize),
        activation_dtype_width: af::dtype_width(ACTIVATION_DTYPE),
    }
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    gen_core::resolved_snapshot_root(spec)
        .map(|root| architecture_facts_from_snapshot(provider_id, root, spec))
        .unwrap_or_default()
}

pub(crate) fn validate_load(provider_id: &'static str, spec: &LoadSpec) -> gen_core::Result<()> {
    known_provider(provider_id)?;
    if !matches!(spec.weights, WeightsSource::Dir(_)) {
        return Err(gen_core::Error::Unsupported(
            "Bernini Candle memory contract requires a snapshot directory".into(),
        ));
    }
    if spec.load_shape != LoadShape::EagerMaterialization {
        return Err(gen_core::Error::Unsupported(
            "Bernini Candle memory contract requires EagerMaterialization".into(),
        ));
    }
    expected_packing(spec)?;
    Ok(())
}

pub(crate) fn runtime_facts(
    provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let (facts, _tier, adapter_identity) = production_assets(provider_id, spec)?;
    let calibration = production_calibration_identity(provider_id, spec)?;
    let resident_components = adapter_identity
        .map(|id| {
            vec![MemoryResidentComponent {
                id,
                kind: MemoryComponentKind::AdapterStack,
                resident_bytes: facts.overlay_bytes,
                bounded_by: None,
                residency: MemoryComponentResidency::WholeRender,
            }]
        })
        .unwrap_or_default();
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: facts,
        resident_components,
        replace_resident_components: true,
        include_overlay_variable: None,
        calibration_override: Some(calibration),
        streamable_override: None,
        phase_facts_override: None,
        architecture_facts_override: None,
        resolved_quant_override: None,
    })
}

fn production_assets(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<(MemoryAssetFacts, MemoryNumericTier, Option<String>)> {
    known_provider(provider_id)?;
    let gen_core::WeightsSource::Dir(root) = &spec.weights else {
        return Err(gen_core::Error::Unsupported(
            "Bernini Candle memory contract requires a snapshot directory".into(),
        ));
    };
    if spec.load_shape != LoadShape::EagerMaterialization {
        return Err(gen_core::Error::Unsupported(
            "Bernini Candle memory contract requires EagerMaterialization".into(),
        ));
    }
    let expected = expected_packing(spec)?;
    let conditioning =
        component_receipt(root, "text_encoder", ComponentPacking::Dense, 4)?.resident_bytes;
    let high = component_receipt(root, "transformer", expected, 2)?;
    let low = component_receipt(root, "transformer_2", expected, 2)?;
    let transformer = high
        .resident_bytes
        .checked_add(low.resident_bytes)
        .ok_or_else(|| gen_core::Error::Msg("Bernini transformer bytes overflow".into()))?;
    let decoder = component_receipt(root, "vae", ComponentPacking::Dense, 4)?.resident_bytes;
    let planner = if provider_id == crate::bernini::MODEL_ID {
        let mllm = component_receipt(root, "mllm", expected, 2)?.resident_bytes;
        let connector =
            component_receipt(root, "connector", ComponentPacking::Dense, 2)?.resident_bytes;
        let vit_decoder =
            component_receipt(root, "vit_decoder", ComponentPacking::Dense, 2)?.resident_bytes;
        mllm.checked_add(connector)
            .and_then(|total| total.checked_add(vit_decoder))
            .ok_or_else(|| gen_core::Error::Msg("Bernini planner bytes overflow".into()))?
    } else {
        0
    };
    let (overlay_bytes, overlay_identity) =
        adapter_identity(spec, expected, &high.projections, &low.projections)?;
    let facts = MemoryAssetFacts {
        base_bytes: conditioning
            .checked_add(planner)
            .and_then(|value| value.checked_add(transformer))
            .and_then(|value| value.checked_add(decoder))
            .ok_or_else(|| gen_core::Error::Msg("Bernini base bytes overflow".into()))?,
        conditioning_bytes: conditioning
            .checked_add(planner)
            .ok_or_else(|| gen_core::Error::Msg("Bernini conditioning bytes overflow".into()))?,
        transformer_bytes: transformer,
        decoder_bytes: decoder,
        overlay_bytes,
    };
    Ok((
        facts,
        tier(spec),
        (!overlay_identity.is_empty()).then_some(overlay_identity),
    ))
}

/// Artifact-tier label of a Bernini Candle load.
fn calibration_tier_label(packing: ComponentPacking) -> &'static str {
    match packing {
        ComponentPacking::Dense => "bf16",
        ComponentPacking::Q4 => "q4",
        ComponentPacking::Q8 => "q8",
    }
}

/// The route token one provider id contributes to its identity — the same two routes the MLX
/// sibling names, so a cell's key differs across the lanes only in the lane token.
const FINGERPRINTS: gen_core::MemoryFingerprintTable = gen_core::MemoryFingerprintTable {
    template: "bernini-{route}-{tier}-candle-dual-expert-ladder-v1",
    routes: &[
        (crate::bernini::MODEL_ID, "image"),
        (crate::pipeline::MODEL_ID, "renderer"),
    ],
    pins: &[],
};

/// The production calibration identity for one `(provider, artifact-proven tier)` cell.
///
/// ## sc-22737 (epic sc-22723 E1/E4)
///
/// This lane published `None` for every load, on the reasoning that no Windows/CUDA evidence
/// campaign exists yet. But a fingerprint is a KEY for evidence, not a claim that evidence exists —
/// and while nothing was published, no anchor could bind to a Candle Bernini load at all, so the
/// lane was permanently unmeasurable rather than merely unmeasured. Optimized selection still fails
/// closed at admission for any cell without a record, so nothing here claims an unproven saving.
///
/// The tier is **artifact-proven rather than requested**: this is only ever called with the
/// `expected` packing that [`production_assets`] has already reconciled against the transformer's
/// own `quantize_config.json` AND its direct tensor geometry (`component_receipt` errors on either
/// disagreement). A dense root asked for as q4 therefore never reaches this function, so it can
/// never publish the q4 identity for dense weights.
/// An OVERLAID load is deliberately not a base cell. The LoKr/LoRA factors are a second residency
/// whose bytes `asset_facts.overlay_bytes` prices separately, so an anchor measured on the plain
/// ladder does not describe it; the adapter's own identity is carried by `adapter_identity`.
fn production_calibration_fingerprint(
    provider_id: &str,
    spec: &LoadSpec,
    packing: ComponentPacking,
) -> Option<String> {
    if !spec.adapters.is_empty() {
        return None;
    }
    MEMORY_PROFILE
        .fingerprint?
        .fingerprint(provider_id, calibration_tier_label(packing))
}

/// The production calibration identity of one Candle Bernini load, derived **once** for every seam
/// that publishes or re-derives a production contract.
///
/// ## sc-22738 (epic sc-22723 E1/E4)
///
/// sc-22737 minted the identity in [`memory_strategy_contract`] alone — the registry closure. But
/// the production load path seals its own contract through [`contract_for_loaded`], which passed a
/// hard-coded `None`, and it is *that* contract a loaded generator publishes and the SceneWorks
/// worker reads. So a loaded Bernini generator carried no identity on either lane: admission saw an
/// uncalibrated provider, and no anchor could name the cell it had just loaded, which left every
/// Candle Bernini evidence cell unrecordable rather than merely unmeasured.
///
/// Every seam now calls this one function, so the two derivations cannot drift — there is only one.
/// [`validate_loaded_contract`] is included deliberately: it rebuilds the contract around the lazy
/// component load and compares it *by value* against the sealed one, so a seam that minted the
/// identity while the validator withheld it would refuse every adapter-free render.
fn production_calibration_identity(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<Option<MemoryCalibrationIdentity>> {
    Ok(
        production_calibration_fingerprint(provider_id, spec, expected_packing(spec)?)
            .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, spec.load_shape)),
    )
}

/// Real loads expose load-exact asset/tier identity and, since sc-22737, the per-(provider, tier)
/// production calibration identity that lets an anchor name this cell. A withheld identity is never
/// a failed load: `production_assets` is what refuses a crossed tier, and every shape it admits has
/// had its packing proven against the artifact.
pub fn memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    crate::route_for_id(provider_id)?.memory_contract_for_route(spec)
}

/// Recompute the load-exact contract immediately around the lazy component load. A caller may keep
/// the same adapter path while replacing its contents after provider construction; that path must
/// never execute new bytes under the old receipt.
pub fn validate_loaded_contract(
    provider_id: &str,
    spec: &LoadSpec,
    expected_contract: &MemoryProviderContract,
    expected_tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    let actual_contract = memory_strategy_contract(provider_id, spec)?;
    let actual_tier = tier(spec);
    if actual_tier != expected_tier || actual_contract != *expected_contract {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini {provider_id} lazy-load artifacts changed after the memory contract was sealed"
        )));
    }
    Ok(())
}

fn validate_decode(edge: Option<u32>, overlap: Option<u32>) -> gen_core::Result<()> {
    candle_gen::request_scope::validate_r2_decode_domain(
        "Bernini",
        &gen_core::WAN_VAE16_CAUSAL_TILING_LAW,
        DECODE_TILE_EDGES,
        DECODE_OVERLAP,
        edge,
        overlap,
    )
}

fn route_ok(contract: &MemoryProviderContract, context: &MemoryRunContext) -> gen_core::Result<()> {
    let mode = context.mode.as_key();
    if matches!(mode, "text_to_image" | "edit") {
        let expected_references = u32::from(mode == "edit");
        if context.geometry.reference_count != expected_references
            || context.has_reference != (expected_references == 1)
            || context.geometry.batch != 1
            || context.geometry.frames != 1
            || context.use_pid
            || context.has_phases
            || !ADVERTISED_STILL_GEOMETRIES
                .contains(&(context.geometry.width, context.geometry.height))
            || context
                .overlay
                .as_deref()
                .is_some_and(|overlay| overlay != "lora")
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{} still-memory evidence requires one advertised T2I/edit frame with its exact reference identity",
                contract.provider_id
            )));
        }
        if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
            validate_decode(
                context.selection.parameters.decode_tile_edge,
                context.selection.parameters.decode_overlap,
            )?;
        }
        return Ok(());
    }
    let expected_provider_mode = match mode {
        "video_to_video" if context.geometry.reference_count == 1 => "provider_video_mode:v2v",
        "reference_to_video" if (1..=8).contains(&context.geometry.reference_count) => {
            "provider_video_mode:r2v"
        }
        "reference_video_to_video" if (2..=9).contains(&context.geometry.reference_count) => {
            "provider_video_mode:rv2v"
        }
        "multi_video_to_video" if (2..=8).contains(&context.geometry.reference_count) => {
            "provider_video_mode:mv2v"
        }
        "ads2v" if (3..=10).contains(&context.geometry.reference_count) => "provider_video_mode:ads2v",
        _ => {
            return Err(gen_core::Error::Unsupported(format!(
                "{} memory evidence covers exact video_to_video/one-clip, reference_to_video/1-8-image, reference_video_to_video/one-clip-plus-1-8-image, multi_video_to_video/2-8-clip, or ads2v/source-plus-reference-clip-plus-1-8-image routes",
                contract.provider_id
            )))
        }
    };
    if !context.has_reference
        || context.geometry.batch != 1
        || context.use_pid
        || context.has_phases
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{} memory evidence requires one batch, references, and no PiD/phases",
            contract.provider_id
        )));
    }
    validate_geometry(context.geometry.width, context.geometry.height)?;
    let axes: Vec<_> = context
        .overlay
        .as_deref()
        .unwrap_or_default()
        .split('+')
        .filter(|axis| !axis.is_empty())
        .collect();
    if !axes.contains(&expected_provider_mode) {
        return Err(gen_core::Error::Unsupported(format!(
            "{} provider task identity is missing or crossed",
            contract.provider_id
        )));
    }
    let reference_axis = axes
        .iter()
        .copied()
        .find(|axis| is_reference_receipt_axis(axis));
    let seal_axis = axes
        .iter()
        .copied()
        .find(|axis| axis.starts_with(R2V_REFERENCE_SEAL_DOMAIN));
    let exact_receipt = reference_receipt_from_overlay(context.overlay.as_deref());
    let mv2v_axis = axes.iter().copied().find(|axis| is_mv2v_receipt_axis(axis));
    let mv2v_seal = axes
        .iter()
        .copied()
        .find(|axis| axis.starts_with(MV2V_SEAL_DOMAIN));
    let ads2v_axis = axes
        .iter()
        .copied()
        .find(|axis| is_ads2v_receipt_axis(axis));
    let ads2v_seal = axes
        .iter()
        .copied()
        .find(|axis| axis.starts_with(ADS2V_SEAL_DOMAIN));
    let reference_axis_count = axes
        .iter()
        .filter(|axis| is_reference_receipt_axis(axis))
        .count();
    let seal_axis_count = axes
        .iter()
        .filter(|axis| axis.starts_with(R2V_REFERENCE_SEAL_DOMAIN))
        .count();
    let mv2v_axis_count = axes
        .iter()
        .filter(|axis| is_mv2v_receipt_axis(axis))
        .count();
    let mv2v_seal_count = axes
        .iter()
        .filter(|axis| axis.starts_with(MV2V_SEAL_DOMAIN))
        .count();
    let ads2v_axis_count = axes
        .iter()
        .filter(|axis| is_ads2v_receipt_axis(axis))
        .count();
    let ads2v_seal_count = axes
        .iter()
        .filter(|axis| axis.starts_with(ADS2V_SEAL_DOMAIN))
        .count();
    let receipt_has_video = reference_axis.is_some_and(reference_receipt_has_video);
    if mode == "reference_to_video"
        && (reference_axis.and_then(receipt_count) != Some(context.geometry.reference_count)
            || receipt_has_video
            || seal_axis.is_none()
            || exact_receipt.is_none())
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{} requires an ordered Candle receipt for all {} R2V references",
            contract.provider_id, context.geometry.reference_count
        )));
    }
    if mode == "reference_video_to_video"
        && (reference_axis.and_then(receipt_count) != Some(context.geometry.reference_count - 1)
            || !receipt_has_video
            || !reference_axis.is_some_and(|axis| {
                rv2v_receipt_matches_context(&contract.provider_id, axis, context)
            })
            || seal_axis.is_none()
            || exact_receipt.is_none())
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{} requires one normalized clip plus an ordered Candle receipt for all {} RV2V references",
            contract.provider_id,
            context.geometry.reference_count - 1
        )));
    }
    if mode == "video_to_video" && (reference_axis.is_some() || seal_axis.is_some()) {
        return Err(gen_core::Error::Unsupported(
            "Bernini V2V cannot carry an R2V reference receipt".into(),
        ));
    }
    if mode == "multi_video_to_video"
        && (source_receipt_from_overlay(context.overlay.as_deref()).is_none()
            || mv2v_axis.is_none()
            || mv2v_seal.is_none()
            || mv2v_axis_count != 1
            || mv2v_seal_count != 1
            || reference_axis_count != 0
            || seal_axis_count != 0
            || !mv2v_axis.is_some_and(|axis| {
                axis.contains(&format!(":count-{}:", context.geometry.reference_count))
                    && axis.matches("video-").count() == context.geometry.reference_count as usize
                    && axis.contains(&format!(
                        "source-ids-{}",
                        mv2v_source_ids(context.geometry.reference_count as usize).join(",")
                    ))
            }))
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{} requires ordered normalized Candle receipts for all {} MV2V source clips",
            contract.provider_id, context.geometry.reference_count
        )));
    }
    if mode == "ads2v"
        && (source_receipt_from_overlay(context.overlay.as_deref()).is_none()
            || ads2v_axis.is_none()
            || ads2v_seal.is_none()
            || ads2v_axis_count != 1
            || ads2v_seal_count != 1
            || reference_axis_count != 0
            || seal_axis_count != 0
            || mv2v_axis_count != 0
            || mv2v_seal_count != 0
            || !ads2v_axis.is_some_and(|axis| {
                axis.contains(&format!(":count-{}:", context.geometry.reference_count))
                    && axis.matches("source-video:").count() == 1
                    && axis.matches("reference-video:").count() == 1
                    && axis.matches("image-").count()
                        == context.geometry.reference_count.saturating_sub(2) as usize
                    && axis.contains(&format!(
                        "source-ids-{}",
                        ads2v_source_ids(context.geometry.reference_count as usize).join(",")
                    ))
            }))
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{} requires ordered source/reference clips and 1-8 ordered ADS2V images",
            contract.provider_id
        )));
    }
    let adapter_axis = axes
        .iter()
        .copied()
        .find(|axis| axis.starts_with(ADAPTER_RECEIPT_AXIS_DOMAIN));
    let expected_adapter_axis = adapter_receipt_axis(contract);
    if adapter_axis != expected_adapter_axis.as_deref() {
        return Err(gen_core::Error::Unsupported(format!(
            "{} adapter artifact identity is missing or crossed the loaded contract",
            contract.provider_id
        )));
    }
    if axes.iter().any(|axis| {
        *axis != expected_provider_mode
            && !is_reference_receipt_axis(axis)
            && !axis.starts_with(R2V_REFERENCE_SEAL_DOMAIN)
            && !is_mv2v_receipt_axis(axis)
            && !axis.starts_with(MV2V_SEAL_DOMAIN)
            && !is_ads2v_receipt_axis(axis)
            && !axis.starts_with(ADS2V_SEAL_DOMAIN)
            && Some(*axis) != expected_adapter_axis.as_deref()
    }) {
        return Err(gen_core::Error::Unsupported(format!(
            "{} memory evidence has an unknown or crossed overlay axis",
            contract.provider_id
        )));
    }
    let area = u64::from(context.geometry.width) * u64::from(context.geometry.height);
    if !context.geometry.width.is_multiple_of(SIZE_MULTIPLE_14B)
        || !context.geometry.height.is_multiple_of(SIZE_MULTIPLE_14B)
        || area > MAX_AREA_14B as u64
        || !matches!(context.geometry.frames, 45 | 61 | 77)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{} memory evidence does not cover {}x{} frames={}",
            contract.provider_id,
            context.geometry.width,
            context.geometry.height,
            context.geometry.frames
        )));
    }
    if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
        validate_decode(
            context.selection.parameters.decode_tile_edge,
            context.selection.parameters.decode_overlap,
        )?;
    }
    Ok(())
}

/// The Candle Bernini memory profile (sc-27307): the requested tier, the route gate
/// (`route_ok`) inside the shared pipeline, the snapshot-gated preset geometry and the
/// fingerprint spelling. Its behavior fixtures are provider-owned (multi-request assembly).
const MEMORY_PROFILE: gen_core::ProviderMemoryProfile = gen_core::ProviderMemoryProfile {
    gates: gen_core::MemoryProfileGates::within(profile_route_gate),
    fingerprint: Some(FINGERPRINTS),
    architecture: Some(gen_core::MemoryArchitectureSource::Snapshot(
        architecture_facts_from_snapshot,
    )),
    ..gen_core::ProviderMemoryProfile::STANDARD
};

fn profile_route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    route_ok(contract, context)
}

pub fn safety_check(
    contract: &MemoryProviderContract,
    loaded_tier: MemoryNumericTier,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_safety_check(&MEMORY_PROFILE, contract, context, loaded_tier)
}

pub fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

fn validate_still_request(request: &GenerationRequest) -> gen_core::Result<()> {
    if matches!(request.video_mode.as_deref(), Some("t2i") | Some("i2i")) {
        let references = request.image_reference_count();
        let expected_references = u32::from(request.video_mode.as_deref() == Some("i2i"));
        if request.frames != Some(1)
            || request.count != 1
            || request.features.phases.is_some()
            || request.use_pid()
            || !request.video_clips().is_empty()
            || references != expected_references
            || !ADVERTISED_STILL_GEOMETRIES.contains(&(request.width, request.height))
        {
            return Err(gen_core::Error::Unsupported(
                "Bernini Candle still memory scope requires exact T2I/I2I single-frame identity"
                    .to_owned(),
            ));
        }
        if let Some(memory) = request.memory {
            if memory.stage_residency || memory.chunk_attention || memory.stream_transformer_blocks
            {
                return Err(gen_core::Error::Unsupported(
                    "Bernini Candle still request carries an unsupported memory mechanism"
                        .to_owned(),
                ));
            }
            if memory.tile_vae_decode {
                validate_decode(memory.decode_tile_edge, memory.decode_overlap)?;
            } else if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
                return Err(gen_core::Error::Unsupported(
                    "Bernini Candle decode parameters require bounded decode".to_owned(),
                ));
            }
        }
        return Ok(());
    }
    Err(gen_core::Error::Unsupported(
        "Bernini Candle still memory scope requires video_mode=t2i or i2i".to_owned(),
    ))
}

fn validate_memory_request(
    provider_id: &str,
    request: &GenerationRequest,
    route: BerniniMemoryRoute,
) -> gen_core::Result<Option<String>> {
    if request.features.phases.is_some() {
        return Err(gen_core::Error::Unsupported(
            "Bernini Candle memory scope does not implement multi-phase denoise requests"
                .to_owned(),
        ));
    }
    if request.fps.unwrap_or(Defaults::FPS) != Defaults::FPS
        || request.count != 1
        || !matches!(request.frames, Some(45 | 61 | 77))
    {
        return Err(gen_core::Error::Unsupported(
            "Bernini Candle memory scope requires count1, FPS16, and 45/61/77 frames".to_owned(),
        ));
    }
    let receipt = match route {
        BerniniMemoryRoute::Clip => {
            if request.video_mode.as_deref() != Some("v2v")
                || request.image_reference_count() != 0
                || request.video_clips().len() != 1
                || !matches!(
                    request.conditioning.as_slice(),
                    [Conditioning::VideoClip { .. }]
                )
            {
                return Err(gen_core::Error::Unsupported(
                    "Bernini Candle V2V scope requires exactly one VideoClip and video_mode=v2v"
                        .to_owned(),
                ));
            }
            None
        }
        BerniniMemoryRoute::Images => {
            if request.video_mode.as_deref() != Some("r2v")
                || !request.video_clips().is_empty()
                || !matches!(
                    request.conditioning.as_slice(),
                    [Conditioning::MultiReference { .. }]
                )
            {
                return Err(gen_core::Error::Unsupported(
                    "Bernini Candle R2V scope requires video_mode=r2v and no VideoClip".to_owned(),
                ));
            }
            Some(r2v_reference_receipt(provider_id, request)?)
        }
        BerniniMemoryRoute::ClipAndImages => {
            if request.video_mode.as_deref() != Some("rv2v")
                || request.video_clips().len() != 1
                || !(1..=8).contains(&request.image_reference_count())
                || !matches!(
                    request.conditioning.as_slice(),
                    [
                        Conditioning::VideoClip { .. },
                        Conditioning::MultiReference { .. }
                    ]
                )
            {
                return Err(gen_core::Error::Unsupported(
                    "Bernini Candle RV2V scope requires one normalized VideoClip followed by one MultiReference with 1-8 images"
                        .to_owned(),
                ));
            }
            Some(r2v_reference_receipt(provider_id, request)?)
        }
        BerniniMemoryRoute::MultiClip => Some(mv2v_clip_receipt(provider_id, request)?),
        BerniniMemoryRoute::Ads2v => Some(ads2v_source_receipt(provider_id, request)?),
    };
    validate_geometry(request.width, request.height)?;
    Ok(receipt)
}

/// Validate the public request surface before provider construction. The later memory scope repeats
/// the route-specific check with the actual provider id and retains the matching immutable receipt.
pub(crate) fn validate_request(request: &GenerationRequest) -> gen_core::Result<()> {
    if matches!(request.video_mode.as_deref(), Some("t2i") | Some("i2i")) {
        return validate_still_request(request);
    }
    let route = match request.video_mode.as_deref() {
        Some("v2v") => BerniniMemoryRoute::Clip,
        Some("r2v") => BerniniMemoryRoute::Images,
        Some("rv2v") => BerniniMemoryRoute::ClipAndImages,
        Some("mv2v") => BerniniMemoryRoute::MultiClip,
        Some("ads2v") => BerniniMemoryRoute::Ads2v,
        _ => {
            return Err(gen_core::Error::Unsupported(
                "Bernini Candle memory scope requires an exact supported still or video mode"
                    .to_owned(),
            ))
        }
    };
    validate_memory_request(crate::bernini::MODEL_ID, request, route).map(|_| ())
}

pub(crate) fn validate_public_request(request: &GenerationRequest) -> gen_core::Result<()> {
    validate_request(request)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BerniniMemoryRoute {
    Clip,
    Images,
    ClipAndImages,
    MultiClip,
    Ads2v,
}

fn validate_bernini_request_receipt(
    provider_id: &str,
    route: Option<BerniniMemoryRoute>,
    expected_reference_receipt: Option<&str>,
    request: &GenerationRequest,
) -> gen_core::Result<()> {
    let receipt = if let Some(route) = route {
        validate_memory_request(provider_id, request, route)?
    } else {
        validate_still_request(request)?;
        None
    };
    if receipt.as_deref() != expected_reference_receipt {
        return Err(gen_core::Error::Unsupported(
            "Bernini Candle ordered conditioning sources changed after admission".into(),
        ));
    }
    Ok(())
}

fn normalize_bernini_geometry(
    route: Option<BerniniMemoryRoute>,
    mut geometry: gen_core::MemoryGeometry,
) -> gen_core::MemoryGeometry {
    if matches!(
        route,
        Some(BerniniMemoryRoute::Clip | BerniniMemoryRoute::MultiClip)
    ) {
        geometry.reference_count = 0;
    } else if route == Some(BerniniMemoryRoute::ClipAndImages) {
        geometry.reference_count = geometry.reference_count.saturating_sub(1);
    } else if route == Some(BerniniMemoryRoute::Ads2v) {
        geometry.reference_count = geometry.reference_count.saturating_sub(2);
    }
    geometry
}

fn bernini_route_from_context(
    context: &MemoryRunContext,
) -> gen_core::Result<(bool, Option<BerniniMemoryRoute>)> {
    let is_still = matches!(context.mode.as_key(), "text_to_image" | "edit");
    let route = if is_still {
        None
    } else {
        Some(match context.mode.as_key() {
            "video_to_video" => BerniniMemoryRoute::Clip,
            "reference_to_video" => BerniniMemoryRoute::Images,
            "reference_video_to_video" => BerniniMemoryRoute::ClipAndImages,
            "multi_video_to_video" => BerniniMemoryRoute::MultiClip,
            "ads2v" => BerniniMemoryRoute::Ads2v,
            mode => {
                return Err(gen_core::Error::Unsupported(format!(
                    "Bernini memory scope cannot configure crossed mode {mode}"
                )))
            }
        })
    };
    Ok((is_still, route))
}

fn component_lifetimes_for_provider(provider_id: &str) -> Option<gen_core::ComponentLifetimes> {
    let residency = match provider_id {
        crate::pipeline::MODEL_ID => crate::pipeline::route_renderer().structure.residency,
        crate::bernini::MODEL_ID => crate::bernini::route_full().structure.residency,
        _ => return None,
    };
    Some(gen_core::ComponentLifetimes::from_residency_surface(
        &residency,
    ))
}

/// Seal the load-exact memory contract, or report *why* no contract exists.
///
/// Bernini's provider `load` is lazy (F-097) — a weights-free registry walk resolves the descriptor
/// without touching a snapshot — so a missing or unreadable snapshot must not fail the load. It must
/// however fail *closed* at the memory seams: the `Err(reason)` carried here is the refusal a
/// crossed, corrupted, or unparseable artifact returns from `memory_strategy_safety_check` and
/// `begin_memory_strategy_request`, instead of the previous silent `Accept`.
///
/// The sealed contract carries the same `production_calibration_identity` the registry closure
/// publishes (sc-22738): this is the contract the loaded generator hands to admission and to the
/// SceneWorks worker, so withholding it here made the cell unnameable everywhere that matters.
pub fn contract_for_loaded(
    spec: &LoadSpec,
    provider_id: &str,
) -> Result<(MemoryProviderContract, MemoryNumericTier), String> {
    memory_strategy_contract(provider_id, spec)
        .map(|contract| (contract, tier(spec)))
        .map_err(|error| {
            format!("{provider_id}: no sealed memory receipt for the loaded artifact ({error})")
        })
}

pub fn registered_valid_fixtures(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<MemoryBehaviorFixture>> {
    if !strategy.is_optimized()
        || !matches!(
            contract.capability(strategy).map(|c| &c.support),
            Some(MemoryStrategySupport::Implemented)
        )
    {
        return Ok(Vec::new());
    }
    let mut context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        tier(spec),
        MemoryBehaviorRoute {
            mode: MemoryMode::Other("video_to_video".to_owned()),
            reference_count: 1,
            use_pid: false,
            has_phases: false,
            overlay: Some("provider_video_mode:v2v".to_owned()),
        },
    )?;
    context.geometry.width = 848;
    context.geometry.height = 480;
    context.geometry.frames = 45;
    if let Some(adapter_axis) = adapter_receipt_axis(contract) {
        context.overlay = Some(format!("provider_video_mode:v2v+{adapter_axis}"));
    }
    let mut fixture = MemoryBehaviorFixture::new(context);
    fixture.request.prompt = "weights-free Bernini v2v memory behavior".to_owned();
    fixture.request.video_mode = Some("v2v".into());
    fixture.request.fps = Some(16);
    fixture.request.conditioning.clear();
    fixture.request.conditioning.push(Conditioning::VideoClip {
        frames: vec![gen_core::Image {
            width: 2,
            height: 2,
            pixels: vec![0; 12],
        }],
        frame_idx: 0,
        strength: 1.0,
    });
    let images = vec![
        gen_core::Image {
            width: 40,
            height: 24,
            pixels: vec![1; 40 * 24 * 3],
        },
        gen_core::Image {
            width: 24,
            height: 40,
            pixels: vec![2; 24 * 40 * 3],
        },
    ];
    let mut r2v_request = fixture.request.clone();
    r2v_request.prompt = "weights-free Bernini r2v memory behavior".to_owned();
    r2v_request.video_mode = Some("r2v".into());
    r2v_request.conditioning = vec![Conditioning::MultiReference { images }];
    let reference_axis = r2v_reference_receipt(&contract.provider_id, &r2v_request)?;
    let mut r2v_context = fixture.context.clone();
    r2v_context.mode = MemoryMode::Other("reference_to_video".to_owned());
    r2v_context.geometry.reference_count = 2;
    let mut r2v_axes = vec!["provider_video_mode:r2v".to_owned(), reference_axis];
    if let Some(adapter_axis) = adapter_receipt_axis(contract) {
        r2v_axes.push(adapter_axis);
    }
    r2v_context.overlay = Some(r2v_axes.join("+"));
    let mut rv2v_request = r2v_request.clone();
    rv2v_request.prompt = "weights-free Bernini rv2v memory behavior".to_owned();
    rv2v_request.video_mode = Some("rv2v".into());
    rv2v_request.width = 848;
    rv2v_request.height = 480;
    rv2v_request.frames = Some(45);
    let clip_frame = gen_core::Image {
        width: rv2v_request.width,
        height: rv2v_request.height,
        pixels: vec![3; rv2v_request.width as usize * rv2v_request.height as usize * 3],
    };
    let mut conditioning = std::mem::take(&mut rv2v_request.conditioning);
    let images = match conditioning.pop() {
        Some(Conditioning::MultiReference { images }) if conditioning.is_empty() => images,
        _ => unreachable!("R2V fixture has one MultiReference"),
    };
    rv2v_request.conditioning = vec![
        Conditioning::VideoClip {
            frames: vec![clip_frame; 45],
            frame_idx: 0,
            strength: 1.0,
        },
        Conditioning::MultiReference { images },
    ];
    let rv2v_reference_axis = r2v_reference_receipt(&contract.provider_id, &rv2v_request)?;
    let mut rv2v_context = fixture.context.clone();
    rv2v_context.mode = MemoryMode::Other("reference_video_to_video".to_owned());
    rv2v_context.geometry.reference_count = 3;
    let mut rv2v_axes = vec!["provider_video_mode:rv2v".to_owned(), rv2v_reference_axis];
    if let Some(adapter_axis) = adapter_receipt_axis(contract) {
        rv2v_axes.push(adapter_axis);
    }
    rv2v_context.overlay = Some(rv2v_axes.join("+"));
    let mut mv2v_request = fixture.request.clone();
    mv2v_request.prompt = "weights-free Bernini mv2v memory behavior".to_owned();
    mv2v_request.video_mode = Some("mv2v".into());
    mv2v_request.width = 848;
    mv2v_request.height = 480;
    mv2v_request.frames = Some(45);
    let mv2v_frame = gen_core::Image {
        width: mv2v_request.width,
        height: mv2v_request.height,
        pixels: vec![4; mv2v_request.width as usize * mv2v_request.height as usize * 3],
    };
    mv2v_request.conditioning = (0..2)
        .map(|_| Conditioning::VideoClip {
            frames: vec![mv2v_frame.clone(); 45],
            frame_idx: 0,
            strength: 1.0,
        })
        .collect();
    let mv2v_axis = mv2v_clip_receipt(&contract.provider_id, &mv2v_request)?;
    let mut mv2v_context = fixture.context.clone();
    mv2v_context.mode = MemoryMode::Other("multi_video_to_video".to_owned());
    mv2v_context.geometry.reference_count = 2;
    let mut mv2v_axes = vec!["provider_video_mode:mv2v".to_owned(), mv2v_axis];
    if let Some(adapter_axis) = adapter_receipt_axis(contract) {
        mv2v_axes.push(adapter_axis);
    }
    mv2v_context.overlay = Some(mv2v_axes.join("+"));
    // ADS2V is the one admitted mode whose source ordering this branch changed, so it needs a
    // positive control of its own: [source clip, reference clip, 1-8 ordered images].
    let mut ads2v_request = fixture.request.clone();
    ads2v_request.prompt = "weights-free Bernini ads2v memory behavior".to_owned();
    ads2v_request.video_mode = Some("ads2v".into());
    ads2v_request.width = 848;
    ads2v_request.height = 480;
    ads2v_request.frames = Some(45);
    let ads2v_frame = gen_core::Image {
        width: ads2v_request.width,
        height: ads2v_request.height,
        pixels: vec![5; ads2v_request.width as usize * ads2v_request.height as usize * 3],
    };
    ads2v_request.conditioning = vec![
        Conditioning::VideoClip {
            frames: vec![ads2v_frame.clone(); 45],
            frame_idx: 0,
            strength: 1.0,
        },
        Conditioning::VideoClip {
            frames: vec![ads2v_frame; 45],
            frame_idx: 0,
            strength: 1.0,
        },
        Conditioning::MultiReference {
            images: vec![gen_core::Image {
                width: 40,
                height: 24,
                pixels: vec![6; 40 * 24 * 3],
            }],
        },
    ];
    let ads2v_axis = ads2v_source_receipt(&contract.provider_id, &ads2v_request)?;
    let mut ads2v_context = fixture.context.clone();
    ads2v_context.mode = MemoryMode::Other("ads2v".to_owned());
    ads2v_context.geometry.reference_count = 3;
    let mut ads2v_axes = vec!["provider_video_mode:ads2v".to_owned(), ads2v_axis];
    if let Some(adapter_axis) = adapter_receipt_axis(contract) {
        ads2v_axes.push(adapter_axis);
    }
    ads2v_context.overlay = Some(ads2v_axes.join("+"));
    let load_spec = fixture.load_spec.clone();
    Ok(vec![
        fixture,
        MemoryBehaviorFixture {
            context: r2v_context,
            request: r2v_request,
            load_spec: load_spec.clone(),
        },
        MemoryBehaviorFixture {
            context: rv2v_context,
            request: rv2v_request,
            load_spec: load_spec.clone(),
        },
        MemoryBehaviorFixture {
            context: mv2v_context,
            request: mv2v_request,
            load_spec: load_spec.clone(),
        },
        MemoryBehaviorFixture {
            context: ads2v_context,
            request: ads2v_request,
            load_spec,
        },
    ])
}

pub fn registered_begin_request(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    if contract.provider_id != provider_id {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini behavior registration {provider_id} received crossed contract {}",
            contract.provider_id
        )));
    }
    // The registration's contract factory already validated production assets and sealed their
    // exact receipts. Re-reading them here makes weights-free registry fixtures non-executable and
    // creates a second, racy asset read between contract construction and request configuration.
    // Use the same spec-derived tier as the paired registered safety check; real lazy loads still
    // revalidate their sealed contract at the component-load boundary.
    gen_core::standard_begin_request(
        &MEMORY_PROFILE,
        provider_id,
        spec,
        contract,
        context,
        registered_scope,
    )
}

pub fn registered_prepare_execution(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    if contract.provider_id != provider_id {
        return Err(gen_core::Error::Unsupported(format!(
            "Bernini behavior registration {provider_id} received crossed contract {}",
            contract.provider_id
        )));
    }
    gen_core::standard_prepare_execution(
        &MEMORY_PROFILE,
        provider_id,
        spec,
        contract,
        context,
        registered_execution,
    )
}

fn registered_scope(
    _provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_tier: MemoryNumericTier,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    begin_request(contract, loaded_tier, Device::Cpu, context)
}

fn registered_execution(
    _provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_tier: MemoryNumericTier,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    prepare_execution(contract, loaded_tier, Device::Cpu, context)
}

pub fn begin_request(
    contract: &MemoryProviderContract,
    loaded_tier: MemoryNumericTier,
    device: Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    if let MemorySafetyDecision::Reject { reason } = safety_check(contract, loaded_tier, context) {
        return Err(gen_core::Error::Unsupported(reason));
    }
    let (is_still, route) = bernini_route_from_context(context)?;
    let expected_reference_receipt =
        route.and_then(|_| source_receipt_from_overlay(context.overlay.as_deref()));
    let geometry = normalize_bernini_geometry(route, context.geometry);
    let provider_id = match contract.provider_id.as_str() {
        crate::pipeline::MODEL_ID => crate::pipeline::MODEL_ID,
        crate::bernini::MODEL_ID => crate::bernini::MODEL_ID,
        _ => {
            return Err(gen_core::Error::Unsupported(
                "unknown Bernini provider".into(),
            ))
        }
    };
    let mut config = candle_gen::request_scope::CandleRequestScopeConfig::new(
        provider_id,
        device.clone(),
        geometry,
        contract.generation_memory(&context.selection),
        context.use_pid,
        80,
        |_pid, edge, overlap| validate_decode(Some(edge), Some(overlap)),
    )?;
    config.default_frames = if is_still { 1 } else { DEFAULT_FRAMES_14B };
    config.set_decode_geometry_normalizer(move |geometry| {
        normalize_bernini_geometry(route, geometry)
    });
    config.set_request_validator(move |request| {
        validate_bernini_request_receipt(
            provider_id,
            route,
            expected_reference_receipt.as_deref(),
            request,
        )
    });
    Ok(Some(Box::new(
        candle_gen::request_scope::CandleRequestScopeCore::with_outcome_cleanup(
            config,
            move |_| {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
                )
                .map_err(gen_core::Error::from)
            },
        ),
    )))
}

pub fn prepare_execution(
    contract: &MemoryProviderContract,
    loaded_tier: MemoryNumericTier,
    device: Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    if let MemorySafetyDecision::Reject { reason } = safety_check(contract, loaded_tier, context) {
        return Err(gen_core::Error::Unsupported(reason));
    }
    let (is_still, route) = bernini_route_from_context(context)?;
    let expected_reference_receipt =
        route.and_then(|_| source_receipt_from_overlay(context.overlay.as_deref()));
    let provider_id = match contract.provider_id.as_str() {
        crate::pipeline::MODEL_ID => crate::pipeline::MODEL_ID,
        crate::bernini::MODEL_ID => crate::bernini::MODEL_ID,
        _ => {
            return Err(gen_core::Error::Unsupported(
                "unknown Bernini provider".into(),
            ))
        }
    };
    let sync_device = device.clone();
    let mut plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        provider_id,
        device,
        contract,
        context,
    )?
    .with_component_lifetimes(component_lifetimes_for_provider(provider_id))
    .with_default_frames(if is_still { 1 } else { DEFAULT_FRAMES_14B })
    .with_transformer_blocks(80)?;
    plan.execution.geometry = normalize_bernini_geometry(route, plan.execution.geometry);
    let plan = plan.with_request_validator(move |request| {
        validate_bernini_request_receipt(
            provider_id,
            route,
            expected_reference_receipt.as_deref(),
            request,
        )
    });
    Ok(Some(plan.into_handle_with_action(move |_| {
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(sync_device.clone()),
        )
        .map_err(gen_core::Error::from)
    })))
}

pub fn selected_decode_cap(request: &GenerationRequest) -> CandleResult<Option<u32>> {
    let Some(memory) = request.memory else {
        return Ok(None);
    };
    if !memory.tile_vae_decode {
        if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
            return Err(CandleError::Msg(
                "Bernini decode parameters require bounded decode".into(),
            ));
        }
        return Ok(None);
    }
    validate_decode(memory.decode_tile_edge, memory.decode_overlap)
        .map_err(|error| CandleError::Msg(error.to_string()))?;
    Ok(memory.decode_tile_edge)
}

pub const RENDERER_MEMORY_REGISTRATION: gen_core::MemoryRegistration =
    gen_core::MemoryRegistration {
        provider_id: crate::pipeline::MODEL_ID,
        contract: |spec| memory_strategy_contract(crate::pipeline::MODEL_ID, spec),
        safety_check: registered_safety_check,
    };

pub const FULL_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: crate::bernini::MODEL_ID,
    contract: |spec| memory_strategy_contract(crate::bernini::MODEL_ID, spec),
    safety_check: registered_safety_check,
};

pub const RENDERER_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: crate::pipeline::MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        begin_request: |spec, contract, context| {
            registered_begin_request(crate::pipeline::MODEL_ID, spec, contract, context)
        },
    };

pub const FULL_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: crate::bernini::MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        begin_request: |spec, contract, context| {
            registered_begin_request(crate::bernini::MODEL_ID, spec, contract, context)
        },
    };

pub const fn renderer_memory_execution() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: crate::pipeline::MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        prepare_execution: |spec, contract, context| {
            registered_prepare_execution(crate::pipeline::MODEL_ID, spec, contract, context)
        },
    }
}

pub const fn full_memory_execution() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: crate::bernini::MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        prepare_execution: |spec, contract, context| {
            registered_prepare_execution(crate::bernini::MODEL_ID, spec, contract, context)
        },
    }
}

/// Provider-owned registration hook used by the CUDA catalog and source-derived wiring checks.
///
/// The lifecycle behaviors register unconditionally (as SenseNova and LTX already do): the
/// weights-free fixtures and `begin_request` callback need no CUDA, and gating them behind
/// `cfg(cuda)` left non-CUDA catalog conformance walking a Bernini surface with no lifecycle
/// coverage at all.
pub fn register_memory_strategy(
    registry: gen_core::ProviderRegistryBuilder,
) -> gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(RENDERER_MEMORY_REGISTRATION)
        .register_memory_strategy(FULL_MEMORY_REGISTRATION)
        .register_memory_behavior(RENDERER_MEMORY_BEHAVIOR)
        .register_memory_behavior(FULL_MEMORY_BEHAVIOR)
        .register_memory_execution(renderer_memory_execution())
        .register_memory_execution(full_memory_execution())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{MemoryPhase, MemoryRunOutcome};

    fn weights_free_contract_for(
        provider_id: &str,
        spec: &LoadSpec,
    ) -> gen_core::Result<MemoryProviderContract> {
        crate::route_for_id(provider_id)?.weights_free_memory_contract(spec)
    }

    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(gen_core::WeightsSource::Dir(fixture.path().to_path_buf()));
        let expected = gen_core::MemoryArchitectureFacts {
            // `TransformerConfig::t2v_14b()` — the hardcoded A14B expert geometry `components.rs`
            // loads both experts with. Nothing here is read from a `config.json`, because the
            // loader reads none.
            attention_heads: Some(40),
            head_dim: Some(128),
            transformer_blocks: Some(40),
            // The spatial entry of `patch = (1, 2, 2)` (temporal, height, width).
            patch_size: Some(2),
            // `Vae16Config::wan21().z_dim`, and the z16 VAE's declared strides.
            latent_channels: Some(16),
            vae_spatial_scale: Some(8),
            // Bernini is a VIDEO model: `VAE16_STRIDE_TEMPORAL` is a real axis here, not an absent
            // one (latent `T = (frames - 1) / 4 + 1`).
            vae_temporal_scale: Some(4),
            activation_dtype_width: Some(2),
        };
        for provider_id in [crate::pipeline::MODEL_ID, crate::bernini::MODEL_ID] {
            let contract = crate::route_for_id(provider_id)
                .unwrap()
                .derive_memory_contract_with_overrides(
                    &spec,
                    gen_core::RouteMemoryDerivationMode::Production,
                    Default::default(),
                )
                .unwrap();
            assert_eq!(contract.architecture_facts, expected, "{provider_id}");
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);
        }

        // The registry's contract surface names a sentinel that is not on disk: no pipeline is
        // resolved there, so no axis is knowable and every one stays undeclared.
        let surface = LoadSpec::new(gen_core::WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ));
        assert!(
            weights_free_contract_for(crate::pipeline::MODEL_ID, &surface)
                .unwrap()
                .architecture_facts
                .is_empty()
        );
    }

    fn write_tensor_file(
        path: &Path,
        tensors: &[(&str, safetensors::Dtype, Vec<usize>)],
        metadata: Option<std::collections::HashMap<String, String>>,
    ) {
        let owned = tensors
            .iter()
            .map(|(name, dtype, shape)| {
                let elements = shape.iter().product::<usize>();
                (
                    (*name).to_owned(),
                    *dtype,
                    shape.clone(),
                    vec![0_u8; (elements * dtype.bitsize()).div_ceil(8)],
                )
            })
            .collect::<Vec<_>>();
        let views = owned
            .iter()
            .map(|(name, dtype, shape, bytes)| {
                (
                    name.clone(),
                    safetensors::tensor::TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
                )
            })
            .collect::<BTreeMap<_, _>>();
        safetensors::serialize_to_file(views, metadata, path).unwrap();
    }

    fn write_component_with_marker(
        root: &Path,
        component: &str,
        packing: ComponentPacking,
        marker: ComponentPacking,
    ) {
        let dir = root.join(component);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        match packing {
            ComponentPacking::Dense => write_tensor_file(
                &path,
                &[
                    ("proj_out.weight", safetensors::Dtype::F16, vec![2, 64]),
                    (
                        "blocks.0.attn1.to_q.weight",
                        safetensors::Dtype::BF16,
                        vec![2, 64],
                    ),
                ],
                None,
            ),
            ComponentPacking::Q4 | ComponentPacking::Q8 => {
                let columns = if packing == ComponentPacking::Q4 {
                    8
                } else {
                    16
                };
                write_tensor_file(
                    &path,
                    &[
                        ("proj_out.weight", safetensors::Dtype::U32, vec![2, columns]),
                        ("proj_out.scales", safetensors::Dtype::F16, vec![2, 1]),
                        ("proj_out.biases", safetensors::Dtype::BF16, vec![2, 1]),
                        (
                            "blocks.0.attn1.to_q.weight",
                            safetensors::Dtype::U32,
                            vec![2, columns],
                        ),
                        (
                            "blocks.0.attn1.to_q.scales",
                            safetensors::Dtype::BF16,
                            vec![2, 1],
                        ),
                        (
                            "blocks.0.attn1.to_q.biases",
                            safetensors::Dtype::F32,
                            vec![2, 1],
                        ),
                    ],
                    None,
                );
            }
        }
        let bits = match marker {
            ComponentPacking::Dense => None,
            ComponentPacking::Q4 => Some(4),
            ComponentPacking::Q8 => Some(8),
        };
        if let Some(bits) = bits {
            std::fs::write(
                dir.join("quantize_config.json"),
                format!(r#"{{"bits":{bits},"quantization":{{"group_size":64}}}}"#),
            )
            .unwrap();
        }
    }

    fn write_component(root: &Path, component: &str, packing: ComponentPacking) {
        write_component_with_marker(root, component, packing, packing);
    }

    fn write_full_snapshot(root: &Path, packing: ComponentPacking) {
        for component in ["text_encoder", "connector", "vit_decoder", "vae"] {
            write_component(root, component, ComponentPacking::Dense);
        }
        for component in ["transformer", "transformer_2", "mllm"] {
            write_component(root, component, packing);
        }
    }

    fn write_lora(path: &Path, dtype: safetensors::Dtype, extra_unknown: bool) {
        let mut tensors = vec![
            ("blocks.0.attn1.to_q.lora_A.weight", dtype, vec![2, 64]),
            ("blocks.0.attn1.to_q.lora_B.weight", dtype, vec![2, 2]),
        ];
        if extra_unknown {
            tensors.push(("text_encoder.unused.weight", dtype, vec![128, 128]));
        }
        write_tensor_file(path, &tensors, None);
    }

    fn write_lokr(path: &Path, dtype: safetensors::Dtype) {
        write_tensor_file(
            path,
            &[
                ("blocks.0.attn1.to_q.lokr_w1", dtype, vec![1, 8]),
                ("blocks.0.attn1.to_q.lokr_w2", dtype, vec![2, 8]),
            ],
            Some(std::collections::HashMap::from([
                ("networkType".to_owned(), "lokr".to_owned()),
                ("rank".to_owned(), "2".to_owned()),
                ("alpha".to_owned(), "2".to_owned()),
            ])),
        );
    }

    fn fixture_projections() -> BTreeMap<String, (usize, usize)> {
        BTreeMap::from([("blocks.0.attn1.to_q".to_owned(), (2, 64))])
    }

    #[test]
    fn candle_bernini_declares_missing_attention_and_transformer_rungs() {
        let spec = LoadSpec::new(gen_core::WeightsSource::Dir("/missing".into()));
        let contract = weights_free_contract_for(crate::pipeline::MODEL_ID, &spec).unwrap();
        assert_eq!(
            contract
                .capability(MemoryStrategy::StagedResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::Missing
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedAttention)
                .unwrap()
                .support,
            MemoryStrategySupport::Missing
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::Missing
        );
    }

    #[test]
    fn candle_bernini_decode_cap_is_exactly_admitted() {
        let mut request = GenerationRequest {
            memory: Some(gen_core::GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(512),
                decode_overlap: Some(64),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(selected_decode_cap(&request).unwrap(), Some(512));
        request.memory.as_mut().unwrap().decode_tile_edge = Some(511);
        assert!(selected_decode_cap(&request).is_err());
    }

    #[test]
    fn candle_bernini_scope_rejects_plain_and_wrong_fps_requests() {
        let clip = Conditioning::VideoClip {
            frames: vec![gen_core::Image {
                width: 2,
                height: 2,
                pixels: vec![0; 12],
            }],
            frame_idx: 0,
            strength: 1.0,
        };
        let mut request = GenerationRequest {
            prompt: "v2v".to_owned(),
            width: 848,
            height: 480,
            frames: Some(45),
            fps: Some(16),
            video_mode: Some("v2v".into()),
            conditioning: vec![clip],
            ..Default::default()
        };
        assert!(validate_memory_request(
            crate::bernini::MODEL_ID,
            &request,
            BerniniMemoryRoute::Clip
        )
        .is_ok());
        request.video_mode = None;
        assert!(validate_memory_request(
            crate::bernini::MODEL_ID,
            &request,
            BerniniMemoryRoute::Clip
        )
        .is_err());
        request.video_mode = Some("v2v".into());
        request.fps = Some(24);
        assert!(validate_memory_request(
            crate::bernini::MODEL_ID,
            &request,
            BerniniMemoryRoute::Clip
        )
        .is_err());
    }

    #[test]
    fn candle_bernini_public_validation_keeps_t2i_and_i2i_single_frame_routes() {
        let mut request = GenerationRequest {
            prompt: "still Bernini".to_owned(),
            width: 512,
            height: 512,
            frames: Some(1),
            video_mode: Some("t2i".into()),
            ..Default::default()
        };
        assert!(validate_request(&request).is_ok());

        request.video_mode = Some("i2i".into());
        request.conditioning = vec![Conditioning::MultiReference {
            images: vec![gen_core::Image {
                width: 16,
                height: 16,
                pixels: vec![0; 16 * 16 * 3],
            }],
        }];
        assert!(validate_request(&request).is_ok());

        request.frames = Some(45);
        assert!(validate_request(&request).is_err());
    }

    #[test]
    fn candle_bernini_scope_admits_only_advertised_geometry_and_frames() {
        for &(width, height) in ADVERTISED_GEOMETRIES {
            for frames in [45, 61, 77] {
                let request = GenerationRequest {
                    prompt: "v2v".to_owned(),
                    width,
                    height,
                    frames: Some(frames),
                    fps: Some(16),
                    video_mode: Some("v2v".into()),
                    conditioning: vec![Conditioning::VideoClip {
                        frames: vec![gen_core::Image {
                            width: 2,
                            height: 2,
                            pixels: vec![0; 12],
                        }],
                        frame_idx: 0,
                        strength: 1.0,
                    }],
                    ..Default::default()
                };
                assert!(
                    validate_memory_request(
                        crate::bernini::MODEL_ID,
                        &request,
                        BerniniMemoryRoute::Clip,
                    )
                    .is_ok(),
                    "{width}x{height}/{frames}"
                );
            }
        }
        let mut crossed = GenerationRequest {
            width: 640,
            height: 640,
            frames: Some(45),
            fps: Some(16),
            video_mode: Some("v2v".into()),
            conditioning: vec![Conditioning::VideoClip {
                frames: vec![gen_core::Image {
                    width: 2,
                    height: 2,
                    pixels: vec![0; 12],
                }],
                frame_idx: 0,
                strength: 1.0,
            }],
            ..Default::default()
        };
        assert!(validate_memory_request(
            crate::bernini::MODEL_ID,
            &crossed,
            BerniniMemoryRoute::Clip
        )
        .is_err());
        crossed.width = 848;
        crossed.height = 480;
        crossed.fps = Some(24);
        assert!(validate_memory_request(
            crate::bernini::MODEL_ID,
            &crossed,
            BerniniMemoryRoute::Clip
        )
        .is_err());
    }

    fn r2v_request() -> GenerationRequest {
        GenerationRequest {
            prompt: "ordered subjects".to_owned(),
            width: 848,
            height: 480,
            frames: Some(45),
            fps: Some(16),
            video_mode: Some("r2v".into()),
            conditioning: vec![Conditioning::MultiReference {
                images: vec![
                    gen_core::Image {
                        width: 640,
                        height: 360,
                        pixels: vec![11; 640 * 360 * 3],
                    },
                    gen_core::Image {
                        width: 360,
                        height: 640,
                        pixels: vec![29; 360 * 640 * 3],
                    },
                ],
            }],
            ..Default::default()
        }
    }

    fn rv2v_request() -> GenerationRequest {
        let mut request = r2v_request();
        request.prompt = "ordered clip and subjects".to_owned();
        request.video_mode = Some("rv2v".into());
        let [Conditioning::MultiReference { images }] = request.conditioning.as_mut_slice() else {
            unreachable!()
        };
        let images = std::mem::take(images);
        let frame = gen_core::Image {
            width: request.width,
            height: request.height,
            pixels: vec![7; request.width as usize * request.height as usize * 3],
        };
        request.conditioning = vec![
            Conditioning::VideoClip {
                frames: vec![frame; request.frames.unwrap() as usize],
                frame_idx: 0,
                strength: 1.0,
            },
            Conditioning::MultiReference { images },
        ];
        request
    }

    fn mv2v_request(count: usize) -> GenerationRequest {
        let mut request = rv2v_request();
        request.prompt = "ordered multi-source clips".to_owned();
        request.video_mode = Some("mv2v".into());
        let frame = gen_core::Image {
            width: request.width,
            height: request.height,
            pixels: vec![41; request.width as usize * request.height as usize * 3],
        };
        request.conditioning = (0..count)
            .map(|index| Conditioning::VideoClip {
                frames: vec![
                    gen_core::Image {
                        pixels: vec![41 + index as u8; frame.pixels.len()],
                        ..frame.clone()
                    };
                    45
                ],
                frame_idx: 0,
                strength: 1.0,
            })
            .collect();
        request
    }

    #[test]
    fn candle_mv2v_receipt_binds_count_order_shape_and_source_id_schedule() {
        let two = mv2v_request(2);
        let receipt = mv2v_clip_receipt(crate::bernini::MODEL_ID, &two).unwrap();
        assert!(receipt.contains("count-2:packed-source-tokens-"));
        assert!(receipt.contains("source-ids-1,2"));
        assert_eq!(mv2v_source_ids(5), ["1", "2", "3", "4", "5"]);
        assert_eq!(
            mv2v_source_ids(8),
            ["1", "1.571429", "2.142857", "2.714286", "3.285714", "3.857143", "4.428571", "5"]
        );
        let mut reversed = two.clone();
        reversed.conditioning.reverse();
        assert_ne!(
            receipt,
            mv2v_clip_receipt(crate::bernini::MODEL_ID, &reversed).unwrap()
        );
        assert!(mv2v_clip_receipt(crate::bernini::MODEL_ID, &mv2v_request(1)).is_err());
    }

    #[test]
    fn candle_ads2v_receipt_binds_roles_images_and_three_to_four_source_schedule() {
        let mut request = rv2v_request();
        request.video_mode = Some("ads2v".into());
        let clip = request.conditioning[0].clone();
        let mut images = match request.conditioning.pop() {
            Some(Conditioning::MultiReference { images }) => images,
            _ => unreachable!(),
        };
        images.truncate(1);
        request.conditioning = vec![clip.clone(), clip, Conditioning::MultiReference { images }];
        let Conditioning::VideoClip { frames, .. } = &mut request.conditioning[1] else {
            unreachable!()
        };
        frames[0].pixels[0] ^= 1;
        let three = ads2v_source_receipt(crate::bernini::MODEL_ID, &request).unwrap();
        assert!(three.contains("count-3:") && three.contains("source-ids-1,2,3"));
        let mut swapped = request.clone();
        swapped.conditioning.swap(0, 1);
        assert_ne!(
            three,
            ads2v_source_receipt(crate::bernini::MODEL_ID, &swapped).unwrap()
        );
        let Conditioning::MultiReference { images } = &mut request.conditioning[2] else {
            unreachable!()
        };
        images.push(images[0].clone());
        let four = ads2v_source_receipt(crate::bernini::MODEL_ID, &request).unwrap();
        assert!(four.contains("source-ids-1,1.666667,2.333333,3"));
        assert_eq!(
            source_receipt_from_overlay(Some(&format!("provider_video_mode:ads2v+{four}"))),
            Some(four)
        );
    }

    fn distinct_references(count: usize) -> Vec<gen_core::Image> {
        (0..count)
            .map(|index| gen_core::Image {
                width: 28,
                height: 28,
                pixels: vec![u8::try_from(index + 1).unwrap(); 28 * 28 * 3],
            })
            .collect()
    }

    #[test]
    fn candle_r2v_receipt_binds_order_bytes_and_backend_effective_shapes() {
        let request = r2v_request();
        let receipt = r2v_reference_receipt(crate::bernini::MODEL_ID, &request).unwrap();
        assert_eq!(
            receipt,
            "bernini-r2v-references-v2:backend-candle:source-preprocess-full-vae624-v1:count-2:0:native-640x360;vit-280x168;vae-624x352|1:native-360x640;vit-168x280;vae-352x624+bernini-r2v-request-seal-v1-cd11cf62ec83e85860e1790538062a88b39ae384d2956fd1dc54c0e45d6fa8f5"
        );

        let mut reversed = request.clone();
        let [Conditioning::MultiReference { images }] = reversed.conditioning.as_mut_slice() else {
            unreachable!()
        };
        images.reverse();
        assert_ne!(
            receipt,
            r2v_reference_receipt(crate::bernini::MODEL_ID, &reversed).unwrap()
        );

        let mut duplicate = request;
        let [Conditioning::MultiReference { images }] = duplicate.conditioning.as_mut_slice()
        else {
            unreachable!()
        };
        images[1] = images[0].clone();
        assert!(r2v_reference_receipt(crate::bernini::MODEL_ID, &duplicate).is_ok());

        let mut crossed = r2v_request();
        crossed.conditioning.clear();
        assert!(r2v_reference_receipt(crate::bernini::MODEL_ID, &crossed).is_err());
        crossed.conditioning = vec![Conditioning::Reference {
            image: distinct_references(1).into_iter().next().unwrap(),
            strength: Some(1.0),
        }];
        assert!(r2v_reference_receipt(crate::bernini::MODEL_ID, &crossed).is_err());
    }

    #[test]
    fn candle_r2v_scope_covers_every_public_geometry_duration_and_reference_bound() {
        for count in [1, 8] {
            for (width, height) in ADVERTISED_GEOMETRIES {
                for frames in [45, 61, 77] {
                    let mut request = r2v_request();
                    request.width = *width;
                    request.height = *height;
                    request.frames = Some(frames);
                    request.conditioning = vec![Conditioning::MultiReference {
                        images: distinct_references(count),
                    }];
                    validate_memory_request(
                        crate::bernini::MODEL_ID,
                        &request,
                        BerniniMemoryRoute::Images,
                    )
                    .unwrap_or_else(|error| panic!("{count}/{width}x{height}/{frames}: {error}"));
                }
            }
        }
    }

    #[test]
    fn candle_rv2v_binds_the_composite_packed_surface_and_cannot_borrow_r2v_evidence() {
        let request = rv2v_request();
        for quant in [None, Some(gen_core::Quant::Q4), Some(gen_core::Quant::Q8)] {
            let mut tier_spec = LoadSpec::new(gen_core::WeightsSource::Dir("/missing".into()));
            tier_spec.quantize = quant;
            for provider_id in [crate::pipeline::MODEL_ID, crate::bernini::MODEL_ID] {
                let receipt =
                    r2v_reference_receipt(provider_id, &request).expect("exact RV2V receipt");
                let (total, image_tokens, preprocess) = if provider_id == crate::pipeline::MODEL_ID
                {
                    (22_260, 1_590, "source-preprocess-renderer-output-v1")
                } else {
                    (12_012, 858, "source-preprocess-full-vae624-v1")
                };
                assert!(receipt.contains(&format!(
                    "{preprocess}:count-2:packed-source-tokens-{total}:"
                )));
                assert!(receipt.contains(&format!(";tokens-{image_tokens}")));
                let r2v_receipt = r2v_reference_receipt(provider_id, &r2v_request()).unwrap();
                assert_ne!(receipt, r2v_receipt);
                let contract = weights_free_contract_for(provider_id, &tier_spec).unwrap();
                let mut context =
                    registered_valid_fixtures(&tier_spec, &contract, MemoryStrategy::BoundedDecode)
                        .unwrap()
                        .remove(1)
                        .context;
                context.mode = MemoryMode::Other("reference_video_to_video".to_owned());
                context.geometry.reference_count = 3;
                context.overlay = Some(format!("provider_video_mode:rv2v+{receipt}"));
                assert_eq!(
                    safety_check(&contract, tier(&tier_spec), &context),
                    MemorySafetyDecision::Accept,
                    "{provider_id}/{quant:?}"
                );

                let crossed_provider = if provider_id == crate::pipeline::MODEL_ID {
                    crate::bernini::MODEL_ID
                } else {
                    crate::pipeline::MODEL_ID
                };
                let mut crossed_provider_context = context.clone();
                crossed_provider_context.overlay = Some(format!(
                    "provider_video_mode:rv2v+{}",
                    r2v_reference_receipt(crossed_provider, &request).unwrap()
                ));
                assert!(matches!(
                    safety_check(&contract, tier(&tier_spec), &crossed_provider_context),
                    MemorySafetyDecision::Reject { .. }
                ));

                let mut crossed = context.clone();
                crossed.geometry.reference_count = 2;
                assert!(matches!(
                    safety_check(&contract, tier(&tier_spec), &crossed),
                    MemorySafetyDecision::Reject { .. }
                ));
                crossed = context.clone();
                crossed.geometry.width = 1280;
                crossed.geometry.height = 720;
                assert!(matches!(
                    safety_check(&contract, tier(&tier_spec), &crossed),
                    MemorySafetyDecision::Reject { .. }
                ));
                crossed = context.clone();
                crossed.overlay = crossed.overlay.take().map(|overlay| {
                    overlay.replace(
                        &format!("packed-source-tokens-{total}"),
                        &format!("packed-source-tokens-{}", total + 1),
                    )
                });
                assert!(matches!(
                    safety_check(&contract, tier(&tier_spec), &crossed),
                    MemorySafetyDecision::Reject { .. }
                ));
                crossed = context;
                crossed.mode = MemoryMode::Other("reference_to_video".to_owned());
                assert!(matches!(
                    safety_check(&contract, tier(&tier_spec), &crossed),
                    MemorySafetyDecision::Reject { .. }
                ));
            }
        }

        let spec = LoadSpec::new(gen_core::WeightsSource::Dir("/missing".into()));
        let contract = weights_free_contract_for(crate::bernini::MODEL_ID, &spec).unwrap();
        let mut context =
            registered_valid_fixtures(&spec, &contract, MemoryStrategy::BoundedDecode)
                .unwrap()
                .remove(1)
                .context;
        context.mode = MemoryMode::Other("reference_video_to_video".to_owned());
        context.geometry.reference_count = 3;
        let receipt = r2v_reference_receipt(crate::bernini::MODEL_ID, &request).unwrap();
        context.overlay = Some(format!("provider_video_mode:rv2v+{receipt}"));
        let mut scope = begin_request(&contract, tier(&spec), Device::Cpu, &context)
            .unwrap()
            .expect("RV2V request scope");
        let mut exact = request.clone();
        scope.configure_request(&mut exact).unwrap();
        scope.enter_phase(MemoryPhase::Conditioning).unwrap();
        scope.leave_phase(MemoryPhase::Conditioning).unwrap();
        scope.finish(MemoryRunOutcome::Complete).unwrap();

        let mut scope = begin_request(&contract, tier(&spec), Device::Cpu, &context)
            .unwrap()
            .expect("RV2V request scope");
        let mut canceled = request.clone();
        scope.configure_request(&mut canceled).unwrap();
        scope.enter_phase(MemoryPhase::Conditioning).unwrap();
        scope.leave_phase(MemoryPhase::Conditioning).unwrap();
        scope.finish(MemoryRunOutcome::Canceled).unwrap();

        let mut mutated = request;
        let [Conditioning::VideoClip { frames, .. }, Conditioning::MultiReference { .. }] =
            mutated.conditioning.as_mut_slice()
        else {
            unreachable!()
        };
        frames[0].pixels[0] ^= 1;
        let mut scope = begin_request(&contract, tier(&spec), Device::Cpu, &context)
            .unwrap()
            .expect("RV2V request scope");
        assert!(scope.configure_request(&mut mutated).is_err());
        scope
            .finish(MemoryRunOutcome::Error {
                message: "crossed clip".to_owned(),
            })
            .unwrap();
    }

    /// A crossed / corrupted / unparseable snapshot seals no memory contract. That must refuse at
    /// the provider's memory seams — the previous `Accept` admitted *any* strategy at *any*
    /// geometry on exactly the artifact whose identity could not be read. SVD and SCAIL-2 already
    /// `Reject` here.
    #[test]
    fn a_corrupted_snapshot_refuses_every_admitted_memory_context() {
        for provider_id in [crate::pipeline::MODEL_ID, crate::bernini::MODEL_ID] {
            let root = tempfile::tempdir().unwrap();
            write_full_snapshot(root.path(), ComponentPacking::Q4);
            let spec = LoadSpec::new(gen_core::WeightsSource::Dir(root.path().to_owned()))
                .with_quant(gen_core::Quant::Q4);
            // Baseline: the intact snapshot does seal a contract.
            assert!(
                contract_for_loaded(&spec, provider_id).is_ok(),
                "{provider_id}"
            );

            // The exact context a sealed receipt admits.
            let weights_free = weights_free_contract_for(provider_id, &spec).unwrap();
            let fixtures =
                registered_valid_fixtures(&spec, &weights_free, MemoryStrategy::BoundedDecode)
                    .unwrap();
            let context = fixtures[0].context.clone();
            assert_eq!(
                safety_check(&weights_free, tier(&spec), &context),
                MemorySafetyDecision::Accept,
                "{provider_id}"
            );

            std::fs::write(
                root.path().join("transformer_2/model.safetensors"),
                b"not safetensors",
            )
            .unwrap();
            assert!(
                contract_for_loaded(&spec, provider_id).is_err(),
                "{provider_id}"
            );
            let generator = crate::provider_registry()
                .unwrap()
                .load(provider_id, &spec)
                .unwrap();
            assert!(
                generator.memory_strategy_contract().is_none(),
                "{provider_id}"
            );
            match generator.memory_strategy_safety_check(&context) {
                MemorySafetyDecision::Reject { reason } => assert!(
                    reason.contains("no sealed memory receipt"),
                    "{provider_id}: {reason}"
                ),
                decision => {
                    panic!("{provider_id}: unsealed artifact admitted {decision:?}")
                }
            }
            assert!(
                generator.begin_memory_strategy_request(&context).is_err(),
                "{provider_id}"
            );
        }
    }

    #[test]
    fn candle_implemented_rungs_expose_every_admitted_video_route_lifecycle_fixture() {
        let spec = LoadSpec::new(gen_core::WeightsSource::Dir("/missing".into()));
        for provider_id in [crate::pipeline::MODEL_ID, crate::bernini::MODEL_ID] {
            let contract = weights_free_contract_for(provider_id, &spec).unwrap();
            let fixtures =
                registered_valid_fixtures(&spec, &contract, MemoryStrategy::BoundedDecode).unwrap();
            // Shape, not a pinned count: every mode `route_ok` admits owns exactly one positive
            // control, so adding an admission arm without its fixture reds here.
            let covered: Vec<&str> = fixtures
                .iter()
                .map(|fixture| fixture.context.mode.as_key())
                .collect();
            assert_eq!(
                covered,
                [
                    "video_to_video",
                    "reference_to_video",
                    "reference_video_to_video",
                    "multi_video_to_video",
                    "ads2v",
                ],
                "{provider_id}"
            );
            assert_eq!(fixtures[1].context.geometry.reference_count, 2);
            assert_eq!(fixtures[2].context.geometry.reference_count, 3);
            assert_eq!(fixtures[3].context.geometry.reference_count, 2);
            assert_eq!(fixtures[4].context.geometry.reference_count, 3);
            for fixture in &fixtures {
                assert_eq!(
                    safety_check(&contract, tier(&spec), &fixture.context),
                    MemorySafetyDecision::Accept,
                    "{provider_id}/{}",
                    fixture.context.mode.as_key()
                );
                let mut scope =
                    registered_begin_request(provider_id, &spec, &contract, &fixture.context)
                        .unwrap()
                        .expect("positive-control scope");
                let mut request = fixture.request.clone();
                scope.configure_request(&mut request).unwrap();
                scope.finish(MemoryRunOutcome::Complete).unwrap();

                let mut handle =
                    registered_prepare_execution(provider_id, &spec, &contract, &fixture.context)
                        .unwrap()
                        .expect("positive-control execution handle");
                assert!(handle.execution().component_lifetimes.is_some());
                let mut exec_request = fixture.request.clone();
                handle.apply_to_request(&mut exec_request).unwrap();
                handle.finish(MemoryRunOutcome::Complete).unwrap();
            }

            for outcome in [
                MemoryRunOutcome::Complete,
                MemoryRunOutcome::Canceled,
                MemoryRunOutcome::Error {
                    message: "fixture error".to_owned(),
                },
            ] {
                let mut scope =
                    registered_begin_request(provider_id, &spec, &contract, &fixtures[1].context)
                        .unwrap()
                        .expect("scope");
                let mut request = fixtures[1].request.clone();
                scope.configure_request(&mut request).unwrap();
                scope.enter_phase(MemoryPhase::Conditioning).unwrap();
                scope.leave_phase(MemoryPhase::Conditioning).unwrap();
                scope.finish(outcome.clone()).unwrap();

                let mut handle = registered_prepare_execution(
                    provider_id,
                    &spec,
                    &contract,
                    &fixtures[1].context,
                )
                .unwrap()
                .expect("execution handle");
                let mut exec_request = fixtures[1].request.clone();
                handle.apply_to_request(&mut exec_request).unwrap();
                {
                    use gen_core::PhaseObserver;
                    let id = gen_core::render::RenderPhaseIdentity {
                        pass: 0,
                        phase: 0,
                        geometry: fixtures[1].context.geometry,
                    };
                    let mut observer = handle.execution().observer();
                    observer
                        .on_enter_phase(MemoryPhase::Conditioning, &id)
                        .unwrap();
                    observer.on_leave_phase(MemoryPhase::Conditioning).unwrap();
                }
                handle.finish(outcome).unwrap();
            }

            let mut scope =
                begin_request(&contract, tier(&spec), Device::Cpu, &fixtures[3].context)
                    .unwrap()
                    .expect("MV2V scope");
            let mut request = fixtures[3].request.clone();
            scope.configure_request(&mut request).unwrap();
            let parameters = fixtures[3].context.selection.parameters;
            scope
                .configure_decode(
                    parameters.decode_tile_edge.unwrap(),
                    parameters.decode_overlap.unwrap(),
                    fixtures[3].context.geometry,
                )
                .unwrap();
            scope.finish(MemoryRunOutcome::Complete).unwrap();

            let mut handle =
                prepare_execution(&contract, tier(&spec), Device::Cpu, &fixtures[3].context)
                    .unwrap()
                    .expect("MV2V execution handle");
            let mut exec_request = fixtures[3].request.clone();
            handle.apply_to_request(&mut exec_request).unwrap();
            {
                use gen_core::PhaseObserver;
                let mut observer = handle.execution().observer();
                observer
                    .on_configure_decode(
                        parameters.decode_tile_edge.unwrap(),
                        parameters.decode_overlap.unwrap(),
                        normalize_bernini_geometry(
                            Some(BerniniMemoryRoute::MultiClip),
                            fixtures[3].context.geometry,
                        ),
                    )
                    .unwrap();
            }
            handle.finish(MemoryRunOutcome::Complete).unwrap();
        }
    }

    #[test]
    fn candle_mv2v_safety_rejects_duplicate_crossed_and_malformed_source_axes_before_scope() {
        let spec = LoadSpec::new(gen_core::WeightsSource::Dir("/missing".into()));
        for provider_id in [crate::pipeline::MODEL_ID, crate::bernini::MODEL_ID] {
            let contract = weights_free_contract_for(provider_id, &spec).unwrap();
            let fixtures =
                registered_valid_fixtures(&spec, &contract, MemoryStrategy::BoundedDecode).unwrap();
            let exact = fixtures[3].context.clone();
            assert_eq!(
                safety_check(&contract, tier(&spec), &exact),
                MemorySafetyDecision::Accept,
                "{provider_id}: exact MV2V context"
            );
            let overlay = exact.overlay.clone().unwrap();
            let mv2v_axis = overlay
                .split('+')
                .find(|axis| is_mv2v_receipt_axis(axis))
                .unwrap();
            let mv2v_seal = overlay
                .split('+')
                .find(|axis| axis.starts_with(MV2V_SEAL_DOMAIN))
                .unwrap();
            let r2v_overlay = fixtures[1].context.overlay.as_deref().unwrap();
            let r2v_axis = r2v_overlay
                .split('+')
                .find(|axis| is_reference_receipt_axis(axis))
                .unwrap();
            let r2v_seal = r2v_overlay
                .split('+')
                .find(|axis| axis.starts_with(R2V_REFERENCE_SEAL_DOMAIN))
                .unwrap();

            for invalid_overlay in [
                format!("{overlay}+{mv2v_axis}"),
                format!("{overlay}+{mv2v_seal}"),
                format!("{overlay}+{r2v_axis}+{r2v_seal}"),
                format!(
                    "provider_video_mode:mv2v+{MV2V_RECEIPT_DOMAIN}:backend-candle:malformed+{MV2V_SEAL_DOMAIN}-bad"
                ),
            ] {
                let mut crossed = exact.clone();
                crossed.overlay = Some(invalid_overlay);
                assert!(matches!(
                    safety_check(&contract, tier(&spec), &crossed),
                    MemorySafetyDecision::Reject { .. }
                ));
            }
        }
    }

    #[test]
    fn candle_r2v_scope_refuses_crossed_mode_and_post_admission_mutation() {
        let spec = LoadSpec::new(gen_core::WeightsSource::Dir("/missing".into()));
        let contract = weights_free_contract_for(crate::bernini::MODEL_ID, &spec).unwrap();
        let fixture = registered_valid_fixtures(&spec, &contract, MemoryStrategy::BoundedDecode)
            .unwrap()
            .remove(1);
        let mut empty_phases = fixture.request.clone();
        empty_phases.features.phases = Some(Vec::new());
        assert!(validate_memory_request(
            crate::bernini::MODEL_ID,
            &empty_phases,
            BerniniMemoryRoute::Images
        )
        .is_err());
        let mut crossed = fixture.request.clone();
        crossed.video_mode = Some("v2v".into());
        assert!(validate_memory_request(
            crate::bernini::MODEL_ID,
            &crossed,
            BerniniMemoryRoute::Images
        )
        .is_err());

        let mut scope = begin_request(&contract, tier(&spec), Device::Cpu, &fixture.context)
            .unwrap()
            .expect("scope");
        let mut mutated = fixture.request.clone();
        let [Conditioning::MultiReference { images }] = mutated.conditioning.as_mut_slice() else {
            unreachable!()
        };
        images[0].pixels[0] ^= 1;
        assert!(scope.configure_request(&mut mutated).is_err());
        scope
            .finish(MemoryRunOutcome::Error {
                message: "crossed references".to_owned(),
            })
            .unwrap();

        let mut scope = begin_request(&contract, tier(&spec), Device::Cpu, &fixture.context)
            .unwrap()
            .expect("scope");
        let mut phased = fixture.request;
        phased.features.phases = Some(vec![gen_core::GenerationPhase {
            steps: 1,
            ..Default::default()
        }]);
        assert!(scope.configure_request(&mut phased).is_err());
        scope
            .finish(MemoryRunOutcome::Error {
                message: "crossed phases".to_owned(),
            })
            .unwrap();
    }

    #[test]
    fn candle_bernini_loaded_contract_prices_shared_adapter_per_expert_and_exact_tier() {
        let root = tempfile::tempdir().unwrap();
        write_full_snapshot(root.path(), ComponentPacking::Q4);
        let adapter = root.path().join("adapter.safetensors");
        write_lora(&adapter, safetensors::Dtype::F16, true);
        let high_adapter = root.path().join("high-adapter.safetensors");
        write_lokr(&high_adapter, safetensors::Dtype::BF16);
        let projections = fixture_projections();
        let adapter_bytes = read_adapter_receipt(
            &gen_core::AdapterSpec::new(adapter.clone(), 0.5, gen_core::AdapterKind::Lora),
            &[&projections, &projections],
        )
        .unwrap()
        .applied_f32_bytes;
        let high_bytes = read_adapter_receipt(
            &gen_core::AdapterSpec::new(high_adapter.clone(), 1.0, gen_core::AdapterKind::Lokr),
            &[&projections],
        )
        .unwrap()
        .applied_f32_bytes;
        assert_eq!(adapter_bytes, 1_056, "F16 shared factors retain F32 twice");
        assert_eq!(
            high_bytes, 96,
            "BF16 LoKr factors retain their built F32 form"
        );
        let mut spec = LoadSpec::new(gen_core::WeightsSource::Dir(root.path().to_owned()))
            .with_quant(gen_core::Quant::Q4);
        spec.adapters = vec![
            gen_core::AdapterSpec::new(adapter, 0.5, gen_core::AdapterKind::Lora),
            gen_core::AdapterSpec {
                path: high_adapter,
                scale: 1.0,
                kind: gen_core::AdapterKind::Lokr,
                moe_expert: Some(gen_core::MoeExpert::High),
                pass_scales: None,
            },
        ];
        let contract = memory_strategy_contract(crate::bernini::MODEL_ID, &spec).unwrap();
        // sc-22737: a plain load publishes a per-(provider, tier) identity, but an OVERLAID one
        // does not — the adapter factors are a second residency an anchor on the plain ladder never
        // measured, and `adapter_identity` is what names them.
        assert_eq!(contract.calibration, None);
        assert_eq!(
            contract.asset_facts.overlay_bytes,
            adapter_bytes + high_bytes
        );
        assert!(contract.formula.uses(MemoryFormulaVariable::OverlayBytes));
        assert!(contract.resident_components().iter().any(|component| {
            component.kind == MemoryComponentKind::AdapterStack
                && component.resident_bytes == adapter_bytes + high_bytes
                && component.id.contains("digest=sha256:")
                && component.id.contains("scale_bits=3f000000")
                && component.id.contains("expert=Some(High)")
                && component.id.contains("applied_f32_bytes=")
        }));
        let stale = LoadSpec::new(gen_core::WeightsSource::Dir(root.path().to_owned()));
        assert!(memory_strategy_contract(crate::bernini::MODEL_ID, &stale).is_err());
    }

    #[test]
    fn adapter_receipt_binds_every_load_knob_and_post_read_artifact() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("adapter.safetensors");
        write_lora(&path, safetensors::Dtype::F16, false);
        let projections = fixture_projections();
        let base =
            gen_core::AdapterSpec::new(path.clone(), 0.123_456_79, gen_core::AdapterKind::Lora);
        let base_id = read_adapter_receipt(&base, &[&projections])
            .unwrap()
            .identity();
        assert!(base_id.contains(&format!("scale_bits={:08x}", base.scale.to_bits())));
        assert!(base_id.contains("pass_scale_bits=none"));
        assert!(base_id.contains("expert=None"));
        assert!(base_id.contains("artifact_bytes="));
        assert!(base_id.contains("applied_f32_bytes=528"));
        assert!(base_id.contains("stable=true"));

        let mut crossed_scale = base.clone();
        crossed_scale.scale = f32::from_bits(base.scale.to_bits() + 1);
        let mut crossed_pass = base.clone();
        crossed_pass.pass_scales = Some(vec![0.25, 0.75]);
        let crossed_high = base.clone().with_moe_expert(gen_core::MoeExpert::High);
        let mut crossed_kind = base.clone();
        crossed_kind.kind = gen_core::AdapterKind::Lokr;
        for crossed in [&crossed_scale, &crossed_pass, &crossed_high, &crossed_kind] {
            let result = read_adapter_receipt(crossed, &[&projections]);
            if crossed.kind == gen_core::AdapterKind::Lokr {
                assert!(result.is_err(), "kind/file disagreement must fail closed");
            } else {
                assert_ne!(result.unwrap().identity(), base_id);
            }
        }
        assert!(read_adapter_receipt(&crossed_pass, &[&projections])
            .unwrap()
            .identity()
            .contains(&format!(
                "pass_scale_bits={:08x}/{:08x}",
                0.25_f32.to_bits(),
                0.75_f32.to_bits()
            )));

        // A post-receipt artifact mutation cannot borrow the old identity, even when the file stays
        // valid safetensors and happens to retain the same filesystem path.
        write_lora(&path, safetensors::Dtype::BF16, true);
        let mutated_id = read_adapter_receipt(&base, &[&projections])
            .unwrap()
            .identity();
        assert_ne!(mutated_id, base_id);
        assert!(mutated_id.contains("applied_f32_bytes=528"));

        let unapplied = root.path().join("unapplied.safetensors");
        write_tensor_file(
            &unapplied,
            &[(
                "unknown.branch.weight",
                safetensors::Dtype::F16,
                vec![64, 64],
            )],
            None,
        );
        let unapplied = gen_core::AdapterSpec::new(unapplied, 1.0, gen_core::AdapterKind::Lora);
        assert!(
            read_adapter_receipt(&unapplied, &[&projections]).is_err(),
            "a valid adapter container with no factors applied to the selected expert must fail closed"
        );

        let second = root.path().join("second.safetensors");
        write_lora(&second, safetensors::Dtype::BF16, false);
        let mut stack = LoadSpec::new(gen_core::WeightsSource::Dir(root.path().to_owned()));
        stack.adapters = vec![
            base,
            gen_core::AdapterSpec::new(second, 1.0, gen_core::AdapterKind::Lora)
                .with_moe_expert(gen_core::MoeExpert::Low),
        ];
        let (_, multi) =
            adapter_identity(&stack, ComponentPacking::Q4, &projections, &projections).unwrap();
        assert_eq!(
            adapter_identity(&stack, ComponentPacking::Q4, &projections, &projections)
                .unwrap()
                .0,
            1_584,
            "shared retained f32 factors are installed on both experts and Low-targeted factors once"
        );
        assert_eq!(multi.matches("artifact=safetensors").count(), 2);
        assert!(multi.contains("expert=Some(Low)"));
    }

    #[test]
    fn dense_folded_adapters_keep_exact_identity_but_zero_independent_residency() {
        let root = tempfile::tempdir().unwrap();
        write_full_snapshot(root.path(), ComponentPacking::Dense);
        let shared = root.path().join("shared.safetensors");
        let low = root.path().join("low.safetensors");
        write_lora(&shared, safetensors::Dtype::F16, true);
        write_lokr(&low, safetensors::Dtype::BF16);
        let mut spec = LoadSpec::new(gen_core::WeightsSource::Dir(root.path().to_owned()));
        spec.adapters = vec![
            gen_core::AdapterSpec::new(shared, 0.75, gen_core::AdapterKind::Lora),
            gen_core::AdapterSpec::new(low, 1.25, gen_core::AdapterKind::Lokr)
                .with_moe_expert(gen_core::MoeExpert::Low),
        ];
        let contract = memory_strategy_contract(crate::bernini::MODEL_ID, &spec).unwrap();
        assert_eq!(contract.asset_facts.overlay_bytes, 0);
        let receipt = contract
            .resident_components()
            .iter()
            .find(|component| component.kind == MemoryComponentKind::AdapterStack)
            .expect("dense folded stack retains request identity");
        assert_eq!(receipt.resident_bytes, 0);
        assert_eq!(receipt.id.matches("artifact=safetensors").count(), 2);
        assert!(receipt.id.contains("expert=Some(Low)"));
    }

    #[test]
    fn component_receipt_uses_only_direct_parseable_loader_evidence() {
        let root = tempfile::tempdir().unwrap();
        write_full_snapshot(root.path(), ComponentPacking::Q4);
        let mut spec = LoadSpec::new(gen_core::WeightsSource::Dir(root.path().to_owned()))
            .with_quant(gen_core::Quant::Q4);
        assert!(memory_strategy_contract(crate::bernini::MODEL_ID, &spec).is_ok());

        // A stale marker cannot upgrade dense direct weights.
        write_component(root.path(), "transformer", ComponentPacking::Dense);
        std::fs::write(
            root.path().join("transformer/quantize_config.json"),
            r#"{"bits":4}"#,
        )
        .unwrap();
        assert!(memory_strategy_contract(crate::bernini::MODEL_ID, &spec).is_err());

        // Restore the direct tier, then add a foreign nested container. Recursive byte counters
        // would price it even though component_vb never opens it.
        write_component(root.path(), "transformer", ComponentPacking::Q4);
        let nested = root.path().join("transformer/foreign");
        std::fs::create_dir_all(&nested).unwrap();
        write_tensor_file(
            &nested.join("model.safetensors"),
            &[("proj_out.scales", safetensors::Dtype::F16, vec![2, 1])],
            None,
        );
        assert!(memory_strategy_contract(crate::bernini::MODEL_ID, &spec).is_err());
        std::fs::remove_dir_all(nested).unwrap();

        // A `.safetensors` suffix is not evidence unless the direct artifact parses.
        std::fs::write(
            root.path().join("transformer_2/model.safetensors"),
            b"not safetensors",
        )
        .unwrap();
        assert!(memory_strategy_contract(crate::bernini::MODEL_ID, &spec).is_err());

        // Mixed expert tiers are rejected even if each marker is internally plausible.
        write_component(root.path(), "transformer_2", ComponentPacking::Q8);
        spec.quantize = Some(gen_core::Quant::Q4);
        assert!(memory_strategy_contract(crate::bernini::MODEL_ID, &spec).is_err());
    }

    // ------------------------------------------------------------------------------------------
    // sc-22737 (epic sc-22723 E1/E4): the per-(provider, tier) production identity on the Candle
    // lane. Before it this crate published `None` for every load, so no anchor could name a Candle
    // Bernini cell at all and the lane was unmeasurable rather than merely unmeasured.
    // ------------------------------------------------------------------------------------------

    fn bernini_candle_tier_spec(root: &Path, packing: ComponentPacking) -> LoadSpec {
        let spec = LoadSpec::new(gen_core::WeightsSource::Dir(root.to_owned()));
        match packing {
            ComponentPacking::Dense => spec,
            ComponentPacking::Q4 => spec.with_quant(gen_core::Quant::Q4),
            ComponentPacking::Q8 => spec.with_quant(gen_core::Quant::Q8),
        }
    }

    /// Six cells — two providers x three shipped tiers — and six DISTINCT identities, each of which
    /// reaches the production contract rather than merely the table.
    #[test]
    fn every_provider_and_tier_publishes_a_distinct_candle_identity() {
        let mut seen = std::collections::BTreeSet::new();
        for packing in [
            ComponentPacking::Dense,
            ComponentPacking::Q4,
            ComponentPacking::Q8,
        ] {
            let root = tempfile::tempdir().unwrap();
            write_full_snapshot(root.path(), packing);
            let spec = bernini_candle_tier_spec(root.path(), packing);
            for provider in [crate::pipeline::MODEL_ID, crate::bernini::MODEL_ID] {
                let contract = memory_strategy_contract(provider, &spec).unwrap();
                let identity = contract
                    .calibration
                    .as_ref()
                    .unwrap_or_else(|| panic!("{provider} {packing:?} publishes an identity"));
                assert_eq!(identity.load_shape, spec.load_shape);
                assert!(
                    seen.insert(identity.fingerprint.clone()),
                    "{provider} {packing:?} reuses {}",
                    identity.fingerprint
                );
                // The lane is part of the key: a Candle cell may never collide with its MLX twin.
                assert!(
                    identity.fingerprint.contains("-candle-"),
                    "{}",
                    identity.fingerprint
                );
                assert_ne!(identity.fingerprint, STATIC_CALIBRATION);
            }
        }
        assert_eq!(seen.len(), 6);
    }

    /// **The tier is proven by the artifact, not asked for.** A q8 snapshot requested as q4 never
    /// reaches the identity at all — `production_assets` refuses it — so a crossed request can
    /// never publish the identity of a tier the weights do not carry.
    #[test]
    fn a_crossed_tier_request_publishes_no_candle_identity() {
        let root = tempfile::tempdir().unwrap();
        write_full_snapshot(root.path(), ComponentPacking::Q8);
        let crossed = bernini_candle_tier_spec(root.path(), ComponentPacking::Q4);
        assert!(memory_strategy_contract(crate::bernini::MODEL_ID, &crossed).is_err());

        let honest = bernini_candle_tier_spec(root.path(), ComponentPacking::Q8);
        assert_eq!(
            memory_strategy_contract(crate::bernini::MODEL_ID, &honest)
                .unwrap()
                .calibration
                .unwrap()
                .fingerprint,
            "bernini-image-q8-candle-dual-expert-ladder-v1"
        );

        // An unknown provider is refused by name before any identity is minted.
        assert!(memory_strategy_contract("not_a_bernini", &honest).is_err());
    }

    /// **sc-22738: the LOADED contract and the registry closure are one publication, not two.**
    ///
    /// sc-22737 put the identity on `memory_strategy_contract` only. `contract_for_loaded` — the
    /// seam a real load seals, the one a loaded generator publishes and the SceneWorks worker reads
    /// — still passed `None`, so all six production cells were anonymous where it counted and the
    /// candle Bernini campaign could not record a single one.
    ///
    /// Comparing the WHOLE contract, not just the identity string, is what makes this a drift
    /// guard: the two seams share one derivation, so any future divergence in tier, load shape, or
    /// asset facts reds here too. `validate_loaded_contract` is asserted in the same loop because
    /// it re-derives the sealed contract around the lazy component load and compares it by value —
    /// publishing an identity the validator withheld would refuse every adapter-free render.
    #[test]
    fn the_loaded_contract_publishes_the_same_identity_as_the_registry_closure() {
        let mut seen = std::collections::BTreeSet::new();
        for packing in [
            ComponentPacking::Dense,
            ComponentPacking::Q4,
            ComponentPacking::Q8,
        ] {
            let root = tempfile::tempdir().unwrap();
            write_full_snapshot(root.path(), packing);
            let spec = bernini_candle_tier_spec(root.path(), packing);
            for provider in [crate::pipeline::MODEL_ID, crate::bernini::MODEL_ID] {
                let declared = memory_strategy_contract(provider, &spec).unwrap();
                let (loaded, loaded_tier) = contract_for_loaded(&spec, provider).unwrap();
                let identity = loaded.calibration.as_ref().unwrap_or_else(|| {
                    panic!("loaded {provider} {packing:?} publishes no calibration identity")
                });
                assert_eq!(
                    Some(identity),
                    declared.calibration.as_ref(),
                    "{provider} {packing:?} drifts between the loaded seam and the closure"
                );
                assert_eq!(identity.load_shape, spec.load_shape);
                assert_ne!(
                    identity.fingerprint, STATIC_CALIBRATION,
                    "{provider} {packing:?} seals the weights-free string"
                );
                assert_eq!(
                    loaded, declared,
                    "{provider} {packing:?} seals a different contract than it declares"
                );
                seen.insert(identity.fingerprint.clone());
                // The lazy-load re-derivation must reproduce what was sealed, identity included.
                validate_loaded_contract(provider, &spec, &loaded, loaded_tier).unwrap();
            }
        }
        assert_eq!(
            seen.len(),
            6,
            "six cells, six distinct identities: {seen:?}"
        );
    }

    /// The weights-free declaration surface can never publish a production string.
    #[test]
    fn the_candle_weights_free_declaration_cannot_publish_a_production_string() {
        let root = tempfile::tempdir().unwrap();
        write_full_snapshot(root.path(), ComponentPacking::Q4);
        let spec = bernini_candle_tier_spec(root.path(), ComponentPacking::Q4);
        for provider in [crate::pipeline::MODEL_ID, crate::bernini::MODEL_ID] {
            let declared = weights_free_contract_for(provider, &spec)
                .unwrap()
                .calibration
                .unwrap()
                .fingerprint;
            assert_eq!(declared, STATIC_CALIBRATION);
            assert_ne!(
                memory_strategy_contract(provider, &spec)
                    .unwrap()
                    .calibration
                    .unwrap()
                    .fingerprint,
                declared
            );
        }
    }

    #[test]
    fn packed_tier_and_resident_bytes_come_from_tensor_geometry_not_the_marker() {
        let q4 = tempfile::tempdir().unwrap();
        write_full_snapshot(q4.path(), ComponentPacking::Q4);
        let q4_spec = LoadSpec::new(gen_core::WeightsSource::Dir(q4.path().to_owned()))
            .with_quant(gen_core::Quant::Q4);
        let (q4_contract, q4_tier) =
            contract_for_loaded(&q4_spec, crate::pipeline::MODEL_ID).unwrap();
        assert_eq!(q4_tier.quant, Some(gen_core::Quant::Q4));
        assert_eq!(q4_contract.asset_facts.transformer_bytes, 320);

        let q8 = tempfile::tempdir().unwrap();
        write_full_snapshot(q8.path(), ComponentPacking::Q8);
        let q8_spec = LoadSpec::new(gen_core::WeightsSource::Dir(q8.path().to_owned()))
            .with_quant(gen_core::Quant::Q8);
        let (q8_contract, q8_tier) =
            contract_for_loaded(&q8_spec, crate::pipeline::MODEL_ID).unwrap();
        assert_eq!(q8_tier.quant, Some(gen_core::Quant::Q8));
        assert_eq!(q8_contract.asset_facts.transformer_bytes, 544);
        assert!(
            q8_contract.asset_facts.transformer_bytes > q4_contract.asset_facts.transformer_bytes
        );

        write_component_with_marker(
            q8.path(),
            "transformer",
            ComponentPacking::Q8,
            ComponentPacking::Q4,
        );
        assert!(memory_strategy_contract(crate::pipeline::MODEL_ID, &q8_spec).is_err());
        write_component_with_marker(
            q4.path(),
            "transformer_2",
            ComponentPacking::Q4,
            ComponentPacking::Q8,
        );
        assert!(memory_strategy_contract(crate::pipeline::MODEL_ID, &q4_spec).is_err());
    }

    #[test]
    fn lazy_load_rejects_post_contract_adapter_mutation() {
        let root = tempfile::tempdir().unwrap();
        write_full_snapshot(root.path(), ComponentPacking::Q4);
        let adapter = root.path().join("adapter.safetensors");
        write_lora(&adapter, safetensors::Dtype::F16, false);
        let mut spec = LoadSpec::new(gen_core::WeightsSource::Dir(root.path().to_owned()))
            .with_quant(gen_core::Quant::Q4);
        spec.adapters.push(gen_core::AdapterSpec::new(
            adapter.clone(),
            0.5,
            gen_core::AdapterKind::Lora,
        ));
        let (sealed, tier) = contract_for_loaded(&spec, crate::pipeline::MODEL_ID).unwrap();
        validate_loaded_contract(crate::pipeline::MODEL_ID, &spec, &sealed, tier).unwrap();

        // Same path and still-loadable LoRA, but different bytes after provider construction. The
        // before/after guard used by the lazy component load compares against the sealed contract.
        write_lora(&adapter, safetensors::Dtype::BF16, true);
        let error =
            validate_loaded_contract(crate::pipeline::MODEL_ID, &spec, &sealed, tier).unwrap_err();
        assert!(error.to_string().contains("changed after"), "{error}");
        let refreshed = memory_strategy_contract(crate::pipeline::MODEL_ID, &spec).unwrap();
        assert_ne!(refreshed, sealed);
    }
}

#[cfg(test)]
mod fingerprint_pin_tests {
    use super::*;

    /// sc-27307: every production calibration fingerprint this lane publishes, pinned byte for byte
    /// before the spelling moved into a `MemoryFingerprintTable`.
    #[test]
    fn production_calibration_fingerprints_are_pinned() {
        let spec = LoadSpec::new(gen_core::WeightsSource::Dir("/pin".into()));
        for (provider_id, route) in [
            (crate::bernini::MODEL_ID, "image"),
            (crate::pipeline::MODEL_ID, "renderer"),
        ] {
            for (packing, tier) in [
                (ComponentPacking::Dense, "bf16"),
                (ComponentPacking::Q4, "q4"),
                (ComponentPacking::Q8, "q8"),
            ] {
                assert_eq!(
                    production_calibration_fingerprint(provider_id, &spec, packing).as_deref(),
                    Some(format!("bernini-{route}-{tier}-candle-dual-expert-ladder-v1").as_str())
                );
            }
        }
        assert_eq!(
            production_calibration_fingerprint("not_bernini", &spec, ComponentPacking::Q4),
            None
        );
        let mut adapted = spec.clone();
        adapted.adapters.push(gen_core::AdapterSpec::new(
            "/pin/lora.safetensors".into(),
            1.0,
            gen_core::AdapterKind::Lora,
        ));
        assert_eq!(
            production_calibration_fingerprint(
                crate::bernini::MODEL_ID,
                &adapted,
                ComponentPacking::Dense
            ),
            None
        );
    }
}
