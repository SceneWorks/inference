//! The Normalized Attention Guidance declaration of the LTX-2.x AudioVideo DiT, shared by the Candle
//! and MLX providers (SW-F405 / SW-7522).
//!
//! The LTX block attends text in two cross-attentions: the video stream's `attn2` (video context)
//! and the audio stream's `audio_attn2` (audio context). NAG guides only the video one, and only
//! the generated video rows of it:
//!
//! | Rows | Role |
//! |---|---|
//! | Generated video grid tokens (denoise mask exactly `1`) and DFR generated-keyframe slots | [`NagRole::Target`](gen_core::nag::NagRole::Target): guided |
//! | In-place first-frame / keyframe tokens (mask `< 1`), and every appended clip, reference and IC-LoRA control token | [`NagRole::Shared`](gen_core::nag::NagRole::Shared): positive result only |
//! | Audio tokens | Not part of the call: the audio text cross-attention stays positive-only |
//!
//! The keys are the positive video context followed by the negative video context, so the call is
//! [`NagLayout::new`] with the video query roles above and `[positive, negative]` keys. Only the
//! shared op splits and reduces; the providers build the layout with [`video_text_nag_layout`].
//!
//! The distilled checkpoints have no classifier-free guidance at all, so NAG is always admissible
//! there ([`ltx_distilled_nag_capability`]). The dev checkpoint's stage one is the fixed
//! CFG + STG + modality guider, which a request cannot turn off: it declares no capability and the
//! shared policy refuses NAG with a typed `Unsupported`.

use std::collections::BTreeSet;

use gen_core::nag::{NagLayout, NagSpan};
use gen_core::{
    Capabilities, Error, GenerationRequest, NagCapability, NagRequestShape, NagVideoRows,
    NagWorkspace, Result,
};

use crate::ltx_dfr::{self, DfrTileRange, MAX_TEMPORAL_UPSAMPLE_ROUNDS, TILE_LEAD_SEGMENTS};
use crate::ltx_plan::{
    LtxModelFamily, LtxRenderPlan, LtxVariant, MemoryBudgetDomainKey, LTX_MAX_FRAMES,
    LTX_TEMPORAL_SCALE,
};

/// Extra activation geometry of NAG on the LTX-2.x video text cross-attention: the 4096-wide video
/// trunk with its 16384-wide feed-forward, the 4096-wide connector output the negative context is
/// held at, the longest prompt either backend encodes (MLX: 1024 Gemma tokens; Candle: 256), f32
/// attention, and one latent token per 32 output pixels. It prices one frame of target rows;
/// [`LTX_NAG_VIDEO_ROWS`] multiplies them by the clip's latent frames.
pub const LTX_NAG_WORKSPACE: NagWorkspace = NagWorkspace {
    hidden_size: 4096,
    intermediate_size: 16384,
    text_embedding_width: 4096,
    max_text_tokens: 1024,
    max_edit_text_tokens: 1024,
    activation_element_bytes: 4,
    image_patch_edge: 32,
};

/// The temporal row law of the LTX-2.x video stream: the causal VAE encodes the first frame alone
/// and then [`LTX_TEMPORAL_SCALE`] frames per latent frame, the
/// DiT patch is one latent frame deep, and every forward carries the whole clip.
pub const LTX_NAG_VIDEO_ROWS: NagVideoRows =
    NagVideoRows::new(crate::ltx_plan::LTX_TEMPORAL_SCALE, 1);

/// NAG on a distilled LTX-2.x route: the route reads no classifier-free guidance (`guidance` is
/// refused by the shared floor), so the default is CFG off and NAG is always admissible.
pub const fn ltx_distilled_nag_capability() -> NagCapability {
    NagCapability::new(1.0, 1.0)
        .with_workspace(LTX_NAG_WORKSPACE)
        .with_video_rows(LTX_NAG_VIDEO_ROWS)
}

/// The typed refusal of NAG on the LTX-2.5 dev checkpoint, shared by both providers: its stage one
/// is the fixed four-branch CFG + STG + modality-isolation guider, which NAG cannot replace and a
/// request cannot turn off.
pub const LTX_DEV_NAG_REFUSAL: &str =
    "ltx_2_5 dev: NAG is unavailable because the dev checkpoint's fixed CFG + STG guider cannot be \
     turned off; use the distilled checkpoint for NAG";

/// Roles of the video query rows of one sample, in token order, from its per-token denoise mask,
/// the length of its generated grid (`target_tokens`, the leading rows) and the token range of its
/// generated-keyframe slots (DFR), if any.
///
/// A grid row the sampler generates outright (mask exactly `1.0`) and a generated-keyframe slot are
/// guided targets. An in-place first frame or keyframe (mask below one) and every row appended
/// after the grid as conditioning (a clip, reference, IC-LoRA control or DFR anchor token, whatever
/// its strength) is shared: it attends the positive text only and is never guided. Adjacent rows
/// of one role form one span.
pub fn video_nag_rows(
    denoise_mask: &[f32],
    target_tokens: usize,
    generated_slots: Option<std::ops::Range<usize>>,
) -> Vec<NagSpan> {
    let mut spans: Vec<NagSpan> = Vec::new();
    for (row, &value) in denoise_mask.iter().enumerate() {
        let generated = (row < target_tokens && value == 1.0)
            || generated_slots
                .as_ref()
                .is_some_and(|slots| slots.contains(&row));
        let span = if generated {
            NagSpan::target(1)
        } else {
            NagSpan::shared(1)
        };
        match spans.last_mut() {
            Some(last) if last.role == span.role => last.rows += 1,
            _ => spans.push(span),
        }
    }
    spans
}

/// [`video_nag_rows`] of a `[batch, rows]` mask read back in row-major order. Every sample must
/// declare the same roles: one layout describes every sample of a call.
pub fn video_nag_rows_batched(
    denoise_mask: &[f32],
    batch: usize,
    target_tokens: usize,
    generated_slots: Option<std::ops::Range<usize>>,
) -> gen_core::Result<Vec<NagSpan>> {
    if batch == 0 || !denoise_mask.len().is_multiple_of(batch) {
        return Err(gen_core::Error::Msg(format!(
            "ltx NAG: a {}-value denoise mask does not split into {batch} samples",
            denoise_mask.len()
        )));
    }
    let rows = denoise_mask.len() / batch;
    if target_tokens > rows {
        return Err(gen_core::Error::Msg(format!(
            "ltx NAG: {target_tokens} generated rows in a {rows}-row video stream"
        )));
    }
    let roles = |sample: &[f32]| video_nag_rows(sample, target_tokens, generated_slots.clone());
    let first = roles(&denoise_mask[..rows]);
    if denoise_mask
        .chunks_exact(rows.max(1))
        .any(|sample| roles(sample) != first)
    {
        return Err(gen_core::Error::Msg(
            "ltx NAG: the samples of one call condition different video rows".into(),
        ));
    }
    Ok(first)
}

/// The layout of one guided video text cross-attention: q = the video rows with their `rows`
/// roles, k = `[positive context, negative context]`.
pub fn video_text_nag_layout(
    rows: &[NagSpan],
    positive_text_rows: usize,
    negative_text_rows: usize,
) -> gen_core::Result<NagLayout> {
    NagLayout::new(
        rows.to_vec(),
        [
            NagSpan::positive(positive_text_rows),
            NagSpan::negative(negative_text_rows),
        ],
    )
}

/// The backend-owned facts an LTX request's run geometry depends on: the route the provider
/// validates and plans with, its default fps, and the clip length it renders when a request omits
/// `frames` and sets no `auto_duration` (Candle `DEFAULT_FRAMES`, MLX one frame).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LtxNagRoute {
    pub family: LtxModelFamily,
    pub variant: LtxVariant,
    pub domain: MemoryBudgetDomainKey,
    /// The fps the provider renders `req` at (its default when `req.fps` is unset).
    pub fps: f32,
    pub omitted_frames: u32,
    pub has_temporal_upsampler: bool,
}

/// The DFR canvas a provider renders for a resolved frame count: the (possibly padded) canvas and
/// the pixel positions of the generated-keyframe slots appended beside its grid. Each backend
/// resolves it with the same function its render path uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LtxDfrCanvas {
    pub canvas_frames: u32,
    pub keyframe_positions: Vec<i64>,
}

/// One guided video text cross-attention geometry of an LTX render: the canvas its grid runs at,
/// its guided token frames (grid latent frames plus generated-keyframe slots, one latent frame of
/// rows each) and the shared rows packed beside them (IC-LoRA clip and DFR anchor tokens).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LtxNagForward {
    pub width: u32,
    pub height: u32,
    pub target_token_frames: u64,
    pub shared_rows: u64,
}

impl LtxNagForward {
    /// The output frame count whose [`LTX_NAG_VIDEO_ROWS`] token frames are exactly
    /// [`Self::target_token_frames`]: the shape the shared NAG price reads.
    pub fn priced_frames(&self) -> u32 {
        let token_frames = u32::try_from(self.target_token_frames.max(1)).unwrap_or(u32::MAX);
        (token_frames - 1)
            .saturating_mul(LTX_TEMPORAL_SCALE)
            .saturating_add(1)
    }
}

/// The clip length an LTX provider plans before any weight loads: `req.frames` when set; else,
/// with `auto_duration`, the frames of its `max_seconds` bound (the duration head can only predict
/// shorter), capped at [`LTX_MAX_FRAMES`] exactly as the provider's validation bounds it; else the
/// provider's own default clip.
pub fn ltx_nag_request_frames(
    req: &GenerationRequest,
    fps: f32,
    omitted_frames: u32,
) -> Result<u32> {
    let auto_duration = req
        .extensions
        .ltx
        .as_ref()
        .and_then(|ext| ext.auto_duration);
    match (req.frames, auto_duration) {
        (Some(frames), _) => Ok(frames),
        (None, Some(range)) => Ok(crate::duration_head::resolve_auto_duration_frames(
            range.max_seconds,
            fps,
            range,
            LTX_TEMPORAL_SCALE,
        )?
        .min(LTX_MAX_FRAMES)),
        (None, None) => Ok(omitted_frames),
    }
}

/// The tiles of every DFR temporal round, in the order the backends' `run_temporal_rounds`
/// denoises them: each round doubles the canvas, re-tiles it on the carried seams with
/// [`ltx_dfr::tile_ranges`] (`2^round` tiles) and carries the seams plus that round's slot
/// positions into the next one.
pub fn ltx_dfr_round_tiles(
    keyframe_positions: &[i64],
    canvas_frames: i64,
    rounds: u32,
) -> Result<Vec<Vec<DfrTileRange>>> {
    if rounds > MAX_TEMPORAL_UPSAMPLE_ROUNDS {
        return Err(Error::Msg(format!(
            "ltx dfr: temporal_upsample_rounds must be 0..={MAX_TEMPORAL_UPSAMPLE_ROUNDS}, got \
             {rounds}"
        )));
    }
    let temporal_scale = i64::from(LTX_TEMPORAL_SCALE);
    let mut carry = keyframe_positions.to_vec();
    let mut num_frames = canvas_frames;
    let mut rounds_tiles = Vec::with_capacity(rounds as usize);
    for round in 1..=rounds {
        if carry.is_empty() {
            return Err(Error::Msg(format!(
                "ltx dfr: temporal round {round}: missing carry-forward keyframes"
            )));
        }
        num_frames = ltx_dfr::temporal_upsampled_frames(num_frames);
        let seams: Vec<i64> = carry.iter().map(|position| 2 * position).collect();
        let tiles = ltx_dfr::tile_ranges(
            &seams,
            num_frames,
            1usize << round,
            temporal_scale,
            TILE_LEAD_SEGMENTS,
        )?;
        let mut next: BTreeSet<i64> = seams.into_iter().collect();
        next.extend(
            tiles
                .iter()
                .flat_map(|tile| tile.slot_kf_global.iter().copied()),
        );
        carry = next.into_iter().collect();
        rounds_tiles.push(tiles);
    }
    Ok(rounds_tiles)
}

/// Latent frames of a `frames`-frame conditioning clip under the causal VAE (an off-grid length
/// rounds up, so the count never falls short).
fn clip_latent_frames(frames: usize) -> u64 {
    let frames = u64::try_from(frames.max(1)).unwrap_or(u64::MAX);
    (frames - 1).div_ceil(u64::from(LTX_TEMPORAL_SCALE)) + 1
}

/// Every guided video text cross-attention geometry `req` runs, from the plan's `canvas_frames`
/// and the backend's DFR canvas (`None` off DFR).
///
/// Off DFR: stage one at half resolution with every IC-LoRA clip and the replace-person control
/// clip appended as shared rows, then stage two at full resolution. On DFR: both stages with the
/// generated-keyframe slots as targets, then every temporal-round tile at full resolution with its
/// slots as targets and its seam anchors as shared rows. Replace-latent keyframes sit inside the
/// grid, which is already counted.
pub fn ltx_nag_forwards(
    workspace: &NagWorkspace,
    req: &GenerationRequest,
    canvas_frames: u32,
    dfr: Option<&LtxDfrCanvas>,
) -> Result<Vec<LtxNagForward>> {
    let (width, height) = (req.width, req.height);
    let (half_width, half_height) = (width / 2, height / 2);
    let latent_frames = |frames: u32| u64::from((frames.max(1) - 1) / LTX_TEMPORAL_SCALE) + 1;
    let Some(dfr) = dfr else {
        let clip_frames = req
            .video_clips()
            .iter()
            .map(|clip| clip_latent_frames(clip.frames.len()))
            .chain(
                req.control_clip()
                    .map(|control| clip_latent_frames(control.frames.len())),
            )
            .fold(0u64, u64::saturating_add);
        let grid = latent_frames(canvas_frames);
        return Ok(vec![
            LtxNagForward {
                width: half_width,
                height: half_height,
                target_token_frames: grid,
                shared_rows: clip_frames
                    .saturating_mul(workspace.frame_target_rows(half_width, half_height)),
            },
            LtxNagForward {
                width,
                height,
                target_token_frames: grid,
                shared_rows: 0,
            },
        ]);
    };
    let slots = u64::try_from(dfr.keyframe_positions.len()).unwrap_or(u64::MAX);
    let grid = latent_frames(dfr.canvas_frames.max(canvas_frames));
    let mut forwards = vec![
        LtxNagForward {
            width: half_width,
            height: half_height,
            target_token_frames: grid.saturating_add(slots),
            shared_rows: 0,
        },
        LtxNagForward {
            width,
            height,
            target_token_frames: grid.saturating_add(slots),
            shared_rows: 0,
        },
    ];
    let rounds = req
        .extensions
        .ltx
        .as_ref()
        .and_then(|ext| ext.temporal_upsample_rounds)
        .unwrap_or(0);
    let frame_rows = workspace.frame_target_rows(width, height);
    for tiles in ltx_dfr_round_tiles(
        &dfr.keyframe_positions,
        i64::from(dfr.canvas_frames),
        rounds,
    )? {
        forwards.extend(tiles.iter().map(|tile| LtxNagForward {
            width,
            height,
            target_token_frames: (tile.latent_frames() + tile.slot_kf_global.len()) as u64,
            shared_rows: (tile.anchor_kf_global.len() as u64).saturating_mul(frame_rows),
        }));
    }
    Ok(forwards)
}

/// Extra live bytes `req`'s active NAG adds to an LTX-2.x render (SW-7522), on either backend: the
/// provider's `Generator::request_nag_workspace_bytes`.
///
/// `Ok(None)` without doing any other work when the request carries no active NAG or the route
/// declares no workspace; the dev variant refuses an active request with
/// [`LTX_DEV_NAG_REFUSAL`], and a route whose NAG policy refuses it returns that typed error.
///
/// Otherwise the geometry is the provider's own: the clip length from
/// [`ltx_nag_request_frames`], the [`LtxRenderPlan`] its generate path builds (so a request the
/// plan refuses returns the plan's error), and `dfr_canvas`, the backend's own DFR canvas resolver
/// for those frames. Every guided forward of [`ltx_nag_forwards`] runs one after another, so the
/// price is the largest one's.
pub fn ltx_request_nag_workspace_bytes(
    capabilities: &Capabilities,
    route: LtxNagRoute,
    req: &GenerationRequest,
    dfr_canvas: impl FnOnce(u32) -> Result<Option<LtxDfrCanvas>>,
) -> Result<Option<u64>> {
    if route.variant == LtxVariant::Dev && req.active_nag().is_some() {
        return Err(Error::Unsupported(LTX_DEV_NAG_REFUSAL.into()));
    }
    let Some(config) = capabilities.resolve_nag(req)? else {
        return Ok(None);
    };
    if !config.is_active() {
        return Ok(None);
    }
    let Some(workspace) = capabilities.nag.and_then(|nag| nag.workspace) else {
        return Ok(None);
    };
    let frames = ltx_nag_request_frames(req, route.fps, route.omitted_frames)?;
    let plan = LtxRenderPlan::from_generation_request(
        route.family,
        route.variant,
        route.domain,
        req,
        frames,
        route.fps,
        route.has_temporal_upsampler,
    )?;
    let dfr = dfr_canvas(frames)?;
    let mut price = None;
    for forward in ltx_nag_forwards(&workspace, req, plan.canvas_frames, dfr.as_ref())? {
        let bytes = gen_core::nag_request_workspace_bytes(
            capabilities,
            req,
            NagRequestShape::of(req)
                .with_canvas(forward.width, forward.height)
                .with_frames(forward.priced_frames())
                .with_reference_tokens(forward.shared_rows),
        )?;
        price = price.max(bytes);
    }
    Ok(price)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::nag::{NagBranch, NagOutput};

    #[test]
    fn generated_rows_are_targets_and_conditioning_rows_are_shared() {
        // Grid [first frame (strength 1) x2, partial keyframe (strength 0.4), two generated rows],
        // then an appended IC/control clip row and a DFR generated-keyframe slot row.
        let rows = video_nag_rows(&[0.0, 0.0, 0.6, 1.0, 1.0, 0.0, 1.0], 5, Some(6..7));
        assert_eq!(
            rows,
            vec![
                NagSpan::shared(3),
                NagSpan::target(2),
                NagSpan::shared(1),
                NagSpan::target(1),
            ]
        );
        let layout = video_text_nag_layout(&rows, 5, 3).unwrap();
        assert_eq!((layout.query_rows(), layout.key_rows()), (7, 8));
        assert_eq!(layout.target_rows(), 3);
        // Conditioning rows attend the positive text only and keep the positive result.
        assert_eq!(layout.query_ranges(NagBranch::Negative), vec![3..5, 6..7]);
        assert_eq!(layout.key_ranges(NagBranch::Positive), vec![0..5]);
        assert_eq!(layout.key_ranges(NagBranch::Negative), vec![5..8]);
        assert_eq!(
            layout.outputs(),
            vec![
                (NagOutput::Positive, 0..3),
                (NagOutput::Guided, 3..5),
                (NagOutput::Positive, 5..6),
                (NagOutput::Guided, 6..7),
            ]
        );
        // Unconditioned text-to-video guides every row.
        let t2v = video_text_nag_layout(&video_nag_rows(&[1.0; 4], 4, None), 5, 3).unwrap();
        assert_eq!(t2v, NagLayout::cross(4, 5, 3).unwrap());
        // An appended clip at strength 0 (mask 1) is still conditioning, never a target.
        assert_eq!(
            video_nag_rows(&[1.0, 1.0, 1.0], 2, None),
            vec![NagSpan::target(2), NagSpan::shared(1)]
        );
    }

    #[test]
    fn an_all_conditioning_call_and_mismatched_samples_are_refused() {
        // A call with no generated row has nothing to guide.
        let rows = video_nag_rows(&[0.0, 0.5], 2, None);
        assert!(video_text_nag_layout(&rows, 5, 3).is_err());
        let one = video_nag_rows(&[1.0], 1, None);
        assert!(video_text_nag_layout(&one, 0, 3).is_err());
        assert!(video_text_nag_layout(&one, 5, 0).is_err());

        assert_eq!(
            video_nag_rows_batched(&[0.0, 1.0, 0.0, 1.0], 2, 2, None).unwrap(),
            vec![NagSpan::shared(1), NagSpan::target(1)]
        );
        assert!(video_nag_rows_batched(&[0.0, 1.0, 1.0, 1.0], 2, 2, None).is_err());
        assert!(video_nag_rows_batched(&[1.0; 3], 2, 1, None).is_err());
        assert!(video_nag_rows_batched(&[1.0; 3], 0, 1, None).is_err());
        assert!(video_nag_rows_batched(&[1.0; 4], 2, 3, None).is_err());
    }

    fn distilled_capabilities() -> Capabilities {
        Capabilities {
            nag: Some(ltx_distilled_nag_capability()),
            ..Capabilities::default()
        }
    }

    fn route(omitted_frames: u32) -> LtxNagRoute {
        LtxNagRoute {
            family: LtxModelFamily::Ltx25,
            variant: LtxVariant::Distilled,
            domain: MemoryBudgetDomainKey::DeviceVram,
            fps: 24.0,
            omitted_frames,
            has_temporal_upsampler: true,
        }
    }

    fn nag_request(frames: Option<u32>, phi: f32) -> GenerationRequest {
        let mut req = GenerationRequest {
            prompt: "a quiet moonlit harbor".into(),
            width: 512,
            height: 512,
            frames,
            ..Default::default()
        };
        req.features.nag = Some(gen_core::NagConfig {
            negative_prompt: "static, blurry".into(),
            phi,
            ..Default::default()
        });
        req
    }

    /// A backend DFR resolver of the Candle shape: the padded segment canvas plus the evenly
    /// spaced count slots, sorted and deduplicated.
    fn dfr_canvas(req: &GenerationRequest, frames: u32) -> Result<Option<LtxDfrCanvas>> {
        let ltx = req.extensions.ltx.as_ref();
        let count = ltx.and_then(|ext| ext.num_generated_keyframes).unwrap_or(0);
        let rounds = ltx
            .and_then(|ext| ext.temporal_upsample_rounds)
            .unwrap_or(0);
        if count == 0 && rounds == 0 {
            return Ok(None);
        }
        let (canvas, _, mut positions) =
            ltx_dfr::resolve_canvas(i64::from(frames), i64::from(LTX_TEMPORAL_SCALE))?;
        positions.extend(ltx_dfr::evenly_spaced_keyframe_positions(count, canvas));
        positions.sort_unstable();
        positions.dedup();
        Ok(Some(LtxDfrCanvas {
            canvas_frames: canvas as u32,
            keyframe_positions: positions,
        }))
    }

    fn price(omitted_frames: u32, req: &GenerationRequest) -> Result<Option<u64>> {
        ltx_request_nag_workspace_bytes(
            &distilled_capabilities(),
            route(omitted_frames),
            req,
            |frames| dfr_canvas(req, frames),
        )
    }

    fn clip_image() -> gen_core::media::Image {
        gen_core::media::Image {
            width: 8,
            height: 8,
            pixels: vec![127; 8 * 8 * 3],
        }
    }

    #[test]
    fn omitted_and_auto_duration_frames_price_the_clip_the_provider_renders() {
        // The default refuses an unset clip length; the provider prices its own default clip.
        let omitted = nag_request(None, 4.0);
        assert!(gen_core::nag_request_workspace_bytes(
            &distilled_capabilities(),
            &omitted,
            NagRequestShape::of(&omitted)
        )
        .is_err());
        for default in [49, 1] {
            let priced = price(default, &omitted)
                .unwrap()
                .expect("active NAG is priced");
            assert_eq!(
                Some(priced),
                price(default, &nag_request(Some(default), 4.0)).unwrap()
            );
        }
        assert!(price(49, &omitted).unwrap() > price(1, &omitted).unwrap());

        // auto_duration prices its max-duration bound, never the omitted default.
        let mut auto = nag_request(None, 4.0);
        let range = gen_core::duration_head::AutoDurationRange {
            min_seconds: 1.0,
            max_seconds: 5.0,
        };
        auto.extensions.ltx_mut().auto_duration = Some(range);
        let bound = crate::duration_head::resolve_auto_duration_frames(
            range.max_seconds,
            24.0,
            range,
            LTX_TEMPORAL_SCALE,
        )
        .unwrap()
        .min(LTX_MAX_FRAMES);
        assert_eq!(ltx_nag_request_frames(&auto, 24.0, 1).unwrap(), bound);
        assert!(bound > 49);
        let mut explicit = auto.clone();
        explicit.frames = Some(bound);
        assert_eq!(price(1, &auto).unwrap(), price(1, &explicit).unwrap());
        assert!(price(1, &auto).unwrap() > price(49, &nag_request(Some(49), 4.0)).unwrap());
        // An explicit frame count always wins over the duration bound.
        explicit.frames = Some(17);
        assert_eq!(ltx_nag_request_frames(&explicit, 24.0, 1).unwrap(), 17);
    }

    #[test]
    fn dfr_prices_the_padded_canvas_the_slots_and_every_temporal_tile() {
        let caps = distilled_capabilities();
        let workspace = LTX_NAG_WORKSPACE;
        // 153 frames pad to a 161-frame DFR canvas (32-frame segments).
        let mut temporal = nag_request(Some(153), 4.0);
        temporal.extensions.ltx_mut().temporal_upsample_rounds = Some(1);
        let canvas = dfr_canvas(&temporal, 153).unwrap().unwrap();
        assert_eq!(canvas.canvas_frames, 161);
        let forwards = ltx_nag_forwards(&workspace, &temporal, 153, Some(&canvas)).unwrap();
        // Stage two: 21 latent frames of the padded canvas + 5 seam slots, above the 20 latent
        // frames of the raw request.
        assert_eq!(forwards[1].target_token_frames, 21 + 5);
        assert!(forwards
            .iter()
            .all(|forward| forward.target_token_frames > 20));
        // Two round-one tiles, each with its slots as targets and its seam anchors shared.
        let tiles = ltx_dfr_round_tiles(&canvas.keyframe_positions, 161, 1).unwrap();
        assert_eq!(tiles.len(), 1);
        assert_eq!(forwards.len(), 2 + tiles[0].len());
        for (forward, tile) in forwards[2..].iter().zip(&tiles[0]) {
            assert_eq!(
                forward.target_token_frames,
                (tile.latent_frames() + tile.slot_kf_global.len()) as u64
            );
            assert_eq!(
                forward.shared_rows,
                tile.anchor_kf_global.len() as u64 * workspace.frame_target_rows(512, 512)
            );
        }
        let plain = price(49, &nag_request(Some(153), 4.0)).unwrap().unwrap();
        let dfr = price(49, &temporal).unwrap().unwrap();
        assert!(
            dfr > plain,
            "the padded canvas, slots and tiles price above the raw clip"
        );
        let largest = forwards
            .iter()
            .map(|forward| {
                gen_core::nag_request_workspace_bytes(
                    &caps,
                    &temporal,
                    NagRequestShape::of(&temporal)
                        .with_canvas(forward.width, forward.height)
                        .with_frames(forward.priced_frames())
                        .with_reference_tokens(forward.shared_rows),
                )
                .unwrap()
                .unwrap()
            })
            .max();
        assert_eq!(Some(dfr), largest);

        // A single-segment canvas's round-one tile spans the whole doubled clip plus its slot and
        // its terminal anchor: more rows than stage two, which the price covers.
        let mut short = nag_request(Some(25), 4.0);
        short.extensions.ltx_mut().temporal_upsample_rounds = Some(2);
        let canvas = dfr_canvas(&short, 25).unwrap().unwrap();
        let forwards = ltx_nag_forwards(&workspace, &short, 25, Some(&canvas)).unwrap();
        let stage_two = forwards[1].target_token_frames;
        assert!(forwards[2..]
            .iter()
            .any(|tile| tile.target_token_frames > stage_two && tile.shared_rows > 0));
    }

    #[test]
    fn round_tiles_follow_the_reference_tiling() {
        // The 121-frame canvas: two round-one tiles, then four round-two tiles on the merged bag
        // (the goldens of `ltx_dfr`'s tile tests).
        let (canvas, _, positions) = ltx_dfr::resolve_canvas(121, 8).unwrap();
        let rounds = ltx_dfr_round_tiles(&positions, canvas, 2).unwrap();
        assert_eq!(rounds.len(), 2);
        let brief = |tiles: &[DfrTileRange]| -> Vec<(i64, i64)> {
            tiles
                .iter()
                .map(|tile| (tile.pixel_start, tile.pixel_end))
                .collect()
        };
        assert_eq!(brief(&rounds[0]), vec![(0, 144), (96, 240)]);
        assert_eq!(
            brief(&rounds[1]),
            vec![(0, 144), (96, 288), (240, 384), (336, 480)]
        );
        assert_eq!(rounds[1][1].anchor_kf_global, vec![96, 144, 192, 240, 288]);
        assert!(ltx_dfr_round_tiles(&positions, canvas, 3).is_err());
        assert!(ltx_dfr_round_tiles(&[], canvas, 1).is_err());
        assert!(ltx_dfr_round_tiles(&[], canvas, 0).unwrap().is_empty());
    }

    #[test]
    fn generated_keyframes_add_targets_and_control_clips_add_shared_rows() {
        let base = nag_request(Some(49), 4.0);
        let plain = price(49, &base).unwrap().unwrap();

        let mut keyframes = base.clone();
        keyframes.extensions.ltx_mut().num_generated_keyframes = Some(2);
        let canvas = dfr_canvas(&keyframes, 49).unwrap().unwrap();
        let forwards = ltx_nag_forwards(&LTX_NAG_WORKSPACE, &keyframes, 49, Some(&canvas)).unwrap();
        // 7 latent frames + the canvas seams and the two count slots.
        assert_eq!(
            forwards[1].target_token_frames,
            7 + canvas.keyframe_positions.len() as u64
        );
        assert!(price(49, &keyframes).unwrap().unwrap() > plain);

        // A replace-person control clip is appended in stage one only, at half resolution: a
        // 57-frame clip packs 8 latent frames beside a 9-frame request's 2, so stage one's
        // 2/4 + 8/4 = 2.5 full frames of rows outgrow stage two's 2.
        let short = nag_request(Some(9), 4.0);
        let mut control = short.clone();
        control
            .conditioning
            .push(gen_core::Conditioning::ControlClip {
                frames: vec![clip_image(); 57],
                mask: vec![clip_image(); 57],
                masking_strength: 1.0,
                start_frame: 0,
                mode: gen_core::ReplacementMode::FaceOnly,
            });
        let forwards = ltx_nag_forwards(&LTX_NAG_WORKSPACE, &control, 9, None).unwrap();
        assert_eq!(
            forwards[0],
            LtxNagForward {
                width: 256,
                height: 256,
                target_token_frames: 2,
                shared_rows: 8 * LTX_NAG_WORKSPACE.frame_target_rows(256, 256),
            }
        );
        assert_eq!(forwards[1].shared_rows, 0);
        assert!(price(49, &control).unwrap().unwrap() > price(49, &short).unwrap().unwrap());
        // A short clip stays inside stage two's rows, which the price already covers.
        let mut small = base.clone();
        small.conditioning = control.conditioning.clone();
        if let Some(gen_core::Conditioning::ControlClip { frames, mask, .. }) =
            small.conditioning.first_mut()
        {
            frames.truncate(17);
            mask.truncate(17);
        }
        let forwards = ltx_nag_forwards(&LTX_NAG_WORKSPACE, &small, 49, None).unwrap();
        assert_eq!(
            forwards[0].shared_rows,
            3 * LTX_NAG_WORKSPACE.frame_target_rows(256, 256)
        );
        assert_eq!(price(49, &small).unwrap().unwrap(), plain);
    }

    #[test]
    fn inactive_nag_costs_nothing_and_dev_or_off_grid_requests_are_refused() {
        // Inactive NAG returns before any geometry is resolved.
        for req in [
            nag_request(Some(49), 0.0),
            GenerationRequest {
                features: Default::default(),
                ..nag_request(Some(49), 4.0)
            },
        ] {
            assert_eq!(
                ltx_request_nag_workspace_bytes(
                    &distilled_capabilities(),
                    route(49),
                    &req,
                    |_| -> Result<Option<LtxDfrCanvas>> { panic!("no geometry for inactive NAG") },
                )
                .unwrap(),
                None
            );
        }

        // The dev checkpoint's fixed guider refuses active NAG typed.
        let dev = LtxNagRoute {
            variant: LtxVariant::Dev,
            ..route(49)
        };
        match ltx_request_nag_workspace_bytes(
            &Capabilities::default(),
            dev,
            &nag_request(Some(49), 4.0),
            |_| Ok(None),
        ) {
            Err(Error::Unsupported(message)) => assert_eq!(message, LTX_DEV_NAG_REFUSAL),
            other => panic!("dev NAG must refuse typed, got {other:?}"),
        }
        assert_eq!(
            ltx_request_nag_workspace_bytes(
                &Capabilities::default(),
                dev,
                &nag_request(Some(49), 0.0),
                |_| Ok(None),
            )
            .unwrap(),
            None
        );

        // Frames off the 1 + 8k grid return the plan's error.
        match price(49, &nag_request(Some(50), 4.0)) {
            Err(Error::Msg(message)) => assert!(message.contains("frames % 8 == 1"), "{message}"),
            other => panic!("off-grid frames must return the plan's error, got {other:?}"),
        }
    }

    #[test]
    fn the_distilled_capability_is_cfg_free_with_a_valid_workspace() {
        let capability = ltx_distilled_nag_capability();
        assert!(capability.cfg_is_off(None, None));
        assert!(!capability.cfg_is_off(Some(3.0), None));
        assert!(LTX_NAG_WORKSPACE.is_valid());
        assert_eq!(capability.workspace, Some(LTX_NAG_WORKSPACE));
        // The workspace counts every latent frame of the clip: 121 frames are 16 latent frames.
        assert_eq!(capability.video, Some(LTX_NAG_VIDEO_ROWS));
        assert_eq!(LTX_NAG_VIDEO_ROWS.guided_token_frames(121), 16);
        let one_frame = LTX_NAG_WORKSPACE.frame_target_rows(768, 512);
        assert_eq!(
            capability.incremental_workspace_bytes(768, 512, Some(121), 1, 256, 256, 0),
            Some(LTX_NAG_WORKSPACE.incremental_target_workspace_bytes(
                16 * one_frame,
                1,
                256,
                256,
                0
            ))
        );
    }
}
