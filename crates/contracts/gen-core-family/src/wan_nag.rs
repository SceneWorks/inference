//! Normalized Attention Guidance (NAG) on the Wan video DiTs, shared by the MLX and Candle providers
//! of Wan 2.2 TI2V-5B, the Wan 2.2 A14B T2V/I2V pair, Wan-VACE, Wan 2.2 VACE-Fun A14B, SCAIL-2 and
//! the two Bernini routes (SW-7522, SW-7521).
//!
//! Every Wan block reads the prompt only through its text cross-attention, so NAG is the
//! cross-attention form ([`gen_core::nag::NagLayout::cross`] generalised by [`cross_layout`]): the
//! keys and values are the positive prompt's followed by the negative prompt's, and the queries are
//! the video tokens. Only generated video tokens are guided. Tokens that carry conditioning keep the
//! ordinary positive-prompt result ([`NagSpan::shared`] queries):
//!
//! | Route | Unguided query rows |
//! |---|---|
//! | TI2V-5B with a reference image or keyframes | the latent frames the clean conditioning is pinned to (first frame, last frame, any keyframe) |
//! | A14B I2V | none: the image enters by channel concatenation, every token is generated |
//! | VACE, VACE-Fun | the leading reference-image latent frames; the VACE control blocks run unguided |
//! | SCAIL-2 | the reference-character, extra-character and driving-pose tokens, and the clean history frames of a continuation window |
//! | Bernini renderer, full Bernini and Bernini Image | every packed source segment (reference images, video clips, the source video of an edit) ahead of the target |
//!
//! Image cross-attention (SCAIL-2's CLIP `k_img`/`v_img`) is a separate unguided call added after the
//! guided text term, as the [`gen_core::nag`] table prescribes. The A14B experts each project the
//! negative prompt through their own text embedder, so the expert that runs a step always reads its
//! own negative keys.
//!
//! NAG replaces classifier-free guidance: every route declares CFG off at `guidance == 1.0`.

use gen_core::nag::{NagLayout, NagSpan};
use gen_core::{
    Conditioning, GenerationRequest, ModelDescriptor, NagCapability, NagConfig, NagExecutionReport,
    NagVideoRows, NagWorkspace, Result,
};

/// UMT5-XXL caption rows per prompt; Wan pads every caption to this length.
pub const WAN_TEXT_TOKENS: u32 = 512;
/// UMT5-XXL hidden width.
const UMT5_WIDTH: u32 = 4096;

/// Workspace of one Wan DiT. `text_embedding_width` prices what one negative caption row holds for
/// the whole render: its projected context row plus its key and value in every block, because the
/// negative K/V is prepared once and retained across steps.
const fn workspace(dim: u32, ffn: u32, blocks: u32, pixels_per_token: u32) -> NagWorkspace {
    NagWorkspace {
        hidden_size: dim,
        intermediate_size: ffn,
        text_embedding_width: UMT5_WIDTH + dim + 2 * blocks * dim,
        max_text_tokens: WAN_TEXT_TOKENS,
        max_edit_text_tokens: WAN_TEXT_TOKENS,
        // MLX keeps f32 activations; Candle is bf16 on a GPU and f32 on the CPU.
        activation_element_bytes: 4,
        image_patch_edge: pixels_per_token,
    }
}

/// Wan 2.2 TI2V-5B: 30 blocks of width 3072, z48 VAE (16 px) with a 2x2 patch.
pub const WAN_TI2V_5B_NAG_WORKSPACE: NagWorkspace = workspace(3072, 14336, 30, 32);
/// One Wan 14B DiT (A14B expert, VACE base stack, SCAIL-2): 40 blocks of width 5120, z16 VAE (8 px)
/// with a 2x2 patch. The A14B experts never hold their negative K/V at the same time.
pub const WAN_14B_NAG_WORKSPACE: NagWorkspace = workspace(5120, 13824, 40, 16);

/// The temporal row law of every Wan DiT: both Wan VAEs (z16 and the TI2V z48) encode the first
/// frame alone and then four frames per latent frame, and the DiT patch is one latent frame deep.
pub const WAN_VIDEO_ROWS: NagVideoRows = NagVideoRows::new(4, 1);

/// NAG on a Wan route whose request `guidance` is classifier-free guidance, off at `1.0`.
/// `default_guidance` is the route default the provider resolves when the request sets none. Every
/// forward carries the whole clip, so the workspace counts all of its token frames.
pub const fn wan_nag_capability(default_guidance: f32, workspace: NagWorkspace) -> NagCapability {
    NagCapability::new(default_guidance, 1.0)
        .with_workspace(workspace)
        .with_video_rows(WAN_VIDEO_ROWS)
}

/// Route default classifier-free guidance of Wan 2.2 TI2V-5B.
pub const WAN_TI2V_5B_DEFAULT_GUIDANCE: f32 = 5.0;
/// Route default classifier-free guidance of Wan 2.2 T2V-A14B (the high-noise expert's).
pub const WAN_A14B_T2V_DEFAULT_GUIDANCE: f32 = 4.0;
/// Route default classifier-free guidance of Wan 2.2 I2V-A14B (the high-noise expert's).
pub const WAN_A14B_I2V_DEFAULT_GUIDANCE: f32 = 3.5;
/// Route default classifier-free guidance of Wan-VACE 14B.
pub const WAN_VACE_DEFAULT_GUIDANCE: f32 = 5.0;
/// Route default classifier-free guidance of Wan 2.2 VACE-Fun A14B: it is VACE-trained on the
/// T2V-A14B base and inherits that route's high-noise default.
pub const WAN_VACE_FUN_DEFAULT_GUIDANCE: f32 = WAN_A14B_T2V_DEFAULT_GUIDANCE;
/// Route default classifier-free guidance of SCAIL-2.
pub const SCAIL2_DEFAULT_GUIDANCE: f32 = 5.0;

/// NAG on Wan 2.2 TI2V-5B, declared by its route on both backends.
pub const fn wan_ti2v_5b_nag_capability() -> NagCapability {
    wan_nag_capability(WAN_TI2V_5B_DEFAULT_GUIDANCE, WAN_TI2V_5B_NAG_WORKSPACE)
}

/// NAG on Wan 2.2 T2V-A14B, declared by its route on both backends. Each expert projects the
/// negative prompt itself and holds its own negative K/V only while it runs.
pub const fn wan_a14b_t2v_nag_capability() -> NagCapability {
    wan_nag_capability(WAN_A14B_T2V_DEFAULT_GUIDANCE, WAN_14B_NAG_WORKSPACE)
}

/// NAG on Wan 2.2 I2V-A14B, declared by its route on both backends.
pub const fn wan_a14b_i2v_nag_capability() -> NagCapability {
    wan_nag_capability(WAN_A14B_I2V_DEFAULT_GUIDANCE, WAN_14B_NAG_WORKSPACE)
}

/// NAG on Wan-VACE 14B, declared by its route on both backends: the base stack is a 14B Wan DiT.
pub const fn wan_vace_nag_capability() -> NagCapability {
    wan_nag_capability(WAN_VACE_DEFAULT_GUIDANCE, WAN_14B_NAG_WORKSPACE)
}

/// NAG on Wan 2.2 VACE-Fun A14B, declared by its route on both backends. The experts never hold
/// their negative K/V at the same time.
pub const fn wan_vace_fun_nag_capability() -> NagCapability {
    wan_nag_capability(WAN_VACE_FUN_DEFAULT_GUIDANCE, WAN_14B_NAG_WORKSPACE)
}

/// NAG on SCAIL-2, declared by its route on both backends.
pub const fn scail2_nag_capability() -> NagCapability {
    wan_nag_capability(SCAIL2_DEFAULT_GUIDANCE, WAN_14B_NAG_WORKSPACE)
}

/// NAG on Krea Realtime 14B, the causal Wan 2.1 T2V-14B DiT. The Self-Forcing sampler runs with
/// classifier-free guidance off (`1.0`) by construction and accepts no guidance. It generates the
/// clip in causal chunks of `frames_per_block` latent frames, one chunk per guided forward, and
/// holds the negative prompt's K/V in every block for the whole clip, which the 14B workspace
/// prices.
pub const fn krea_realtime_nag_capability(frames_per_block: u32) -> NagCapability {
    wan_nag_capability(1.0, WAN_14B_NAG_WORKSPACE)
        .with_video_rows(WAN_VIDEO_ROWS.with_max_guided_frames(frames_per_block))
}

/// Route default text guidance (`omega_txt`) of both Bernini routes.
pub const BERNINI_DEFAULT_GUIDANCE: f32 = 4.0;

/// Workspace of the Bernini expert pair. Both experts' negative contexts are prepared before the
/// denoise starts and held until it ends (MLX prepares every block's negative K/V of both experts
/// up front; Candle holds both experts' projected negative context), so a negative caption row
/// holds its UMT5 row plus, for each of the two experts, its projected row and its key and value
/// in every block.
pub const BERNINI_NAG_WORKSPACE: NagWorkspace = {
    let one = WAN_14B_NAG_WORKSPACE;
    NagWorkspace {
        text_embedding_width: UMT5_WIDTH + 2 * (one.text_embedding_width - UMT5_WIDTH),
        ..one
    }
};

/// NAG on the Bernini renderer and the full Bernini pipeline (which also serves Bernini Image as a
/// one-frame request), declared by both routes on both backends. The DiT is a Wan2.2-A14B expert
/// pair that reads the caption only through the text cross-attention; both experts hold their
/// negative context for the whole denoise ([`BERNINI_NAG_WORKSPACE`]).
///
/// A Bernini request turns its multi-pass guidance off with `guidance == 1.0`, the same law as every
/// Wan route. While NAG is active every renderer mode (`t2v`, `t2v_apg`, `v2v`, `v2v_chain`,
/// `v2v_apg`, `r2v_apg`, `rv2v`) and every full-Bernini ViT mode (`vae_txt_vit[_wapg]`,
/// `rv2v_wapg`, `r2v_wapg`, `v2v_apg`) runs only its fully conditioned pass, with NAG guiding the
/// packed target rows; the image, video and target omegas and the APG momentum are not used.
///
/// The packed source segments (reference images, video clips, the source video of an edit) sit
/// outside the target clip on the token axis, so the row law's `frames` does not count them: they are
/// priced as `reference_tokens` at the size each generator's VAE encodes them
/// ([`bernini_request_source_rows`] with that generator's [`BerniniSourceEncode`]). A consumer asks
/// the generator, through `Generator::request_nag_workspace_bytes`, rather than pricing them itself.
///
/// The full route's semantic planner (the Qwen2.5-VL MAR loop that plans the ViT embeddings both
/// DiT branches read) is outside the NAG and CFG law: its fixed planner-internal text and image ViT
/// guidance and its three streams ([`bernini_planner_captions`], the unconditional one over the
/// request's CFG negative caption) run the same whether NAG is active or not. NAG and the request's
/// `guidance` govern the DiT denoise only.
pub const fn bernini_nag_capability() -> NagCapability {
    wan_nag_capability(BERNINI_DEFAULT_GUIDANCE, BERNINI_NAG_WORKSPACE)
}

/// Packed source token rows of one Bernini forward for a `width` x `height` request: every reference
/// image (one latent frame each) and every conditioning video clip (its Wan token frames), each
/// encoded at the request's size and packed ahead of the target
/// ([`BerniniSourceEncode::OutputCanvas`]); see [`bernini_request_source_rows`] for both laws. Pass as `reference_tokens` to [`NagCapability::incremental_workspace_bytes`]; the row
/// law's `frames` counts the target only.
pub fn bernini_packed_source_rows(width: u32, height: u32, conditioning: &[Conditioning]) -> u64 {
    bernini_request_source_rows(
        BerniniSourceEncode::OutputCanvas,
        width,
        height,
        conditioning,
    )
}

/// The size a Bernini generator's VAE encodes its packed sources at. This is a property of each
/// backend's preprocessing, not of the route: each generator names the law its own encode applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BerniniSourceEncode {
    /// Every source is cover-resized to the request's canvas: the renderer route on both backends,
    /// and Candle's full Bernini and Bernini Image (its `preprocess::encode_image` /
    /// `encode_videoclip` take the output width and height).
    OutputCanvas,
    /// Every source keeps its own aspect, its long edge capped at 624 and both edges snapped to 16
    /// ([`bernini_full_vae_dims`]): MLX's full Bernini and Bernini Image (`vae_transform_image`).
    CappedSource,
}

/// The size the MLX full Bernini route's VAE encodes a `width` x `height` source at:
/// `MaxLongEdgeMinShortEdgeResize(max 624, min 1, stride 16)` with Python's banker's rounding.
pub fn bernini_full_vae_dims(width: u32, height: u32) -> (u32, u32) {
    const MAX: f64 = 624.0;
    const STRIDE: i64 = 16;
    fn round_half_even(value: f64) -> i64 {
        let floor = value.floor();
        let fraction = value - floor;
        if fraction < 0.5 || (fraction == 0.5 && (floor as i64) % 2 == 0) {
            floor as i64
        } else {
            floor as i64 + 1
        }
    }
    let divisible = |value: f64| STRIDE.max(round_half_even(value / STRIDE as f64) * STRIDE);
    let scaled = |w: f64, h: f64, scale: f64| {
        (
            divisible(round_half_even(w * scale) as f64),
            divisible(round_half_even(h * scale) as f64),
        )
    };
    let (w, h) = (f64::from(width.max(1)), f64::from(height.max(1)));
    let scale = (MAX / w.max(h)).min(1.0).max(1.0 / w.min(h));
    let (mut nw, mut nh) = scaled(w, h, scale);
    if nw.max(nh) as f64 > MAX {
        let scale = MAX / nw.max(nh) as f64;
        (nw, nh) = scaled(nw as f64, nh as f64, scale);
    }
    (nw as u32, nh as u32)
}

/// Packed source token rows of one Bernini forward: each reference image is one latent frame and
/// each conditioning video clip its Wan token frames, at the size `encode` puts them.
pub fn bernini_request_source_rows(
    encode: BerniniSourceEncode,
    width: u32,
    height: u32,
    conditioning: &[Conditioning],
) -> u64 {
    let rows = |source: &gen_core::Image| match encode {
        BerniniSourceEncode::OutputCanvas => BERNINI_NAG_WORKSPACE.frame_target_rows(width, height),
        BerniniSourceEncode::CappedSource => {
            let (w, h) = bernini_full_vae_dims(source.width, source.height);
            BERNINI_NAG_WORKSPACE.frame_target_rows(w, h)
        }
    };
    conditioning
        .iter()
        .map(|c| match c {
            Conditioning::Reference { image, .. } => rows(image),
            Conditioning::MultiReference { images } => {
                images.iter().map(rows).fold(0u64, u64::saturating_add)
            }
            Conditioning::VideoClip { frames, .. } => frames.first().map_or(0, |first| {
                WAN_VIDEO_ROWS
                    .guided_token_frames(u32::try_from(frames.len()).unwrap_or(u32::MAX))
                    .saturating_mul(rows(first))
            }),
            _ => 0,
        })
        .fold(0u64, u64::saturating_add)
}

/// Extra live bytes an active NAG request adds to a Bernini denoise, on either backend and every
/// Bernini route: the declared workspace at the request's canvas and target clip (the planner's
/// default clip when `frames` is unset), with every packed source segment priced as reference rows
/// at the size `encode` puts it ([`bernini_request_source_rows`]). `Ok(None)` without active NAG.
/// The Bernini generators report it through `Generator::request_nag_workspace_bytes`, which the
/// caller adds to the peak it admits.
pub fn bernini_request_nag_workspace_bytes(
    capabilities: &gen_core::Capabilities,
    encode: BerniniSourceEncode,
    req: &GenerationRequest,
) -> Result<Option<u64>> {
    let frames = req
        .frames
        .unwrap_or(crate::bernini_plan::BERNINI_DEFAULT_FRAMES as u32)
        .max(1);
    gen_core::nag_request_workspace_bytes(
        capabilities,
        req,
        gen_core::NagRequestShape::of(req)
            .with_frames(frames)
            .with_reference_tokens(bernini_request_source_rows(
                encode,
                req.width,
                req.height,
                &req.conditioning,
            )),
    )
}

/// The negative caption a Bernini route encodes for its DiT, on either backend: the NAG negative
/// caption while NAG is active (the collapsed pass never reads a CFG negative, so none is encoded),
/// otherwise the request's CFG negative caption `cfg_negative`.
pub fn bernini_negative_caption<'a>(nag: Option<&'a NagConfig>, cfg_negative: &'a str) -> &'a str {
    match nag {
        Some(config) => config.negative_prompt.as_str(),
        None => cfg_negative,
    }
}

/// Captions of the full route's three MAR planner streams, `[cond, imgcond, uncond]`: the prompt
/// with the source visuals, the prompt alone, and the request's CFG negative caption alone. The
/// planner is outside the NAG law ([`bernini_nag_capability`]), so these never depend on NAG.
pub fn bernini_planner_captions<'a>(prompt: &'a str, cfg_negative: &'a str) -> [&'a str; 3] {
    [prompt, prompt, cfg_negative]
}

/// Query spans of one Bernini packed forward: the conditioning sources (reference image latents,
/// video clips, the source video of an edit) are packed ahead of the target on the token axis and
/// stay unguided; the target rows, last, are guided. A forward without sources is all target.
pub fn bernini_packed_query_spans(source_rows: usize, target_rows: usize) -> Vec<NagSpan> {
    [NagSpan::shared(source_rows), NagSpan::target(target_rows)]
        .into_iter()
        .filter(|span| span.rows > 0)
        .collect()
}

/// The NAG receipt of a finished Bernini render on either route: the resolved controls and the
/// executed denoise steps. `None` when the request runs without NAG (absent, `phi` 0 or `alpha` 0).
pub fn bernini_nag_report(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    steps: usize,
) -> Result<Option<NagExecutionReport>> {
    Ok(descriptor
        .capabilities
        .resolve_nag(req)?
        .filter(|_| steps > 0)
        .map(|config| config.execution_report(u32::try_from(steps).unwrap_or(u32::MAX))))
}

/// Query spans of a Wan video token stream: `frames` latent token frames of `frame_rows` tokens
/// each, in `(t, h, w)` order. Frames `unguided` selects carry conditioning and stay unguided;
/// the rest are guided. Adjacent frames of one role form one span.
pub fn video_query_spans(
    frames: usize,
    frame_rows: usize,
    unguided: impl Fn(usize) -> bool,
) -> Vec<NagSpan> {
    let mut spans: Vec<NagSpan> = Vec::new();
    for frame in 0..frames {
        let span = if unguided(frame) {
            NagSpan::shared(frame_rows)
        } else {
            NagSpan::target(frame_rows)
        };
        match spans.last_mut() {
            Some(last) if last.role == span.role => last.rows += frame_rows,
            _ => spans.push(span),
        }
    }
    spans
}

/// The text cross-attention layout: `queries` over the packed keys `[positive text, negative text]`.
/// Refuses a stream without a guided row.
pub fn cross_layout(queries: &[NagSpan], positive: usize, negative: usize) -> Result<NagLayout> {
    NagLayout::new(
        queries.to_vec(),
        [NagSpan::positive(positive), NagSpan::negative(negative)],
    )
}

/// SCAIL-2 packs `[extra references | reference | video | pose]` on the token axis; only the video
/// tokens are generated. The first `history_frames` video token frames of a continuation window are
/// clean history and stay unguided too.
pub fn scail2_query_spans(
    reference_rows: usize,
    video_frames: usize,
    frame_rows: usize,
    history_frames: usize,
    pose_rows: usize,
) -> Vec<NagSpan> {
    let mut spans = vec![NagSpan::shared(reference_rows)];
    spans.extend(video_query_spans(video_frames, frame_rows, |frame| {
        frame < history_frames
    }));
    spans.push(NagSpan::shared(pose_rows));
    spans
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::nag::{NagBranch, NagOutput};
    use gen_core::{resolve_nag, NagConfig};

    #[test]
    fn workspaces_are_valid_and_price_the_retained_negative_kv() {
        for (workspace, dim, blocks) in [
            (WAN_TI2V_5B_NAG_WORKSPACE, 3072u64, 30u64),
            (WAN_14B_NAG_WORKSPACE, 5120, 40),
        ] {
            assert!(workspace.is_valid());
            let one_row = workspace.incremental_workspace_bytes(64, 64, 1, 0, 1, 0)
                - workspace.incremental_workspace_bytes(64, 64, 1, 0, 0, 0);
            assert!(
                one_row >= 2 * blocks * dim * 4,
                "negative K/V of every block"
            );
        }
        assert_eq!(WAN_TI2V_5B_NAG_WORKSPACE.image_patch_edge, 32);
        assert_eq!(WAN_14B_NAG_WORKSPACE.image_patch_edge, 16);
    }

    #[test]
    fn capability_requires_cfg_off_and_refuses_pag() {
        let cap = wan_nag_capability(5.0, WAN_TI2V_5B_NAG_WORKSPACE);
        let config = NagConfig {
            negative_prompt: "static, blurry".into(),
            ..Default::default()
        };
        let resolve = |guidance, phases: &[Option<f32>], pag| {
            resolve_nag(Some(&cap), Some(&config), guidance, phases, pag)
        };
        assert!(resolve(None, &[], false).is_err(), "route default runs CFG");
        assert!(resolve(Some(5.0), &[], false).is_err());
        assert!(resolve(Some(1.0), &[], false).unwrap().is_some());
        assert!(resolve(Some(1.0), &[Some(1.0), Some(3.0)], false).is_err());
        assert!(resolve(Some(1.0), &[], true).is_err());
        let off = NagConfig {
            alpha: 0.0,
            ..config.clone()
        };
        assert!(resolve_nag(Some(&cap), Some(&off), None, &[], false)
            .unwrap()
            .is_none());
        assert!(resolve_nag(None, Some(&config), Some(1.0), &[], false).is_err());
    }

    #[test]
    fn video_spans_leave_conditioning_frames_unguided() {
        // Five token frames of six rows, first and last pinned (first/last-frame generation).
        let spans = video_query_spans(5, 6, |frame| frame == 0 || frame == 4);
        assert_eq!(
            spans,
            vec![NagSpan::shared(6), NagSpan::target(18), NagSpan::shared(6)]
        );
        let layout = cross_layout(&spans, 512, 512).unwrap();
        assert_eq!((layout.query_rows(), layout.key_rows()), (30, 1024));
        assert_eq!(layout.target_rows(), 18);
        assert_eq!(layout.query_ranges(NagBranch::Positive), vec![0..30]);
        assert_eq!(layout.query_ranges(NagBranch::Negative), vec![6..24]);
        assert_eq!(layout.key_ranges(NagBranch::Positive), vec![0..512]);
        assert_eq!(layout.key_ranges(NagBranch::Negative), vec![512..1024]);
        assert_eq!(
            layout.outputs(),
            vec![
                (NagOutput::Positive, 0..6),
                (NagOutput::Guided, 6..24),
                (NagOutput::Positive, 24..30),
            ]
        );
        // Text-to-video: every row guided, the plain cross layout.
        let t2v = video_query_spans(3, 4, |_| false);
        assert_eq!(
            cross_layout(&t2v, 7, 5).unwrap(),
            NagLayout::cross(12, 7, 5).unwrap()
        );
        // Nothing generated: no layout.
        assert!(cross_layout(&video_query_spans(2, 4, |_| true), 7, 5).is_err());
    }

    /// SW-7522: every Wan route declares one capability that both backends share: its own default,
    /// CFG off at 1.0, its DiT's workspace and a row law that counts every token frame of the clip.
    /// Krea Realtime guides one causal chunk per forward.
    #[test]
    fn route_capabilities_price_every_guided_token_frame() {
        for (capability, default, workspace) in [
            (wan_ti2v_5b_nag_capability(), 5.0, WAN_TI2V_5B_NAG_WORKSPACE),
            (wan_a14b_t2v_nag_capability(), 4.0, WAN_14B_NAG_WORKSPACE),
            (wan_a14b_i2v_nag_capability(), 3.5, WAN_14B_NAG_WORKSPACE),
            (wan_vace_nag_capability(), 5.0, WAN_14B_NAG_WORKSPACE),
            (wan_vace_fun_nag_capability(), 4.0, WAN_14B_NAG_WORKSPACE),
            (scail2_nag_capability(), 5.0, WAN_14B_NAG_WORKSPACE),
            (krea_realtime_nag_capability(3), 1.0, WAN_14B_NAG_WORKSPACE),
        ] {
            assert_eq!(capability.default_guidance, default);
            assert_eq!(capability.cfg_off_guidance, 1.0);
            assert_eq!(capability.workspace, Some(workspace));
            assert!(capability.video.is_some_and(|video| video.is_valid()));
        }
        // An 832x480, 81-frame A14B render guides 21 token frames of 52 x 30 rows each.
        let a14b = wan_a14b_t2v_nag_capability();
        let clip = a14b
            .incremental_workspace_bytes(832, 480, Some(81), 1, 512, 512, 0)
            .unwrap();
        assert_eq!(
            clip,
            WAN_14B_NAG_WORKSPACE.incremental_target_workspace_bytes(21 * 52 * 30, 1, 512, 512, 0)
        );
        let one_frame = WAN_14B_NAG_WORKSPACE.incremental_workspace_bytes(832, 480, 1, 512, 512, 0);
        assert!(clip - one_frame >= 20 * 52 * 30 * 6 * 5120 * 4);
        // Krea Realtime: one causal chunk of three latent frames per forward, whatever the clip.
        let krea = krea_realtime_nag_capability(3);
        assert_eq!(krea.video.unwrap().guided_token_frames(81), 3);
        assert_eq!(
            krea.incremental_workspace_bytes(832, 480, Some(81), 1, 512, 512, 0),
            Some(WAN_14B_NAG_WORKSPACE.incremental_target_workspace_bytes(
                3 * 52 * 30,
                1,
                512,
                512,
                0
            ))
        );
    }

    /// SW-7522 / SW-7521: both Bernini routes share one declaration: the route default `omega_txt`,
    /// CFG off at 1.0, the expert pair's workspace and the Wan row law (a one-frame Bernini Image
    /// request is one token frame). A packed forward guides only its trailing target rows.
    #[test]
    fn bernini_guides_only_the_packed_target_rows() {
        let capability = bernini_nag_capability();
        assert_eq!(capability.default_guidance, BERNINI_DEFAULT_GUIDANCE);
        assert_eq!(capability.cfg_off_guidance, 1.0);
        assert_eq!(capability.workspace, Some(BERNINI_NAG_WORKSPACE));
        assert_eq!(capability.video, Some(WAN_VIDEO_ROWS));
        assert_eq!(WAN_VIDEO_ROWS.guided_token_frames(1), 1, "Bernini Image");
        assert_eq!(WAN_VIDEO_ROWS.guided_token_frames(81), 21);

        // Two reference-image segments of 16 rows, then a 32-row target.
        let spans = bernini_packed_query_spans(32, 32);
        assert_eq!(spans, vec![NagSpan::shared(32), NagSpan::target(32)]);
        let layout = cross_layout(&spans, 512, 512).unwrap();
        assert_eq!(layout.query_rows(), 64);
        assert_eq!(layout.target_rows(), 32);
        assert_eq!(layout.query_ranges(NagBranch::Positive), vec![0..64]);
        assert_eq!(layout.query_ranges(NagBranch::Negative), vec![32..64]);
        assert_eq!(
            layout.outputs(),
            vec![(NagOutput::Positive, 0..32), (NagOutput::Guided, 32..64)]
        );
        // No source: the plain cross layout over the target alone.
        assert_eq!(bernini_packed_query_spans(0, 12), vec![NagSpan::target(12)]);
        assert_eq!(
            cross_layout(&bernini_packed_query_spans(0, 12), 512, 512).unwrap(),
            NagLayout::cross(12, 512, 512).unwrap()
        );
        // Nothing to guide: no layout.
        assert!(cross_layout(&bernini_packed_query_spans(8, 0), 512, 512).is_err());
    }

    /// Both Bernini experts hold their negative context for the whole denoise, so one negative
    /// caption row prices two experts' projected row and per-block K/V, the 14B DiT's geometry
    /// otherwise.
    #[test]
    fn bernini_prices_both_experts_retained_negative_context() {
        let (dim, blocks) = (5120u64, 40u64);
        assert!(BERNINI_NAG_WORKSPACE.is_valid());
        let one_row = |w: NagWorkspace| {
            w.incremental_workspace_bytes(64, 64, 1, 0, 1, 0)
                - w.incremental_workspace_bytes(64, 64, 1, 0, 0, 0)
        };
        assert_eq!(
            one_row(BERNINI_NAG_WORKSPACE) - one_row(WAN_14B_NAG_WORKSPACE),
            (dim + 2 * blocks * dim) * 4,
            "the second expert's projected row and per-block K/V"
        );
        assert_eq!(
            NagWorkspace {
                text_embedding_width: WAN_14B_NAG_WORKSPACE.text_embedding_width,
                ..BERNINI_NAG_WORKSPACE
            },
            WAN_14B_NAG_WORKSPACE
        );
    }

    /// A source of the given size whose pixels the pricing never reads.
    fn sized(width: u32, height: u32) -> gen_core::Image {
        gen_core::Image {
            width,
            height,
            pixels: Vec::new(),
        }
    }

    fn frame(width: u32, height: u32) -> gen_core::Image {
        gen_core::Image {
            width,
            height,
            pixels: vec![0; (width * height * 3) as usize],
        }
    }

    /// The packed sources sit outside the target clip, so a Bernini request prices them as
    /// reference rows: a v2v request's bytes grow with its source clip, and every reference image
    /// adds one frame of rows.
    #[test]
    fn bernini_prices_its_packed_source_rows() {
        let (w, h) = (832u32, 480u32);
        let frame_rows = 52 * 30;
        let clip = |frames: usize| Conditioning::VideoClip {
            frames: (0..frames).map(|_| frame(8, 8)).collect(),
            frame_idx: 0,
            strength: 1.0,
        };
        let reference = Conditioning::Reference {
            image: frame(8, 8),
            strength: None,
        };
        assert_eq!(bernini_packed_source_rows(w, h, &[]), 0);
        assert_eq!(
            bernini_packed_source_rows(w, h, &[clip(81)]),
            21 * frame_rows
        );
        assert_eq!(
            bernini_packed_source_rows(
                w,
                h,
                &[
                    clip(5),
                    reference.clone(),
                    Conditioning::MultiReference {
                        images: vec![frame(8, 8), frame(8, 8)]
                    }
                ]
            ),
            (2 + 1 + 2) * frame_rows
        );
        let capability = bernini_nag_capability();
        let priced = |conditioning: &[Conditioning]| {
            capability
                .incremental_workspace_bytes(
                    w,
                    h,
                    Some(81),
                    1,
                    512,
                    512,
                    bernini_packed_source_rows(w, h, conditioning),
                )
                .unwrap()
        };
        let t2v = priced(&[]);
        let short = priced(&[clip(5)]);
        let long = priced(&[clip(81)]);
        assert!(t2v < short && short < long, "{t2v} {short} {long}");
        // The 81-frame source clip's 21 token frames, at six packed hidden-width rows each.
        assert_eq!(long - t2v, 21 * frame_rows * 6 * 5120 * 4);
        assert!(priced(&[reference]) > t2v);
    }

    /// SW-7522: the Bernini generators report an active NAG request's workspace at the target clip
    /// (the planner's default when unset) with the packed sources as reference rows; phi 0, alpha 0
    /// or no NAG report none, and a CFG-on request is refused as the route refuses it.
    #[test]
    fn bernini_request_nag_workspace_prices_target_and_sources() {
        let capabilities = gen_core::Capabilities {
            nag: Some(bernini_nag_capability()),
            ..Default::default()
        };
        let clip = Conditioning::VideoClip {
            frames: (0..17).map(|_| frame(8, 8)).collect(),
            frame_idx: 0,
            strength: 1.0,
        };
        let request = |phi: f32, alpha: f32, frames: Option<u32>| GenerationRequest {
            prompt: "a fox".into(),
            width: 832,
            height: 480,
            frames,
            count: 1,
            guidance: Some(1.0),
            conditioning: vec![clip.clone()],
            features: gen_core::FeatureParams {
                nag: Some(NagConfig {
                    negative_prompt: "blurry".into(),
                    phi,
                    alpha,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let price = |req: &GenerationRequest| {
            bernini_request_nag_workspace_bytes(
                &capabilities,
                BerniniSourceEncode::OutputCanvas,
                req,
            )
            .unwrap()
        };
        let workspace = BERNINI_NAG_WORKSPACE;
        let expected = |frames: u32| {
            bernini_nag_capability().incremental_workspace_bytes(
                832,
                480,
                Some(frames),
                1,
                u64::from(workspace.max_edit_text_tokens),
                u64::from(workspace.max_text_tokens),
                bernini_packed_source_rows(832, 480, std::slice::from_ref(&clip)),
            )
        };
        assert_eq!(price(&request(4.0, 0.25, Some(33))), expected(33));
        assert_eq!(
            price(&request(4.0, 0.25, None)),
            expected(crate::bernini_plan::BERNINI_DEFAULT_FRAMES as u32)
        );
        assert!(price(&request(4.0, 0.25, Some(33))).unwrap() > 0);
        assert_eq!(price(&request(0.0, 0.25, Some(33))), None);
        assert_eq!(price(&request(4.0, 0.0, Some(33))), None);
        let mut cfg_on = request(4.0, 0.25, Some(33));
        cfg_on.guidance = Some(4.0);
        assert!(bernini_request_nag_workspace_bytes(
            &capabilities,
            BerniniSourceEncode::OutputCanvas,
            &cfg_on
        )
        .is_err());
        let mut plain = request(4.0, 0.25, Some(33));
        plain.features.nag = None;
        assert_eq!(price(&plain), None);
    }

    /// The capped law matches MLX's `vae_preprocess::resize_dims` (MLX full Bernini and Bernini
    /// Image): long edge capped at 624,
    /// both edges snapped to 16 with banker's rounding, never upscaled past the source.
    #[test]
    fn bernini_full_vae_dims_follow_the_source_preprocessing() {
        assert_eq!(bernini_full_vae_dims(200, 200), (192, 192));
        assert_eq!(bernini_full_vae_dims(24, 24), (32, 32));
        assert_eq!(bernini_full_vae_dims(1920, 1080), (624, 352));
        assert_eq!(bernini_full_vae_dims(1280, 720), (624, 352));
        assert_eq!(bernini_full_vae_dims(24, 625), (32, 624));
        assert_eq!(bernini_full_vae_dims(320, 240), (320, 240));
        assert_eq!(bernini_full_vae_dims(640, 360), (624, 352));
        assert_eq!(bernini_full_vae_dims(360, 640), (352, 624));
    }

    /// Each law prices sources at the size its encode puts them, whichever way the source and
    /// output sizes differ. MLX's full route keeps the source's capped size: a 1280x720 clip on a
    /// 480x272 request packs 624x352 rows per token frame, a 1024² reference on a 512² still 624x624.
    /// Candle's full route (and both renderers) resizes to the canvas: a 64x64 77-frame clip on a
    /// 1280x720 request packs 20 token frames of 80x45 rows, far more than the source's own size.
    #[test]
    fn bernini_sources_are_priced_at_their_encode_size() {
        let small_clip = Conditioning::VideoClip {
            frames: (0..77).map(|_| sized(64, 64)).collect(),
            frame_idx: 0,
            strength: 1.0,
        };
        let canvas = bernini_request_source_rows(
            BerniniSourceEncode::OutputCanvas,
            1280,
            720,
            std::slice::from_ref(&small_clip),
        );
        assert_eq!(canvas, 20 * 80 * 45);
        assert_eq!(canvas, 72_000);
        assert_eq!(
            bernini_request_source_rows(
                BerniniSourceEncode::CappedSource,
                1280,
                720,
                std::slice::from_ref(&small_clip),
            ),
            20 * 4 * 4
        );
        let clip = Conditioning::VideoClip {
            frames: (0..81).map(|_| sized(1280, 720)).collect(),
            frame_idx: 0,
            strength: 1.0,
        };
        let full = bernini_request_source_rows(
            BerniniSourceEncode::CappedSource,
            480,
            272,
            std::slice::from_ref(&clip),
        );
        let renderer = bernini_request_source_rows(
            BerniniSourceEncode::OutputCanvas,
            480,
            272,
            std::slice::from_ref(&clip),
        );
        assert_eq!(full, 21 * (624 / 16) * (352 / 16));
        assert_eq!(renderer, 21 * (480 / 16) * (272 / 16));
        assert!(full > renderer);
        let reference = Conditioning::Reference {
            image: sized(1024, 1024),
            strength: None,
        };
        assert_eq!(
            bernini_request_source_rows(
                BerniniSourceEncode::CappedSource,
                512,
                512,
                std::slice::from_ref(&reference)
            ),
            39 * 39
        );
    }

    /// The DiT's negative caption is the NAG one while NAG is active, the CFG one otherwise; the
    /// MAR planner's captions never depend on NAG.
    #[test]
    fn bernini_negative_and_planner_captions() {
        let config = NagConfig {
            negative_prompt: "nag negative".into(),
            ..Default::default()
        };
        assert_eq!(
            bernini_negative_caption(Some(&config), "cfg negative"),
            "nag negative"
        );
        assert_eq!(
            bernini_negative_caption(None, "cfg negative"),
            "cfg negative"
        );
        assert_eq!(
            bernini_planner_captions("prompt", "cfg negative"),
            ["prompt", "prompt", "cfg negative"]
        );
    }

    #[test]
    fn scail2_guides_only_generated_video_tokens() {
        // Reference rows, one clean history frame, two generated frames, pose rows.
        let spans = scail2_query_spans(8, 3, 4, 1, 6);
        assert_eq!(
            spans,
            vec![
                NagSpan::shared(8),
                NagSpan::shared(4),
                NagSpan::target(8),
                NagSpan::shared(6)
            ]
        );
        assert!(spans
            .iter()
            .all(|span| span.role != gen_core::nag::NagRole::Positive
                && span.role != gen_core::nag::NagRole::Negative));
        let layout = cross_layout(&spans, 512, 512).unwrap();
        assert_eq!(layout.query_rows(), 8 + 12 + 6);
        assert_eq!(layout.target_rows(), 8);
        assert_eq!(layout.query_ranges(NagBranch::Negative), vec![12..20]);
    }

    /// The SCAIL-2 query-window contract both backends share (SW-7522). MLX runs its text
    /// cross-attention in query row blocks and sends each block to the shared op as
    /// `query_window(start, len)`; Candle sends the whole packed sequence as one call, which is the
    /// window covering every row. A window without a generated video row (reference, clean
    /// history or pose rows only) has no negative-branch query, so both shared ops return the
    /// positive result for it, never a layout error.
    #[test]
    fn scail2_query_windows_without_generated_rows_are_positive_only() {
        let spans = scail2_query_spans(8, 3, 4, 1, 6);
        let layout = cross_layout(&spans, 5, 3).unwrap();
        assert_eq!(layout.query_window(0, 26).unwrap(), layout);
        for block in [1, 3, 5, 7, 26] {
            let mut start = 0;
            while start < 26 {
                let len = block.min(26 - start);
                let window = layout.query_window(start, len).unwrap();
                assert_eq!(window.query_rows(), len);
                assert_eq!(window.key_rows(), 8, "every window sees both captions");
                let guided = (start..start + len)
                    .filter(|row| (12..20).contains(row))
                    .count();
                assert_eq!(window.target_rows(), guided, "block {block} at {start}");
                assert_eq!(
                    window.query_ranges(NagBranch::Negative).is_empty(),
                    guided == 0,
                    "block {block} at {start}"
                );
                start += len;
            }
        }
        // Reference + clean history only: positive-only, though the stream itself has a target.
        let history = layout.query_window(0, 12).unwrap();
        assert_eq!(history.target_rows(), 0);
        assert!(history.query_ranges(NagBranch::Negative).is_empty());
        assert_eq!(
            history
                .query_ranges(NagBranch::Positive)
                .iter()
                .map(|rows| rows.len())
                .sum::<usize>(),
            12
        );
        // A whole stream without a generated row is still refused, on both backends alike.
        assert!(cross_layout(&scail2_query_spans(8, 3, 4, 3, 6), 5, 3).is_err());
    }
}
