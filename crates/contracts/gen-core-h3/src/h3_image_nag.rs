//! Packed rows of a MiniMax-H3 request with Normalized Attention Guidance (NAG), for both
//! MiniMax-H3-Image and the MiniMax-H3 audio+video routes (SW-7522). Both run the same 50-block DiT
//! over one packed sequence, so both declare their rows through [`negative_rows`].
//!
//! An ordinary image request packs `[caption | references, then RefMods | generated image]`. An
//! audio+video request (`t2va`, `fl2va`, `ref2va` and their compositions) packs
//! `[caption | anchors, references, RefMods and their soundtracks | target audio | target video]`.
//! The negative caption's own rows are appended after the generated rows, so no existing row moves.
//! Only the generated image or the generated **video** rows are guided: every row between the
//! caption and them, the target audio included, is context of both branches.
//!
//! # Negative caption of an edit
//!
//! A native-reference edit encodes its negative prompt alone, in the text-to-image presentation,
//! and puts it behind the positive caption's vision rows ([`vision_prefix_rows`]). Both branches
//! read those rows; only the negative prompt's rows are appended. SW-7517 compared this with
//! encoding the negative prompt with the references as the positive one is, on one q4 1024x1024
//! six-step MLX edit with the same seed and negative prompt. The two images were near-identical:
//! the same composition, dog and scene. Reusing the vision rows denoised at 28.0 s per step against
//! 33.2 s (23.9 s with NAG off), encoded the negative prompt in 0.63 s against 5.45 s, and peaked at
//! the same ~15.0 GB. Reuse was kept and the full encode removed.

use gen_core::nag::{NagLayout, NagSpan, NagTextShift};
use gen_core::{Error, NagCapability, NagWorkspace, Result};

/// NAG on the MiniMax-H3 audio+video routes. The checkpoint is guidance-distilled and the routes
/// take no `guidance`, so classifier-free guidance is off by default and NAG carries the only
/// negative prompt. The workspace is the shared DiT's geometry (56 heads x 128 attention width).
pub const fn minimax_h3_video_nag_capability() -> NagCapability {
    NagCapability::new(VIDEO_CFG_OFF_GUIDANCE, VIDEO_CFG_OFF_GUIDANCE).with_workspace(
        NagWorkspace {
            hidden_size: 7168,
            intermediate_size: 14_336,
            text_embedding_width: 5120,
            max_text_tokens: gen_core::h3_image::MAX_PROMPT_TOKENS as u32,
            max_edit_text_tokens: gen_core::h3_image::MAX_PROMPT_TOKENS as u32,
            activation_element_bytes: 4,
            // One DiT row per 32 x 32 pixels of a frame (the VAE's 16x stride by the 2 x 2 patch).
            image_patch_edge: crate::h3_memory::SPATIAL_STRIDE,
        },
    )
}

/// The guidance value the distilled audio+video checkpoint runs at: classifier-free guidance off.
pub const VIDEO_CFG_OFF_GUIDANCE: f32 = 1.0;

/// Upper bound on the rows an audio+video request's negative caption appends: one row per byte of
/// the negative prompt, which is encoded alone as a text caption, plus the slack the image pricing
/// gives a caption.
pub fn video_negative_rows_bound(negative_prompt: &str) -> usize {
    negative_prompt.len().saturating_add(64)
}

/// The declared [`NagWorkspace`] law of one guided audio+video forward, in bytes: both branches'
/// gathered rows and outputs, the negative caption's text path and the reducer. `target_rows` are
/// the generated video's rows, `context_rows` every other row of the positive side (caption,
/// anchors, references, RefMods, soundtracks and the target audio) and `negative_rows` the
/// negative caption's appended rows. H3 counts its own packed rows, so the law is priced over them
/// directly. This is the one H3 video NAG law: [`video_nag_workspace_rows`] packs it into rows and
/// [`video_request_nag_workspace_bytes`] reports it in bytes.
pub fn video_nag_workspace_bytes(target_rows: u64, context_rows: u64, negative_rows: u64) -> u64 {
    let Some(workspace) = minimax_h3_video_nag_capability().workspace else {
        return u64::MAX;
    };
    workspace.incremental_target_workspace_bytes(target_rows, 1, context_rows, negative_rows, 0)
}

/// The NAG attention workspace of an audio+video request, in packed rows: the
/// [`video_nag_workspace_bytes`] law at its own per-row width of six hidden-width activations.
/// Added to the packed sequence, these rows are priced by H3's per-row denoise model like every
/// other packed row, on every backend, without a second pricing path.
///
/// `seq_rows` is the packed sequence with the negative caption's `negative_rows` appended; the
/// generated video is `target_rows` of it.
pub fn video_nag_workspace_rows(seq_rows: u64, target_rows: u64, negative_rows: u64) -> u64 {
    let Some(workspace) = minimax_h3_video_nag_capability().workspace else {
        return u64::MAX;
    };
    let bytes = video_nag_workspace_bytes(
        target_rows,
        seq_rows.saturating_sub(target_rows.saturating_add(negative_rows)),
        negative_rows,
    );
    let row = 6 * u64::from(workspace.hidden_size) * u64::from(workspace.activation_element_bytes);
    bytes.div_ceil(row)
}

/// [`gen_core::Generator::request_nag_workspace_bytes`] of the MiniMax-H3 audio+video routes, on
/// both backends: the NAG bytes the caller must add to the peak it admits, and no more.
///
/// # Where H3's NAG is already priced
///
/// The shared H3 row bound ([`crate::veda::workspace::h3_row_bound`]) reads the active NAG's
/// negative prompt from [`crate::veda::workspace::Request`] (whose `From<&GenerationRequest>` sets
/// it) and packs the negative caption's rows plus [`video_nag_workspace_rows`] into the request's
/// packed rows. Every native H3 pricer reads those rows: the provider's warm estimate and, in
/// SceneWorks, the native allocation floor of the video admission (`native_quant_phase_floor`),
/// which builds its request with `..Request::from(&request)` from the loaded contract's
/// `phase_facts.native_quant`. That floor is the request-scoped upper envelope the worker takes the
/// maximum of with its NAG-off evidence, so when the loaded contract carries native allocation
/// facts (`rows_priced_natively`) the NAG workspace is already in the admitted peak. The price is
/// then `Some(0)`: adding the law again would count it twice. The default
/// ([`gen_core::nag_request_workspace_bytes`]) would also be wrong there in the other direction:
/// the route declares no `NagVideoRows`, so it prices one frame of target rows and captions capped
/// at 4096 rows, while H3 guides every token frame of the clip and encodes both prompts untruncated.
///
/// Without native facts no H3 pricer sees the NAG rows, so the whole law is reported, priced at the
/// rows the forward packs: every token frame of the generated video as the target, every other
/// packed row as the positive side and the negative caption at [`video_negative_rows_bound`]. Both
/// captions are untruncated, so each is priced at the larger of its byte bound and the declared
/// 4096-row cap, which keeps a short caption at the cap the default prices.
///
/// NAG absent, `phi` 0 or `alpha` 0 is `Ok(None)` before any geometry is read; a request the
/// route's NAG policy refuses returns that typed error.
pub fn video_request_nag_workspace_bytes(
    capabilities: &gen_core::Capabilities,
    req: &gen_core::GenerationRequest,
    rows_priced_natively: bool,
) -> Result<Option<u64>> {
    let Some(config) = capabilities.resolve_nag(req)? else {
        return Ok(None);
    };
    if !config.is_active() {
        return Ok(None);
    }
    if rows_priced_natively {
        return Ok(Some(0));
    }
    let request = crate::veda::workspace::Request::from(req);
    let Some(negative) = request.nag_negative_prompt else {
        return Ok(None);
    };
    let plain = crate::veda::workspace::Request {
        nag_negative_prompt: None,
        ..request
    };
    let (seq, _) = crate::veda::workspace::h3_row_bound(plain)?;
    let (target, _) = crate::veda::workspace::h3_visual_grids(plain)?;
    let target = target.iter().fold(1u64, |n, &axis| n.saturating_mul(axis));
    let cap = gen_core::h3_image::MAX_PROMPT_TOKENS as u64;
    let context = seq.saturating_sub(target).max(cap);
    let negative = (video_negative_rows_bound(negative) as u64).max(cap);
    Ok(Some(
        video_nag_workspace_bytes(target, context, negative)
            .saturating_mul(u64::from(request.count.max(1))),
    ))
}

/// The NAG bytes a MiniMax-H3-Image request adds above its NAG-off denoise peak, on both backends:
/// the negative caption's finished f32 context (`negative_rows` of the declared text width, which an
/// edit's caption shares with the positive one up to its vision prefix) and the declared
/// [`NagWorkspace`] law over the rendered `canvas`, the positive caption's `text_rows`, the negative
/// prompt's own `negative_prompt_rows` and every reference slot's `slot_rows`. One image at a time:
/// a `count` request renders its images in series over one DiT.
///
/// The denoise phase is where the NAG increment is largest (the conditioning and reference-encode
/// phases add the negative context alone), so this bounds the increment of the request's peak.
pub fn image_nag_workspace_bytes(
    canvas: (u32, u32),
    text_rows: u64,
    negative_rows: u64,
    negative_prompt_rows: u64,
    slot_rows: u64,
) -> u64 {
    let Some(workspace) = gen_core::h3_image::minimax_h3_image_nag_capability().workspace else {
        return u64::MAX;
    };
    // The context is carried f32, whatever the activation width.
    let context = negative_rows
        .saturating_mul(u64::from(workspace.text_embedding_width))
        .saturating_mul(4);
    context.saturating_add(workspace.incremental_workspace_bytes(
        canvas.0,
        canvas.1,
        1,
        text_rows,
        negative_prompt_rows,
        slot_rows,
    ))
}

/// Refuse an audio+video request with an active NAG and Veda sparse attention enabled. NAG runs
/// through the dense shared NAG attention, which Veda's structured sparse kernels do not have, so
/// the pair is a typed capability refusal raised before any weight is read, never one silently
/// dropped.
pub fn refuse_video_nag_with_veda(
    model_id: &str,
    req: &gen_core::GenerationRequest,
    nag_active: bool,
) -> Result<()> {
    let veda = req
        .extensions
        .h3
        .as_ref()
        .and_then(|h3| h3.veda.as_ref())
        .is_some_and(|veda| veda.enabled);
    if nag_active && veda {
        return Err(Error::Unsupported(format!(
            "{model_id}: Normalized Attention Guidance (NAG) cannot be combined with Veda sparse \
             attention; disable one of them"
        )));
    }
    Ok(())
}

/// Refuse combining NAG's two branch reductions with selective scene/motion probability
/// reweighting. Ordinary protection, including the appended trailing scene, can use NAG.
pub fn refuse_video_nag_with_selective_protection(
    model_id: &str,
    req: &gen_core::GenerationRequest,
    nag_active: bool,
) -> Result<()> {
    let selective = req
        .extensions
        .h3
        .as_ref()
        .and_then(|h3| h3.protection.as_deref())
        .and_then(|protection| protection.attention.as_ref())
        .is_some_and(|attention| attention.balance != 1.0);
    if nag_active && selective {
        return Err(Error::Unsupported(format!(
            "{model_id}: Normalized Attention Guidance (NAG) cannot be combined with selective scene attention balance; disable NAG or set scene attention balance to 1"
        )));
    }
    Ok(())
}

/// The NAG layout of an audio+video request: [`negative_rows`] with every row between the caption
/// and the generated video (anchors, references, RefMods, every soundtrack and the target audio) as
/// shared context and the generated video as the only target.
///
/// `caption_rows` is the whole negative caption, of which the first `shared_rows` are the positive
/// caption's vision prefix. `generated_video` must be the trailing run of the `seq_len`-row packed
/// sequence, as every H3 packing puts it.
pub fn video_negative_rows(
    positive_rows: usize,
    caption_rows: usize,
    shared_rows: usize,
    seq_len: usize,
    generated_video: &[impl Copy + Into<i64>],
) -> Result<(Vec<[f64; 3]>, NagLayout)> {
    let target = generated_video.len();
    let start = seq_len
        .checked_sub(target)
        .filter(|&start| start >= positive_rows);
    let trailing = start.is_some_and(|start| {
        generated_video
            .iter()
            .enumerate()
            .all(|(i, &row)| row.into() == (start + i) as i64)
    });
    let Some(start) = start.filter(|_| trailing && target > 0) else {
        return Err(Error::Msg(format!(
            "minimax-h3 NAG: the {target} generated video rows are not the trailing run of the \
             {seq_len}-row packed sequence"
        )));
    };
    negative_rows(
        positive_rows,
        caption_rows,
        shared_rows,
        start - positive_rows,
        target,
    )
}

/// Rows of an edit caption up to the end of its last vision block: all but the prompt. `0` for a
/// caption without a vision block. An edit's negative caption shares these rows with the positive
/// one.
pub fn vision_prefix_rows<T: Copy + Into<i64>>(tags: &[T]) -> usize {
    tags.iter()
        .rposition(|&tag| tag.into() == i64::from(gen_core::h3_image::IMAGE_TAG))
        .map_or(0, |last| last + 1)
}

/// The `(t, h, w)` positions of the appended negative rows, and the roles of all packed rows.
///
/// `negative_rows` is the whole negative caption. Its first `shared_rows` rows are not appended:
/// both branches read the positive caption's rows there. `reference_rows` includes RefMod rows.
pub fn negative_rows(
    positive_rows: usize,
    negative_rows: usize,
    shared_rows: usize,
    reference_rows: usize,
    generated_rows: usize,
) -> Result<(Vec<[f64; 3]>, NagLayout)> {
    if shared_rows > positive_rows.min(negative_rows) {
        return Err(Error::Msg(format!(
            "minimax-h3-image NAG: {shared_rows} shared rows do not fit captions of \
             {positive_rows} and {negative_rows} rows"
        )));
    }
    let shift = NagTextShift::keep_positive(positive_rows, negative_rows);
    let positions = (shared_rows..negative_rows)
        .map(|row| [(row as i64 + shift) as f64, 0.0, 0.0])
        .collect();
    let layout = NagLayout::joint([
        NagSpan::shared(shared_rows),
        NagSpan::positive(positive_rows - shared_rows),
        NagSpan::shared(reference_rows),
        NagSpan::target(generated_rows),
        NagSpan::negative(negative_rows - shared_rows),
    ])?;
    Ok((positions, layout))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_active_nag_and_selective_scene_attention_conflict() {
        use gen_core::h3_protection::{H3Protection, H3ProtectionAttention};

        let mut request = gen_core::GenerationRequest::default();
        request.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            attention: Some(H3ProtectionAttention::lighting(10.0)),
            ..Default::default()
        }));
        refuse_video_nag_with_selective_protection("h3", &request, false).unwrap();
        assert!(matches!(
            refuse_video_nag_with_selective_protection("h3", &request, true),
            Err(Error::Unsupported(_))
        ));
        request
            .extensions
            .h3_mut()
            .protection
            .as_mut()
            .unwrap()
            .attention
            .as_mut()
            .unwrap()
            .balance = 1.0;
        refuse_video_nag_with_selective_protection("h3", &request, true).unwrap();
    }

    use gen_core::nag::NagBranch;

    /// The media start right after the caption (`t = caption rows`), so a row keeps its offset when
    /// its distance to that origin is the one it has in a request with the negative caption alone.
    #[test]
    fn negative_rows_keep_the_text_to_media_offsets_of_a_separate_run() {
        for (positive, negative, references) in [(9, 5, 0), (5, 5, 0), (5, 9, 0), (30, 41, 24)] {
            let (positions, layout) = negative_rows(positive, negative, 0, references, 16).unwrap();
            assert_eq!(positions.len(), negative);
            for (row, &[t, h, w]) in positions.iter().enumerate() {
                assert_eq!(t - positive as f64, row as f64 - negative as f64);
                assert_eq!([h, w], [0.0, 0.0]);
            }
            let expected = NagLayout::joint([
                NagSpan::positive(positive),
                NagSpan::shared(references),
                NagSpan::target(16),
                NagSpan::negative(negative),
            ]);
            assert_eq!(layout, expected.unwrap());
        }
    }

    #[test]
    fn reuse_shares_the_vision_prefix_and_appends_only_the_prompt() {
        // Captions of 20 vision rows, then a 7-row and a 4-row prompt.
        let (positions, layout) = negative_rows(27, 24, 20, 8, 16).unwrap();
        assert_eq!(positions, [23.0, 24.0, 25.0, 26.0].map(|t| [t, 0.0, 0.0]));
        assert_eq!(
            layout,
            NagLayout::joint([
                NagSpan::shared(20),
                NagSpan::positive(7),
                NagSpan::shared(8),
                NagSpan::target(16),
                NagSpan::negative(4),
            ])
            .unwrap()
        );
        assert_eq!(
            layout.key_ranges(NagBranch::Negative),
            [0..20, 27..55],
            "vision rows, then media and the negative prompt"
        );
    }

    #[test]
    fn the_video_capability_is_valid_and_needs_no_guidance_change() {
        let cap = minimax_h3_video_nag_capability();
        assert!(cap.workspace.unwrap().is_valid());
        assert!(cap.guidance.is_cfg());
        // The routes take no `guidance`: an omitted one is CFG off.
        assert!(cap.cfg_is_off(None, None));
        assert!(!cap.cfg_is_off(Some(4.0), None));
        assert_eq!(video_negative_rows_bound("blur"), 4 + 64);
        // Every joint row, plus the negative caption's text path, plus the reducer.
        let (seq, target, negative) = (10_000, 6_000, 70);
        let rows = video_nag_workspace_rows(seq, target, negative);
        assert!(rows > seq, "{rows}");
        assert!(rows < 2 * seq, "{rows}");
        assert!(video_nag_workspace_rows(seq + 1, target, negative) > rows);
        assert!(video_nag_workspace_rows(seq, target, negative + 1) > rows);
    }

    /// `[vision prefix | prompt | anchors, references and soundtracks | target audio | target
    /// video]`: only the target video is guided.
    #[test]
    fn the_video_layout_guides_the_generated_video_alone() {
        let (positive, conditioning, audio, target) = (9, 10, 6, 8);
        let seq = positive + conditioning + audio + target;
        let generated: Vec<u32> = ((seq - target) as u32..seq as u32).collect();
        let (positions, layout) = video_negative_rows(positive, 7, 4, seq, &generated).unwrap();
        assert_eq!(positions, [6.0, 7.0, 8.0].map(|t| [t, 0.0, 0.0]));
        assert_eq!(
            layout,
            NagLayout::joint([
                NagSpan::shared(4),
                NagSpan::positive(5),
                NagSpan::shared(conditioning + audio),
                NagSpan::target(target),
                NagSpan::negative(3),
            ])
            .unwrap()
        );
        assert_eq!(layout.target_rows(), target);
        assert_eq!(
            layout.query_ranges(NagBranch::Negative),
            std::slice::from_ref(&(seq - target..seq + 3)),
            "only the generated video and the negative prompt attend in the negative branch"
        );
        // Text-to-video: no vision prefix, no conditioning rows.
        let t2va_generated: Vec<u32> = (11..19).collect();
        let (_, t2va) = video_negative_rows(5, 3, 0, 19, &t2va_generated).unwrap();
        assert_eq!(
            t2va,
            NagLayout::joint([
                NagSpan::positive(5),
                NagSpan::shared(6),
                NagSpan::target(8),
                NagSpan::negative(3),
            ])
            .unwrap()
        );
    }

    fn video_caps() -> gen_core::Capabilities {
        gen_core::Capabilities {
            nag: Some(minimax_h3_video_nag_capability()),
            ..Default::default()
        }
    }

    fn video_request(negative: Option<&str>) -> gen_core::GenerationRequest {
        let mut req = gen_core::GenerationRequest {
            prompt: "a cellist on a rooftop".into(),
            width: 1344,
            height: 768,
            frames: Some(124),
            count: 1,
            ..Default::default()
        };
        req.features.nag = negative.map(|negative| gen_core::NagConfig {
            negative_prompt: negative.into(),
            ..Default::default()
        });
        req
    }

    /// NAG absent, phi 0 or alpha 0 prices nothing before any geometry is read (an unresolved
    /// canvas would be refused by the row bound), on either side of the native-facts switch.
    #[test]
    fn inactive_video_nag_is_none_before_any_geometry() {
        let caps = video_caps();
        let mut unresolved = video_request(None);
        unresolved.width = 0;
        for native in [false, true] {
            assert_eq!(
                video_request_nag_workspace_bytes(&caps, &unresolved, native).unwrap(),
                None
            );
            for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
                let mut req = video_request(Some("blurry"));
                req.width = 0;
                let nag = req.features.nag.as_mut().unwrap();
                (nag.phi, nag.alpha) = (phi, alpha);
                assert_eq!(
                    video_request_nag_workspace_bytes(&caps, &req, native).unwrap(),
                    None
                );
            }
        }
        // Active NAG on a route without NAG is the policy's typed refusal, not a price.
        assert!(video_request_nag_workspace_bytes(
            &gen_core::Capabilities::default(),
            &video_request(Some("blurry")),
            false
        )
        .is_err());
    }

    /// With native allocation facts, the H3 row bound every native pricer reads already packs the
    /// negative caption and the law's rows: the seam adds nothing, so the caller cannot count it
    /// twice.
    #[test]
    fn natively_priced_video_nag_adds_nothing_beyond_the_row_bound() {
        let caps = video_caps();
        let guided = video_request(Some("blurry, distorted"));
        assert_eq!(
            video_request_nag_workspace_bytes(&caps, &guided, true).unwrap(),
            Some(0)
        );
        // The row bound the native pricers read is where it is priced.
        let plain = video_request(None);
        let (with, _) = crate::veda::workspace::h3_row_bound((&guided).into()).unwrap();
        let (without, _) = crate::veda::workspace::h3_row_bound((&plain).into()).unwrap();
        assert!(with > without);
    }

    /// Without native facts the whole law is reported at the rows the forward packs: every token
    /// frame of the clip as the target, the negative at the larger of its byte bound and the cap.
    #[test]
    fn unpriced_video_nag_reports_the_clip_law_and_prices_a_long_negative() {
        let caps = video_caps();
        let price = |negative: &str| {
            video_request_nag_workspace_bytes(&caps, &video_request(Some(negative)), false)
                .unwrap()
                .unwrap()
        };
        let plain = video_request(None);
        let (seq, _) = crate::veda::workspace::h3_row_bound((&plain).into()).unwrap();
        let (grid, _) = crate::veda::workspace::h3_visual_grids((&plain).into()).unwrap();
        let target: u64 = grid.iter().product();
        let cap = gen_core::h3_image::MAX_PROMPT_TOKENS as u64;
        let context = (seq - target).max(cap);

        // A short negative is priced at the declared cap, as the default prices it.
        let short = price("blurry");
        assert_eq!(short, price("b"));
        assert_eq!(short, video_nag_workspace_bytes(target, context, cap));
        // A negative longer than the cap prices its own rows.
        let long = "a".repeat(5000);
        let rows = video_negative_rows_bound(&long) as u64;
        assert!(rows > cap);
        assert_eq!(
            price(&long),
            video_nag_workspace_bytes(target, context, rows)
        );
        assert!(price(&long) > short);
        // Never below the shared default, which prices one frame of target rows.
        let guided = video_request(Some("blurry"));
        let default = gen_core::nag_request_workspace_bytes(
            &caps,
            &guided,
            gen_core::NagRequestShape::of(&guided),
        )
        .unwrap()
        .unwrap();
        assert!(short > default, "{short} <= {default}");
        // The packed-row form is the same law.
        let workspace = minimax_h3_video_nag_capability().workspace.unwrap();
        let row =
            6 * u64::from(workspace.hidden_size) * u64::from(workspace.activation_element_bytes);
        assert_eq!(
            video_nag_workspace_rows(seq + rows, target, rows),
            video_nag_workspace_bytes(target, seq - target, rows).div_ceil(row)
        );
    }

    #[test]
    fn the_image_nag_increment_is_the_negative_context_and_the_declared_law() {
        let workspace = gen_core::h3_image::minimax_h3_image_nag_capability()
            .workspace
            .unwrap();
        let (text, negative, prompt, slots) = (4096 + 1040, 68 + 1040, 68, 1024);
        assert_eq!(
            image_nag_workspace_bytes((2048, 2048), text, negative, prompt, slots),
            negative * 5120 * 4
                + workspace.incremental_workspace_bytes(2048, 2048, 1, text, prompt, slots)
        );
        assert!(
            image_nag_workspace_bytes((2048, 2048), text, negative + 1, prompt + 1, slots)
                > image_nag_workspace_bytes((2048, 2048), text, negative, prompt, slots)
        );
    }

    #[test]
    fn nag_with_veda_is_a_typed_refusal() {
        let mut req = gen_core::GenerationRequest::default();
        assert!(refuse_video_nag_with_veda("h3", &req, true).is_ok());
        req.extensions.h3 = Some(gen_core::H3Extension {
            veda: Some(gen_core::VedaRequest {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        });
        assert!(refuse_video_nag_with_veda("h3", &req, false).is_ok());
        assert!(matches!(
            refuse_video_nag_with_veda("h3", &req, true),
            Err(Error::Unsupported(message)) if message.contains("Veda")
        ));
    }

    #[test]
    fn the_video_layout_refuses_generated_rows_that_are_not_trailing() {
        let seq = 30;
        let trailing: Vec<u32> = (22..30).collect();
        let early: Vec<u32> = (20..28).collect();
        let gapped: Vec<u32> = (21..30).filter(|&r| r != 25).collect();
        assert!(video_negative_rows(9, 4, 0, seq, &trailing).is_ok());
        assert!(video_negative_rows(9, 4, 0, seq, &early).is_err());
        assert!(video_negative_rows(9, 4, 0, seq, &gapped).is_err());
        assert!(video_negative_rows(9, 4, 0, seq, &[] as &[u32]).is_err());
        // The generated rows cannot overlap the caption.
        assert!(video_negative_rows(25, 4, 0, seq, &trailing).is_err());
    }

    #[test]
    fn a_negative_caption_needs_rows_of_its_own() {
        assert!(negative_rows(27, 20, 20, 8, 16).is_err());
        assert!(negative_rows(27, 0, 0, 8, 16).is_err());
        assert!(negative_rows(27, 15, 20, 8, 16).is_err());
        assert!(negative_rows(19, 24, 20, 8, 16).is_err());
    }

    #[test]
    fn the_vision_prefix_ends_at_the_last_vision_block() {
        let ids = gen_core::h3_image::VisionBlockIds {
            vision_start: 1,
            image_pad: 2,
            vision_end: 3,
        };
        let (_, tags) =
            gen_core::h3_image::edit_presentation("p", &[4, 2], ids, |_| Ok(vec![7; 3])).unwrap();
        // Two blocks of a 3-row label, the markers and the pads, then the 3-row prompt.
        assert_eq!(vision_prefix_rows(&tags), (3 + 2 + 4) + (3 + 2 + 2));
        assert_eq!(tags.len() - vision_prefix_rows(&tags), 3);
        assert_eq!(vision_prefix_rows(&[1u32, 1, 1]), 0);
    }
}
