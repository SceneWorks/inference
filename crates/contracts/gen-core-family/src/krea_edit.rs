//! Krea 2 grounded-edit NAG geometry, shared by the MLX and Candle providers (SW-7522).
//!
//! A Krea 2 edit (`krea_2_edit`, `krea_2_turbo_edit`) runs one guided forward over
//! `[positive caption, references, target, negative caption]`. Every reference is VAE-encoded at the
//! output canvas, so each packs one target frame of rows. Both captions are *grounded*: the Qwen3-VL
//! edit template `{prefix}(<|vision_start|><|image_pad|>×nₖ<|vision_end|>)ₖ{text}{suffix}` carries
//! every reference's merged vision tokens, the NAG negative included, and the condition encoder drops
//! the system prefix. The shared default prices the negative at the text cap alone, which falls short
//! by every reference's pads (4096 for one 2048² reference). Both providers price an active NAG edit
//! through [`edit_request_nag_workspace_bytes`], passing the merged vision-token count of their own
//! image processor, so the encode and the price read one geometry.

use gen_core::{Capabilities, Conditioning, GenerationRequest, Image, NagRequestShape, Result};

use crate::caption_bound::caption_text_token_bound;

/// Template-prefix tokens the condition encoder drops from every caption (both providers'
/// `tokenizer::PREFIX_TOKENS`); the encode's token cap counts them, the DiT never reads them.
pub const TEMPLATE_PREFIX_TOKENS: u64 = 34;

/// Tokens of the assistant cue after the caption text, `<|im_end|>\n<|im_start|>assistant\n`:
/// `<|im_end|>`, `\n`, `<|im_start|>`, `assistant`, `\n`.
pub const TEMPLATE_SUFFIX_TOKENS: u64 = 5;

/// `<|vision_start|>` and `<|vision_end|>` around each reference's `<|image_pad|>` run.
pub const VISION_MARKER_TOKENS: u64 = 2;

/// Rows of one grounded caption the DiT reads: each reference's merged vision tokens and its two
/// markers, then the caption text and the assistant cue at no fewer than `text_cap` rows (the
/// route's text law; a longer text lifts it to its own bound), capped at what the encode admits:
/// `max_edit_tokens` less the dropped prefix.
///
/// The text's bound is [`caption_text_token_bound`] under the Qwen2 byte-level BPE both providers
/// share; the template's special tokens split the caption text from its neighbors, so the bound
/// holds for the text alone.
pub fn grounded_caption_rows(
    text: &str,
    vision_tokens: &[u64],
    text_cap: u64,
    max_edit_tokens: u64,
) -> u64 {
    let vision = vision_tokens
        .iter()
        .map(|tokens| tokens.saturating_add(VISION_MARKER_TOKENS))
        .fold(0u64, u64::saturating_add);
    let text_rows =
        text_cap.max(caption_text_token_bound(text).saturating_add(TEMPLATE_SUFFIX_TOKENS));
    vision
        .saturating_add(text_rows)
        .min(max_edit_tokens.saturating_sub(TEMPLATE_PREFIX_TOKENS))
}

/// The edit sources in their fixed order (image 1, then image 2): a `Reference` image or every
/// `MultiReference` image, as both providers resolve them.
pub fn edit_reference_images(req: &GenerationRequest) -> Vec<&Image> {
    let mut references = Vec::new();
    for conditioning in &req.conditioning {
        match conditioning {
            Conditioning::Reference { image, .. } => references.push(image),
            Conditioning::MultiReference { images } => references.extend(images.iter()),
            _ => {}
        }
    }
    references
}

/// Extra live bytes an active NAG Krea edit request adds above the route's NAG-off peak, on either
/// provider. `Ok(None)` without active NAG (absent, `phi` 0 or `alpha` 0), before any other work.
///
/// `vision_tokens` is the provider's own merged vision-token count for a reference (its image
/// processor's resize and the tower's spatial merge), the `<|image_pad|>` run the encode emits. Both
/// captions are priced at [`grounded_caption_rows`] with the route's declared text and edit caps,
/// and the references at one canvas frame of rows each, the rows the DiT packs beside the target.
pub fn edit_request_nag_workspace_bytes(
    capabilities: &Capabilities,
    req: &GenerationRequest,
    vision_tokens: impl Fn(&Image) -> Result<u64>,
) -> Result<Option<u64>> {
    let Some(nag) = req.active_nag() else {
        return Ok(None);
    };
    let Some(workspace) = capabilities.nag.and_then(|nag| nag.workspace) else {
        return gen_core::nag_request_workspace_bytes(capabilities, req, NagRequestShape::of(req));
    };
    let references = edit_reference_images(req);
    let vision = references
        .iter()
        .map(|image| vision_tokens(image))
        .collect::<Result<Vec<_>>>()?;
    let text_cap = u64::from(workspace.max_text_tokens);
    let max_edit_tokens = u64::from(workspace.max_edit_text_tokens);
    let reference_rows = (references.len() as u64)
        .saturating_mul(workspace.frame_target_rows(req.width, req.height));
    let shape = NagRequestShape::of(req)
        .with_reference_tokens(reference_rows)
        .with_positive_tokens(grounded_caption_rows(
            &req.prompt,
            &vision,
            text_cap,
            max_edit_tokens,
        ))
        .with_negative_tokens(grounded_caption_rows(
            &nag.negative_prompt,
            &vision,
            text_cap,
            max_edit_tokens,
        ));
    gen_core::nag_request_workspace_bytes(capabilities, req, shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KREA_NAG_WORKSPACE;
    use gen_core::{NagCapability, NagConfig};

    const TEXT_CAP: u64 = KREA_NAG_WORKSPACE.max_text_tokens as u64;
    const EDIT_CAP: u64 = KREA_NAG_WORKSPACE.max_edit_text_tokens as u64;
    const ROW_CAP: u64 = EDIT_CAP - TEMPLATE_PREFIX_TOKENS;

    /// A stand-in for the providers' Qwen3-VL count on sides that are multiples of 32 inside the
    /// processor's pixel bounds: one merged token per 32-pixel square. The provider crates test their
    /// own processor law.
    fn pads(image: &Image) -> Result<u64> {
        Ok(u64::from(image.width / 32) * u64::from(image.height / 32))
    }

    fn capabilities() -> Capabilities {
        Capabilities {
            nag: Some(NagCapability::new(0.0, 0.0).with_workspace(KREA_NAG_WORKSPACE)),
            ..Capabilities::default()
        }
    }

    fn image(side: u32) -> Image {
        Image {
            width: side,
            height: side,
            pixels: vec![0; (side * side * 3) as usize],
        }
    }

    fn active() -> NagConfig {
        NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        }
    }

    fn request(side: u32, references: Vec<Image>, nag: Option<NagConfig>) -> GenerationRequest {
        let mut req = GenerationRequest {
            prompt: "make it autumn".into(),
            width: side,
            height: side,
            count: 1,
            guidance: Some(0.0),
            conditioning: vec![Conditioning::MultiReference { images: references }],
            ..Default::default()
        };
        req.features.nag = nag;
        req
    }

    fn price(req: &GenerationRequest) -> Option<u64> {
        edit_request_nag_workspace_bytes(&capabilities(), req, pads).unwrap()
    }

    fn law(side: u32, positive: u64, negative: u64, references: u64) -> u64 {
        KREA_NAG_WORKSPACE.incremental_workspace_bytes(
            side,
            side,
            1,
            positive,
            negative,
            references * KREA_NAG_WORKSPACE.frame_target_rows(side, side),
        )
    }

    #[test]
    fn caption_rows_add_vision_blocks_to_the_text_cap_and_stop_at_the_encode_cap() {
        assert_eq!(
            grounded_caption_rows("blurry", &[], TEXT_CAP, EDIT_CAP),
            1024
        );
        assert_eq!(
            grounded_caption_rows("blurry", &[4096], TEXT_CAP, EDIT_CAP),
            1024 + 4096 + 2
        );
        assert_eq!(
            grounded_caption_rows("blurry", &[1024, 256], TEXT_CAP, EDIT_CAP),
            1024 + 1026 + 258
        );
        // Two 2048² references exceed what the encode admits: the rows stop at its cap.
        assert_eq!(
            grounded_caption_rows("blurry", &[4096, 4096], TEXT_CAP, EDIT_CAP),
            ROW_CAP
        );
        // A caption longer than the text cap prices its own bound, never the cap alone.
        let long = "a".repeat(3000);
        assert_eq!(
            grounded_caption_rows(&long, &[256], TEXT_CAP, EDIT_CAP),
            258 + 3000 + TEMPLATE_SUFFIX_TOKENS
        );
    }

    #[test]
    fn a_2048_reference_prices_its_pads_in_both_grounded_captions() {
        let req = request(1024, vec![image(2048)], Some(active()));
        let caption = TEXT_CAP + 4096 + VISION_MARKER_TOKENS;
        assert_eq!(price(&req), Some(law(1024, caption, caption, 1)));
        // The shared default prices the negative at the text cap and misses the 4096 pads.
        let default =
            gen_core::nag_request_workspace_bytes(&capabilities(), &req, NagRequestShape::of(&req))
                .unwrap()
                .unwrap();
        assert_eq!(default, law(1024, EDIT_CAP, TEXT_CAP, 1));
        assert!(law(1024, caption, caption, 1) > law(1024, caption, TEXT_CAP, 1));
        // The positive is the same grounded caption: its exact rows replace the 8192-row edit cap.
        assert!(caption < EDIT_CAP);
        // `count` multiplies the price.
        let mut batch = req.clone();
        batch.count = 2;
        assert_eq!(price(&batch), Some(2 * price(&req).unwrap()));
    }

    #[test]
    fn two_references_sum_their_pads_and_rows() {
        let one = request(1024, vec![image(1024)], Some(active()));
        let two = request(1024, vec![image(1024), image(512)], Some(active()));
        let caption_one = TEXT_CAP + 1024 + 2;
        let caption_two = TEXT_CAP + (1024 + 2) + (256 + 2);
        assert_eq!(price(&one), Some(law(1024, caption_one, caption_one, 1)));
        assert_eq!(price(&two), Some(law(1024, caption_two, caption_two, 2)));
        assert!(price(&two) > price(&one));
        // A single `Reference` resolves like a one-image `MultiReference`.
        let mut single = one.clone();
        single.conditioning = vec![Conditioning::Reference {
            image: image(1024),
            strength: None,
        }];
        assert_eq!(price(&single), price(&one));
    }

    #[test]
    fn inactive_nag_prices_nothing_before_any_other_work() {
        for nag in [
            None,
            Some(NagConfig {
                phi: 0.0,
                ..active()
            }),
            Some(NagConfig {
                alpha: 0.0,
                ..active()
            }),
        ] {
            let req = request(1024, vec![image(2048)], nag);
            let priced = edit_request_nag_workspace_bytes(&capabilities(), &req, |_| {
                panic!("inactive NAG reads no reference")
            });
            assert_eq!(priced.unwrap(), None);
        }
    }

    #[test]
    fn a_vision_count_error_or_a_refused_request_is_returned() {
        let req = request(1024, vec![image(2048)], Some(active()));
        assert!(
            edit_request_nag_workspace_bytes(&capabilities(), &req, |_| {
                Err(gen_core::Error::Msg("zero dimension".into()))
            })
            .is_err()
        );
        let mut cfg_on = req;
        cfg_on.guidance = Some(3.5);
        assert!(edit_request_nag_workspace_bytes(&capabilities(), &cfg_on, pads).is_err());
    }
}
