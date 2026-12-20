//! Qwen-Image-Edit reference geometry, shared by the MLX and Candle providers (SW-7522).
//!
//! An edit forward packs `[positive caption, target, references, negative caption]`. Every
//! reference is VAE-encoded at the **condition size** of the *last* reference (~384² area, each side
//! a multiple of 32), never at the output canvas, and packed at one row per 16-pixel square beside
//! the target rows. The *first* reference is the one vision input of the edit chat template, so its
//! `<|image_pad|>` tokens are rows of every caption encoded through that template, the NAG negative
//! included. Both providers encode with [`condition_resize_dims`] and price an active NAG request
//! through [`edit_request_nag_workspace_bytes`], so the encode and the price read one geometry.

use gen_core::{Conditioning, GenerationRequest, Image, NagRequestShape, Result};

/// Target condition area (fork `CONDITION_IMAGE_SIZE`): a reference is scaled to ~384², preserving
/// aspect, with each side rounded to a multiple of 32.
const CONDITION_AREA: f64 = 384.0 * 384.0;

/// Pixels per packed reference row: the 8x VAE downsample followed by the 2x2 latent pack.
const PACKED_ROW_EDGE: usize = 16;

/// Condition-resize dims `(width, height)`: `w = round(√(area·ratio)/32)·32`, `h = round((w/ratio)
/// /32)·32`, `ratio = width/height`. Round-half-to-even (Python `round`). An extreme aspect ratio
/// collapses a side to 0, which both providers refuse before encoding.
pub fn condition_resize_dims(width: usize, height: usize) -> (usize, usize) {
    let ratio = width as f64 / height as f64;
    let cw = (CONDITION_AREA * ratio).sqrt();
    let ch = cw / ratio;
    let cw = (cw / 32.0).round_ties_even() * 32.0;
    let ch = (ch / 32.0).round_ties_even() * 32.0;
    (cw as usize, ch as usize)
}

/// Packed rows of one reference VAE-encoded at `width` x `height`: the `(height/16, width/16)`
/// `cond_grid` the encode returns.
pub fn reference_latent_rows(width: usize, height: usize) -> u64 {
    ((height / PACKED_ROW_EDGE) as u64).saturating_mul((width / PACKED_ROW_EDGE) as u64)
}

/// Both native Qwen-Image edit routes admit at most five references.
pub const MAX_EDIT_REFERENCES: usize = 5;

pub fn validate_edit_reference_count(route_id: &str, count: usize) -> Result<()> {
    if count == 0 {
        return Err(gen_core::Error::Msg(format!(
            "{route_id} requires a Reference or MultiReference conditioning image"
        )));
    }
    if count > MAX_EDIT_REFERENCES {
        return Err(gen_core::Error::Msg(format!(
            "{route_id}: {count} references exceed the maximum of {MAX_EDIT_REFERENCES}"
        )));
    }
    Ok(())
}

/// Count without collecting or cloning reference images, before request admission.
pub fn validate_edit_request_reference_count(
    route_id: &str,
    req: &GenerationRequest,
) -> Result<()> {
    let count = req
        .conditioning
        .iter()
        .map(|conditioning| match conditioning {
            Conditioning::Reference { .. } => 1,
            Conditioning::MultiReference { images } => images.len(),
            _ => 0,
        })
        .fold(0usize, usize::saturating_add);
    validate_edit_reference_count(route_id, count)
}

/// The edit references in order: a `Reference` image or every `MultiReference` image. The first
/// drives the caption's vision tokens, the last sets the condition size of all of them.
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

/// Reference rows one edit forward packs beside the target: every reference encoded at the
/// condition size of the last one.
pub fn edit_reference_rows(references: &[&Image]) -> u64 {
    let Some(last) = references.last() else {
        return 0;
    };
    let (width, height) = condition_resize_dims(last.width as usize, last.height as usize);
    reference_latent_rows(width, height).saturating_mul(references.len() as u64)
}

/// The length law of the edit caption encode, as a provider's encode applies it to every caption
/// (positive and NAG negative alike): the tokenizer right-truncates the whole formatted caption
/// (system prefix, the first reference's image pads, the prompt) at `max_length` ids, then the
/// vision-language encoder drops the leading `prefix_trim` template tokens. Each provider builds it
/// from the values its own encode reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EditCaptionEncode {
    /// Right-truncation length of the whole formatted caption (the tokenizer's `max_length`).
    pub max_length: usize,
    /// Leading template tokens the encoder drops from every encoded caption.
    pub prefix_trim: usize,
}

impl EditCaptionEncode {
    /// The most caption rows the encode keeps for any prompt and any reference:
    /// `max_length - prefix_trim`.
    pub const fn max_kept_rows(self) -> u64 {
        self.max_length.saturating_sub(self.prefix_trim) as u64
    }
}

/// Extra live bytes an active NAG edit request adds above the route's NAG-off peak, on either
/// provider. `Ok(None)` without active NAG (absent, `phi` 0 or `alpha` 0), before any other work.
///
/// The declared workspace is priced at the request's canvas (the edit renders it unchanged) with the
/// exact reference rows of [`edit_reference_rows`], which the shared default would price at the
/// canvas instead. The negative caption is an edit caption as well, so the first reference's image
/// pads sit inside it beside the text: the declared text cap prices it at `max_text_tokens + pads`
/// rows. The encode right-truncates that whole caption, pads included, at `caption.max_length` and
/// drops `caption.prefix_trim` template tokens, so whatever the prompt it never keeps more than
/// [`EditCaptionEncode::max_kept_rows`]; the shape's negative rows are the smaller of the two,
/// priced by the shared law. With the shipped Qwen-Image encode (1058 - 64 = 994 rows, below even
/// the 1024-row text cap) the truncation always binds, so the price is the encode's hard bound.
/// `image_pad_tokens` is the provider's own count for an image of the given condition
/// `(width, height)`.
pub fn edit_request_nag_workspace_bytes(
    capabilities: &gen_core::Capabilities,
    req: &GenerationRequest,
    caption: EditCaptionEncode,
    image_pad_tokens: impl FnOnce(usize, usize) -> u64,
) -> Result<Option<u64>> {
    if req.active_nag().is_none() {
        return Ok(None);
    }
    let references = edit_reference_images(req);
    let mut shape = NagRequestShape::of(req)
        .with_canvas(req.width, req.height)
        .with_reference_tokens(edit_reference_rows(&references));
    if let (Some(first), Some(workspace)) = (
        references.first(),
        capabilities.nag.and_then(|nag| nag.workspace),
    ) {
        let (width, height) = condition_resize_dims(first.width as usize, first.height as usize);
        let pads = image_pad_tokens(width, height);
        let uncapped = u64::from(workspace.max_text_tokens).saturating_add(pads);
        shape = shape.with_negative_tokens(uncapped.min(caption.max_kept_rows()));
    }
    gen_core::nag_request_workspace_bytes(capabilities, req, shape)
}

#[cfg(test)]
mod tests {
    #[test]
    fn edit_reference_count_matches_native_admission_ceiling() {
        assert!(super::validate_edit_reference_count("qwen_image_edit", 0).is_err());
        assert!(super::validate_edit_reference_count("qwen_image_edit", 1).is_ok());
        assert!(super::validate_edit_reference_count(
            "qwen_image_edit",
            super::MAX_EDIT_REFERENCES
        )
        .is_ok());
        assert!(super::validate_edit_reference_count(
            "qwen_image_edit",
            super::MAX_EDIT_REFERENCES + 1
        )
        .is_err());
    }

    use super::*;
    use gen_core::{Capabilities, NagCapability, NagConfig, NagWorkspace};

    /// The Qwen-Image MMDiT workspace both providers declare.
    const WORKSPACE: NagWorkspace = NagWorkspace {
        hidden_size: 3072,
        intermediate_size: 12288,
        text_embedding_width: 3584,
        max_text_tokens: 1024,
        max_edit_text_tokens: 2048,
        activation_element_bytes: 4,
        image_patch_edge: 16,
    };
    /// The edit caption encode both providers run: right-truncate at 1058 ids, drop 64 template
    /// tokens (each provider pins its own values to its encoder contract).
    const ENCODE: EditCaptionEncode = EditCaptionEncode {
        max_length: 1058,
        prefix_trim: 64,
    };
    /// The negative rows the shipped encode keeps at most: below the 1024-row text cap.
    const KEPT: u64 = 1058 - 64;
    /// A Qwen2-VL count for the tests: one pad per 28-pixel square.
    fn qwen_pads(width: usize, height: usize) -> u64 {
        ((width / 28) * (height / 28)) as u64
    }

    fn capabilities() -> Capabilities {
        Capabilities {
            nag: Some(NagCapability::new(4.0, 1.0).with_workspace(WORKSPACE)),
            ..Capabilities::default()
        }
    }

    fn image(width: u32, height: u32) -> Image {
        Image {
            width,
            height,
            pixels: vec![0; (width * height * 3) as usize],
        }
    }

    fn request(side: u32, references: Vec<Image>, nag: Option<NagConfig>) -> GenerationRequest {
        let mut req = GenerationRequest {
            prompt: "make it night".into(),
            width: side,
            height: side,
            count: 1,
            guidance: Some(1.0),
            conditioning: vec![Conditioning::MultiReference { images: references }],
            ..Default::default()
        };
        req.features.nag = nag;
        req
    }

    fn active() -> NagConfig {
        NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        }
    }

    fn price(req: &GenerationRequest) -> Option<u64> {
        edit_request_nag_workspace_bytes(&capabilities(), req, ENCODE, qwen_pads).unwrap()
    }

    #[test]
    fn condition_dims_and_rows_match_the_encode() {
        assert_eq!(condition_resize_dims(512, 512), (384, 384));
        assert_eq!(condition_resize_dims(768, 512), (480, 320));
        assert_eq!(condition_resize_dims(512, 768), (320, 480));
        assert_eq!(condition_resize_dims(64, 64), (384, 384));
        assert_eq!(reference_latent_rows(384, 384), 576);
        assert_eq!(reference_latent_rows(480, 320), 600);
        // Every reference takes the last one's condition size.
        let refs = [image(512, 512), image(768, 512)];
        assert_eq!(
            edit_reference_rows(&refs.iter().collect::<Vec<_>>()),
            2 * 600
        );
        assert_eq!(edit_reference_rows(&[]), 0);
    }

    #[test]
    fn a_small_canvas_prices_each_reference_at_its_condition_rows() {
        let req = request(256, vec![image(64, 64)], Some(active()));
        // The canvas default prices the reference at 256 rows; the encode packs 576.
        let canvas_rows = WORKSPACE.frame_target_rows(256, 256);
        assert_eq!(canvas_rows, 256);
        // 1024 + 196 pads uncapped, but the encode keeps at most 994 negative rows.
        assert!(1024 + qwen_pads(384, 384) > KEPT);
        let expected = WORKSPACE.incremental_workspace_bytes(256, 256, 1, 2048, KEPT, 576);
        assert_eq!(price(&req), Some(expected));
        let default =
            gen_core::nag_request_workspace_bytes(&capabilities(), &req, NagRequestShape::of(&req))
                .unwrap()
                .unwrap();
        assert!(expected > default, "the canvas default under-prices");
        // Two references both pack at the condition size.
        let two = request(256, vec![image(64, 64), image(64, 64)], Some(active()));
        assert_eq!(
            price(&two),
            Some(WORKSPACE.incremental_workspace_bytes(256, 256, 1, 2048, KEPT, 1152))
        );
    }

    #[test]
    fn a_large_canvas_keeps_its_target_rows_and_the_exact_references() {
        let req = request(1024, vec![image(1024, 1024)], Some(active()));
        let bytes = price(&req).unwrap();
        assert_eq!(
            bytes,
            WORKSPACE.incremental_workspace_bytes(1024, 1024, 1, 2048, KEPT, 576)
        );
        // Exactly the shared law at this canvas with the exact reference rows and the negative rows
        // the encode keeps.
        let shared = gen_core::nag_request_workspace_bytes(
            &capabilities(),
            &req,
            NagRequestShape::of(&req)
                .with_reference_tokens(576)
                .with_negative_tokens(KEPT),
        )
        .unwrap()
        .unwrap();
        assert_eq!(bytes, shared);
        // `count` multiplies the price.
        let mut batch = req.clone();
        batch.count = 2;
        assert_eq!(price(&batch), Some(2 * bytes));
    }

    /// The pre-shape formula: the shared law with the text-cap negative, moved by hand at the edit
    /// positive cap to the negative rows the encode keeps (`min(max_length - prefix_trim, text cap +
    /// pads)`), up for the pads or down for the truncation. Kept only to pin the shape-based price to
    /// it byte for byte.
    fn hand_priced(
        capabilities: &Capabilities,
        req: &GenerationRequest,
        caption: EditCaptionEncode,
        image_pad_tokens: impl FnOnce(usize, usize) -> u64,
    ) -> Result<Option<u64>> {
        if req.active_nag().is_none() {
            return Ok(None);
        }
        let references = edit_reference_images(req);
        let reference_rows = edit_reference_rows(&references);
        let shape = NagRequestShape::of(req)
            .with_canvas(req.width, req.height)
            .with_reference_tokens(reference_rows);
        let Some(bytes) = gen_core::nag_request_workspace_bytes(capabilities, req, shape)? else {
            return Ok(None);
        };
        let Some(workspace) = capabilities.nag.and_then(|nag| nag.workspace) else {
            return Ok(Some(bytes));
        };
        let Some(first) = references.first() else {
            return Ok(Some(bytes));
        };
        let (width, height) = condition_resize_dims(first.width as usize, first.height as usize);
        let pads = image_pad_tokens(width, height);
        let negative = u64::from(workspace.max_text_tokens);
        let kept = negative
            .saturating_add(pads)
            .min(caption.max_length.saturating_sub(caption.prefix_trim) as u64);
        let priced = |negative_tokens: u64| {
            workspace.incremental_workspace_bytes(
                shape.width,
                shape.height,
                req.count.max(1),
                u64::from(workspace.max_edit_text_tokens),
                negative_tokens,
                reference_rows,
            )
        };
        Ok(Some(if kept >= negative {
            bytes.saturating_add(priced(kept) - priced(negative))
        } else {
            bytes - (priced(negative) - priced(kept))
        }))
    }

    /// The negative rows priced through `with_negative_tokens` equal the hand-moved cost for every
    /// canvas, reference layout, batch and NAG state, with or without a declared workspace, and
    /// under the shipped encode (truncation binds), a roomy one (the pads bind) and a tight one.
    #[test]
    fn shape_priced_negative_pads_match_the_hand_formula() {
        let encodes = [
            ENCODE,
            EditCaptionEncode {
                max_length: 4096,
                prefix_trim: 64,
            },
            EditCaptionEncode {
                max_length: 512,
                prefix_trim: 64,
            },
        ];
        let undeclared = Capabilities {
            nag: Some(NagCapability::new(4.0, 1.0)),
            ..Capabilities::default()
        };
        let layouts: Vec<Vec<Conditioning>> = vec![
            vec![],
            vec![Conditioning::MultiReference { images: vec![] }],
            vec![Conditioning::Reference {
                image: image(64, 64),
                strength: None,
            }],
            vec![Conditioning::Reference {
                image: image(1024, 768),
                strength: None,
            }],
            vec![Conditioning::MultiReference {
                images: vec![image(512, 512), image(768, 512)],
            }],
            vec![Conditioning::MultiReference {
                images: vec![image(40, 120), image(1024, 1024), image(300, 500)],
            }],
            vec![
                Conditioning::Reference {
                    image: image(96, 64),
                    strength: None,
                },
                Conditioning::MultiReference {
                    images: vec![image(640, 480)],
                },
            ],
        ];
        let (mut checked, mut padded) = (0, 0);
        for caps in [capabilities(), undeclared] {
            for (width, height) in [(256, 256), (512, 768), (1024, 1024), (1328, 800)] {
                for (layout, conditioning) in layouts.iter().enumerate() {
                    for count in [0, 1, 3] {
                        for nag in [
                            None,
                            Some(active()),
                            Some(NagConfig {
                                phi: 0.0,
                                ..active()
                            }),
                        ] {
                            for guidance in [Some(1.0), Some(4.0), None] {
                                let mut req = GenerationRequest {
                                    prompt: "make it night".into(),
                                    width,
                                    height,
                                    count,
                                    guidance,
                                    conditioning: conditioning.clone(),
                                    ..Default::default()
                                };
                                req.features.nag = nag.clone();
                                for caption in encodes {
                                    let shaped = edit_request_nag_workspace_bytes(
                                        &caps, &req, caption, qwen_pads,
                                    );
                                    let hand = hand_priced(&caps, &req, caption, qwen_pads);
                                    match (shaped, hand) {
                                        (Ok(shaped), Ok(hand)) => {
                                            assert_eq!(
                                                shaped, hand,
                                                "{width}x{height} count {count} layout {layout} \
                                                 {caption:?}"
                                            );
                                            if shaped.is_some()
                                                && !edit_reference_images(&req).is_empty()
                                            {
                                                padded += 1;
                                            }
                                        }
                                        (Err(_), Err(_)) => {}
                                        (shaped, hand) => panic!(
                                            "layout {layout} diverged: {shaped:?} vs {hand:?}"
                                        ),
                                    }
                                    checked += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 2 * 4 * 7 * 3 * 3 * 3 * 3);
        // Priced with pads: 4 canvases x 5 reference layouts x 3 counts x active NAG x CFG off
        // (guidance 1.0; the default guidance 4.0 is CFG on and refused) x 3 encodes.
        assert_eq!(padded, 4 * 5 * 3 * 3);
    }

    /// The encode's truncation caps the negative's rows: the shipped encode keeps 994 rows of a
    /// 1024 + 196-row caption, a roomy encode keeps every row, and a tight one keeps fewer; the
    /// price follows the kept rows and never exceeds the uncapped bound.
    #[test]
    fn truncation_caps_the_negative_caption_rows() {
        let req = request(512, vec![image(512, 512)], Some(active()));
        let pads = qwen_pads(384, 384);
        assert_eq!(pads, 169);
        let at =
            |negative: u64| WORKSPACE.incremental_workspace_bytes(512, 512, 1, 2048, negative, 576);
        let priced = |caption: EditCaptionEncode| {
            edit_request_nag_workspace_bytes(&capabilities(), &req, caption, qwen_pads)
                .unwrap()
                .unwrap()
        };
        // Shipped: the truncation binds below even the 1024-row text cap.
        assert_eq!(ENCODE.max_kept_rows(), KEPT);
        assert!(KEPT < u64::from(WORKSPACE.max_text_tokens));
        assert_eq!(priced(ENCODE), at(KEPT));
        // Roomy: nothing truncates, the text cap plus pads binds.
        let roomy = EditCaptionEncode {
            max_length: 4096,
            prefix_trim: 64,
        };
        assert_eq!(priced(roomy), at(1024 + pads));
        // Between the text cap and the uncapped bound: the truncation still binds.
        let between = EditCaptionEncode {
            max_length: 1024 + 64 + 100,
            prefix_trim: 64,
        };
        assert_eq!(priced(between), at(1124));
        assert!(priced(ENCODE) < priced(between) && priced(between) < priced(roomy));
        // A trim at or past the truncation length keeps nothing.
        let empty = EditCaptionEncode {
            max_length: 64,
            prefix_trim: 100,
        };
        assert_eq!(empty.max_kept_rows(), 0);
        assert_eq!(priced(empty), at(0));
    }

    #[test]
    fn inactive_nag_costs_nothing_and_cfg_on_is_refused() {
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
            let req = request(256, vec![image(64, 64)], nag);
            let priced = edit_request_nag_workspace_bytes(&capabilities(), &req, ENCODE, |_, _| {
                panic!("inactive NAG prices nothing")
            });
            assert_eq!(priced.unwrap(), None);
        }
        let mut cfg_on = request(256, vec![image(64, 64)], Some(active()));
        cfg_on.guidance = Some(4.0);
        assert!(
            edit_request_nag_workspace_bytes(&capabilities(), &cfg_on, ENCODE, qwen_pads).is_err()
        );
    }
}
