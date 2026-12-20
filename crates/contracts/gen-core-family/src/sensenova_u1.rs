//! SenseNova-U1 host policy shared by `mlx-gen-sensenova` and `candle-gen-sensenova`: the
//! Normalized Attention Guidance (NAG) capability of the image routes.
//!
//! SenseNova-U1 is a cached-prefix model: the prompt (and, for an edit, the source images) is
//! prefilled into an understanding-path KV cache, and every denoise step runs the generated image
//! block on the generation path over `[cached prefix, image block]`. NAG prefills the negative
//! prompt, with the same source images, into its own cache once per render, and the image block
//! attends over `[positive prefix, image block, negative prefix]`
//! ([`gen_core::nag::NagLayout::cached_prefix`]).
//!
//! Source images are rows of those prefixes, never packed beside the image block: both providers
//! smart-resize every source with [`smart_resize`] into `[SOURCE_MIN_PIXELS, SOURCE_MAX_PIXELS]`
//! (independent of the canvas) and splice one `<IMG_CONTEXT>` row per [`CELL`] square. An active
//! NAG request is priced through [`request_nag_workspace_bytes`], which reads the same law.

use gen_core::{
    Conditioning, GenerationRequest, Image, NagCapability, NagRequestShape, NagWorkspace, Result,
};

use crate::caption_bound::caption_text_token_bound;

/// Decoder layers of the released 8B-MoT backbone.
const LAYERS: u32 = 42;
/// Key/value width of one layer: 8 KV heads x 128.
const KV_WIDTH: u32 = 8 * 128;
/// Hidden width of the backbone.
const HIDDEN: u32 = 4096;
/// Prompt rows one branch is priced at no fewer than (the declared text cap). Chosen, not measured:
/// the condition query is never truncated, so a longer caption prices its own
/// [`condition_text_rows`].
pub const NAG_MAX_TEXT_TOKENS: u32 = 1024;
/// Tokens of the no-think generation query of an empty caption, as the shared Qwen2 byte-level BPE
/// snapshot tokenizer encodes it (`add_special`): the
/// `<|im_start|>system\n{SYSTEM_MESSAGE_FOR_GEN}<|im_end|>\n<|im_start|>user\n` head and the
/// `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<img>` tail both providers wrap every
/// caption in, positive and negative, text-to-image and edit. Measured from the snapshot
/// `tokenizer.json`; `candle-gen-sensenova` re-measures it (an ignored test that needs the
/// tokenizer), and both providers pin the template text to [`QUERY_TEMPLATE_BYTES`] weight-free.
pub const QUERY_TEMPLATE_TOKENS: u64 = 251;
/// UTF-8 bytes of the generation query of an empty caption: the template [`QUERY_TEMPLATE_TOKENS`]
/// was measured on. A template change moves it, and the token count must be measured again.
pub const QUERY_TEMPLATE_BYTES: usize = 1279;
/// Source images an edit route accepts.
pub const NAG_MAX_REFERENCES: u32 = 5;
/// Pixels per merged-grid row: patch 16 x merge 2. Every side of a source image and of the canvas
/// is a multiple of it.
pub const CELL: u32 = 32;
/// Smallest area a source image is resized to (the reference `load_image_native`).
pub const SOURCE_MIN_PIXELS: i64 = 512 * 512;
/// Largest area a source image is resized to (the reference `load_image_native`).
pub const SOURCE_MAX_PIXELS: i64 = 2048 * 2048;
/// Prefix rows one source image adds beyond its merged grid: the `<img>` / `</img>` markers and the
/// `Image-N:` label and newline the condition query adds per source, bounded.
pub const SOURCE_MARKER_TOKENS: u32 = 16;
/// Prefix rows of one source image: the merged grid of a 2048x2048 image (`(2048 / 32)^2`) and its
/// markers.
pub const NAG_REFERENCE_TOKENS: u32 = 64 * 64 + SOURCE_MARKER_TOKENS;
/// Default text guidance of `sensenova_u1_8b`.
pub const DEFAULT_GUIDANCE: f32 = 4.0;
/// Default text guidance of the distilled `sensenova_u1_8b_fast`.
pub const DEFAULT_GUIDANCE_FAST: f32 = 1.0;

/// The NAG workspace of both providers.
///
/// `text_embedding_width` is what one negative prefix row holds for the render: its embedding plus
/// its key and value in every layer (`2 x 42 x 1024`), because the negative cache is retained for
/// every step. `max_text_tokens` is a floor, not a cap: the condition query is never truncated, and
/// an edit's prefixes also hold the source-image rows. Both providers price the captions and the
/// sources per request through [`request_nag_workspace_bytes`]. `max_edit_text_tokens`
/// remains the shared default's bound on an edit's positive prefix.
pub const SENSENOVA_U1_NAG_WORKSPACE: NagWorkspace = NagWorkspace {
    hidden_size: HIDDEN,
    intermediate_size: 12_288,
    text_embedding_width: HIDDEN + 2 * LAYERS * KV_WIDTH,
    max_text_tokens: NAG_MAX_TEXT_TOKENS,
    max_edit_text_tokens: NAG_MAX_TEXT_TOKENS + NAG_MAX_REFERENCES * NAG_REFERENCE_TOKENS,
    // Every activation runs in f32 on both backends.
    activation_element_bytes: 4,
    // patch 16 x merge 2: one generated row per 32x32 pixels.
    image_patch_edge: 32,
};

/// NAG capability of `sensenova_u1_8b` (`fast == false`) or `sensenova_u1_8b_fast`. `guidance` is
/// text CFG and `true_cfg` image CFG; both are off at `1.0`.
pub const fn sensenova_u1_nag_capability(fast: bool) -> NagCapability {
    let default_guidance = if fast {
        DEFAULT_GUIDANCE_FAST
    } else {
        DEFAULT_GUIDANCE
    };
    NagCapability::new(default_guidance, 1.0).with_workspace(SENSENOVA_U1_NAG_WORKSPACE)
}

/// `smart_resize` (Qwen2.5-VL, the vendored `utils.smart_resize`): round `height`/`width` to
/// multiples of `factor` (use `patch·merge = 32`) with total pixels held in `[min_pixels,
/// max_pixels]`. Returns `(height, width)`.
pub fn smart_resize(
    height: i32,
    width: i32,
    factor: i32,
    min_pixels: i64,
    max_pixels: i64,
) -> Result<(i32, i32)> {
    if height <= 0 || width <= 0 || factor <= 0 || min_pixels <= 0 || max_pixels < min_pixels {
        return Err(gen_core::Error::Msg(
            "sensenova smart resize: invalid dimensions or pixel bounds".into(),
        ));
    }
    let quantize = |n: f64, round: fn(f64) -> f64| -> Result<i64> {
        let units = round(n / f64::from(factor)) as i64;
        units.checked_mul(i64::from(factor)).ok_or_else(|| {
            gen_core::Error::Msg("sensenova smart resize: dimension overflow".into())
        })
    };
    let factor_i64 = i64::from(factor);
    let (hf, wf) = (f64::from(height), f64::from(width));
    let mut h_bar = factor_i64.max(quantize(hf, f64::round)?);
    let mut w_bar = factor_i64.max(quantize(wf, f64::round)?);
    let area = h_bar
        .checked_mul(w_bar)
        .ok_or_else(|| gen_core::Error::Msg("sensenova smart resize: area overflow".into()))?;
    if area > max_pixels {
        let beta = ((hf * wf) / max_pixels as f64).sqrt();
        h_bar = factor_i64.max(quantize(hf / beta, f64::floor)?);
        w_bar = factor_i64.max(quantize(wf / beta, f64::floor)?);
    } else if area < min_pixels {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        h_bar = quantize(hf * beta, f64::ceil)?;
        w_bar = quantize(wf * beta, f64::ceil)?;
    }
    let invalid = || {
        gen_core::Error::Msg(
            "sensenova smart resize: result does not fit the supported geometry".into(),
        )
    };
    let height = i32::try_from(h_bar).map_err(|_| invalid())?;
    let width = i32::try_from(w_bar).map_err(|_| invalid())?;
    if height <= 0 || width <= 0 || i64::from(height) * i64::from(width) > max_pixels {
        return Err(invalid());
    }
    Ok((height, width))
}

/// The `(height, width)` both providers resize a `width` x `height` source image to before encoding.
/// Return a typed error for malformed or unsupported source dimensions.
pub fn source_image_size(width: u32, height: u32) -> Result<(i32, i32)> {
    let invalid = || {
        gen_core::Error::Msg(format!(
            "sensenova: invalid source dimensions {width}x{height}"
        ))
    };
    smart_resize(
        i32::try_from(height).map_err(|_| invalid())?,
        i32::try_from(width).map_err(|_| invalid())?,
        CELL as i32,
        SOURCE_MIN_PIXELS,
        SOURCE_MAX_PIXELS,
    )
}

/// Prefix rows one `width` x `height` source image adds to a condition query: one `<IMG_CONTEXT>`
/// row per [`CELL`] square of its [`source_image_size`], plus [`SOURCE_MARKER_TOKENS`]. An empty
/// side is priced as one pixel (floored to the minimum area); the providers refuse such an image.
pub fn source_prefix_rows(width: u32, height: u32) -> u64 {
    let Ok((height, width)) = source_image_size(width.max(1), height.max(1)) else {
        // A malformed source will be refused in the provider. Price it conservatively before that.
        return (SOURCE_MAX_PIXELS as u64 / u64::from(CELL).pow(2))
            .saturating_add(u64::from(SOURCE_MARKER_TOKENS));
    };
    let side = |pixels: i32| u64::try_from(pixels / CELL as i32).unwrap_or(0);
    side(height)
        .saturating_mul(side(width))
        .saturating_add(u64::from(SOURCE_MARKER_TOKENS))
}

/// The source images of a request in the order both providers encode them: a `Reference` image or
/// every `MultiReference` image.
pub fn source_images(req: &GenerationRequest) -> impl Iterator<Item = &Image> {
    req.conditioning
        .iter()
        .flat_map(|conditioning| match conditioning {
            Conditioning::Reference { image, .. } => std::slice::from_ref(image),
            Conditioning::MultiReference { images } => images.as_slice(),
            _ => &[],
        })
}

/// Prefix rows every source image of `req` adds to one condition query.
pub fn request_source_rows(req: &GenerationRequest) -> u64 {
    source_images(req)
        .map(|image| source_prefix_rows(image.width, image.height))
        .fold(0, u64::saturating_add)
}

/// Text rows of one condition query whose caption is `caption`, at no fewer than `text_cap`: the
/// [`QUERY_TEMPLATE_TOKENS`] around it plus [`caption_text_token_bound`] of the caption. Neither
/// provider truncates the query, so nothing caps it.
///
/// The bound is sound: the added special tokens split the query before the byte-level
/// pre-tokenizer runs, the caption's segment starts with the template's `user` word and newline
/// (the word never joins a newline, so it encodes as in the empty query), and every token of the
/// newline and the caption covers at least one byte of their normalized text. An edit's
/// `Image-N:<image>` labels and the newline after each source's `</img>` are the source's
/// [`SOURCE_MARKER_TOKENS`].
pub fn condition_text_rows(caption: &str, text_cap: u64) -> u64 {
    text_cap.max(QUERY_TEMPLATE_TOKENS.saturating_add(caption_text_token_bound(caption)))
}

/// Extra live bytes an active NAG request adds above the route's NAG-off peak, on either provider:
/// the provider's `Generator::request_nag_workspace_bytes`. `Ok(None)` without active NAG (absent,
/// `phi` 0 or `alpha` 0), before any other work.
///
/// The positive prefix is the prompt's condition query and the negative prefix the negative
/// prompt's (as resolved, with no provider default; the negative cache is kept for every layer and
/// step), each with every source image: [`condition_text_rows`] of its caption plus
/// [`request_source_rows`]. Sources are prefix rows, so no reference rows are packed beside the
/// image block. The canvas is the request's (the route renders it unchanged). A text-to-image
/// request whose captions fit the text cap prices exactly what the shared default does.
pub fn request_nag_workspace_bytes(
    capabilities: &gen_core::Capabilities,
    req: &GenerationRequest,
) -> Result<Option<u64>> {
    let Some(nag) = req.active_nag() else {
        return Ok(None);
    };
    let text = capabilities
        .nag
        .and_then(|nag| nag.workspace)
        .map_or(NAG_MAX_TEXT_TOKENS, |workspace| workspace.max_text_tokens);
    let text = u64::from(text);
    let sources = request_source_rows(req);
    let positive = condition_text_rows(&req.prompt, text).saturating_add(sources);
    let negative = condition_text_rows(&nag.negative_prompt, text).saturating_add(sources);
    gen_core::nag_request_workspace_bytes(
        capabilities,
        req,
        NagRequestShape::of(req)
            .with_positive_tokens(positive)
            .with_negative_tokens(negative)
            .with_reference_tokens(0),
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn smart_resize_rejects_invalid_or_unrepresentable_geometry() {
        assert!(super::smart_resize(0, 64, 32, 65536, 4_194_304).is_err());
        assert!(super::smart_resize(64, 64, 0, 65536, 4_194_304).is_err());
        assert!(super::source_image_size(u32::MAX, 1).is_err());
        assert!(super::smart_resize(i32::MAX, 1, 32, 65536, 4_194_304).is_err());
    }

    use super::*;
    use gen_core::{resolve_nag_guided, Capabilities, NagConfig};

    fn capabilities() -> Capabilities {
        Capabilities {
            nag: Some(sensenova_u1_nag_capability(false)),
            ..Capabilities::default()
        }
    }

    /// Pricing reads only the dimensions.
    fn image(width: u32, height: u32) -> Image {
        Image {
            width,
            height,
            pixels: Vec::new(),
        }
    }

    fn active() -> NagConfig {
        NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        }
    }

    fn request(sources: Vec<Image>, nag: Option<NagConfig>) -> GenerationRequest {
        let mut req = GenerationRequest {
            prompt: "make it night".into(),
            width: 1024,
            height: 1024,
            count: 1,
            guidance: Some(1.0),
            ..Default::default()
        };
        if !sources.is_empty() {
            req.conditioning = vec![Conditioning::MultiReference { images: sources }];
        }
        req.features.nag = nag;
        req
    }

    fn price(req: &GenerationRequest) -> Option<u64> {
        request_nag_workspace_bytes(&capabilities(), req).unwrap()
    }

    #[test]
    fn source_rows_follow_the_encode_resize() {
        assert_eq!(source_image_size(2048, 2048).unwrap(), (2048, 2048));
        assert_eq!(
            source_prefix_rows(2048, 2048),
            u64::from(NAG_REFERENCE_TOKENS)
        );
        // Larger sources are clamped to the maximum area, smaller ones floored at the minimum.
        assert_eq!(source_image_size(4096, 4096).unwrap(), (2048, 2048));
        assert_eq!(source_image_size(64, 64).unwrap(), (512, 512));
        assert_eq!(source_prefix_rows(64, 64), 16 * 16 + 16);
        assert_eq!(source_image_size(1024, 512).unwrap(), (512, 1024));
        assert_eq!(source_prefix_rows(1024, 512), 16 * 32 + 16);
        // An empty image never prices below the minimum area.
        assert_eq!(source_prefix_rows(0, 0), 16 * 16 + 16);
        // A `Reference` and a `MultiReference` both count, in order.
        let mut req = request(vec![image(64, 64)], None);
        req.conditioning.push(Conditioning::Reference {
            image: image(1024, 512),
            strength: None,
        });
        assert_eq!(request_source_rows(&req), (256 + 16) + (512 + 16));
    }

    /// Two 2048² sources: both prefixes carry `text + 2 x (64² + 16)` rows, priced at the canvas
    /// with no reference rows, and the negative's source rows are priced on top of the text cap.
    #[test]
    fn two_large_sources_price_their_rows_in_both_prefixes() {
        let req = request(vec![image(2048, 2048), image(2048, 2048)], Some(active()));
        let caption = 1024 + 2 * u64::from(NAG_REFERENCE_TOKENS);
        let bytes = price(&req).unwrap();
        assert_eq!(
            bytes,
            SENSENOVA_U1_NAG_WORKSPACE
                .incremental_workspace_bytes(1024, 1024, 1, caption, caption, 0)
        );
        let text_only_negative =
            SENSENOVA_U1_NAG_WORKSPACE.incremental_workspace_bytes(1024, 1024, 1, caption, 1024, 0);
        assert!(
            bytes > text_only_negative,
            "the negative's sources are priced"
        );
        // `count` multiplies the price.
        let mut batch = req.clone();
        batch.count = 2;
        assert_eq!(price(&batch), Some(2 * bytes));
    }

    /// A small source is encoded at the 512² floor whatever the canvas, so it is priced there.
    #[test]
    fn a_small_source_is_priced_at_the_minimum_area() {
        let mut req = request(vec![image(64, 64)], Some(active()));
        req.width = 256;
        req.height = 256;
        let caption = 1024 + 16 * 16 + 16;
        assert_eq!(
            price(&req),
            Some(
                SENSENOVA_U1_NAG_WORKSPACE
                    .incremental_workspace_bytes(256, 256, 1, caption, caption, 0)
            )
        );
    }

    #[test]
    fn inactive_nag_costs_nothing() {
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
            // Inactive NAG is free even where CFG is on, which an active request refuses.
            let mut req = request(vec![image(2048, 2048)], nag);
            req.guidance = Some(4.0);
            assert_eq!(
                request_nag_workspace_bytes(&capabilities(), &req).unwrap(),
                None
            );
        }
        let mut cfg_on = request(vec![image(64, 64)], Some(active()));
        cfg_on.guidance = Some(4.0);
        assert!(request_nag_workspace_bytes(&capabilities(), &cfg_on).is_err());
    }

    #[test]
    fn caption_rows_are_the_template_and_the_caption_bound_floored_at_the_cap() {
        // A short caption (and the empty default negative) is the cap, exactly as before.
        assert_eq!(condition_text_rows("blurry", 1024), 1024);
        assert_eq!(condition_text_rows("", 1024), 1024);
        // The template leaves the cap room for a 773-byte ASCII caption.
        let fits = "a".repeat(1024 - QUERY_TEMPLATE_TOKENS as usize);
        assert_eq!(condition_text_rows(&fits, 1024), 1024);
        assert_eq!(condition_text_rows(&format!("{fits}a"), 1024), 1025);
        // Past the cap a caption prices the template and its own bound, uncapped (no truncation).
        let long = "a".repeat(5000);
        assert_eq!(
            condition_text_rows(&long, 1024),
            QUERY_TEMPLATE_TOKENS + 5000
        );
        assert_eq!(
            condition_text_rows(&"é".repeat(400), 1024),
            QUERY_TEMPLATE_TOKENS + 400 * 6
        );
    }

    /// A 2000-byte negative prompt (up to 2000 tokens) is prefilled whole into the negative cache:
    /// its rows lift the negative branch above the 1024-row price by exactly what they add, and the
    /// positive stays at the cap.
    #[test]
    fn a_long_negative_prompt_prices_its_own_rows() {
        let long_negative = "blurry, ".repeat(250);
        assert_eq!(long_negative.len(), 2000);
        let negative_rows = QUERY_TEMPLATE_TOKENS + 2000;
        let mut nag = active();
        nag.negative_prompt = long_negative;
        let req = request(Vec::new(), Some(nag.clone()));
        let law = |positive, negative| {
            SENSENOVA_U1_NAG_WORKSPACE
                .incremental_workspace_bytes(1024, 1024, 1, positive, negative, 0)
        };
        let short = price(&request(Vec::new(), Some(active()))).unwrap();
        assert_eq!(short, law(1024, 1024));
        let bytes = price(&req).unwrap();
        assert_eq!(bytes, law(1024, negative_rows));
        let one_row = law(1024, 1025) - law(1024, 1024);
        assert_eq!(bytes - short, (negative_rows - 1024) * one_row);

        // An edit adds the same source rows to each branch on top.
        let edit = request(vec![image(2048, 2048)], Some(nag));
        let sources = u64::from(NAG_REFERENCE_TOKENS);
        assert_eq!(
            price(&edit),
            Some(law(1024 + sources, negative_rows + sources))
        );

        // A long prompt prices the positive branch the same way.
        let mut long_prompt = request(Vec::new(), Some(active()));
        long_prompt.prompt = "a".repeat(3000);
        assert_eq!(
            price(&long_prompt),
            Some(law(QUERY_TEMPLATE_TOKENS + 3000, 1024))
        );
    }

    #[test]
    fn text_to_image_prices_the_shared_default() {
        let req = request(Vec::new(), Some(active()));
        let default =
            gen_core::nag_request_workspace_bytes(&capabilities(), &req, NagRequestShape::of(&req))
                .unwrap();
        assert!(default.is_some());
        assert_eq!(price(&req), default);
    }

    #[test]
    fn capability_is_valid_and_prices_the_retained_negative_cache() {
        for fast in [false, true] {
            let cap = sensenova_u1_nag_capability(fast);
            let workspace = cap.workspace.unwrap();
            assert!(workspace.is_valid());
            assert!(cap.guidance.is_cfg());
            let one_row = workspace.incremental_workspace_bytes(32, 32, 1, 0, 1, 0)
                - workspace.incremental_workspace_bytes(32, 32, 1, 0, 0, 0);
            assert!(one_row >= 2 * 42 * 1024 * 4);
        }
    }

    #[test]
    fn text_and_image_cfg_must_be_off() {
        let nag = NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let base = sensenova_u1_nag_capability(false);
        let fast = sensenova_u1_nag_capability(true);
        let resolve = |cap: &NagCapability, guidance, true_cfg| {
            resolve_nag_guided(Some(cap), Some(&nag), guidance, true_cfg, &[], false)
        };
        // The base default (4.0) is CFG on; the distilled default (1.0) is off.
        assert!(resolve(&base, None, None).is_err());
        assert!(resolve(&base, Some(1.0), None).unwrap().is_some());
        assert!(resolve(&fast, None, None).unwrap().is_some());
        assert!(resolve(&fast, Some(1.0), Some(1.5)).is_err());
        assert!(resolve(&fast, Some(2.0), None).is_err());
    }
}
