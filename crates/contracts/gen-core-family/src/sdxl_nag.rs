//! SDXL-family NAG caption rows under the long-prompt CLIP chunker, shared by the MLX and Candle
//! providers (SW-7522).
//!
//! Both SDXL lanes (sc-20528) split a prompt longer than CLIP's 77-id context into windows of 75
//! content ids, re-wrap each in `BOS … EOS`, pad it to 77 ids, and concatenate the windows on the
//! sequence axis. The request-wide window count is the max over the prompt and the second row, and
//! under NAG that second row is the NAG negative, topped up with empty windows to the same count.
//! The guided cross-attention therefore reads `77 x windows` caption rows on both sides, while the
//! shared default prices one 77-row window per caption.
//!
//! [`clip_windowed_nag_workspace_bytes`] prices both captions at the common window count. A provider
//! that holds its tokenizers supplies the chunker's exact count; one that does not gets
//! [`clip_text_window_bound`], the same chunk law over an upper bound on each text's ids.

use gen_core::{Capabilities, GenerationRequest, NagRequestShape, Result};

/// The `BOS` and `EOS` every CLIP encoding is wrapped in, and that every chunked window re-wraps.
pub const CLIP_SPECIAL_TOKENS: u64 = 2;

/// Windows the long-prompt chunker splits one CLIP encoding of `ids` ids (specials included) into:
/// one when it fits the `window`-id context, else `ceil((ids - 2) / (window - 2))`, the content ids
/// over the content each re-wrapped window holds. Never fewer than one.
pub fn clip_window_count(ids: u64, window: u64) -> u64 {
    if ids <= window {
        return 1;
    }
    let per_window = window.saturating_sub(CLIP_SPECIAL_TOKENS).max(1);
    ids.saturating_sub(CLIP_SPECIAL_TOKENS)
        .div_ceil(per_window)
        .max(1)
}

/// Upper bound on the ids a CLIP tokenizer encodes `text` to, `BOS` and `EOS` included.
///
/// The CLIP BPE covers at least one byte of its normalized text with every id (byte-level merges,
/// whitespace dropped by the pre-tokenizer). Its normalizer (NFC, whitespace collapse, lowercase)
/// never grows ASCII, and grows any other UTF-8 at most threefold (UAX #15; the one lowercase
/// mapping that lengthens, `İ`, grows 2 bytes to 3), which is the bound
/// [`crate::caption_bound::caption_text_token_bound`] already counts.
pub fn clip_text_token_bound(text: &str) -> u64 {
    crate::caption_bound::caption_text_token_bound(text).saturating_add(CLIP_SPECIAL_TOKENS)
}

/// The common window count the chunker could reach for `texts`, from [`clip_text_token_bound`]:
/// never below the exact count, since [`clip_window_count`] only grows with the id count. One for
/// no text.
pub fn clip_text_window_bound(texts: &[&str], window: u64) -> u64 {
    texts
        .iter()
        .map(|text| clip_window_count(clip_text_token_bound(text), window))
        .max()
        .unwrap_or(1)
}

/// Caption rows of one CLIP-chunked caption at `windows` common windows of `window` rows each.
pub fn clip_window_rows(windows: u64, window: u64) -> u64 {
    window.saturating_mul(windows.max(1))
}

/// Extra live bytes an active NAG request adds above an SDXL-family route's NAG-off peak.
/// `Ok(None)` without active NAG (absent, `phi` 0 or `alpha` 0), before any other work.
///
/// `prompt` is the caption the provider encodes. `exact_windows` receives it and the NAG negative
/// and returns the chunker's exact request-wide window count when the provider holds its
/// tokenizers, or `None` when it does not; then the count is [`clip_text_window_bound`] over the
/// two. Both captions are priced at that count of the route's declared one-window caption rows
/// ([`gen_core::NagWorkspace::max_text_tokens`], 77), so a prompt that fits prices exactly the
/// shared default.
pub fn clip_windowed_nag_workspace_bytes(
    capabilities: &Capabilities,
    req: &GenerationRequest,
    prompt: &str,
    exact_windows: impl FnOnce(&str, &str) -> Option<Result<u64>>,
) -> Result<Option<u64>> {
    let Some(nag) = req.active_nag() else {
        return Ok(None);
    };
    let Some(workspace) = capabilities.nag.and_then(|nag| nag.workspace) else {
        return gen_core::nag_request_workspace_bytes(capabilities, req, NagRequestShape::of(req));
    };
    let window = u64::from(workspace.max_text_tokens);
    let negative = nag.negative_prompt.as_str();
    let windows = match exact_windows(prompt, negative) {
        Some(windows) => windows?,
        None => clip_text_window_bound(&[prompt, negative], window),
    };
    let rows = clip_window_rows(windows, window);
    let shape = NagRequestShape::of(req)
        .with_positive_tokens(rows)
        .with_negative_tokens(rows);
    gen_core::nag_request_workspace_bytes(capabilities, req, shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::{NagCapability, NagConfig, NagWorkspace};

    /// The SDXL UNet geometry both providers declare (`SDXL_NAG_WORKSPACE`).
    const WORKSPACE: NagWorkspace = NagWorkspace {
        hidden_size: 1280,
        intermediate_size: 5120,
        text_embedding_width: 2048,
        max_text_tokens: 77,
        max_edit_text_tokens: 77,
        activation_element_bytes: 4,
        image_patch_edge: 16,
    };
    const WINDOW: u64 = 77;

    fn capabilities() -> Capabilities {
        Capabilities {
            nag: Some(NagCapability::new(7.0, 1.0).with_workspace(WORKSPACE)),
            ..Capabilities::default()
        }
    }

    fn active(negative: &str) -> NagConfig {
        NagConfig {
            negative_prompt: negative.into(),
            ..Default::default()
        }
    }

    fn request(prompt: &str, nag: Option<NagConfig>) -> GenerationRequest {
        let mut req = GenerationRequest {
            prompt: prompt.into(),
            width: 1024,
            height: 1024,
            count: 1,
            guidance: Some(1.0),
            ..Default::default()
        };
        req.features.nag = nag;
        req
    }

    fn law(positive: u64, negative: u64) -> u64 {
        WORKSPACE.incremental_workspace_bytes(1024, 1024, 1, positive, negative, 0)
    }

    /// `n` one-byte words: `n` content ids under any CLIP tokenizer, `n + 2` with the specials.
    fn words(n: usize) -> String {
        vec!["a"; n].join(" ")
    }

    #[test]
    fn the_window_count_is_the_chunker_law() {
        // 77 ids (75 content) is one window; 78 is two; 300 content ids is ceil(300 / 75) = 4.
        assert_eq!(clip_window_count(0, WINDOW), 1);
        assert_eq!(clip_window_count(77, WINDOW), 1);
        assert_eq!(clip_window_count(78, WINDOW), 2);
        assert_eq!(clip_window_count(152, WINDOW), 2);
        assert_eq!(clip_window_count(153, WINDOW), 3);
        assert_eq!(clip_window_count(302, WINDOW), 4);
        assert_eq!(clip_window_count(303, WINDOW), 5);
        assert_eq!(clip_window_rows(4, WINDOW), 308);
        assert_eq!(clip_window_rows(0, WINDOW), 77);
    }

    #[test]
    fn the_text_bound_counts_every_byte_and_the_specials() {
        assert_eq!(clip_text_token_bound(""), 2);
        assert_eq!(clip_text_token_bound("abc"), 5);
        assert_eq!(clip_text_token_bound("é"), 8);
        // A run of single-byte words bounds at its bytes, spaces included; the exact count is 300.
        let long = words(300);
        assert_eq!(clip_text_token_bound(&long), 599 + 2);
        assert!(clip_text_window_bound(&[&long], WINDOW) >= 4);
        assert_eq!(clip_text_window_bound(&[], WINDOW), 1);
        assert_eq!(clip_text_window_bound(&["blurry", "a cat"], WINDOW), 1);
    }

    fn price(
        req: &GenerationRequest,
        exact: impl FnOnce(&str, &str) -> Option<Result<u64>>,
    ) -> Option<u64> {
        clip_windowed_nag_workspace_bytes(&capabilities(), req, &req.prompt, exact).unwrap()
    }

    fn bound(_: &str, _: &str) -> Option<Result<u64>> {
        None
    }

    #[test]
    fn a_300_token_prompt_prices_four_windows_on_both_sides() {
        let req = request(&words(300), Some(active("blurry")));
        let priced = price(&req, |_, _| Some(Ok(4)));
        assert_eq!(priced, Some(law(308, 308)));
        // The shared default prices one window per caption and falls short.
        let default =
            gen_core::nag_request_workspace_bytes(&capabilities(), &req, NagRequestShape::of(&req))
                .unwrap()
                .unwrap();
        assert_eq!(default, law(77, 77));
        assert!(priced.unwrap() > default);
        // Without a tokenizer the byte bound never prices below the exact four windows.
        assert!(price(&req, bound).unwrap() >= priced.unwrap());
        // `count` multiplies the price.
        let mut batch = req.clone();
        batch.count = 2;
        assert_eq!(price(&batch, |_, _| Some(Ok(4))), Some(2 * law(308, 308)));
    }

    #[test]
    fn a_short_prompt_prices_exactly_the_old_default() {
        let req = request("a lighthouse in a storm", Some(active("blurry")));
        let default =
            gen_core::nag_request_workspace_bytes(&capabilities(), &req, NagRequestShape::of(&req))
                .unwrap();
        assert_eq!(default, Some(law(77, 77)));
        assert_eq!(price(&req, |_, _| Some(Ok(1))), default);
        assert_eq!(price(&req, bound), default);
    }

    #[test]
    fn a_negative_longer_than_the_prompt_drives_the_count() {
        let long = words(300);
        let req = request("a cat", Some(active(&long)));
        let mut seen = None;
        let priced = price(&req, |prompt, negative| {
            seen = Some((prompt.to_owned(), negative.to_owned()));
            Some(Ok(4))
        });
        assert_eq!(seen, Some(("a cat".to_owned(), long.clone())));
        assert_eq!(priced, Some(law(308, 308)));
        // The byte bound reaches at least the negative's own windows, on both captions.
        let windows = clip_text_window_bound(&[&long], WINDOW);
        assert!(windows >= 4);
        assert_eq!(price(&req, bound), Some(law(77 * windows, 77 * windows)));
        // The caption the provider encodes is the one priced, not the request's.
        let substituted =
            clip_windowed_nag_workspace_bytes(&capabilities(), &req, &long, |prompt, _| {
                assert_eq!(prompt, long);
                Some(Ok(4))
            })
            .unwrap();
        assert_eq!(substituted, Some(law(308, 308)));
    }

    #[test]
    fn inactive_nag_prices_nothing_before_any_other_work() {
        for nag in [
            None,
            Some(NagConfig {
                phi: 0.0,
                ..active("blurry")
            }),
            Some(NagConfig {
                alpha: 0.0,
                ..active("blurry")
            }),
        ] {
            let req = request(&words(300), nag);
            assert_eq!(
                price(&req, |_, _| panic!("inactive NAG counts no window")),
                None
            );
        }
    }

    #[test]
    fn a_window_count_error_or_a_refused_request_is_returned() {
        let req = request("a cat", Some(active("blurry")));
        assert!(
            clip_windowed_nag_workspace_bytes(&capabilities(), &req, &req.prompt, |_, _| {
                Some(Err(gen_core::Error::Msg("tokenizer".into())))
            })
            .is_err()
        );
        let mut cfg_on = req;
        cfg_on.guidance = Some(7.0);
        assert!(clip_windowed_nag_workspace_bytes(
            &capabilities(),
            &cfg_on,
            &cfg_on.prompt,
            |_, _| Some(Ok(1))
        )
        .is_err());
    }
}
