//! Normalized Attention Guidance (NAG) capability of Qwen-Image 2.1, shared by the MLX and Candle
//! providers of `qwen_image_2_1` and `qwen_image_2_1_turbo`.
//!
//! Qwen-Image 2.1 is a cached-prefix model: the prompt and every reference image form a
//! block-causal prefix that never reads the target, so each prompt has its own prefix keys and
//! values. NAG keeps both: the target rows attend over
//! `[positive prefix, target, negative prefix]` ([`gen_core::nag::NagLayout::cached_prefix`]), and
//! the negative prefix comes from its own text pass over the negative prompt and the same
//! references. It is built once per render and held for the whole denoise loop.
//!
//! Both providers price an active NAG request through [`qwen_image_2_1_nag_workspace_bytes`]: the
//! negative prefix keeps every reference's rows, with their K/V in every block, so its rows are
//! the text bound plus the fitted reference grids ([`nag_reference_rows`], the same
//! [`reference_target_size`] fit the encode runs), not the text bound alone.
//!
//! Each prompt's text rows are priced from the prompt itself ([`prompt_text_rows`]): the
//! tokenizer keeps up to the provider's `MAX_PROMPT_TOKENS` (4096, template included, right
//! truncated) and the negative prefix keeps every one of them, so a long prompt is priced at its
//! own byte bound, never below [`NAG_MAX_TEXT_TOKENS`] and never above what the encode keeps.

use gen_core::{
    Capabilities, Conditioning, GenerationRequest, NagCapability, NagRequestShape, NagWorkspace,
    Result,
};

use super::config::{DEFAULT_TRUE_CFG, MAX_REFERENCE_IMAGES, OUTPUT_RESOLUTION, VAE_SCALE_FACTOR};
use super::reference::reference_target_size;
use crate::caption_bound::caption_text_token_bound;

/// Blocks of the released DiT.
const DIT_BLOCKS: u32 = 32;
/// Joint width of the released DiT (32 heads x 128).
const DIT_INNER: u32 = 4096;
/// Text rows one prompt branch is priced at no fewer than (the declared cap). Chosen, not
/// measured; the same bound as the prefix KV cache's `PREFIX_KV_CACHE_CONDITIONING_TOKENS`. A
/// longer prompt lifts its own branch to its byte bound ([`prompt_text_rows`]).
pub const NAG_MAX_TEXT_TOKENS: u32 = 1024;
/// Upper bound on the text rows both prompt templates (`prompt_template`, `prompt_template_ti2i`)
/// put around the caption once the encode has dropped the system prefix: one row per special
/// token and one per byte of the text between them (every byte-level BPE token covers at least
/// one byte). Before the caption, `<|im_start|>` and `user\n` (5 bytes); after it, `<|im_end|>`,
/// `\n`, `<|im_start|>` and `assistant\n` (10 bytes). The released tokenizer encodes them to 8.
pub const PROMPT_TEMPLATE_TEXT_ROWS: u64 = 1 + 5 + 1 + 1 + 1 + 10;
/// Prefix rows one reference adds: the largest grid any aspect ratio is fitted to, the prefix KV
/// cache's `PREFIX_KV_CACHE_REFERENCE_TOKENS`.
pub const NAG_REFERENCE_TOKENS: u32 = 4920;

/// The NAG workspace of both providers.
///
/// `text_embedding_width` is what one negative prefix row holds for the render: its 4096-wide text
/// embedding plus its key and value in every block (`2 x 32 x 4096`), because the negative prefix is
/// retained for every step. An edit's prefixes also hold the reference rows, so
/// `max_edit_text_tokens` adds [`NAG_REFERENCE_TOKENS`] per supported reference for a consumer that
/// prices the declared caps alone. The providers price the request itself
/// ([`qwen_image_2_1_nag_workspace_bytes`]): the negative prefix at the text bound plus the fitted
/// reference rows, at the negative-row width, which the declared caps price at the positive rate
/// only.
pub const QWEN_IMAGE_2_1_NAG_WORKSPACE: NagWorkspace = NagWorkspace {
    hidden_size: DIT_INNER,
    intermediate_size: 3 * DIT_INNER,
    text_embedding_width: DIT_INNER + 2 * DIT_BLOCKS * DIT_INNER,
    max_text_tokens: NAG_MAX_TEXT_TOKENS,
    max_edit_text_tokens: NAG_MAX_TEXT_TOKENS + MAX_REFERENCE_IMAGES as u32 * NAG_REFERENCE_TOKENS,
    // MLX packed tiers compute in f32; Candle computes in bf16 on a GPU and f32 on the CPU.
    activation_element_bytes: 4,
    image_patch_edge: VAE_SCALE_FACTOR,
};

/// NAG capability of both ids on both backends. CFG is `true_cfg` with `guidance` as fallback
/// (`true_cfg.or(guidance)`), off at `1.0`, which is also the default.
pub const fn qwen_image_2_1_nag_capability() -> NagCapability {
    NagCapability::new(DEFAULT_TRUE_CFG, 1.0).with_workspace(QWEN_IMAGE_2_1_NAG_WORKSPACE)
}

/// Latent rows one reference of source `size` adds to a prompt prefix: its
/// [`reference_target_size`] fit at `output_resolution`, one row per [`VAE_SCALE_FACTOR`] square
/// (the `latent_grid` each engine's `joint_layout` lays out).
pub fn reference_prefix_rows(size: (u32, u32), output_resolution: u32) -> Result<u64> {
    let (width, height) = reference_target_size(size, output_resolution)?;
    Ok(u64::from(width / VAE_SCALE_FACTOR) * u64::from(height / VAE_SCALE_FACTOR))
}

/// Latent rows every reference of `req` adds to one prompt prefix, at `output_resolution`: the
/// [`Conditioning::Reference`], [`Conditioning::ReferenceRgba`] and [`Conditioning::MultiReference`]
/// images `collect_references` flattens, each at its own fit. Other conditioning adds nothing
/// (the route refuses it). Reads sizes only, never pixels.
pub fn nag_reference_rows(req: &GenerationRequest, output_resolution: u32) -> Result<u64> {
    let mut rows = 0u64;
    for size in reference_sizes(req) {
        rows = rows.saturating_add(reference_prefix_rows(size, output_resolution)?);
    }
    Ok(rows)
}

/// Source sizes of the references `collect_references` flattens, in order.
fn reference_sizes(req: &GenerationRequest) -> Vec<(u32, u32)> {
    let mut sizes = Vec::new();
    for conditioning in &req.conditioning {
        match conditioning {
            Conditioning::Reference { image, .. } => sizes.push((image.width, image.height)),
            Conditioning::ReferenceRgba { image, .. } => sizes.push((image.width, image.height)),
            Conditioning::MultiReference { images } => {
                sizes.extend(images.iter().map(|image| (image.width, image.height)))
            }
            _ => {}
        }
    }
    sizes
}

/// The most rows one prompt's encode keeps: the tokenizer's `max_length` (each provider's
/// `loader::MAX_PROMPT_TOKENS`, which counts the whole rendered template and right-truncates it)
/// less the system-prefix tokens the encode then drops (`system_prompt_drop_count`).
pub fn prompt_row_limit(max_prompt_tokens: usize, dropped_prefix_tokens: usize) -> u64 {
    max_prompt_tokens.saturating_sub(dropped_prefix_tokens) as u64
}

/// Text rows of reference `index` (1-based) in `prompt_template_ti2i`: the separating space
/// before the second and later groups and `<image{index}>` (one row per byte), and
/// `<|vision_start|>` and `<|vision_end|>`. The `<|image_pad|>` run is not a text row: the DiT
/// lays the reference's latent rows there instead ([`nag_reference_rows`]).
fn reference_group_text_rows(index: usize) -> u64 {
    let separator = u64::from(index > 1);
    separator + format!("<image{index}>").len() as u64 + 2
}

/// Text rows one prompt's prefix holds, as both providers encode it with `references` reference
/// images: never below `floor` (the declared [`NagWorkspace::max_text_tokens`]), lifted to the
/// prompt's own upper bound (the template's [`PROMPT_TEMPLATE_TEXT_ROWS`], each reference group's
/// rows and [`caption_text_token_bound`] of the caption, an empty one rendered as the single space
/// upstream encodes), and capped at what the encode keeps: `row_limit`
/// ([`prompt_row_limit`]) less the `references` `<|image_pad|>` placeholders the truncated
/// template must still carry (an encode that lost one refuses the request).
pub fn prompt_text_rows(prompt: &str, references: usize, floor: u64, row_limit: u64) -> u64 {
    let caption = if prompt.is_empty() { " " } else { prompt };
    let groups = (1..=references)
        .map(reference_group_text_rows)
        .fold(0u64, u64::saturating_add);
    let bound = PROMPT_TEMPLATE_TEXT_ROWS
        .saturating_add(groups)
        .saturating_add(caption_text_token_bound(caption));
    floor
        .max(bound)
        .min(row_limit.saturating_sub(references as u64))
}

/// Extra live bytes an active NAG request adds above the NAG-off peak, on either provider and
/// either id. `Ok(None)` without active NAG (absent, `phi` 0 or `alpha` 0), before any other work.
///
/// The forward attends over `[positive prefix, target, negative prefix]`, each prefix being the
/// prompt's text rows and the fitted rows of every reference. So the shape prices: the positive
/// caption's [`prompt_text_rows`], the packed reference rows at their exact fitted sum
/// ([`nag_reference_rows`] at `output_resolution`, the snapshot's reference fit,
/// [`OUTPUT_RESOLUTION`] on the released snapshots), and the negative prefix at the
/// [`prompt_text_rows`] of the negative the encode builds
/// ([`GenerationRequest::negative_conditioning_prompt`]: the NAG negative, which the shared policy
/// requires nonblank, through the same template) **plus** those reference rows, since it retains
/// every row's K/V in every block. Both prompts are capped at `row_limit` ([`prompt_row_limit`] of
/// the provider's tokenizer). The canvas is the request's: a reference never changes the target
/// grid, and a low-res start renders below it.
pub fn qwen_image_2_1_nag_workspace_bytes(
    capabilities: &Capabilities,
    req: &GenerationRequest,
    output_resolution: u32,
    row_limit: u64,
) -> Result<Option<u64>> {
    if req.active_nag().is_none() {
        return Ok(None);
    }
    let floor = u64::from(
        capabilities
            .nag
            .and_then(|nag| nag.workspace)
            .map_or(NAG_MAX_TEXT_TOKENS, |workspace| workspace.max_text_tokens),
    );
    let count = reference_sizes(req).len();
    let references = nag_reference_rows(req, output_resolution)?;
    let negative_prompt = req.negative_conditioning_prompt(false).unwrap_or_default();
    let positive = prompt_text_rows(&req.prompt, count, floor, row_limit);
    let negative = prompt_text_rows(negative_prompt, count, floor, row_limit);
    let shape = NagRequestShape::of(req)
        .with_positive_tokens(positive)
        .with_reference_tokens(references)
        .with_negative_tokens(negative.saturating_add(references));
    gen_core::nag_request_workspace_bytes(capabilities, req, shape)
}

/// [`qwen_image_2_1_nag_workspace_bytes`] at the released reference fit, [`OUTPUT_RESOLUTION`] —
/// what both providers' `Generator::request_nag_workspace_bytes` run, each passing its own
/// [`prompt_row_limit`]. The encode fits at the snapshot's `VisionConfig::output_resolution`, which
/// is [`OUTPUT_RESOLUTION`] clamped into the processor's pixel budget and snapped down: exactly
/// 1024 on the released snapshots, smaller (so over-priced here, never short) on a miniature one.
/// Only a processor whose minimum side exceeds 1024 would fit larger; the released processor's
/// minimum side is 256.
pub fn qwen_image_2_1_request_nag_workspace_bytes(
    capabilities: &Capabilities,
    req: &GenerationRequest,
    row_limit: u64,
) -> Result<Option<u64>> {
    qwen_image_2_1_nag_workspace_bytes(capabilities, req, OUTPUT_RESOLUTION, row_limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::{resolve_nag_guided, NagConfig};

    #[test]
    fn capability_is_valid_and_prices_the_retained_negative_prefix() {
        let cap = qwen_image_2_1_nag_capability();
        let workspace = cap.workspace.unwrap();
        assert!(workspace.is_valid());
        assert!(cap.guidance.is_cfg());
        assert_eq!(workspace.max_edit_text_tokens, 1024 + 10 * 4920);
        // One negative text row holds its embedding and 32 blocks of K and V, in f32.
        let one_row = workspace.incremental_workspace_bytes(16, 16, 1, 0, 1, 0)
            - workspace.incremental_workspace_bytes(16, 16, 1, 0, 0, 0);
        assert_eq!(
            one_row,
            6 * 4096 * 4 + (12 * 4096 + 3 * 12288 + 4096 + 2 * 32 * 4096) * 4
        );
        assert!(one_row >= 2 * 32 * 4096 * 4);
    }

    #[test]
    fn cfg_must_be_off_and_pag_refused() {
        let cap = qwen_image_2_1_nag_capability();
        let nag = NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let resolve = |guidance, true_cfg, pag| {
            resolve_nag_guided(Some(&cap), Some(&nag), guidance, true_cfg, &[], pag)
        };
        assert!(resolve(None, None, false).unwrap().is_some());
        assert!(resolve(Some(1.0), Some(1.0), false).unwrap().is_some());
        assert!(resolve(None, Some(4.0), false).is_err());
        assert!(resolve(Some(4.0), None, false).is_err());
        assert!(resolve(None, None, true).is_err());
        let off = NagConfig {
            phi: 0.0,
            ..nag.clone()
        };
        assert!(
            resolve_nag_guided(Some(&cap), Some(&off), None, None, &[], false)
                .unwrap()
                .is_none()
        );
    }

    /// The providers' tokenizer `max_length` (`loader::MAX_PROMPT_TOKENS` on both backends).
    const MAX_PROMPT_TOKENS: usize = 4096;
    /// An illustrative system-prefix drop; the providers derive theirs from the tokenizer.
    const DROPPED: usize = 13;
    /// What the encode keeps of one prompt at [`MAX_PROMPT_TOKENS`] less [`DROPPED`].
    const LIMIT: u64 = (MAX_PROMPT_TOKENS - DROPPED) as u64;

    fn capabilities() -> Capabilities {
        Capabilities {
            nag: Some(qwen_image_2_1_nag_capability()),
            ..Capabilities::default()
        }
    }

    fn active() -> NagConfig {
        NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        }
    }

    fn image(width: u32, height: u32) -> gen_core::Image {
        gen_core::Image {
            width,
            height,
            pixels: vec![0; width as usize * height as usize * 3],
        }
    }

    fn reference(width: u32, height: u32) -> Conditioning {
        Conditioning::Reference {
            image: image(width, height),
            strength: None,
        }
    }

    fn request(conditioning: Vec<Conditioning>, nag: Option<NagConfig>) -> GenerationRequest {
        let mut req = GenerationRequest {
            prompt: "a red fox".into(),
            width: 1024,
            height: 1024,
            count: 1,
            conditioning,
            ..Default::default()
        };
        req.features.nag = nag;
        req
    }

    fn price(req: &GenerationRequest) -> u64 {
        qwen_image_2_1_request_nag_workspace_bytes(&capabilities(), req, LIMIT)
            .unwrap()
            .expect("active NAG is priced")
    }

    /// Bytes one more row adds at the 1024² canvas: a packed row (positive caption or reference)
    /// and a retained negative prefix row (packed, plus its embedding and K/V in every block).
    fn row_costs() -> (u64, u64) {
        let w = QWEN_IMAGE_2_1_NAG_WORKSPACE;
        let base = w.incremental_workspace_bytes(1024, 1024, 1, 0, 0, 0);
        let packed = w.incremental_workspace_bytes(1024, 1024, 1, 0, 0, 1) - base;
        let negative = w.incremental_workspace_bytes(1024, 1024, 1, 0, 1, 0) - base;
        (packed, negative)
    }

    /// The largest fitted grid (an 819x5 source fits to 13120x96 at 1024², 820 x 6 rows) is packed
    /// once beside the target and held once more in the negative prefix: against text-to-image it
    /// adds exactly 4920 packed rows plus 4920 negative rows, and against the same shape with the
    /// negative priced at the text bound alone (what the shared default does) exactly its
    /// 4920 negative rows.
    #[test]
    fn one_reference_raises_the_price_by_its_negative_rows() {
        assert_eq!(
            reference_prefix_rows((819, 5), OUTPUT_RESOLUTION).unwrap(),
            4920
        );
        let (packed, negative) = row_costs();
        assert!(negative > packed);
        let t2i = price(&request(vec![], Some(active())));
        let req = request(vec![reference(819, 5)], Some(active()));
        assert_eq!(nag_reference_rows(&req, OUTPUT_RESOLUTION).unwrap(), 4920);
        let edit = price(&req);
        assert_eq!(edit - t2i, 4920 * packed + 4920 * negative);
        let text = u64::from(NAG_MAX_TEXT_TOKENS);
        let negative_at_text_only = gen_core::nag_request_workspace_bytes(
            &capabilities(),
            &req,
            NagRequestShape::of(&req)
                .with_positive_tokens(text)
                .with_reference_tokens(4920)
                .with_negative_tokens(text),
        )
        .unwrap()
        .unwrap();
        assert_eq!(edit - negative_at_text_only, 4920 * negative);
        // The shared default prices the reference allowance at the positive rate only, and falls
        // short of what the negative prefix holds.
        let default =
            gen_core::nag_request_workspace_bytes(&capabilities(), &req, NagRequestShape::of(&req))
                .unwrap()
                .unwrap();
        assert!(edit > default, "{edit} <= {default}");
    }

    /// Each reference is fitted on its own, and the price is linear in their rows: two references
    /// (any carrier) cost the sum of what each costs alone.
    #[test]
    fn two_references_sum() {
        let t2i = price(&request(vec![], Some(active())));
        let tall = price(&request(vec![reference(819, 5)], Some(active())));
        let square = price(&request(vec![reference(640, 640)], Some(active())));
        let both = request(
            vec![
                reference(819, 5),
                Conditioning::MultiReference {
                    images: vec![image(640, 640)],
                },
            ],
            Some(active()),
        );
        assert_eq!(
            nag_reference_rows(&both, OUTPUT_RESOLUTION).unwrap(),
            4920 + 4096
        );
        assert_eq!(price(&both) - t2i, (tall - t2i) + (square - t2i));
        let (packed, negative) = row_costs();
        assert_eq!(price(&both) - t2i, (4920 + 4096) * (packed + negative));
    }

    /// Absent, `phi` 0 and `alpha` 0 cost nothing, before any reference is read: a zero-sided
    /// reference, which an active request refuses, is never fitted.
    #[test]
    fn inactive_nag_is_none_before_any_work() {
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
            let mut req = request(vec![reference(0, 16)], nag);
            req.prompt = "x".repeat(10_000);
            assert_eq!(
                qwen_image_2_1_request_nag_workspace_bytes(&capabilities(), &req, LIMIT).unwrap(),
                None
            );
        }
        let req = request(vec![reference(0, 16)], Some(active()));
        assert!(qwen_image_2_1_request_nag_workspace_bytes(&capabilities(), &req, LIMIT).is_err());
    }

    /// Text-to-image with prompts under the declared cap carries no reference: the shape is the
    /// shared default's, at every canvas and count.
    #[test]
    fn text_to_image_is_the_shared_price() {
        for (width, height, count) in [(1024, 1024, 1), (2400, 1792, 1), (512, 768, 3)] {
            let mut req = request(vec![], Some(active()));
            req.width = width;
            req.height = height;
            req.count = count;
            assert_eq!(
                qwen_image_2_1_request_nag_workspace_bytes(&capabilities(), &req, LIMIT).unwrap(),
                gen_core::nag_request_workspace_bytes(
                    &capabilities(),
                    &req,
                    NagRequestShape::of(&req)
                )
                .unwrap()
            );
        }
    }

    /// The text rows of one prompt: the template's 19-row bound, each reference group's rows and
    /// one row per ASCII byte of the caption (3x the UTF-8 length per other char), floored at the
    /// declared cap and capped at the encode's limit less the placeholders.
    #[test]
    fn prompt_text_rows_is_the_floored_and_capped_byte_bound() {
        assert_eq!(PROMPT_TEMPLATE_TEXT_ROWS, 19);
        assert_eq!(prompt_row_limit(MAX_PROMPT_TOKENS, DROPPED), LIMIT);
        assert_eq!(prompt_row_limit(8, 13), 0);
        // `<image1>` + two markers; ` <image2>` + two markers; ` <image10>` + two markers.
        assert_eq!(reference_group_text_rows(1), 10);
        assert_eq!(reference_group_text_rows(2), 11);
        assert_eq!(reference_group_text_rows(10), 12);
        // Short prompts (and the empty one, encoded as a space) sit on the floor.
        for prompt in ["", "a red fox", "blurry"] {
            assert_eq!(prompt_text_rows(prompt, 0, 1024, LIMIT), 1024);
            assert_eq!(prompt_text_rows(prompt, 10, 1024, LIMIT), 1024);
        }
        assert_eq!(prompt_text_rows("", 0, 0, LIMIT), 19 + 1);
        assert_eq!(prompt_text_rows("abc", 0, 0, LIMIT), 19 + 3);
        assert_eq!(prompt_text_rows("abc", 2, 0, LIMIT), 19 + 10 + 11 + 3);
        // Past the floor the bound is the prompt's own.
        let long = "a".repeat(3000);
        assert_eq!(prompt_text_rows(&long, 0, 1024, LIMIT), 3019);
        assert_eq!(prompt_text_rows(&long, 1, 1024, LIMIT), 3029);
        // Non-ASCII counts three rows per UTF-8 byte: 1000 `é` bound 6000, capped.
        assert_eq!(prompt_text_rows(&"é".repeat(1000), 0, 1024, LIMIT), LIMIT);
        assert_eq!(
            prompt_text_rows(&"é".repeat(300), 0, 1024, LIMIT),
            19 + 1800
        );
        // An overlong prompt stops at what the encode keeps, less each surviving placeholder.
        let overlong = "x".repeat(50_000);
        assert_eq!(prompt_text_rows(&overlong, 0, 1024, LIMIT), LIMIT);
        assert_eq!(prompt_text_rows(&overlong, 3, 1024, LIMIT), LIMIT - 3);
        // A limit below the floor (an encode that provably truncates below it) wins.
        assert_eq!(prompt_text_rows("a red fox", 0, 1024, 512), 512);
    }

    /// A ~3000-token NAG negative is priced at its ~3000 rows, at the negative-row width, not at
    /// the 1024-row cap; the positive stays on the floor.
    #[test]
    fn a_long_negative_prices_its_own_rows() {
        let (packed, negative) = row_costs();
        let short = price(&request(vec![], Some(active())));
        let long = NagConfig {
            negative_prompt: "a".repeat(3000),
            ..active()
        };
        let req = request(vec![], Some(long.clone()));
        assert_eq!(req.negative_conditioning_prompt(false).unwrap().len(), 3000);
        assert_eq!(price(&req) - short, (3019 - 1024) * negative);
        assert_eq!(
            price(&req),
            gen_core::nag_request_workspace_bytes(
                &capabilities(),
                &req,
                NagRequestShape::of(&req)
                    .with_positive_tokens(1024)
                    .with_reference_tokens(0)
                    .with_negative_tokens(3019)
            )
            .unwrap()
            .unwrap()
        );
        // With a reference the negative prefix keeps the long text and the reference rows.
        let edit = request(vec![reference(819, 5)], Some(long));
        let edit_short = price(&request(vec![reference(819, 5)], Some(active())));
        assert_eq!(price(&edit) - edit_short, (3029 - 1024) * negative);
        // The same long text as the positive prompt is priced at the packed rate.
        let mut positive = request(vec![], Some(active()));
        positive.prompt = "a".repeat(3000);
        assert_eq!(price(&positive) - short, (3019 - 1024) * packed);
    }

    /// An overlong prompt and negative are priced at the encode's truncation limit, not their
    /// byte bound; the limit moves with the provider's tokenizer.
    #[test]
    fn an_overlong_prompt_is_capped_at_the_truncation_limit() {
        let (packed, negative) = row_costs();
        let short = price(&request(vec![], Some(active())));
        let overlong = "x".repeat(50_000);
        let mut req = request(
            vec![],
            Some(NagConfig {
                negative_prompt: overlong.clone(),
                ..active()
            }),
        );
        req.prompt = overlong;
        assert_eq!(price(&req) - short, (LIMIT - 1024) * (packed + negative));
        let tighter = qwen_image_2_1_request_nag_workspace_bytes(&capabilities(), &req, LIMIT - 96)
            .unwrap()
            .unwrap();
        assert_eq!(price(&req) - tighter, 96 * (packed + negative));
    }

    /// Short prompts price exactly as before (both branches at the 1024-row floor), with and
    /// without references.
    #[test]
    fn short_prompts_are_unchanged() {
        for conditioning in [vec![], vec![reference(819, 5)]] {
            let req = request(conditioning, Some(active()));
            let references = nag_reference_rows(&req, OUTPUT_RESOLUTION).unwrap();
            let before = gen_core::nag_request_workspace_bytes(
                &capabilities(),
                &req,
                NagRequestShape::of(&req)
                    .with_positive_tokens(1024)
                    .with_reference_tokens(references)
                    .with_negative_tokens(1024 + references),
            )
            .unwrap()
            .unwrap();
            assert_eq!(price(&req), before);
        }
        // The shared policy refuses the blank default NAG negative before anything is priced.
        let blank = request(vec![], Some(NagConfig::default()));
        assert!(blank
            .features
            .nag
            .as_ref()
            .unwrap()
            .negative_prompt
            .is_empty());
        assert!(
            qwen_image_2_1_request_nag_workspace_bytes(&capabilities(), &blank, LIMIT).is_err()
        );
    }
}
