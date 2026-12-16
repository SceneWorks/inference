//! Qwen-Image-Edit VL tokenization (sc-2465 slice 6b-2). Port of the fork's
//! `QwenVisionLanguageTokenizer` (`use_picture_prefix=False`) + `QwenVisionLanguageProcessor`:
//! turn a reference image + edit prompt into the four inputs the [`QwenVisionLanguageEncoder`]
//! consumes — `input_ids`, `attention_mask`, `pixel_values`, `image_grid_thw`.
//!
//! Pipeline: resize the reference to the **condition size** (~384² area, sides rounded to /32,
//! BICUBIC) → the [`QwenImageProcessor`] (smart_resize to /28 + patchify, already parity-tested) →
//! expand the single `<|image_pad|>` in the fixed edit template to `prod(grid)//merge²` copies →
//! tokenize the formatted string with special tokens.
//!
//! [`QwenVisionLanguageEncoder`]: crate::text_encoder::QwenVisionLanguageEncoder

use gen_core_family::qwen_image_edit::EditCaptionEncode;
use mlx_rs::Array;

use mlx_gen::array::host_i32;
use mlx_gen::tokenizer::{TextTokenizer, TokenizerOutput};
use mlx_gen::{Error, Result};

use crate::image_processor::{
    resize_bicubic_u8, resize_lanczos_u8, ImageInput, QwenImageProcessor,
};
use crate::pipeline::pack_latents;
use crate::vae::QwenVae;

/// Inputs for [`crate::text_encoder::QwenVisionLanguageEncoder::encode`].
pub struct EditInputs {
    pub input_ids: Array,
    pub attention_mask: Array,
    pub pixel_values: Array,
    pub grid_thw: Array,
}

/// The image-only output of [`preprocess_edit_image`] — `pixel_values` + `grid_thw` for the vision
/// tower, plus the `<|image_pad|>` count the grid expands to. Depends only on the reference image,
/// so the Edit generator computes it **once** and reuses it for the positive + negative prompts.
pub struct EditImage {
    pub pixel_values: Array,
    pub grid_thw: Array,
    pub n_image_tokens: usize,
}

/// Condition-resize dims `(width, height)` (~384² area, sides /32): the law both providers encode
/// with and price an active NAG request at, shared through `gen_core_family`.
pub use gen_core_family::qwen_image_edit::condition_resize_dims;

/// The length law of [`tokenize_edit_text`] + the VL encode: the edit tokenizer's right-truncation
/// `max_length` (the one `loader::load_validated_tokenizer` builds it with) and the template tokens
/// [`QwenVisionLanguageEncoder::EDIT_DROP_IDX`] drops.
///
/// [`QwenVisionLanguageEncoder::EDIT_DROP_IDX`]: crate::text_encoder::QwenVisionLanguageEncoder::EDIT_DROP_IDX
pub fn edit_caption_encode() -> EditCaptionEncode {
    EditCaptionEncode {
        max_length: crate::loader::MAX_LENGTH,
        prefix_trim: crate::text_encoder::QwenVisionLanguageEncoder::EDIT_DROP_IDX as usize,
    }
}

/// Extra live bytes an active NAG edit request adds above the NAG-off peak (SW-7522): the request's
/// canvas, every reference at the condition size the dual-latent encode uses, and the negative edit
/// caption with the first reference's image pads, counted by `processor` as
/// [`preprocess_edit_image`] expands them, capped at the rows [`edit_caption_encode`] keeps.
/// `Ok(None)` without active NAG.
pub fn edit_request_nag_workspace_bytes(
    capabilities: &mlx_gen::gen_core::Capabilities,
    processor: &QwenImageProcessor,
    req: &mlx_gen::GenerationRequest,
) -> mlx_gen::gen_core::Result<Option<u64>> {
    gen_core_family::qwen_image_edit::edit_request_nag_workspace_bytes(
        capabilities,
        req,
        edit_caption_encode(),
        |width, height| processor.image_pad_tokens(height, width) as u64,
    )
}

/// The fork's edit chat template (`use_picture_prefix=False`) with the single `<|image_pad|>`
/// expanded to `n_image_tokens` copies and the user prompt inserted.
pub fn build_edit_text(prompt: &str, n_image_tokens: usize) -> String {
    let pads = "<|image_pad|>".repeat(n_image_tokens);
    format!(
        "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, \
         texture, objects, background), then explain how the user's text instruction should alter \
         or modify the image. Generate a new image that meets the user's requirements while \
         maintaining consistency with the original input where appropriate.<|im_end|>\n\
         <|im_start|>user\n<|vision_start|>{pads}<|vision_end|>{prompt}<|im_end|>\n\
         <|im_start|>assistant\n"
    )
}

/// Image-only half of [`tokenize_edit`]: condition-resize (BICUBIC, /32) + patchify the reference,
/// returning the `pixel_values`, `grid_thw`, and the `<|image_pad|>` count. `image` is RGB uint8
/// HWC. Independent of the prompt, so the Edit generator runs this **once** per generation (F-004).
pub fn preprocess_edit_image(
    processor: &QwenImageProcessor,
    image: ImageInput,
) -> Result<EditImage> {
    // 1. Condition resize (BICUBIC, /32) — clip8-rounded f32 back to u8 for the processor.
    let (cw, ch) = condition_resize_dims(image.width, image.height);
    // An extreme aspect ratio collapses a side to 0 here (see `condition_resize_dims`), which would
    // feed a zero-dim resize / patchify downstream. The Edit generator rejects this at the request
    // boundary; guard direct callers too (F-005).
    if cw == 0 || ch == 0 {
        return Err(Error::Msg(format!(
            "qwen-image edit: condition-resize of a {}x{} reference collapses to a zero dimension \
             ({cw}x{ch}); aspect ratio is too extreme",
            image.width, image.height
        )));
    }
    let resized: Vec<u8> = if (image.height, image.width) == (ch, cw) {
        image.data.to_vec()
    } else {
        resize_bicubic_u8(image.data, image.height, image.width, ch, cw)?
            .iter()
            .map(|&v| v as u8)
            .collect()
    };

    // 2. Patchify (smart_resize to /28 + flatten) — parity-tested in image_processor.
    let processed = processor.preprocess(ImageInput {
        data: &resized,
        height: ch,
        width: cw,
    })?;

    // image_pad count = prod(grid) // merge².
    let grid = host_i32(&processed.grid_thw)?; // [grid_t, grid_h, grid_w]
    let merge2 = (processor.merge_size * processor.merge_size) as i32;
    let n_image_tokens = (grid[0] * grid[1] * grid[2] / merge2) as usize;

    Ok(EditImage {
        pixel_values: processed.pixel_values,
        grid_thw: processed.grid_thw,
        n_image_tokens,
    })
}

/// Prompt-only half of [`tokenize_edit`]: expand the edit template's `<|image_pad|>` to
/// `n_image_tokens` copies (from [`preprocess_edit_image`]) and tokenize. Run once per prompt
/// (positive + negative) while the image preprocessing is shared.
pub fn tokenize_edit_text(
    tokenizer: &TextTokenizer,
    prompt: &str,
    n_image_tokens: usize,
) -> Result<TokenizerOutput> {
    tokenizer
        .tokenize_preformatted(&build_edit_text(prompt, n_image_tokens))
        .map_err(Into::into)
}

/// Tokenize a reference image + edit prompt for the VL encoder. `image` is RGB uint8 HWC. Composes
/// [`preprocess_edit_image`] + [`tokenize_edit_text`]; the Edit generator calls those two directly
/// so the image work is shared across the positive/negative prompts.
pub fn tokenize_edit(
    tokenizer: &TextTokenizer,
    processor: &QwenImageProcessor,
    prompt: &str,
    image: ImageInput,
) -> Result<EditInputs> {
    let pre = preprocess_edit_image(processor, image)?;
    let tok = tokenize_edit_text(tokenizer, prompt, pre.n_image_tokens)?;
    let (input_ids, attention_mask) = mlx_gen::tokenizer::to_arrays(&tok);
    Ok(EditInputs {
        input_ids,
        attention_mask,
        pixel_values: pre.pixel_values,
        grid_thw: pre.grid_thw,
    })
}

/// VAE-encode + pack a reference image for the dual-latent path. Resize to `(calc_w, calc_h)` via
/// **LANCZOS** (the fork's `scale_to_dimensions`), normalize `[0,255] → [-1,1]` as NCHW, VAE-encode,
/// drop the temporal axis, and `pack_latents`. Returns `(image_latents [1, (calc_h/16)·(calc_w/16),
/// 64], cond_grid (latent_h, latent_w))`. Port of `QwenEditUtil.create_image_conditioning_latents`
/// for a single reference (`calc` = the VL condition dims).
pub fn encode_reference_latents(
    vae: &QwenVae,
    image: ImageInput,
    calc_w: u32,
    calc_h: u32,
) -> Result<(Array, (usize, usize))> {
    let img = reference_image_nchw(&image, calc_w, calc_h)?;
    let latent = vae.encode(&img)?.squeeze_axes(&[2])?; // [1,16,1,h/8,w/8] → [1,16,h/8,w/8]
    let packed = pack_latents(&latent, calc_w, calc_h)?;
    Ok((packed, ((calc_h / 16) as usize, (calc_w / 16) as usize)))
}

/// Validate + resize + normalize the reference image for [`encode_reference_latents`]: reject zero
/// dims and a mismatched pixel buffer (F-081; the guard `QwenImageProcessor::preprocess` already
/// has), then LANCZOS-resize to `(calc_w, calc_h)` and lay out `[0,255] → [-1,1]` NCHW
/// `[1, 3, calc_h, calc_w]` f32 — the VAE encoder input.
fn reference_image_nchw(image: &ImageInput, calc_w: u32, calc_h: u32) -> Result<Array> {
    if image.width == 0 || image.height == 0 || calc_w == 0 || calc_h == 0 {
        return Err(Error::Msg(format!(
            "qwen reference image has a zero dimension ({}x{} -> {calc_w}x{calc_h})",
            image.width, image.height
        )));
    }
    let expected =
        mlx_gen::gen_core::imageops::checked_image_buffer_len(image.width, image.height, 3)
            .unwrap_or(usize::MAX);
    if image.data.len() != expected {
        return Err(Error::Msg(format!(
            "qwen reference image buffer {} bytes != {}x{}x3 ({expected})",
            image.data.len(),
            image.width,
            image.height
        )));
    }
    let (cw, ch) = (calc_w as usize, calc_h as usize);
    let resized = if (image.height, image.width) == (ch, cw) {
        image.data.iter().map(|&p| p as f32).collect::<Vec<f32>>()
    } else {
        resize_lanczos_u8(image.data, image.height, image.width, ch, cw)?
    };
    // [0,255] → [-1,1], laid out NCHW [1, 3, calc_h, calc_w].
    let plane = ch * cw;
    let mut nchw = vec![0f32; 3 * plane];
    for y in 0..ch {
        for x in 0..cw {
            for c in 0..3 {
                let v = resized[(y * cw + x) * 3 + c] / 255.0 * 2.0 - 1.0;
                nchw[c * plane + y * cw + x] = v;
            }
        }
    }
    Ok(Array::from_slice(
        &nchw,
        &[1, 3, calc_h as i32, calc_w as i32],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_text_expands_image_pad_and_keeps_structure() {
        let t = build_edit_text("make it night", 3);
        assert_eq!(t.matches("<|image_pad|>").count(), 3);
        assert!(t.contains("<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>make it night<|im_end|>"));
        assert!(t.starts_with("<|im_start|>system\nDescribe the key features"));
        assert!(t.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn condition_resize_dims_match_reference() {
        assert_eq!(condition_resize_dims(512, 512), (384, 384)); // square
        assert_eq!(condition_resize_dims(768, 512), (480, 320)); // 3:2 landscape
        assert_eq!(condition_resize_dims(512, 768), (320, 480)); // 2:3 portrait
    }

    #[test]
    fn preprocess_edit_image_rejects_extreme_aspect_ratio() {
        // A thin strip (ratio < ~1/576) collapses a condition-resize side to 0 (F-005); the
        // function must reject it instead of feeding a zero-dim resize downstream.
        let (cw, ch) = condition_resize_dims(1, 600);
        assert!(
            cw == 0 || ch == 0,
            "expected a collapsed dim, got ({cw},{ch})"
        );
        let processor = QwenImageProcessor::default();
        let pixels = vec![0u8; 600 * 3];
        // `.err()` (not `.unwrap_err()`) so the `Ok` type `EditImage` need not be `Debug`.
        let err = preprocess_edit_image(
            &processor,
            ImageInput {
                data: &pixels,
                width: 1,
                height: 600,
            },
        )
        .err()
        .expect("expected an extreme-aspect-ratio error")
        .to_string();
        assert!(err.contains("zero dimension"), "got: {err}");
    }

    /// F-081: the reference-latent path indexes the request buffer — a short/mismatched buffer must
    /// be a typed error, not an OOB panic (the guard `QwenImageProcessor::preprocess` already has).
    #[test]
    fn reference_image_nchw_rejects_short_buffer() {
        let pixels = vec![0u8; 5]; // not 4·4·3
        let e = reference_image_nchw(
            &ImageInput {
                data: &pixels,
                width: 4,
                height: 4,
            },
            16,
            16,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("4x4x3"), "unexpected error: {e}");
    }

    /// F-081: zero image or condition dims must be typed errors.
    #[test]
    fn reference_image_nchw_rejects_zero_dims() {
        let e = reference_image_nchw(
            &ImageInput {
                data: &[],
                width: 0,
                height: 0,
            },
            16,
            16,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("zero dimension"), "unexpected error: {e}");
        let pixels = vec![0u8; 4 * 4 * 3];
        assert!(reference_image_nchw(
            &ImageInput {
                data: &pixels,
                width: 4,
                height: 4,
            },
            0,
            16,
        )
        .is_err());
    }

    /// The valid path lays out [0,255] → [-1,1] NCHW at the condition dims.
    #[test]
    fn reference_image_nchw_normalizes_and_lays_out() {
        let pixels = vec![255u8; 4 * 4 * 3];
        let a = reference_image_nchw(
            &ImageInput {
                data: &pixels,
                width: 4,
                height: 4,
            },
            4,
            4,
        )
        .unwrap();
        assert_eq!(a.shape(), &[1, 3, 4, 4]);
        let v = a.as_slice::<f32>();
        assert!(v.iter().all(|&x| (x - 1.0).abs() < 1e-6), "255 → +1");
    }

    use mlx_gen::gen_core::{self, NagConfig};
    use mlx_gen::{Conditioning, GenerationRequest, Image};

    fn reference(width: u32, height: u32) -> Image {
        Image {
            width,
            height,
            pixels: vec![128; (width * height * 3) as usize],
        }
    }

    fn nag_request(side: u32, references: Vec<Image>, nag: Option<NagConfig>) -> GenerationRequest {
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

    fn active_nag() -> Option<NagConfig> {
        Some(NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        })
    }

    /// The pad count the price reads is the one the encode expands: preprocess a reference (no
    /// weights) and compare.
    #[test]
    fn image_pad_tokens_match_the_preprocessed_grid() {
        let processor = QwenImageProcessor::default();
        for (width, height) in [(64usize, 64usize), (96, 64), (40, 120)] {
            let pixels = vec![200u8; width * height * 3];
            let image = ImageInput {
                data: &pixels,
                height,
                width,
            };
            let pre = preprocess_edit_image(&processor, image).unwrap();
            let (cw, ch) = condition_resize_dims(width, height);
            assert_eq!(processor.image_pad_tokens(ch, cw), pre.n_image_tokens);
        }
        assert_eq!(processor.image_pad_tokens(384, 384), 196);
    }

    /// The caption law the price reads is the one the edit encode runs and its encoder contract
    /// declares: right-truncate at 1058 ids, drop 64 template tokens, so at most 994 rows survive.
    #[test]
    fn edit_caption_encode_matches_the_declared_edit_prompt_execution() {
        let encode = edit_caption_encode();
        assert_eq!(
            encode,
            EditCaptionEncode {
                max_length: 1058,
                prefix_trim: 64
            }
        );
        assert_eq!(encode.max_kept_rows(), 994);
        let declared = crate::PROMPT_EXECUTIONS
            .iter()
            .find(|execution| execution.purpose == "qwen_image_edit")
            .expect("the edit prompt execution is declared");
        assert_eq!(
            declared.length,
            gen_core::EncoderPromptLengthPolicy::RightTruncate {
                max_tokens: encode.max_length
            }
        );
        assert_eq!(declared.prefix_trim, encode.prefix_trim);
    }

    /// SW-7522: a 256² edit packs its reference at the 384² condition size (576 rows), not at the
    /// 256-row canvas the default prices it at; the negative caption's 1024 + 196 pad rows are capped
    /// at the 994 rows the encode keeps.
    #[test]
    fn a_small_edit_prices_its_reference_at_the_condition_rows() {
        let caps = crate::model_edit::descriptor().capabilities;
        let processor = QwenImageProcessor::default();
        let workspace = crate::model::QWEN_IMAGE_NAG_WORKSPACE;
        let req = nag_request(256, vec![reference(64, 64)], active_nag());
        let priced = edit_request_nag_workspace_bytes(&caps, &processor, &req)
            .unwrap()
            .unwrap();
        let kept = edit_caption_encode().max_kept_rows();
        assert!(kept < 1024 + 196);
        let expected = workspace.incremental_workspace_bytes(256, 256, 1, 2048, kept, 576);
        assert_eq!(priced, expected);
        let default =
            gen_core::nag_request_workspace_bytes(&caps, &req, gen_core::NagRequestShape::of(&req))
                .unwrap()
                .unwrap();
        assert!(
            priced > default,
            "the canvas default under-prices a 256² edit"
        );
    }

    /// A large canvas keeps every target row and prices the references exactly: both at the last
    /// one's 3:2 condition size (480x320, 600 rows each).
    #[test]
    fn a_large_edit_never_prices_below_its_canvas_and_exact_references() {
        let caps = crate::model_edit::descriptor().capabilities;
        let processor = QwenImageProcessor::default();
        let workspace = crate::model::QWEN_IMAGE_NAG_WORKSPACE;
        let req = nag_request(
            1024,
            vec![reference(1024, 1024), reference(768, 512)],
            active_nag(),
        );
        let priced = edit_request_nag_workspace_bytes(&caps, &processor, &req)
            .unwrap()
            .unwrap();
        let kept = edit_caption_encode().max_kept_rows();
        let exact = gen_core::nag_request_workspace_bytes(
            &caps,
            &req,
            gen_core::NagRequestShape::of(&req)
                .with_reference_tokens(1200)
                .with_negative_tokens(kept),
        )
        .unwrap()
        .unwrap();
        assert_eq!(priced, exact);
        // The first reference's 196 pads would lift the negative past 1024 rows; the encode's
        // truncation keeps 994 of them.
        assert!(1024 + processor.image_pad_tokens(384, 384) as u64 > kept);
        assert_eq!(
            priced,
            workspace.incremental_workspace_bytes(1024, 1024, 1, 2048, kept, 1200)
        );
        let reference_free = workspace.incremental_workspace_bytes(1024, 1024, 1, 1024, 1024, 0);
        assert!(priced > reference_free, "the canvas is never shrunk");
    }

    #[test]
    fn inactive_nag_on_an_edit_costs_nothing() {
        let caps = crate::model_edit::descriptor().capabilities;
        let processor = QwenImageProcessor::default();
        for nag in [
            None,
            Some(NagConfig {
                phi: 0.0,
                ..active_nag().unwrap()
            }),
            Some(NagConfig {
                alpha: 0.0,
                ..active_nag().unwrap()
            }),
        ] {
            let req = nag_request(256, vec![reference(64, 64)], nag);
            assert_eq!(
                edit_request_nag_workspace_bytes(&caps, &processor, &req).unwrap(),
                None
            );
        }
    }
}
