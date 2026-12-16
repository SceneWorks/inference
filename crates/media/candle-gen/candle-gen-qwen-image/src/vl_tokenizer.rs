//! Qwen-Image-Edit VL tokenization + reference latents — candle port of `mlx-gen-qwen-image`'s
//! `vl_tokenizer`. Turns a reference image + edit prompt into the inputs the
//! [`crate::vision_language::QwenVisionLanguageEncoder`] consumes (`input_ids`, `pixel_values`,
//! `grid`), and VAE-encodes the reference for the transformer's **dual-latent** conditioning.
//!
//! Pipeline: resize the reference to the **condition size** (~384² area, sides /32, BICUBIC) → the
//! [`QwenImageProcessor`] (smart_resize /28 + patchify) → expand the single `<|image_pad|>` in the
//! fixed edit template to `prod(grid)//merge²` copies → tokenize. Separately, the dual-latent path
//! LANCZOS-resizes the reference to the VL dims, VAE-encodes, and packs.

use candle_gen::candle_core::{Device, Tensor};
use candle_gen::gen_core::imageops::{resize_bicubic_u8, resize_lanczos_u8};
use candle_gen::{CandleError, Result};
use gen_core_family::qwen_image_edit::EditCaptionEncode;
use gen_core_tokenizer::TextTokenizer;

use crate::image_processor::{Grid, ImageInput, QwenImageProcessor};
use crate::pipeline::pack_latents;
use crate::vae::QwenVaeEncoder;

/// The image-only output of [`preprocess_edit_image`] — `pixel_values` + `grid` for the vision tower,
/// plus the `<|image_pad|>` count the grid expands to. Depends only on the reference image, so it is
/// computed **once** and reused for the positive + negative prompts.
pub struct EditImage {
    pub pixel_values: Tensor,
    pub grid: Grid,
    pub n_image_tokens: usize,
}

/// Condition-resize dims `(width, height)` (~384² area, sides /32): the law both providers encode
/// with and price an active NAG request at, shared through `gen_core_family`.
pub use gen_core_family::qwen_image_edit::condition_resize_dims;

/// The length law of [`tokenize_edit_text`] + the VL encode: the edit tokenizer's right-truncation
/// `max_length` (the shared `control_common::tokenizer_config` the edit load builds its tokenizer
/// with) and the template tokens [`QwenVisionLanguageEncoder::EDIT_DROP_IDX`] drops.
///
/// [`QwenVisionLanguageEncoder::EDIT_DROP_IDX`]: crate::vision_language::QwenVisionLanguageEncoder::EDIT_DROP_IDX
pub fn edit_caption_encode() -> EditCaptionEncode {
    EditCaptionEncode {
        max_length: crate::control_common::tokenizer_config(
            &crate::config::TextEncoderConfig::qwen_image(),
        )
        .max_length,
        prefix_trim: crate::vision_language::QwenVisionLanguageEncoder::EDIT_DROP_IDX,
    }
}

/// Extra live bytes an active NAG edit request adds above the NAG-off peak (SW-7522): the request's
/// canvas, every reference at the condition size the dual-latent encode uses, and the negative edit
/// caption with the first reference's image pads, counted by `processor` as
/// [`preprocess_edit_image`] expands them, capped at the rows [`edit_caption_encode`] keeps.
/// `Ok(None)` without active NAG.
pub fn edit_request_nag_workspace_bytes(
    capabilities: &candle_gen::gen_core::Capabilities,
    processor: &QwenImageProcessor,
    req: &candle_gen::gen_core::GenerationRequest,
) -> candle_gen::gen_core::Result<Option<u64>> {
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

/// Image-only half: condition-resize (BICUBIC, /32) + patchify the reference, returning the
/// `pixel_values`, `grid`, and the `<|image_pad|>` count. `image` is RGB uint8 HWC. Independent of
/// the prompt, so the Edit generator runs this **once** per generation.
pub fn preprocess_edit_image(
    processor: &QwenImageProcessor,
    image: ImageInput,
    device: &Device,
) -> Result<EditImage> {
    let (cw, ch) = condition_resize_dims(image.width, image.height);
    if cw == 0 || ch == 0 {
        return Err(CandleError::Msg(format!(
            "qwen edit: condition-resize of a {}x{} reference collapses to a zero dimension \
             ({cw}x{ch}); aspect ratio is too extreme",
            image.width, image.height
        )));
    }
    let resized: Vec<u8> = if (image.height, image.width) == (ch, cw) {
        image.data.to_vec()
    } else {
        // `resize_bicubic_u8` already returns integer-valued, [0,255]-clamped f32; the `round().clamp()`
        // is an explicit/defensive u8 quantization matching the sibling `image_processor` path
        // (byte-identical here — not a bug fix).
        resize_bicubic_u8(image.data, image.height, image.width, ch, cw)?
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect()
    };

    let processed = processor.preprocess(
        ImageInput {
            data: &resized,
            height: ch,
            width: cw,
        },
        device,
    )?;

    // image_pad count = prod(grid) // merge².
    let merge2 = (processor.merge_size * processor.merge_size) as i32;
    let g = processed.grid;
    let n_image_tokens = (g[0] * g[1] * g[2] / merge2) as usize;

    Ok(EditImage {
        pixel_values: processed.pixel_values,
        grid: processed.grid,
        n_image_tokens,
    })
}

/// Prompt-only half: expand the edit template's `<|image_pad|>` to `n_image_tokens` copies and
/// tokenize, returning the input-id row (u32). Run once per prompt (positive + negative).
pub fn tokenize_edit_text(
    tokenizer: &TextTokenizer,
    prompt: &str,
    n_image_tokens: usize,
) -> Result<Vec<u32>> {
    let out = tokenizer
        .tokenize_preformatted(&build_edit_text(prompt, n_image_tokens))
        .map_err(|e| CandleError::Msg(format!("qwen edit: tokenize: {e}")))?;
    Ok(out.ids.iter().map(|&i| i as u32).collect())
}

/// VAE-encode + pack a reference image for the dual-latent path. Resize to `(calc_w, calc_h)` via
/// **LANCZOS** (the fork's `scale_to_dimensions`), normalize `[0,255] → [-1,1]` as NCHW, VAE-encode,
/// and `pack_latents`. Returns `(image_latents [1, (calc_h/16)·(calc_w/16), 64], cond_grid
/// (latent_h, latent_w))`. Port of `create_image_conditioning_latents` for a single reference.
pub fn encode_reference_latents(
    vae_encoder: &QwenVaeEncoder,
    image: ImageInput,
    calc_w: u32,
    calc_h: u32,
    device: &Device,
) -> Result<(Tensor, (usize, usize))> {
    let (cw, ch) = (calc_w as usize, calc_h as usize);
    let resized: Vec<f32> = if (image.height, image.width) == (ch, cw) {
        image.data.iter().map(|&p| p as f32).collect()
    } else {
        resize_lanczos_u8(image.data, image.height, image.width, ch, cw)?
    };
    // [0,255] → [-1,1], laid out NCHW [1, 3, calc_h, calc_w].
    let plane = ch * cw;
    let mut nchw = vec![0f32; 3 * plane];
    for y in 0..ch {
        for x in 0..cw {
            for c in 0..3 {
                nchw[c * plane + y * cw + x] = resized[(y * cw + x) * 3 + c] / 255.0 * 2.0 - 1.0;
            }
        }
    }
    let img = Tensor::from_vec(nchw, (1, 3, ch, cw), device)?;
    let latent = vae_encoder.encode(&img)?; // [1, 16, ch/8, cw/8]
    let packed = pack_latents(&latent, calc_w, calc_h)?;
    Ok((packed, ((calc_h / 16) as usize, (calc_w / 16) as usize)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_text_expands_image_pad_and_keeps_structure() {
        let t = build_edit_text("make it night", 3);
        assert_eq!(t.matches("<|image_pad|>").count(), 3);
        assert!(t.contains(
            "<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>make it night<|im_end|>"
        ));
        assert!(t.starts_with("<|im_start|>system\nDescribe the key features"));
        assert!(t.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn condition_resize_dims_match_reference() {
        assert_eq!(condition_resize_dims(512, 512), (384, 384)); // square
        assert_eq!(condition_resize_dims(768, 512), (480, 320)); // 3:2 landscape
        assert_eq!(condition_resize_dims(512, 768), (320, 480)); // 2:3 portrait
    }

    use candle_gen::gen_core::{self, Conditioning, GenerationRequest, Image, NagConfig};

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

    fn edit_capabilities() -> gen_core::Capabilities {
        crate::edit_2511_descriptor().capabilities
    }

    /// The pad count the price reads is the one the encode expands: preprocess a reference on the
    /// CPU (no weights) and compare.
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
            let pre = preprocess_edit_image(&processor, image, &Device::Cpu).unwrap();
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
        let caps = edit_capabilities();
        let processor = QwenImageProcessor::default();
        let workspace = crate::QWEN_IMAGE_NAG_WORKSPACE;
        let req = nag_request(256, vec![reference(64, 64)], active_nag());
        let priced = edit_request_nag_workspace_bytes(&caps, &processor, &req)
            .unwrap()
            .unwrap();
        let rows = 24 * 24;
        let kept = edit_caption_encode().max_kept_rows();
        assert!(kept < 1024 + 196);
        let expected = workspace.incremental_workspace_bytes(256, 256, 1, 2048, kept, rows);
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

    /// A large canvas keeps every target row and prices the reference exactly: never below the
    /// shared law at that canvas with the rows the encode packs.
    #[test]
    fn a_large_edit_never_prices_below_its_canvas_and_exact_references() {
        let caps = edit_capabilities();
        let processor = QwenImageProcessor::default();
        let workspace = crate::QWEN_IMAGE_NAG_WORKSPACE;
        // Two references: both at the last one's 3:2 condition size (480x320, 600 rows each).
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
                .with_reference_tokens(2 * 600)
                .with_negative_tokens(kept),
        )
        .unwrap()
        .unwrap();
        assert_eq!(priced, exact);
        // The first reference's 196 pads would lift the negative past 1024 rows; the encode's
        // truncation keeps 994 of them.
        let pads = processor.image_pad_tokens(384, 384) as u64;
        assert!(1024 + pads > kept);
        assert_eq!(
            priced,
            workspace.incremental_workspace_bytes(1024, 1024, 1, 2048, kept, 1200)
        );
        let reference_free = workspace.incremental_workspace_bytes(1024, 1024, 1, 1024, 1024, 0);
        assert!(priced > reference_free, "the canvas is never shrunk");
    }

    #[test]
    fn inactive_nag_on_an_edit_costs_nothing() {
        let caps = edit_capabilities();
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
