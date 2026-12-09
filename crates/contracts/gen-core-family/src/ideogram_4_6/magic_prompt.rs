//! Local Ideogram 4.6 Magic Prompt orchestration shared by Candle and MLX.
//! Adapted from ideogram-oss/ideogram4.6 @ 8d4685de27e2ba222dee8c757842c923f4cbb67d,
//! src/ideogram4/lora_magic_prompt.py (Apache-2.0). The backend owns each learned forward.

use std::borrow::Cow;
use std::fmt::Write;

use gen_core::{Error, GenerationRequest, PromptEnhancementReport, Result};
use serde_json::{json, Value};

use super::{caption, Plan, Reference, MODEL_ID};

mod assets;
mod reference;

pub use assets::{
    MagicPromptAdapterConfig, MagicPromptArtifact, MagicPromptAssetRole, MagicPromptAssets,
    MagicPromptProcessorConfig, ADAPTER_KEY_PREFIX, LM_HEAD_WEIGHT_KEY, MAGIC_PROMPT_ARTIFACTS,
    MAGIC_PROMPT_REPOSITORY, MAGIC_PROMPT_REVISION, MAX_CONTEXT_TOKENS,
};
pub use reference::{prepare_reference, REFERENCE_JPEG_QUALITY, REFERENCE_MAX_SIDE_PX};

pub const MAX_NEW_TOKENS: u32 = 4096;
pub const MODE_TEXT_TO_IMAGE: &str = "text_to_image";
pub const MODE_IMAGE_TO_IMAGE: &str = "image_to_image";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptPlan {
    Plain,
    Authored,
    TextToImage,
    Edit,
}

impl PromptPlan {
    pub fn needs_magic(self) -> bool {
        matches!(self, Self::TextToImage | Self::Edit)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MagicPromptStage {
    TextToImageBrief,
    TextToImageCaption,
    ImageToImage,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagicPromptSampling {
    pub max_new_tokens: u32,
    /// Zero requests greedy decoding.
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub stop_tokens: [i32; 2],
    /// Reset a supplied seed for each turn, as upstream does. An absent seed uses the backend RNG.
    pub seed: Option<u64>,
}

impl MagicPromptSampling {
    /// Match the upstream cutoff check on newly generated IDs, including any terminal EOS.
    pub fn check_completion(&self, generated_ids: &[i32]) -> Result<()> {
        let limit = self.max_new_tokens as usize;
        if generated_ids.len() > limit
            || (generated_ids.len() == limit
                && !generated_ids
                    .last()
                    .is_some_and(|last| self.stop_tokens.contains(last)))
        {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: Magic Prompt reached max_new_tokens={limit} before completion"
            )));
        }
        Ok(())
    }
}

pub struct MagicPromptTurn<'a> {
    pub stage: MagicPromptStage,
    pub system: &'a str,
    pub user: &'a str,
    /// Original images in the same order as denoising. Apply `prepare_reference` before VLM prep.
    pub references: &'a [Reference<'a>],
}

impl MagicPromptTurn<'_> {
    /// Data for the adapter's Qwen3-VL Jinja template. Pixel buffers go to the image processor.
    pub fn template_messages(&self) -> Vec<Value> {
        let mut content = Vec::with_capacity(self.references.len() + 1);
        content.resize_with(self.references.len(), || json!({"type": "image"}));
        content.push(json!({"type": "text", "text": self.user}));
        vec![
            json!({"role": "system", "content": self.system}),
            json!({"role": "user", "content": content}),
        ]
    }
}

/// Detect the caption mode before loading optional model files. Validate structured authored
/// captions even when callers request Magic Prompt, and pass valid ones through byte-for-byte.
pub fn plan_prompt(req: &GenerationRequest, plan: &Plan<'_>) -> Result<PromptPlan> {
    let mode = prompt_mode(req, plan);
    if mode == PromptPlan::Authored {
        verify_caption(&req.prompt)?;
    }
    Ok(mode)
}

fn prompt_mode(req: &GenerationRequest, plan: &Plan<'_>) -> PromptPlan {
    if caption::is_authored_json(&req.prompt) {
        PromptPlan::Authored
    } else if !req.enhance_prompt {
        PromptPlan::Plain
    } else if plan.references.is_empty() {
        PromptPlan::TextToImage
    } else {
        PromptPlan::Edit
    }
}

fn verify_caption(prompt: &str) -> Result<()> {
    caption::verify_prompts(&[prompt], caption::CaptionIssuePolicy::Reject)
        .map_err(|error| Error::Msg(error.to_string()))?;
    Ok(())
}

/// Resolve the effective prompt before stock-encoder tokenization. The backend closure owns one
/// request-scoped adapted decoder turn and returns only its newly generated text. It must release
/// or disable the adapter on success, error, and cancellation. Assets are required only on the
/// enhanced branch. An unsuccessful Magic Prompt has no accepted caption and returns an error.
pub fn resolve_prompt<'a>(
    req: &'a GenerationRequest,
    plan: &Plan<'_>,
    mode: PromptPlan,
    assets: Option<&MagicPromptAssets>,
    mut generate: impl FnMut(MagicPromptTurn<'_>, MagicPromptSampling) -> Result<String>,
) -> Result<Cow<'a, str>> {
    req.cancel.check_or(|| Error::Canceled)?;
    if mode != prompt_mode(req, plan) {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: prompt mode changed after planning"
        )));
    }
    if !mode.needs_magic() {
        if mode == PromptPlan::Authored {
            verify_caption(&req.prompt)?;
        }
        if req.prompt_enhancement.is_active() {
            req.prompt_enhancement
                .emit(PromptEnhancementReport::absent(req.prompt.as_str()))?;
        }
        return Ok(Cow::Borrowed(&req.prompt));
    }
    let assets = assets.ok_or_else(|| {
        Error::Msg(format!(
            "{MODEL_ID}: Magic Prompt assets are required for enhancement"
        ))
    })?;
    let sampling = assets.sampling(req)?;
    let mut run = |stage, user: &str, references: &[Reference<'_>]| -> Result<String> {
        req.cancel.check_or(|| Error::Canceled)?;
        let response = generate(
            MagicPromptTurn {
                stage,
                system: assets.system_prompt(stage),
                user,
                references,
            },
            sampling,
        )?;
        req.cancel.check_or(|| Error::Canceled)?;
        Ok(response)
    };
    let (output, report_mode) = match mode {
        PromptPlan::TextToImage => {
            let (width, height) = plan.output_size;
            let ratio = aspect_ratio(width, height, false);
            let user = format!("Aspect ratio: {ratio}\nPrompt: {}", req.prompt);
            let response = run(MagicPromptStage::TextToImageBrief, &user, &[])?;
            let brief = caption::parse_brief(&response).map_err(caption_error)?;
            let user = format!("Aspect ratio: {ratio}\nPrompt: {brief}");
            let response = run(MagicPromptStage::TextToImageCaption, &user, &[])?;
            let caption = caption::parse_text_to_image_caption(&response).map_err(caption_error)?;
            (caption, MODE_TEXT_TO_IMAGE)
        }
        PromptPlan::Edit => {
            let mut user = String::from("REFERENCE IMAGE ASPECT RATIOS:\n");
            for (index, reference) in plan.references.iter().enumerate() {
                let ratio = aspect_ratio(reference.image.width, reference.image.height, true);
                writeln!(user, "  image {}: {ratio}", index + 1).expect("String accepts writes");
            }
            write!(user, "\nUSER PROMPT:\n{}", req.prompt).expect("String accepts writes");
            let response = run(MagicPromptStage::ImageToImage, &user, &plan.references)?;
            let caption =
                caption::parse_image_to_image_caption(&response).map_err(caption_error)?;
            (caption, MODE_IMAGE_TO_IMAGE)
        }
        PromptPlan::Plain | PromptPlan::Authored => unreachable!("literal prompts returned above"),
    };
    verify_caption(&output)?;
    if req.prompt_enhancement.is_active() {
        req.prompt_enhancement.emit(
            PromptEnhancementReport::enhanced(req.prompt.as_str(), output.as_str())
                .with_mode(report_mode),
        )?;
    }
    Ok(Cow::Owned(output))
}

fn caption_error(error: caption::CaptionError) -> Error {
    Error::Msg(format!("{MODEL_ID}: {error}"))
}

fn aspect_ratio(width: u32, height: u32, clamp: bool) -> String {
    if clamp {
        if width > 6 * height {
            return "6:1".into();
        }
        if height > 6 * width {
            return "1:6".into();
        }
    }
    let (mut a, mut b) = (width, height);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let divisor = a.max(1);
    format!("{}:{}", width / divisor, height / divisor)
}
