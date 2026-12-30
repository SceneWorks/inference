//! Shared contract for the pinned Mistral Nano preview.
//!
//! The publisher ships `params.json`, a Tekken vocabulary and consolidated
//! safetensors. Verify the package before constructing either native provider.
//! Both providers use the same renderer and account for expanded image tokens.

pub mod chat;
pub mod config;
pub mod generation;
pub mod memory;
pub mod native;
pub mod reply;
pub mod snapshot;
pub mod tokenizer;
pub mod vision;

pub use config::*;
pub use tokenizer::Tekken;

/// Render and rollout receipts must also bind the exact tokenizer digest.
pub const RENDERER_ID: &str = "nemochonk_tekken_v15";
pub const MODEL_TYPE: &str = "nemochonk_nano";
pub const BUILD_DTYPE: &str = "mxfp4_mxfp8";

/// Model positions include the rendered conversation, not only user text.
/// Test against the remaining capacity to avoid overflow on hostile requests.
pub fn check_positions(offset: usize, count: usize) -> crate::Result<()> {
    if offset >= MAX_POSITION_EMBEDDINGS || count > MAX_POSITION_EMBEDDINGS - offset {
        return Err(crate::Error::InvalidRequest(format!(
            "NemoChonk positions {offset}+{count} exceed {MAX_POSITION_EMBEDDINGS}"
        )));
    }
    Ok(())
}

/// Intrinsic limits only. Resident bytes, cache layout, speculative state
/// and workspaces belong to the provider's measured admission decision.
pub fn capabilities() -> crate::TextLlmCapabilities {
    use crate::{ConstraintKind, ModelSamplingDefaults, ReasoningEffort, Sampling};
    let sampling = Sampling {
        temperature: 1.0,
        top_p: 1.0,
        ..Sampling::default()
    };
    crate::TextLlmCapabilities {
        max_context_tokens: MAX_POSITION_EMBEDDINGS,
        max_new_tokens: MAX_POSITION_EMBEDDINGS as u32,
        supports_system_prompt: true,
        supports_developer: true,
        supports_vision: true,
        always_on_reasoning: true,
        supports_reasoning_effort: true,
        reasoning_efforts: vec![
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::XHigh,
        ],
        supports_tools: true,
        supports_preserve_thinking: true,
        supported_constraints: vec![ConstraintKind::Json, ConstraintKind::JsonSchema],
        model_sampling_defaults: Some(ModelSamplingDefaults {
            thinking: sampling,
            non_thinking: sampling,
        }),
        ..Default::default()
    }
}

/// Render first so the allocator sees exactly the input the decoder will consume.
pub fn prepare(
    tokenizer: &Tekken,
    request: &crate::TextLlmRequest,
    capabilities: &crate::TextLlmCapabilities,
) -> crate::Result<chat::Prompt> {
    prepare_with_call_ids(tokenizer, request, capabilities, None)
}

/// Preserve external tool IDs through the authorization layer. The model
/// receives tool results in declaration order, including any embedded images.
pub fn prepare_with_call_ids(
    tokenizer: &Tekken,
    request: &crate::TextLlmRequest,
    capabilities: &crate::TextLlmCapabilities,
    ids: Option<(&[&str], &[&str])>,
) -> crate::Result<chat::Prompt> {
    capabilities.validate_request(MODEL_TYPE, request)?;
    let prompt = match ids {
        Some((calls, results)) => chat::render_with_call_ids(tokenizer, request, calls, results)?,
        None => chat::render(tokenizer, request)?,
    };
    check_positions(prompt.ids.len(), request.max_new_tokens as usize)?;
    image_inputs(&prompt, &request.messages)?;
    Ok(prompt)
}

/// A tokenizer image row and the exact RGB buffer that supplied it. A draw
/// receipt must bind the pixels as well as the marker IDs: equal-size images
/// have identical IDs and cannot share an encoded prefix on that basis.
pub struct ImageInput<'a> {
    pub span: std::ops::Range<usize>,
    pub image: &'a crate::ImageRef,
    pub geometry: vision::ImageGeometry,
}

impl ImageInput<'_> {
    pub fn prepare(&self) -> crate::Result<vision::PreparedImage> {
        vision::prepare_image(
            &self.image.pixels,
            self.image.width as usize,
            self.image.height as usize,
        )
        .map_err(|e| crate::Error::InvalidRequest(e.to_string()))
    }
}

/// Bind the exact expanded image spans to input data before entering the
/// device. Row terminators are regular text embeddings and must be retained.
pub fn image_inputs<'a>(
    prompt: &chat::Prompt,
    messages: &'a [crate::Message],
) -> crate::Result<Vec<ImageInput<'a>>> {
    let invalid = || crate::Error::InvalidRequest("invalid Nano image binding".into());
    let mut sources: Vec<_> = messages
        .iter()
        .flat_map(|turn| &turn.content)
        .filter_map(|c| match c {
            crate::Content::Image(image) => Some(Some(image)),
            _ => None,
        })
        .collect();
    if sources.len() != prompt.images.len() {
        return Err(invalid());
    }
    let mut inputs = Vec::with_capacity(prompt.images.len());
    let mut offset = 0;
    for span in &prompt.images {
        let image = sources
            .get_mut(span.source_index)
            .and_then(Option::take)
            .ok_or_else(invalid)?;
        let geometry =
            vision::validate_image(&image.pixels, image.width as usize, image.height as usize)
                .map_err(|e| crate::Error::InvalidRequest(e.to_string()))?;
        let range = span.start..span.end;
        if span.start < offset
            || prompt.ids.get(range.clone()) != Some(geometry.token_ids().as_slice())
            || prompt.ids[offset..span.start].contains(&vision::IMAGE_TOKEN_ID)
        {
            return Err(invalid());
        }
        inputs.push(ImageInput {
            span: range,
            image,
            geometry,
        });
        offset = span.end;
    }
    if prompt.ids[offset..].contains(&vision::IMAGE_TOKEN_ID) {
        return Err(invalid());
    }
    Ok(inputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_charges_the_whole_expanded_prompt() {
        use crate::{Content, ImageRef, Message, TextLlmRequest};
        let tokenizer = tokenizer::byte_tokenizer();
        let mut turn = Message::user("read");
        turn.content
            .push(Content::Image(ImageRef::new(29, 1, vec![0; 87]).unwrap()));
        let mut request = TextLlmRequest::new(vec![turn], 1);
        let caps = capabilities();
        let prompt = prepare(&tokenizer, &request, &caps).unwrap();
        assert_eq!(prompt.images.len(), 1);
        assert_eq!(prompt.images[0].end - prompt.images[0].start, 3);
        request.max_new_tokens = (caps.max_context_tokens - prompt.ids.len()) as u32;
        assert_eq!(prepare(&tokenizer, &request, &caps).unwrap(), prompt);
        request.max_new_tokens += 1;
        assert!(matches!(
            prepare(&tokenizer, &request, &caps),
            Err(crate::Error::InvalidRequest(_))
        ));
        request.max_new_tokens = 1;
        request.reasoning_effort = Some(crate::ReasoningEffort::Medium);
        assert!(prepare(&tokenizer, &request, &caps).is_err());
    }

    #[test]
    fn tool_images_follow_rendered_call_order() {
        use crate::{Content, ImageRef, Message, Role};
        let mut turn = Message::text(Role::Tool, "result");
        for color in [17, 89] {
            turn.content
                .push(Content::Image(ImageRef::new(1, 1, vec![color; 3]).unwrap()));
        }
        let ids = vision::geometry(1, 1).unwrap().token_ids();
        let n = ids.len();
        let mut prompt = chat::Prompt {
            ids: ids.repeat(2),
            images: vec![
                chat::ImageSpan {
                    start: 0,
                    end: n,
                    source_index: 1,
                },
                chat::ImageSpan {
                    start: n,
                    end: n * 2,
                    source_index: 0,
                },
            ],
        };
        let messages = [turn];
        let bound = image_inputs(&prompt, &messages).unwrap();
        assert_eq!(bound[0].image.pixels[0], 89);
        assert_eq!(bound[1].image.pixels[0], 17);
        prompt.images[0].source_index = 0;
        assert!(image_inputs(&prompt, &messages).is_err());
        prompt.images[0].source_index = 1;
        prompt.images[1].start = n - 1;
        assert!(image_inputs(&prompt, &messages).is_err());
        prompt.images[1].start = n;
        prompt.ids.pop();
        assert!(image_inputs(&prompt, &messages).is_err());
    }

    #[test]
    fn context_checks_count_expanded_prompt_and_generation_together() {
        assert!(check_positions(0, MAX_POSITION_EMBEDDINGS).is_ok());
        assert!(check_positions(MAX_POSITION_EMBEDDINGS - 1, 1).is_ok());
        assert!(check_positions(MAX_POSITION_EMBEDDINGS - 1, 2).is_err());
        assert!(check_positions(MAX_POSITION_EMBEDDINGS, 0).is_err());
        assert!(check_positions(usize::MAX, 1).is_err());
        assert!(check_positions(1, usize::MAX).is_err());
    }
}
