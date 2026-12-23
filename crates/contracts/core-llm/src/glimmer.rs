//! Muse Glimmer 1.5, shared by native engines. Only the pinned 30B checkpoints
//! are recognized. The architectural ceiling does not imply a device can host it.
//!
//! The Meta serving template is Apache-2.0, copyright Meta Platforms, Inc.
//! and affiliates. Sources and fixture generation are in crates/llm/testdata/glimmer.

mod chat;
mod config;
pub mod draft;
#[cfg(test)]
mod geometry_tests;
pub mod int4;
mod media;
pub mod q8;
pub mod qualification;
mod reply;
pub mod source;
mod stream;
#[cfg(test)]
mod tests;
pub use chat::{load_tokenizer, Chat, TEMPLATE_SHA256, TOKENIZER_CONFIG_SHA256, TOKENIZER_SHA256};
pub use config::*;
pub use media::*;
pub use reply::*;
pub use stream::*;

use crate::{
    ConstraintKind, ModelSamplingDefaults, ReasoningEffort, Sampling, TextLlmCapabilities,
};

pub const DEFAULT_REASONING_EFFORT: ReasoningEffort = ReasoningEffort::XHigh;
pub const IMAGE_TOKEN_ID: u32 = 200092;
pub const VIDEO_TOKEN_ID: u32 = 200091;
pub const EOM: u32 = 200007;
pub const EOT: u32 = 200008;
pub const START: u32 = 200022;
pub const MESSAGE: u32 = 200023;
pub const EOS_IDS: [u32; 2] = [200001, EOT];

/// Intrinsic model controls. Backends separately admit the expanded prompt,
/// generated positions, KV cache and temporary buffers against device limits.
pub fn capabilities() -> TextLlmCapabilities {
    let sampling = Sampling {
        temperature: 1.,
        top_p: 0.95,
        top_k: 64,
        ..Sampling::default()
    };
    TextLlmCapabilities {
        max_context_tokens: MAX_POSITION_EMBEDDINGS,
        max_new_tokens: MAX_POSITION_EMBEDDINGS as u32,
        supports_system_prompt: true,
        supports_developer: true,
        supports_commentary: true,
        supports_vision: true,
        supports_video: true,
        always_on_reasoning: true,
        supports_reasoning_effort: true,
        reasoning_efforts: vec![
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
            ReasoningEffort::XHigh,
        ],
        supports_tools: true,
        supported_constraints: vec![ConstraintKind::Json, ConstraintKind::JsonSchema],
        model_sampling_defaults: Some(ModelSamplingDefaults {
            thinking: sampling,
            non_thinking: sampling,
        }),
        ..Default::default()
    }
}
