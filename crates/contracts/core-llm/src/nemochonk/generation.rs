//! Sampling and streaming shared by the native Nano providers.
use crate::{CancelFlag, Result, TextLlmRequest};
use super::chat::Prompt;

pub trait Session {
    fn prefill(&mut self, prompt: &Prompt, request: &TextLlmRequest) -> Result<Vec<f32>>;
    fn advance(&mut self, id: u32, cancel: &CancelFlag) -> Result<Vec<f32>>;
}
