//! Structured assistant output. Only Tekken control IDs change channels.
//! Never scan decoded user text for a tool marker or execute a partial group.

use crate::{Result, ToolCall, ToolSpec};

use super::tokenizer::Tekken;
mod stream;
pub use stream::Stream;

#[derive(Debug, Default, PartialEq)]
pub struct Reply {
    pub text: String,
    pub thinking: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    /// Local transport IDs parallel to tool_calls. V15 emits no wire IDs.
    pub call_ids: Vec<String>,
}

/// Parse a complete sample, including its terminating token for tool calls.
/// Text-only samples may also end at a caller's length or stop boundary.
pub fn parse(tokenizer: &Tekken, ids: &[u32], tools: &[ToolSpec]) -> Result<Reply> {
    let mut stream = Stream::new(tokenizer, tools);
    for &id in ids {
        stream.push(id)?;
    }
    stream.finish()
}

#[cfg(test)]
mod tests;
