//! Chat-template resolution for [`LlamaProvider`](super::LlamaProvider) (sc-27302): the sidecar
//! `chat_template.jinja`, the tokenizer config's embedded template, a GGUF's template, and the
//! Llama-3 fallback — plus what each template supports (thinking, tools) and whether a rendered
//! prompt opens a reasoning block.

use super::*;

/// Resolve the chat template and its advertised request controls + reply markers for a snapshot:
/// built-in typed formats (`Qwen4`, canonical `Gemma4`) first, else the sidecar `chat_template.jinja`
/// / embedded `tokenizer_config.json` / Llama-3 fallback via [`load_chat_template`].
pub(super) fn resolve_chat_template(
    dir: &Path,
    arch: Architecture,
    qwen4: Option<&Qwen4Moe>,
) -> ResolvedChatTemplate {
    if arch == Architecture::Glimmer {
        return ResolvedChatTemplate {
            template: Box::new(core_llm::glimmer::Chat::new()),
            supports_tools: true,
            supports_reasoning_effort: true,
            ..ResolvedChatTemplate::llama3_default()
        };
    }
    ResolvedChatTemplate::builtin(arch, qwen4).unwrap_or_else(|| load_chat_template(dir))
}

/// Use the model's own Jinja `chat_template` (sidecar `chat_template.jinja`, then
/// `tokenizer_config.json`) when present; otherwise fall back to the typed Llama-3 template.
pub(super) fn load_chat_template(dir: &Path) -> ResolvedChatTemplate {
    // The sidecar `chat_template.jinja` wins over the embedded key — see `sidecar_chat_template`.
    if let Some(t) = sidecar_chat_template(dir) {
        return ResolvedChatTemplate::from_jinja(t);
    }
    match JinjaChatTemplate::from_tokenizer_config_file(dir.join("tokenizer_config.json")) {
        Ok(t) => ResolvedChatTemplate::from_jinja(t),
        Err(_) => ResolvedChatTemplate::llama3_default(),
    }
}

/// The modern HF layout ships the chat template as a **separate `chat_template.jinja`** beside
/// `tokenizer_config.json` rather than inside it (transformers writes it that way for newer
/// releases — `google/gemma-4-12B-it` is one, and its `tokenizer_config.json` carries no
/// `chat_template` key at all).
///
/// Reading only the embedded key means such a snapshot silently falls back to the typed Llama-3
/// default: the prompt still renders, the model still generates, and every assertion about shapes
/// and lengths still passes — it just answers badly, because it is being addressed in a chat format
/// it was never trained on. Prefer the sidecar file, then the embedded key, then the default.
///
/// BOS/EOS still come from `tokenizer_config.json`; the sidecar carries only the template body.
pub(super) fn sidecar_chat_template(dir: &Path) -> Option<JinjaChatTemplate> {
    let source = crate::__model_input_reader!(
std::fs::read_to_string(dir.join("chat_template.jinja")),
"crates/llm/candle-llm/src/provider.rs::sidecar_chat_template::std::fs::read_to_string@189409",
ArtifactInput,
dir.join("chat_template.jinja"),
|__model_input_path| std::fs::read_to_string(__model_input_path)
)
    .ok()?;
    if source.trim().is_empty() {
        return None;
    }
    let (bos, eos) = tokenizer_special_tokens(dir);
    Some(JinjaChatTemplate::with_tokens(source, bos, eos))
}

/// `(bos_token, eos_token)` strings from `tokenizer_config.json`, empty when absent. Each may be a
/// bare string or an `AddedToken` object carrying `content`.
pub(super) fn tokenizer_special_tokens(dir: &Path) -> (String, String) {
    let Some(v) = read_json(dir, "tokenizer_config.json") else {
        return (String::new(), String::new());
    };
    let token = |key: &str| -> String {
        match v.get(key) {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Object(o)) => o
                .get("content")
                .and_then(|c| c.as_str())
                .unwrap_or_default()
                .to_string(),
            _ => String::new(),
        }
    };
    (token("bos_token"), token("eos_token"))
}

/// Pick a chat template for a GGUF load: a sibling `tokenizer_config.json` first, then the GGUF's
/// own embedded `chat_template` metadata, then the typed Llama-3 default.
pub(super) fn gguf_chat_template(dir: &Path, ck: &GgufCheckpoint) -> ResolvedChatTemplate {
    if let Ok(t) = JinjaChatTemplate::from_tokenizer_config_file(dir.join("tokenizer_config.json"))
    {
        return ResolvedChatTemplate::from_jinja(t);
    }
    if let Some(src) = &ck.chat_template {
        let bos = ck.bos_token.clone().unwrap_or_default();
        let eos = ck.eos_token.clone().unwrap_or_default();
        return ResolvedChatTemplate::from_jinja(JinjaChatTemplate::with_tokens(
            src.clone(),
            bos,
            eos,
        ));
    }
    ResolvedChatTemplate::llama3_default()
}

/// Whether a rendered prompt ends with an **unclosed** `<think>` block — i.e. the chat template
/// opened reasoning in the prompt (a Qwen3-style thinking/auto generation prompt) so the model
/// generates inside it. True iff the last `<think>` occurs after the last `</think>` (or there is no
/// close), so the segmenter is primed into the Thinking channel.
#[cfg(test)]
pub(super) fn prompt_opens_thinking(prompt: &str) -> bool {
    core_llm::prompt_opens_thinking_str(prompt, "<think>", "</think>")
}
