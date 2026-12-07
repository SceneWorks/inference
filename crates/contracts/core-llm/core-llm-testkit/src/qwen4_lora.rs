//! Real-weight Qwen 4 LoRA qualification shared by the dedicated native runner examples.

use crate::conversations::{request, user_message, SequenceRun};
use core_llm::{
    Error, FinishReason, LlmAdapterSpec, LoadSpec, Message, PrefixCheckpointPolicy,
    PrefixDocumentSpan, Sampling, Speculative, SpeculativeProposer, StreamEvent, TextLlm,
    TextLlmRequest, ThinkingMode, AVAILABLE_MEMORY_OVERRIDE,
};
use serde_json::{json, Value};
use std::ffi::OsString;
use std::path::Path;

const PROBE: &str =
    "Write a numbered list of the first ten months of the calendar, one month per line.";
const DOCUMENT: &str = "The blue lighthouse keeps a spare lens and a red notebook in its locked cabinet. The museum records the visit on Tuesday.";

fn plain(prompt: &str) -> TextLlmRequest {
    TextLlmRequest {
        messages: vec![Message::user(prompt)],
        sampling: Sampling::greedy(),
        max_new_tokens: 32,
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        seed: Some(0),
        ..Default::default()
    }
}

/// Load the exact adapter checked by the workflow's fixture manifest.
pub fn adapted_spec(snapshot: &str, adapter: &str, digest: &str) -> LoadSpec {
    LoadSpec::dense(snapshot).with_adapter_spec(
        LlmAdapterSpec::from_source(adapter)
            .with_expected_base_model("Qwen/Qwen4-35B-A3B")
            .with_expected_digest(digest),
    )
}

struct AdmissionOverride(Option<OsString>);

impl AdmissionOverride {
    fn remember() -> Self {
        Self(std::env::var_os(AVAILABLE_MEMORY_OVERRIDE))
    }

    fn restore(&self) {
        if let Some(value) = &self.0 {
            std::env::set_var(AVAILABLE_MEMORY_OVERRIDE, value);
        } else {
            std::env::remove_var(AVAILABLE_MEMORY_OVERRIDE);
        }
    }
}

impl Drop for AdmissionOverride {
    fn drop(&mut self) {
        self.restore();
    }
}

/// Limit just the load. Restore the separately guarded request budget before any forward.
pub fn load_with_budget<T, E>(
    budget: Option<u64>,
    load: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    if let Some(bytes) = budget {
        let _restore = AdmissionOverride::remember();
        std::env::set_var(AVAILABLE_MEMORY_OVERRIDE, bytes.to_string());
        load()
    } else {
        load()
    }
}

pub fn optimized_load_budget(full: u64, physical: Option<u64>) -> Result<u64, String> {
    let threshold = full
        .checked_sub(1)
        .filter(|value| *value > 0)
        .ok_or("missing full native load estimate")?;
    Ok(physical.map_or(threshold, |available| threshold.min(available)))
}

fn decode(
    provider: &dyn TextLlm,
    request: &TextLlmRequest,
    digest: Option<&str>,
) -> Result<(Vec<u32>, core_llm::DecodeReport), String> {
    let mut tokens = Vec::new();
    let done = provider
        .generate_with_execution_report(request, &mut |event| {
            if let StreamEvent::Token { id, .. } = event {
                tokens.push(id);
            }
        })
        .map_err(|e| e.to_string())?;
    let execution = done
        .execution
        .resolved()
        .ok_or("missing resolved execution")?;
    if execution.adapter_digest.as_deref() != digest || tokens.is_empty() {
        return Err(format!(
            "unexpected adapter digest {:?} or empty generated tokens",
            execution.adapter_digest
        ));
    }
    let report = done.output.decode.ok_or("missing decode report")?;
    Ok((tokens, report))
}

fn recovery(
    provider: &dyn TextLlm,
    request: &TextLlmRequest,
    expected: &[u32],
    digest: &str,
) -> Result<Value, String> {
    {
        let _restore = AdmissionOverride::remember();
        std::env::set_var(AVAILABLE_MEMORY_OVERRIDE, "1");
        let refuse = TextLlmRequest {
            max_new_tokens: 65_536,
            ..request.clone()
        };
        let result = provider.complete(&refuse);
        if !matches!(result, Err(Error::RequestResourceExhausted(_))) {
            return Err(format!(
                "expected typed request memory refusal, got {result:?}"
            ));
        }
    }
    if decode(provider, request, Some(digest))?.0 != expected {
        return Err("adapted output changed after memory refusal".into());
    }

    // Cloning a request clones its cancel flag, so use a fresh flag for each attempt.
    let cancelled = TextLlmRequest {
        cancel: core_llm::CancelFlag::new(),
        ..request.clone()
    };
    cancelled.cancel.cancel();
    if !matches!(provider.complete(&cancelled), Err(Error::Canceled)) {
        return Err("pre-cancelled request did not return Canceled".into());
    }
    let mid_stream = TextLlmRequest {
        cancel: core_llm::CancelFlag::new(),
        ..request.clone()
    };
    let mut partial = Vec::new();
    let output = provider
        .generate(&mid_stream, &mut |event| {
            if let StreamEvent::Token { id, .. } = event {
                partial.push(id);
                mid_stream.cancel.cancel();
            }
        })
        .map_err(|e| e.to_string())?;
    // The streaming contract allows at most two tokens after the cancellation callback.
    if partial.is_empty()
        || partial.len() > 3
        || partial.len() >= expected.len()
        || !expected.starts_with(&partial)
        || output.finish_reason != Some(FinishReason::Cancelled)
    {
        return Err(format!(
            "expected a short, proper cancelled prefix, got {partial:?} and {:?}",
            output.finish_reason
        ));
    }
    if decode(provider, request, Some(digest))?.0 != expected {
        return Err("adapted output changed after cancellation".into());
    }
    Ok(json!({
        "request_refusal": "RequestResourceExhausted",
        "after_refusal": expected,
        "pre_cancel": "Canceled",
        "mid_stream_finish": "Cancelled",
        "partial_tokens": partial,
        "after_cancellation": expected,
    }))
}

fn cache_and_draft(
    provider: &dyn TextLlm,
    request: &TextLlmRequest,
    original: &[u32],
    digest: &str,
) -> Result<Value, String> {
    provider.clear_prefix_cache();
    let document = DOCUMENT.repeat(20);
    let cache_request = |question: &str| TextLlmRequest {
        messages: vec![
            Message::user(document.clone()),
            Message::assistant("I have noted the lighthouse record."),
            Message::user(question),
        ],
        prefix_checkpoints: Some(PrefixCheckpointPolicy::with_document(
            PrefixDocumentSpan::Messages { count: 1 },
        )),
        ..plain(PROBE)
    };
    let prime = cache_request("What object is in the cabinet?");
    let next = cache_request("On which day did the museum record the visit?");
    let (_, cold_prime) = decode(provider, &prime, Some(digest))?;
    let (warm, hit) = decode(provider, &next, Some(digest))?;
    provider.clear_prefix_cache();
    let (cold, miss) = decode(provider, &next, Some(digest))?;
    if cold_prime.prefix_hit_tokens != 0
        || hit.prefix_hit_tokens == 0
        || miss.prefix_hit_tokens != 0
        || warm != cold
    {
        return Err(format!(
            "adapted prefix proof failed: prime {}, reuse {}, cold {}, same output {}",
            cold_prime.prefix_hit_tokens,
            hit.prefix_hit_tokens,
            miss.prefix_hit_tokens,
            warm == cold,
        ));
    }

    provider.clear_prefix_cache();
    let draft_request = TextLlmRequest {
        speculative: Some(Speculative::proposer(SpeculativeProposer::Mtp, 2)),
        ..request.clone()
    };
    let (draft, report) = decode(provider, &draft_request, Some(digest))?;
    if draft != original || report.proposer.label() != "mtp" || report.proposed_tokens == 0 {
        return Err(format!(
            "adapted MTP proof failed: proposer {}, proposals {}, same output {}",
            report.proposer.label(),
            report.proposed_tokens,
            draft == original
        ));
    }
    Ok(json!({
        "prefix": {
            "cold_hit_tokens": miss.prefix_hit_tokens,
            "warm_hit_tokens": hit.prefix_hit_tokens,
            "cold_tokens": cold,
            "warm_tokens": warm,
        },
        "mtp": {
            "proposer": report.proposer.label(),
            "proposed_tokens": report.proposed_tokens,
            "accepted_tokens": report.accepted_tokens,
            "tokens": draft,
        },
    }))
}

fn batch(
    provider: &dyn TextLlm,
    adapted_request: &TextLlmRequest,
    expected: &[u32],
    digest: &str,
) -> Result<Value, String> {
    let other = plain("Write a numbered list of the first ten letters of the alphabet.");
    let (other_expected, _) = decode(provider, &other, Some(digest))?;
    provider.clear_prefix_cache();
    let requests = [adapted_request.clone(), other];
    let mut streams = [Vec::new(), Vec::new()];
    let completed =
        provider.generate_batch_with_execution_report(&requests, &mut |index, event| {
            if let StreamEvent::Token { id, .. } = event {
                streams[index].push(id);
            }
        });
    if completed.len() != 2
        || !completed.iter().all(|result| {
            result
                .as_ref()
                .ok()
                .and_then(|done| done.execution.resolved())
                .and_then(|execution| execution.adapter_digest.as_deref())
                == Some(digest)
        })
        || streams[0] != expected
        || streams[1] != other_expected
    {
        return Err(
            "adapted batch output or execution identity differs from individual requests".into(),
        );
    }
    Ok(json!({"expected": [expected, &other_expected], "tokens": streams}))
}

fn logits(run: SequenceRun<'_>, scenario: &Path) -> Result<Value, String> {
    let document: Value =
        serde_json::from_slice(&std::fs::read(scenario).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let probe = &document["logits"];
    let mut request = request(probe)?;
    request.messages.push(user_message(&probe["turns"][0])?);
    // The final prompt position gives one complete logit vector over the same token sequence.
    let mut row = Vec::new();
    let trace = run(&request, &[], &mut |values| {
        row.clear();
        row.extend_from_slice(values);
    })?;
    if trace.ids.is_empty() || row.is_empty() || row.iter().any(|value| !value.is_finite()) {
        return Err("missing or nonfinite logits".into());
    }
    Ok(json!({ "ids": trace.ids, "positions": trace.positions, "logits": row }))
}

fn unload<P: TextLlm>(provider: P, cleanup: &impl Fn()) -> Result<(), String> {
    provider
        .synchronize_before_release()
        .map_err(|e| e.to_string())?;
    drop(provider);
    cleanup();
    Ok(())
}

/// Run base, adapted, and reloaded base in one process, releasing each before the next load.
/// The adapted loader runs the measured conversation scenario before the deterministic probes.
pub struct Qualification<'a> {
    pub plain_spec: &'a LoadSpec,
    pub adapted_spec: &'a LoadSpec,
    pub digest: &'a str,
    pub scenario: &'a Path,
}

pub fn qualify<P: TextLlm>(
    qualification: Qualification<'_>,
    load_base: impl FnOnce(&LoadSpec) -> Result<P, String>,
    load_adapted: impl FnOnce(&LoadSpec) -> Result<P, String>,
    reload_base: impl FnOnce(&LoadSpec) -> Result<P, String>,
    sequence: impl Fn(
        &P,
        &TextLlmRequest,
        &[u32],
        &mut dyn FnMut(&[f32]),
    ) -> Result<crate::SequenceTrace, String>,
    cleanup: impl Fn(),
) -> Result<Value, String> {
    let Qualification {
        plain_spec,
        adapted_spec,
        digest,
        scenario,
    } = qualification;
    let operational_budget = AdmissionOverride::remember();
    let request = plain(PROBE);
    let base = load_base(plain_spec)?;
    operational_budget.restore();
    base.clear_prefix_cache();
    let (base_tokens, base_report) = decode(&base, &request, None)?;
    let base_logits = logits(&|req, ids, row| sequence(&base, req, ids, row), scenario)?;
    unload(base, &cleanup)?;

    let adapted = load_adapted(adapted_spec)?;
    operational_budget.restore();
    let loaded_digest = adapted
        .adapter_identity()
        .map(|a| a.adapter_digest.as_str());
    if loaded_digest != Some(digest) {
        return Err(format!(
            "adapted load reported {loaded_digest:?}, expected {digest}"
        ));
    }
    adapted.clear_prefix_cache();
    let (adapted_tokens, adapted_report) = decode(&adapted, &request, Some(digest))?;
    let adapted_logits = logits(&|req, ids, row| sequence(&adapted, req, ids, row), scenario)?;
    let cache = cache_and_draft(&adapted, &request, &adapted_tokens, digest)?;
    let batch = batch(&adapted, &request, &adapted_tokens, digest)?;
    let recovery = recovery(&adapted, &request, &adapted_tokens, digest)?;
    unload(adapted, &cleanup)?;

    let reloaded = reload_base(plain_spec)?;
    let (reloaded_tokens, reloaded_report) = decode(&reloaded, &request, None)?;
    if reloaded_tokens != base_tokens
        || [base_report, adapted_report, reloaded_report]
            .iter()
            .any(|report| report.prefix_hit_tokens != 0)
    {
        return Err(
            "base/adapted/reloaded identity cold prefix miss or unchanged base proof failed".into(),
        );
    }
    let reloaded_logits = logits(
        &|req, ids, row| sequence(&reloaded, req, ids, row),
        scenario,
    )?;
    unload(reloaded, &cleanup)?;

    Ok(json!({
        "adapter_digest": digest,
        "base": base_logits,
        "adapted": adapted_logits,
        "reloaded_base": reloaded_logits,
        "base_tokens": base_tokens,
        "adapted_tokens": adapted_tokens,
        "reloaded_base_tokens": reloaded_tokens,
        "cold_decode_prefix_hits": [0, 0, 0],
        "cache_and_draft": cache,
        "batch": batch,
        "recovery": recovery,
    }))
}

/// Measure the lowest-memory native endpoint in the same scope and scenario as the
/// full-capability endpoint. The normal loader decides whether the MTP head fits.
pub fn measure_optimized<P: TextLlm>(
    mut base: LoadSpec,
    mut adapted: LoadSpec,
    load_and_run: impl Fn(&LoadSpec, bool) -> Result<P, String>,
    cleanup: impl Fn(),
) -> Result<(), String> {
    let budget = AdmissionOverride::remember();
    base.prefix_cache_bytes = Some(0);
    adapted.prefix_cache_bytes = Some(0);
    for (spec, is_adapted) in [(&base, false), (&adapted, true)] {
        budget.restore();
        let provider = load_and_run(spec, is_adapted)?;
        let expected = spec
            .adapter
            .as_ref()
            .and_then(|adapter| adapter.expected_digest.as_deref());
        if provider
            .adapter_identity()
            .map(|adapter| adapter.adapter_digest.as_str())
            != expected
        {
            return Err("memory anchor loaded a different adapter identity".into());
        }
        unload(provider, &cleanup)?;
    }
    Ok(())
}
