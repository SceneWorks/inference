//! Exact endpoint options and settled-state observations for the manual Glimmer memory campaign.
use core_llm::adapter::glimmer::{Base, Variant};
use core_llm::glimmer::{
    int4::Execution,
    source::{Kv, Mode, Package},
};
use core_llm::{
    DecodeBackend, LayerResidency, LlmAdapterSpec, LoadReport, LoadSpec, OffloadPolicy,
    StreamObservation,
};
use serde_json::{json, Value};
use std::path::Path;

pub const DRAFT_DEPTH: u32 = 8;

pub struct Anchor {
    pub spec: LoadSpec,
    pub mode: Mode,
    build: Variant,
    endpoint: String,
    repository: String,
    revision: String,
    config_sha256: String,
    adapter_digest: Option<String>,
}

fn string<'a>(value: &'a Value, name: &str) -> Result<&'a str, String> {
    value[name]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("missing {name}"))
}

fn optional(value: &Value, name: &str) -> Result<Option<String>, String> {
    if value[name].is_null() {
        Ok(None)
    } else {
        string(value, name).map(|s| Some(s.to_owned()))
    }
}

fn build_label(build: Variant) -> &'static str {
    match build {
        Variant::Bf16 => "bf16",
        Variant::MlxQ8 => "mlx_q8",
        Variant::CandleQ8 => "candle_q8",
        Variant::Int4 => "int4",
        Variant::Nvfp4 => "nvfp4",
    }
}

fn endpoint_mode(build: Variant, optimized: bool) -> Mode {
    match build {
        Variant::Bf16 => Mode::Bf16,
        Variant::MlxQ8 => Mode::MlxQ8,
        Variant::CandleQ8 => Mode::CandleQ8W8A16,
        Variant::Int4 if optimized => Mode::Int4 {
            activation: Execution::W4A8,
            kv: Kv::Int4,
        },
        Variant::Int4 => Mode::Int4 {
            activation: Execution::W4A16,
            kv: Kv::Bf16,
        },
        Variant::Nvfp4 if optimized => Mode::Nvfp4 { kv: Kv::Nvfp4 },
        Variant::Nvfp4 => Mode::Nvfp4 { kv: Kv::Bf16 },
    }
}

fn mode_label(mode: Mode) -> &'static str {
    match mode {
        Mode::Bf16 | Mode::MlxQ8 => "native-bf16kv",
        Mode::CandleQ8W8A16 => "w8a16-bf16kv",
        Mode::Int4 {
            activation: Execution::W4A8,
            kv: Kv::Int4,
        } => "w4a8-q4kv",
        Mode::Int4 {
            activation: Execution::W4A8,
            kv: Kv::Bf16,
        } => "w4a8-bf16kv",
        Mode::Int4 {
            activation: Execution::W4A16,
            kv: Kv::Int4,
        } => "w4a16-q4kv",
        Mode::Int4 {
            activation: Execution::W4A16,
            kv: Kv::Bf16,
        } => "w4a16-bf16kv",
        Mode::Nvfp4 { kv: Kv::Bf16 } => "mixed-bf16kv",
        Mode::Nvfp4 { kv: Kv::Nvfp4 } => "mixed-nvfp4kv",
        _ => "unsupported",
    }
}

fn residency_label(value: OffloadPolicy) -> &'static str {
    if value.is_sequential() {
        "sequential"
    } else {
        "resident"
    }
}

pub fn require_terminal_dispatch() -> Result<(), String> {
    for (key, expected) in [
        ("GITHUB_ACTIONS", "true"),
        ("GITHUB_EVENT_NAME", "workflow_dispatch"),
        ("GLIMMER_MEMORY_TERMINAL", "1"),
    ] {
        if std::env::var(key).as_deref() != Ok(expected) {
            return Err(
                "Glimmer memory capture requires the explicit terminal Actions dispatch".into(),
            );
        }
    }
    Ok(())
}

impl Anchor {
    pub fn read(path: &Path, backend: DecodeBackend) -> Result<Self, String> {
        let request: Value =
            serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let endpoint = string(&request, "endpoint")?.to_owned();
        let optimized = match endpoint.as_str() {
            "resident" => false,
            "optimized" => true,
            _ => return Err("unknown Glimmer memory endpoint".into()),
        };
        let snapshot = string(&request, "snapshot")?;
        let config_path = Path::new(snapshot).join("config.json");
        let config: Value =
            serde_json::from_slice(&std::fs::read(config_path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let package = Package::parse(&config).map_err(|e| e.to_string())?;
        let build = package.variant();
        let mode = endpoint_mode(build, optimized);
        package
            .select(backend, Some(mode))
            .map_err(|e| e.to_string())?;
        if request["build"] != build_label(build) || request["mode"] != mode_label(mode) {
            return Err(
                "Glimmer source build or endpoint execution mode differs from request".into(),
            );
        }
        let policy = if optimized {
            OffloadPolicy::Sequential
        } else {
            OffloadPolicy::Resident
        };
        let mut spec = LoadSpec::dense(snapshot);
        spec.layer_residency = policy;
        spec.offload_policy = policy;
        // Glimmer CUDA graph retention is unqualified; no graph capture in either fit.
        spec.cuda_graphs = Some(false);
        spec.prefix_cache_bytes = Some(if optimized { 0 } else { 1 << 30 });
        spec.block_draft_source = optional(&request, "draft_path")?;
        let adapter_digest = optional(&request, "adapter_digest")?;
        match (
            optional(&request, "adapter_path")?,
            adapter_digest.as_deref(),
        ) {
            (None, None) => {}
            (Some(path), Some(digest)) => {
                spec.adapter = Some(LlmAdapterSpec::from_source(path).with_expected_digest(digest))
            }
            _ => return Err("missing adapter path or exact digest".into()),
        }
        Ok(Self {
            spec,
            mode,
            build,
            endpoint,
            repository: string(&request, "repository")?.to_owned(),
            revision: string(&request, "revision")?.to_owned(),
            config_sha256: string(&request, "config_sha256")?.to_owned(),
            adapter_digest,
        })
    }

    pub fn proposer_depth(
        &self,
        capabilities: &core_llm::TextLlmCapabilities,
    ) -> Result<Option<u32>, String> {
        let actual = capabilities
            .proposer(core_llm::SpeculativeProposer::BlockDraft)
            .map(|p| p.max_depth);
        match (self.spec.block_draft_source.is_some(), actual) {
            (true, Some(maximum)) if maximum >= DRAFT_DEPTH => Ok(Some(maximum)),
            (false, None) => Ok(None),
            _ => {
                Err("Glimmer anchor's actual advertised draft depth differs from weight set".into())
            }
        }
    }

    pub fn settled(
        &self,
        base: Option<&Base>,
        mode: Option<Mode>,
        residency: Option<(LayerResidency, OffloadPolicy)>,
        report: Option<LoadReport>,
    ) -> Result<Value, String> {
        let base = base.ok_or("missing sealed Glimmer target")?;
        let report = report.ok_or("missing load report")?;
        let (layer, component) = residency.ok_or("missing settled Glimmer residency")?;
        if base.variant() != self.build
            || base.repository() != self.repository
            || base.revision() != self.revision
            || base.config_sha256() != self.config_sha256
            || mode != Some(self.mode)
            || layer != self.spec.layer_residency
            || component != self.spec.offload_policy
            || report.prefix_cache_bytes != self.spec.prefix_cache_bytes
            || report.cuda_graphs == Some(true)
            || report.requested.is_some()
        {
            return Err(
                "settled Glimmer source, mode, residency or cache differs from endpoint".into(),
            );
        }
        if report.adapter.as_ref().map(|a| a.adapter_digest.as_str())
            != self.adapter_digest.as_deref()
        {
            return Err("settled Glimmer adapter differs from endpoint".into());
        }
        // Only the named dedicated block-draft report attests this weight set.
        if report.draft.is_some() {
            return Err("generic draft was attached instead of the dedicated block draft".into());
        }
        let draft = report.block_draft.as_ref();
        match (&self.spec.block_draft_source, draft) {
            (None, None) => {}
            (Some(path), Some(draft)) if draft.is_resident() && &draft.source == path => {}
            _ => return Err("settled Glimmer draft differs from endpoint".into()),
        }
        Ok(
            json!({"build": build_label(base.variant()), "repository": base.repository(), "revision": base.revision(), "config_sha256": base.config_sha256(), "mode": mode_label(self.mode), "endpoint": self.endpoint, "layer_residency": residency_label(layer), "offload_policy": residency_label(component), "adapter": report.adapter, "draft_source": draft.map(|d| &d.source), "block_draft": draft.map(|d| json!({"source": d.source, "refusal": d.refusal})), "prefix_cache_bytes": report.prefix_cache_bytes, "cuda_graphs": report.cuda_graphs}),
        )
    }

    pub fn committed(
        &self,
        stream: Option<&StreamObservation>,
        vision_resident: Option<bool>,
        prefix_bytes: u64,
    ) -> Result<Value, String> {
        if self.spec.layer_residency.is_sequential() {
            let observed = stream.ok_or("missing sequential Glimmer stream observation")?;
            if observed.layers_materialized() == 0
                || observed.layers_materialized() != observed.view_drains()
                || observed.passes().checked_mul(core_llm::glimmer::NUM_LAYERS)
                    != Some(observed.layers_materialized())
                || observed.layers_in_last_pass() != core_llm::glimmer::NUM_LAYERS
                || vision_resident != Some(false)
                || prefix_bytes != 0
            {
                return Err(
                    "optimized Glimmer did not stream all layers and release vision/prefix storage"
                        .into(),
                );
            }
        } else if stream.is_some() || vision_resident != Some(true) {
            return Err(
                "resident Glimmer used staged layers or did not retain the used vision tower"
                    .into(),
            );
        }
        Ok(
            json!({"vision_resident": vision_resident, "prefix_cache_resident_bytes": prefix_bytes, "stream": stream.map(|s| json!({"layers_materialized": s.layers_materialized(), "view_drains": s.view_drains(), "completed_passes": s.passes(), "layers_in_last_pass": s.layers_in_last_pass()}))}),
        )
    }
}

/// Every reply names its speculative selection, explicit ones included. Only a selection that
/// `auto` made, or that moved during the reply, differs from the request's fixed setting.
fn adapted(report: &core_llm::AdaptiveSpeculativeReport) -> bool {
    report.adaptive
        || report.depth_changes != 0
        || report.proposer_switches != 0
        || report.lookup_cascade_steps != 0
        || (report.initial_proposer, report.initial_depth)
            != (report.final_proposer, report.final_depth)
}

/// Preserve the existing conversation receipt schema. The explicit terminal
/// anchor alone requires the settled speculative depth and dedicated draft path.
impl core_llm_testkit::conversations::ConversationRequestGuard for &Anchor {
    fn run<T>(
        &mut self,
        request: &core_llm::TextLlmRequest,
        observe: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let expected = if self.spec.block_draft_source.is_some() {
            core_llm::Speculative::proposer(core_llm::SpeculativeProposer::BlockDraft, DRAFT_DEPTH)
        } else {
            core_llm::Speculative::Off
        };
        if request.speculative != Some(expected)
            || request.speculative_verify != core_llm::SpeculativeVerify::Linear
        {
            return Err("Glimmer anchor must use the explicit fixed speculative setting".into());
        }
        observe()
    }

    fn record_decode(
        &mut self,
        report: Option<&core_llm::DecodeReport>,
        reply: &mut Value,
    ) -> Result<(), String> {
        let report = report.ok_or("missing actual Glimmer decode report")?;
        if report.speculative_demoted_at.is_some()
            || report.adaptive_speculative.as_ref().is_some_and(adapted)
            || !report.fallbacks.is_empty()
        {
            return Err(
                "Glimmer anchor decoded with fallback, adaptive speculation or demotion".into(),
            );
        }
        if self.spec.block_draft_source.is_some() {
            if report.proposer != core_llm::ProposerKind::BlockDraft
                || report.draft_tokens != Some(DRAFT_DEPTH)
                || report.proposed_tokens == 0
            {
                return Err(
                    "Glimmer anchor did not execute the exact requested draft depth".into(),
                );
            }
        } else if report.proposer != core_llm::ProposerKind::None
            || report.draft_tokens.is_some()
            || report.proposed_tokens != 0
            || report.accepted_tokens != 0
        {
            return Err("plain Glimmer anchor drafted unexpectedly".into());
        }
        if let Some(draft) = &report.draft {
            if self.spec.block_draft_source.as_deref() != Some(draft.source.as_str()) {
                return Err("decode report identifies a different draft source".into());
            }
        }
        reply["decode"]["draft_tokens"] = json!(report.draft_tokens);
        reply["decode"]["draft"] = json!(report
            .draft
            .as_ref()
            .map(|d| json!({"source": d.source, "format": d.format, "precision": d.precision})));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_llm::{AdaptiveSpeculativeReport, DecodeReport, ProposerKind};
    use core_llm_testkit::conversations::ConversationRequestGuard;

    fn anchor(draft: bool) -> Anchor {
        let mut spec = LoadSpec::dense("snapshot");
        spec.block_draft_source = draft.then(|| "draft".to_string());
        Anchor {
            spec,
            mode: endpoint_mode(Variant::Bf16, false),
            build: Variant::Bf16,
            endpoint: "resident".into(),
            repository: String::new(),
            revision: String::new(),
            config_sha256: String::new(),
            adapter_digest: None,
        }
    }

    fn reply(draft: bool, adaptive: Option<AdaptiveSpeculativeReport>) -> DecodeReport {
        DecodeReport {
            proposer: if draft {
                ProposerKind::BlockDraft
            } else {
                ProposerKind::None
            },
            draft_tokens: draft.then_some(DRAFT_DEPTH),
            proposed_tokens: if draft { 16 } else { 0 },
            adaptive_speculative: adaptive,
            ..Default::default()
        }
    }

    fn recorded(draft: bool, report: &DecodeReport) -> Result<(), String> {
        (&anchor(draft)).record_decode(Some(report), &mut json!({"decode": {}}))
    }

    /// Both backends attach a selection report to every reply, so its presence is no refusal.
    #[test]
    fn a_reply_at_the_fixed_setting_is_recorded_and_an_adapted_one_refused() {
        for (draft, proposer, depth) in [
            (false, ProposerKind::None, 0),
            (true, ProposerKind::BlockDraft, DRAFT_DEPTH),
        ] {
            let explicit = AdaptiveSpeculativeReport::explicit(proposer, depth, None, None);
            recorded(draft, &reply(draft, Some(explicit.clone()))).unwrap();
            let adapted: [fn(&mut AdaptiveSpeculativeReport); 5] = [
                |r| r.adaptive = true,
                |r| r.depth_changes = 1,
                |r| r.proposer_switches = 1,
                |r| r.lookup_cascade_steps = 1,
                |r| r.final_depth += 1,
            ];
            for change in adapted {
                let mut report = explicit.clone();
                change(&mut report);
                assert!(recorded(draft, &reply(draft, Some(report))).is_err());
            }
            let mut fell_back = reply(draft, Some(explicit.clone()));
            fell_back.fallbacks.push("clamped".into());
            assert!(recorded(draft, &fell_back).is_err());
            let mut demoted = reply(draft, Some(explicit));
            demoted.speculative_demoted_at = Some(3);
            assert!(recorded(draft, &demoted).is_err());
        }
    }
}
