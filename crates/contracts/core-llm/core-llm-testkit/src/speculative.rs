//! The speculative-decoding parity suite and decode benchmark harness (epic sc-24432, story
//! sc-24433) — backend-neutral, driven purely through [`TextLlm`], so the MLX and Candle
//! providers run the same checks and write the same evidence rows.
//!
//! * **Parity** ([`check_speculative_greedy_parity`]): every speculative option in a case table,
//!   on every prompt, emits the same greedy stream as the same provider with speculation `off`
//!   (epic E1), and its [`DecodeReport`] names the proposer that actually ran (E3). A backend adds
//!   rows (a proposer, a depth, a decoder type) by extending its case table, not this code.
//! * **Benchmark** ([`run_speculative_bench`]): the [`speculative_prompt_set`] — predictable
//!   (code edit, RAG answer, summary) and open-ended (chat, creative) — under each option, one
//!   [`BenchRow`] per (prompt, option) with decode tok/s and TTFT statistics over measured
//!   repeats, the realized mean accepted length and the report's telemetry, written as one
//!   baseline-format JSON document ([`BenchDocument::write_new`], schema [`BENCH_SCHEMA`]). Both
//!   backends' entry points share [`run_speculative_bench_from_env`]. The pre-epic revision
//!   predates this harness, so its rows come from the standalone driver in this crate's
//!   `baseline/` directory, which emits the same schema; the pre- and post-epic campaign rows
//!   compare field for field.
//! * **Provenance** ([`BenchProvenance`]): every document records the checkout it was built from
//!   — the SHA and dirty flag stamped into the binary at compile time ([`BENCH_BUILD_GIT_SHA_ENV`],
//!   [`BENCH_BUILD_GIT_DIRTY_ENV`]) beside `git rev-parse HEAD` / `git status` at run time, a
//!   mismatch refused — the effective state
//!   of every runtime decode switch ([`BENCH_SWITCHES`], read from the backend's switch objects by
//!   the entry point) and the device-selection environment ([`BENCH_ENV`]), and the reasoning
//!   setting the requests carried ([`BenchThinking`], `SPECULATIVE_BENCH_THINKING`).

use core_llm::{
    Constraint, DecodeReport, FinishReason, JsonSchema, LoadReport, LoadSpec, Message,
    PrefixCheckpointMode, PrefixCheckpointPolicy, PrefixDocumentSpan, ProposerKind, Quantize,
    ReasoningEffort, Sampling, Speculative, SpeculativeProposer, SpeculativeVerify, StreamEvent,
    TextLlm, TextLlmCapabilities, TextLlmRequest, ThinkingMode,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::draft_model::{draft_model_prompts, write_draft_model_fixture, DraftLoader};

/// The benchmark document's schema identifier; bump it when a field changes meaning.
pub const BENCH_SCHEMA: &str = "sceneworks.decode-speedups.baseline/4";

/// The reasoning setting every benchmark request carries (`SPECULATIVE_BENCH_THINKING`): which
/// `enable_thinking` / `reasoning_effort` chat-template kwargs the requests send. A reasoning model
/// decodes a different stream (and, under thinking, a much longer one) per setting, so a row is only
/// comparable with a row of the same setting — the document and every row record it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BenchThinking {
    /// `default`: the template's own default — [`ThinkingMode::Auto`], no `reasoning_effort`, so
    /// neither kwarg is rendered.
    #[default]
    Default,
    /// `off`: [`ThinkingMode::Disabled`] (`enable_thinking=false`).
    Off,
    /// `on`: [`ThinkingMode::Enabled`] (`enable_thinking=true`) at the template's default effort.
    On,
    /// `xhigh` / `high` / `medium` / `low`: [`ThinkingMode::Enabled`] with Qwen's `reasoning_effort` at that
    /// level (refused by a provider that does not advertise `supports_reasoning_effort`).
    Effort(ReasoningEffort),
}

impl BenchThinking {
    /// Parse a `SPECULATIVE_BENCH_THINKING` value: `default`, `off`, `on`, or a `reasoning_effort`
    /// level (`xhigh`, `high`, `medium`, `low`). Anything else is an error, never the default.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "default" => Ok(Self::Default),
            "off" => Ok(Self::Off),
            "on" => Ok(Self::On),
            level => level
                .parse::<ReasoningEffort>()
                .map(Self::Effort)
                .map_err(|_| {
                    format!(
                    "SPECULATIVE_BENCH_THINKING must be default, off, on, xhigh, high, medium or low, \
                     got {value}"
                )
                }),
        }
    }

    /// The setting's spelling (`default`, `off`, `on`, `xhigh`, `high`, `medium`, `low`).
    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Off => "off",
            Self::On => "on",
            Self::Effort(effort) => effort.as_str(),
        }
    }

    /// The request's [`TextLlmRequest::thinking`].
    pub fn mode(self) -> ThinkingMode {
        match self {
            Self::Default => ThinkingMode::Auto,
            Self::Off => ThinkingMode::Disabled,
            Self::On | Self::Effort(_) => ThinkingMode::Enabled,
        }
    }

    /// The request's [`TextLlmRequest::reasoning_effort`].
    pub fn reasoning_effort(self) -> Option<ReasoningEffort> {
        match self {
            Self::Effort(effort) => Some(effort),
            _ => None,
        }
    }

    /// Set `req`'s reasoning controls to this setting.
    pub fn apply(self, req: &mut TextLlmRequest) {
        req.thinking = self.mode();
        req.reasoning_effort = self.reasoning_effort();
    }

    /// The document's `thinking` block: the setting, the kwargs it renders, and whether `caps`
    /// (the loaded provider's) honor them — a setting the model does not support is either
    /// refused (`on`, an effort level) or rendered to no effect (`off`), and the reader needs to
    /// know which run that was.
    pub fn to_json(self, caps: &TextLlmCapabilities) -> Value {
        json!({
            "setting": self.label(),
            "enable_thinking": self.mode().enable_thinking_kwarg(),
            "reasoning_effort": self.reasoning_effort().map(ReasoningEffort::as_str),
            "supports_thinking": caps.supports_thinking,
            "supports_reasoning_effort": caps.supports_reasoning_effort,
        })
    }
}

/// The runtime decode switches every document records (`provenance.switches`), by their
/// environment variable — Candle's and MLX's alike, so documents from both backends (and the
/// pre-epic baseline driver's) have one key set. A backend's entry point reports the **effective**
/// state of its own switches from the switch objects ([`BenchSwitches`]); a switch the backend
/// (or revision) does not have is recorded with `effective: null`.
pub const BENCH_SWITCHES: [&str; 9] = [
    "CANDLE_LLM_CUDA_GRAPHS",
    "CANDLE_LLM_CUDA_STREAM",
    "CANDLE_LLM_DEVICE_POSITIONS",
    "CANDLE_LLM_FUSED_KERNELS",
    "CANDLE_LLM_NVFP4_GEMV",
    "MLX_LLM_PIPELINING",
    "MLX_LLM_DEVICE_SAMPLER",
    "MLX_LLM_FUSED_ROTATION",
    "MLX_LLM_GDN_KERNEL",
];

/// The device-selection variables every document records verbatim (`provenance.env`): which GPU
/// the process saw and whether Candle was forced onto the CPU.
pub const BENCH_ENV: [&str; 2] = ["CUDA_VISIBLE_DEVICES", "CANDLE_LLM_DEVICE"];

/// The operator's SHA override (`source` `SPECULATIVE_BENCH_GIT_SHA`): accepted only when the
/// binary carries no compile-time SHA ([`BENCH_BUILD_GIT_SHA_ENV`]) **and**
/// [`BENCH_ALLOW_SHA_OVERRIDE_ENV`] is `1` (the campaign script's `--allow-sha-override`); then it
/// is the recorded SHA when `git rev-parse HEAD` cannot answer, and must equal `HEAD` when it can.
/// Set in any other case, the run is refused ([`reconcile_git_provenance`]).
pub const BENCH_GIT_SHA_ENV: &str = "SPECULATIVE_BENCH_GIT_SHA";

/// `1` permits [`BENCH_GIT_SHA_ENV`] (see there).
pub const BENCH_ALLOW_SHA_OVERRIDE_ENV: &str = "SPECULATIVE_BENCH_ALLOW_SHA_OVERRIDE";

/// The **compile-time** variable carrying the checkout's 40-hex `HEAD` into the benchmark binary
/// (`option_env!`, so cargo rebuilds the crate when it changes): the campaign script
/// (`scripts/release/speculative_bench_campaign.py`) sets it, after checking `HEAD`, for every
/// build and run. A binary built without it records `build_sha: null`, which the campaign refuses.
pub const BENCH_BUILD_GIT_SHA_ENV: &str = "SPECULATIVE_BENCH_BUILD_GIT_SHA";

/// The compile-time dirty flag (`0` / `1`, `git status --porcelain` non-empty at build time) set
/// beside [`BENCH_BUILD_GIT_SHA_ENV`].
pub const BENCH_BUILD_GIT_DIRTY_ENV: &str = "SPECULATIVE_BENCH_BUILD_GIT_DIRTY";

/// What this binary was compiled from: [`BENCH_BUILD_GIT_SHA_ENV`] and
/// [`BENCH_BUILD_GIT_DIRTY_ENV`] as `option_env!` saw them (each `None` when unset).
pub fn bench_build_stamp() -> (Option<&'static str>, Option<&'static str>) {
    (
        option_env!("SPECULATIVE_BENCH_BUILD_GIT_SHA"),
        option_env!("SPECULATIVE_BENCH_BUILD_GIT_DIRTY"),
    )
}

/// What an entry point reports about its backend's runtime switches: `(variable, effective state)`
/// for each switch the backend has, read from the switch objects (a bool, or a label for a
/// non-boolean switch such as the CUDA stream). Every variable must be one of [`BENCH_SWITCHES`].
pub type BenchSwitches<'a> = &'a dyn Fn() -> Vec<(&'static str, Value)>;

/// The checkout a benchmark binary was built from, and the runtime switches it ran under.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BenchProvenance {
    /// `HEAD` of the checkout at run time (40 hex), or [`BENCH_GIT_SHA_ENV`]'s value; `None` when
    /// neither answered.
    pub git_sha: Option<String>,
    /// The SHA stamped at compile time ([`BENCH_BUILD_GIT_SHA_ENV`]); `None` when the build set
    /// none.
    pub build_sha: Option<String>,
    /// The dirty flag stamped at compile time ([`BENCH_BUILD_GIT_DIRTY_ENV`]).
    pub build_dirty: Option<bool>,
    /// Whether the checkout differed from `HEAD` (`git status --porcelain`, untracked files
    /// included); `None` when `git` did not answer.
    pub git_dirty: Option<bool>,
    /// The `git status --porcelain` lines, at most [`BenchProvenance::MAX_CHANGES`].
    pub git_changes: Vec<String>,
    /// `git`, [`BENCH_GIT_SHA_ENV`], or `None`.
    pub git_source: Option<&'static str>,
    /// The backend's effective switch states ([`BenchSwitches`]).
    pub switches: Vec<(&'static str, Value)>,
    /// Each [`BENCH_SWITCHES`] and [`BENCH_ENV`] variable's raw value at collection (`None` when
    /// unset).
    pub env: Vec<(&'static str, Option<String>)>,
}

impl BenchProvenance {
    /// The most `git status --porcelain` lines a document records.
    pub const MAX_CHANGES: usize = 50;

    /// The provenance of this process: the checkout this crate was compiled from (its manifest
    /// directory — the benchmark binary is built from the same checkout) reconciled with the
    /// compile-time stamp ([`bench_build_stamp`], [`reconcile_git_provenance`]), the raw
    /// environment read through `var`, and `switches` — refused when it names a variable outside
    /// [`BENCH_SWITCHES`] or names one twice, so a renamed switch cannot drop out of the record,
    /// and when the binary's compile-time SHA or dirty flag is not the checkout's now.
    pub fn collect(
        switches: Vec<(&'static str, Value)>,
        var: &dyn Fn(&str) -> Option<String>,
    ) -> Result<Self, String> {
        for (i, (name, _)) in switches.iter().enumerate() {
            if !BENCH_SWITCHES.contains(name) {
                return Err(format!(
                    "switch {name} is not one of the recorded BENCH_SWITCHES"
                ));
            }
            if switches[..i].iter().any(|(other, _)| other == name) {
                return Err(format!("switch {name} is reported twice"));
            }
        }
        let mut provenance = reconcile_git_provenance(
            git_provenance(Path::new(env!("CARGO_MANIFEST_DIR")), var),
            bench_build_stamp(),
            var,
        )?;
        provenance.switches = switches;
        provenance.env = BENCH_SWITCHES
            .iter()
            .chain(&BENCH_ENV)
            .map(|&name| (name, var(name)))
            .collect();
        Ok(provenance)
    }

    /// The document's `provenance` block: `git` (`{"sha", "dirty", "changes", "source",
    /// "build_sha", "build_dirty"}` — run time, then compile time),
    /// `switches` (one `{"env", "effective"}` per [`BENCH_SWITCHES`] variable: the raw value and
    /// the backend's effective state, each `null` when absent) and `env` (each [`BENCH_ENV`]
    /// variable's raw value).
    pub fn to_json(&self) -> Value {
        let raw = |name: &str| {
            self.env
                .iter()
                .find(|(n, _)| *n == name)
                .and_then(|(_, v)| v.clone())
        };
        let switches: serde_json::Map<String, Value> = BENCH_SWITCHES
            .iter()
            .map(|&name| {
                let effective = self
                    .switches
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map_or(Value::Null, |(_, v)| v.clone());
                (
                    name.to_string(),
                    json!({"env": raw(name), "effective": effective}),
                )
            })
            .collect();
        let env: serde_json::Map<String, Value> = BENCH_ENV
            .iter()
            .map(|&name| (name.to_string(), json!(raw(name))))
            .collect();
        json!({
            "git": {
                "sha": self.git_sha,
                "dirty": self.git_dirty,
                "changes": self.git_changes,
                "source": self.git_source,
                "build_sha": self.build_sha,
                "build_dirty": self.build_dirty,
            },
            "switches": switches,
            "env": env,
        })
    }
}

/// The git state of the checkout at `repo`: `git rev-parse HEAD` and `git status --porcelain`,
/// run now; when `git` cannot answer, the SHA from [`BENCH_GIT_SHA_ENV`] (read through `var`)
/// with the tree state unknown; else nothing. [`reconcile_git_provenance`] decides whether the
/// operator's SHA may stand.
pub fn git_provenance(repo: &Path, var: &dyn Fn(&str) -> Option<String>) -> BenchProvenance {
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(args)
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| String::from_utf8(out.stdout).ok())
    };
    let sha = git(&["rev-parse", "HEAD"])
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()));
    if let Some(sha) = sha {
        let status = git(&["status", "--porcelain"]);
        return BenchProvenance {
            git_sha: Some(sha),
            git_dirty: status.as_ref().map(|s| !s.trim().is_empty()),
            git_changes: status
                .iter()
                .flat_map(|s| s.lines())
                .filter(|l| !l.trim().is_empty())
                .take(BenchProvenance::MAX_CHANGES)
                .map(str::to_string)
                .collect(),
            git_source: Some("git"),
            ..BenchProvenance::default()
        };
    }
    match var(BENCH_GIT_SHA_ENV) {
        Some(sha) => BenchProvenance {
            git_sha: Some(sha.trim().to_string()),
            git_source: Some(BENCH_GIT_SHA_ENV),
            ..BenchProvenance::default()
        },
        None => BenchProvenance::default(),
    }
}

/// Reconcile the run-time git state (`runtime`, [`git_provenance`]) with the compile-time stamp
/// `build` (`(sha, dirty)`, [`bench_build_stamp`]) and record the stamp. Refused:
///
/// * a stamped SHA that is not 40 hex, or a dirty flag that is not `0` / `1`;
/// * a stamped SHA (or dirty flag) that differs from what `git` reports for the checkout now —
///   the binary was not built from this tree (a stale test binary, a moved checkout);
/// * [`BENCH_GIT_SHA_ENV`] set while the binary carries a stamped SHA, or without
///   [`BENCH_ALLOW_SHA_OVERRIDE_ENV`] `=1`, or naming a SHA other than the one `git` reports.
pub fn reconcile_git_provenance(
    mut runtime: BenchProvenance,
    build: (Option<&str>, Option<&str>),
    var: &dyn Fn(&str) -> Option<String>,
) -> Result<BenchProvenance, String> {
    let (build_sha, build_dirty) = build;
    let build_sha = build_sha.map(str::trim).filter(|s| !s.is_empty());
    if let Some(sha) = build_sha {
        if sha.len() != 40 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "{BENCH_BUILD_GIT_SHA_ENV} is {sha:?}, not a 40-hex commit"
            ));
        }
    }
    let build_dirty = match build_dirty.map(str::trim).filter(|s| !s.is_empty()) {
        None => None,
        Some("0") => Some(false),
        Some("1") => Some(true),
        Some(other) => {
            return Err(format!(
                "{BENCH_BUILD_GIT_DIRTY_ENV} is {other:?}, not 0 or 1"
            ));
        }
    };
    let from_git = runtime.git_source == Some("git");
    if runtime.git_source == Some(BENCH_GIT_SHA_ENV) || var(BENCH_GIT_SHA_ENV).is_some() {
        let given = var(BENCH_GIT_SHA_ENV).unwrap_or_default();
        if build_sha.is_some() {
            return Err(format!(
                "{BENCH_GIT_SHA_ENV}={given} refused: this binary carries its compile-time SHA"
            ));
        }
        if var(BENCH_ALLOW_SHA_OVERRIDE_ENV).as_deref() != Some("1") {
            return Err(format!(
                "{BENCH_GIT_SHA_ENV}={given} refused without {BENCH_ALLOW_SHA_OVERRIDE_ENV}=1"
            ));
        }
        if from_git && runtime.git_sha.as_deref() != Some(given.trim()) {
            return Err(format!(
                "{BENCH_GIT_SHA_ENV}={given} is not the checkout's HEAD {:?}",
                runtime.git_sha
            ));
        }
    }
    if from_git {
        if let Some(sha) = build_sha {
            if runtime.git_sha.as_deref() != Some(sha) {
                return Err(format!(
                    "this binary was compiled from {sha} but the checkout is at {:?}: rebuild it",
                    runtime.git_sha
                ));
            }
        }
        if let (Some(built), Some(now)) = (build_dirty, runtime.git_dirty) {
            if built != now {
                return Err(format!(
                    "this binary was compiled from a {} tree but the checkout is {} now: rebuild it",
                    if built { "dirty" } else { "clean" },
                    if now { "dirty" } else { "clean" },
                ));
            }
        }
    }
    runtime.build_sha = build_sha.map(str::to_string);
    runtime.build_dirty = build_dirty;
    Ok(runtime)
}

/// `SPECULATIVE_BENCH_THINKING` read through `var` ([`BenchThinking::parse`]); unset is
/// [`BenchThinking::Default`].
pub fn bench_thinking(var: &dyn Fn(&str) -> Option<String>) -> Result<BenchThinking, String> {
    var("SPECULATIVE_BENCH_THINKING").map_or(Ok(BenchThinking::Default), |v| {
        BenchThinking::parse(v.trim())
    })
}

/// Whether a prompt's answer largely re-uses its context (where prompt lookup pays) or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptClass {
    /// The answer copies spans of the prompt (code edit, RAG answer, summary).
    Predictable,
    /// The answer is new text (chat, creative).
    OpenEnded,
}

impl PromptClass {
    /// `predictable` / `open_ended`.
    pub fn label(self) -> &'static str {
        match self {
            PromptClass::Predictable => "predictable",
            PromptClass::OpenEnded => "open_ended",
        }
    }
}

/// One benchmark / parity prompt.
#[derive(Clone, Debug)]
pub struct BenchPrompt {
    /// Stable row identity (`code_edit`, `rag_answer`, …).
    pub id: String,
    /// Predictable or open-ended.
    pub class: PromptClass,
    /// The conversation sent.
    pub messages: Vec<Message>,
    /// Optional per-prompt prefix checkpoint policy (used when checkpoints are enabled or unset).
    pub prefix_checkpoints: Option<PrefixCheckpointPolicy>,
    /// Optional per-prompt sampling defaults (used unless `SPECULATIVE_BENCH_SAMPLING` overrides).
    pub sampling: Option<Sampling>,
    /// Optional per-prompt output constraint (used unless `SPECULATIVE_BENCH_CONSTRAINT` overrides).
    pub constraint: Option<Constraint>,
    /// Optional per-prompt reasoning mode (used when `SPECULATIVE_BENCH_THINKING` is `default`).
    pub thinking: Option<BenchThinking>,
}

impl BenchPrompt {
    /// A single-user-turn prompt.
    pub fn user(id: impl Into<String>, class: PromptClass, text: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            class,
            messages: vec![Message::user(text)],
            prefix_checkpoints: None,
            sampling: None,
            constraint: None,
            thinking: None,
        }
    }

    /// A multi-message conversation prompt with optional prefix checkpoint policy.
    pub fn conversation(
        id: impl Into<String>,
        class: PromptClass,
        messages: Vec<Message>,
        prefix_checkpoints: Option<PrefixCheckpointPolicy>,
    ) -> Self {
        Self {
            id: id.into(),
            class,
            messages,
            prefix_checkpoints,
            sampling: None,
            constraint: None,
            thinking: None,
        }
    }

    /// Attach production sampling defaults to this prompt.
    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = Some(sampling);
        self
    }

    /// Attach a grammar/schema constraint default to this prompt.
    pub fn with_constraint(mut self, constraint: Constraint) -> Self {
        self.constraint = Some(constraint);
        self
    }

    /// Attach a default reasoning setting to this prompt.
    pub fn with_thinking(mut self, thinking: BenchThinking) -> Self {
        self.thinking = Some(thinking);
        self
    }
}

/// Grammar/schema constraint override for benchmark runs (`SPECULATIVE_BENCH_CONSTRAINT`, SW-7352).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchConstraint {
    /// Explicitly disable output constraints (`"none"`).
    None,
    /// Well-formed JSON (`"json"`, `Constraint::Json`).
    Json,
    /// Compiled 7-field SceneWorks describer JSON schema (`"describer_schema"`).
    DescriberSchema,
    /// Compiled H3 prompt-expander T2I JSON schema (`"h3_expand_schema"`).
    H3ExpandSchema,
}

impl BenchConstraint {
    /// Parse `SPECULATIVE_BENCH_CONSTRAINT`.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "none" => Ok(Self::None),
            "json" => Ok(Self::Json),
            "describer_schema" => Ok(Self::DescriberSchema),
            "h3_expand_schema" => Ok(Self::H3ExpandSchema),
            other => Err(format!(
                "SPECULATIVE_BENCH_CONSTRAINT must be none, json, describer_schema or \
                 h3_expand_schema, got {other}"
            )),
        }
    }

    /// Canonical wire spelling (`none`, `json`, `describer_schema`, `h3_expand_schema`).
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Json => "json",
            Self::DescriberSchema => "describer_schema",
            Self::H3ExpandSchema => "h3_expand_schema",
        }
    }

    /// Convert to a request [`Constraint`], compiling the schema when selected.
    pub fn into_constraint(self) -> Result<Option<Constraint>, String> {
        match self {
            Self::None => Ok(None),
            Self::Json => Ok(Some(Constraint::Json)),
            Self::DescriberSchema => {
                describer_json_schema().map(|s| Some(Constraint::JsonSchema(s)))
            }
            Self::H3ExpandSchema => h3_expand_t2i_schema().map(|s| Some(Constraint::JsonSchema(s))),
        }
    }
}

/// `SPECULATIVE_BENCH_CONSTRAINT` read through `var`.
pub fn bench_constraint(
    var: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<BenchConstraint>, String> {
    var("SPECULATIVE_BENCH_CONSTRAINT")
        .map(|v| BenchConstraint::parse(v.trim()))
        .transpose()
}

/// Canonical string label for an optional request [`Constraint`].
fn constraint_label(constraint: Option<&Constraint>) -> &'static str {
    match constraint {
        None => "none",
        Some(Constraint::Json) => "json",
        Some(Constraint::JsonSchema(_)) => "json_schema",
    }
}

/// Compiled SceneWorks 7-field scene describer JSON schema (`description`, `style`, `camera`,
/// `composition`, `lighting`, `environment`, `pose`).
pub fn describer_json_schema() -> Result<JsonSchema, String> {
    JsonSchema::compile(&json!({
        "type": "object",
        "properties": {
            "description": {"type": "string"},
            "style": {"type": "string"},
            "camera": {"type": "string"},
            "composition": {"type": "string"},
            "lighting": {"type": "string"},
            "environment": {"type": "string"},
            "pose": {"type": "string"}
        },
        "required": [
            "description",
            "style",
            "camera",
            "composition",
            "lighting",
            "environment",
            "pose"
        ],
        "additionalProperties": false
    }))
}

/// Compiled H3 text-to-image prompt-expansion JSON schema (`expanded_caption`, `aspect_ratio`).
pub fn h3_expand_t2i_schema() -> Result<JsonSchema, String> {
    JsonSchema::compile_compact(&json!({
        "type": "object",
        "properties": {
            "expanded_caption": {"type": "string"},
            "aspect_ratio": {
                "type": "string",
                "enum": ["16:9", "4:3", "1:1", "3:4", "9:16", "2:3", "3:2", "21:9"]
            }
        },
        "required": ["expanded_caption", "aspect_ratio"],
        "additionalProperties": false
    }))
}

/// Which prompt set a benchmark run executes (`SPECULATIVE_BENCH_PROMPT_SET`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BenchPromptSet {
    /// The canonical 5-prompt speculative decode set (`speculative_prompt_set`).
    #[default]
    Default,
    /// The paired short/long edited-turn and repeated-document prompt set
    /// (`prefix_checkpoint_prompt_set`, SW-F356).
    PrefixCheckpoints,
    /// Mixed production workload for Qwen3.8 BF16/Q8 benchmarking (SW-7352):
    /// text-greedy (`code_edit`, `chat`), `describer_json`, `condense`, and `h3_expand`.
    Qwen38Production,
    /// SceneWorks batch describer JSON+sampled prompts (`temperature=0.4, top_p=0.9,
    /// Constraint::Json, thinking=off`).
    DescriberJson,
    /// SceneWorks 7-field condense sampled prompts (`temperature=0.4, top_p=0.9, thinking=off`).
    Condense,
    /// SceneWorks high-overlap prompt-edit sampled prompts (`temperature=0.4, top_p=0.9,
    /// thinking=off`, SW-7360).
    PromptEdit,
    /// H3 prompt-expander T2I structured-output sampled prompts
    /// (`temperature=1.0, top_p=0.95, top_k=20, Constraint::JsonSchema`).
    H3Expand,
}

impl BenchPromptSet {
    /// Parse `SPECULATIVE_BENCH_PROMPT_SET`.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "default" => Ok(Self::Default),
            "prefix_checkpoints" => Ok(Self::PrefixCheckpoints),
            "qwen38_production" => Ok(Self::Qwen38Production),
            "describer_json" => Ok(Self::DescriberJson),
            "condense" => Ok(Self::Condense),
            "prompt_edit" => Ok(Self::PromptEdit),
            "h3_expand" => Ok(Self::H3Expand),
            other => Err(format!(
                "SPECULATIVE_BENCH_PROMPT_SET must be default, prefix_checkpoints, \
                 qwen38_production, describer_json, condense, prompt_edit or h3_expand, got {other}"
            )),
        }
    }

    /// Canonical label (`"default"`, `"prefix_checkpoints"`, `"qwen38_production"`,
    /// `"describer_json"`, `"condense"`, `"prompt_edit"`, or `"h3_expand"`).
    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::PrefixCheckpoints => "prefix_checkpoints",
            Self::Qwen38Production => "qwen38_production",
            Self::DescriberJson => "describer_json",
            Self::Condense => "condense",
            Self::PromptEdit => "prompt_edit",
            Self::H3Expand => "h3_expand",
        }
    }

    /// The prompt list for this prompt set.
    pub fn prompts(self) -> Vec<BenchPrompt> {
        match self {
            Self::Default => speculative_prompt_set(),
            Self::PrefixCheckpoints => prefix_checkpoint_prompt_set(),
            Self::Qwen38Production => qwen38_production_prompt_set(),
            Self::DescriberJson => describer_json_prompt_set(),
            Self::Condense => condense_prompt_set(),
            Self::PromptEdit => prompt_edit_prompt_set(),
            Self::H3Expand => h3_expand_prompt_set(),
        }
    }
}

const CODE_EDIT: &str = "Rename the function `total` to `sum_prices` everywhere in this Rust \
module and return the whole module, unchanged otherwise:\n\n```rust\npub struct Item {\n    pub \
name: String,\n    pub price: u32,\n}\n\npub fn total(items: &[Item]) -> u32 {\n    \
items.iter().map(|item| item.price).sum()\n}\n\npub fn average(items: &[Item]) -> Option<u32> {\n    \
if items.is_empty() {\n        return None;\n    }\n    Some(total(items) / items.len() as u32)\n}\n\n\
#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn total_adds_prices() {\n        \
let items = vec![Item { name: \"a\".into(), price: 2 }, Item { name: \"b\".into(), price: 3 }];\n        \
assert_eq!(total(&items), 5);\n    }\n}\n```";

const RAG_ANSWER: &str = "Answer the question using only the context, quoting it where you can.\n\n\
Context:\nThe Lindqvist Bridge opened in 1932 and carries two road lanes and one rail track across \
the Vessel River. It was designed by the engineer Maren Lindqvist, who also designed the Harbor \
Street viaduct. The bridge closed for eighteen months in 1987 for a deck replacement, and a \
pedestrian walkway was added on the east side in 2004. The rail track is used by regional freight \
trains; passenger services were withdrawn in 1961.\n\nQuestion: When did the Lindqvist Bridge open, \
who designed it, and what was added in 2004?";

const SUMMARY: &str = "Summarize the following meeting notes in five bullet points, keeping the \
names and dates exactly as written.\n\nNotes: The release review met on March 3. Priya Raman \
reported that the installer build is green on all three platforms. Tomas Okafor said the crash on \
resume is fixed in build 412 and asked for one more day of soak testing. The team agreed to move \
the release date from March 10 to March 12. Priya Raman will update the release notes by March 8. \
Tomas Okafor will send the soak-test results by March 9. The next review is on March 11.";

const CHAT: &str = "I have a free Saturday afternoon in a new city. What are a few good ways to \
spend it if I like walking and trying local food?";

const CREATIVE: &str = "Write a short story, about three paragraphs, about a lighthouse keeper \
who finds a message in a bottle that seems to be addressed to them.";

/// The benchmark prompt set (epic sc-24432 acceptance test 3): three predictable prompts whose
/// answers copy their context — a code edit, a RAG answer, a summary — and two open-ended ones —
/// a chat turn and a creative piece. The same set feeds the pre-epic baseline and every later
/// campaign row, so the rows compare prompt for prompt.
pub fn speculative_prompt_set() -> Vec<BenchPrompt> {
    vec![
        BenchPrompt::user("code_edit", PromptClass::Predictable, CODE_EDIT),
        BenchPrompt::user("rag_answer", PromptClass::Predictable, RAG_ANSWER),
        BenchPrompt::user("summary", PromptClass::Predictable, SUMMARY),
        BenchPrompt::user("chat", PromptClass::OpenEnded, CHAT),
        BenchPrompt::user("creative", PromptClass::OpenEnded, CREATIVE),
    ]
}

fn long_technical_document() -> String {
    let modules = [
        ("admission", "memory budget validation", 12, "megabytes"),
        (
            "tokenizer",
            "UTF-8 incremental detokenizer",
            256,
            "codepoints",
        ),
        ("scheduler", "bounded queue admission", 16, "requests"),
        ("checkpoint", "prefix boundary planning", 4, "boundaries"),
        ("deltanet", "recurrent gate state snapshot", 32, "layers"),
        (
            "attention",
            "contiguous KV sequence window",
            4096,
            "positions",
        ),
        ("proposer", "draft speculative verification", 3, "tokens"),
        (
            "sampler",
            "deterministic seed PRNG draw",
            1024,
            "vocab_slice",
        ),
        (
            "retention",
            "protected document eviction rule",
            75,
            "percent_cap",
        ),
        (
            "telemetry",
            "prefix reuse and fallback counters",
            64,
            "metrics",
        ),
        ("transport", "OpenAI SSE JSON streaming", 8192, "bytes"),
        (
            "watchdog",
            "cancellation flag propagation",
            50,
            "milliseconds",
        ),
        ("quantizer", "packed 4-bit block weights", 128, "elements"),
        (
            "loader",
            "safetensors shard header verification",
            512,
            "entries",
        ),
        ("compiler", "captured step graph replay", 8, "buckets"),
        (
            "diagnostics",
            "offline regression matrix check",
            10,
            "suites",
        ),
    ];
    let mut doc = String::from("Architecture and Operations Reference Handbook\n\n");
    for (idx, (name, role, limit, unit)) in modules.iter().enumerate() {
        let section = idx + 1;
        doc.push_str(&format!(
            "Section {section}: The `{name}` subsystem owns {role}. \
             Under nominal production traffic it enforces a ceiling of {limit} {unit} per turn, \
             records exact transition boundaries before speculative verification begins, and \
             coordinates with neighboring subsystems so an edited tail turn never invalidates \
             earlier validated prefix blocks. Operators inspecting section {section} must verify \
             that retry backoff starts at {} ms, circuit-breaker trip threshold stays at {} errors, \
             and protected retention entries outlive transient near-tail entries.\n\n",
            (idx + 1) * 25,
            idx + 3,
        ));
    }
    doc
}

/// The paired prefix-checkpoint prompt set (SW-F356): short and long multi-turn edited-turn pairs
/// (`short_turn1` / `short_turn1_edited`, `long_turn1` / `long_turn1_edited`) and short and long
/// repeated-document question pairs (`short_doc_q1` / `short_doc_q2`, `long_doc_q1` / `long_doc_q2`).
pub fn prefix_checkpoint_prompt_set() -> Vec<BenchPrompt> {
    let short_context = format!("{RAG_ANSWER}\n\n{SUMMARY}");
    let short_reply = "The Lindqvist Bridge opened in 1932; Maren Lindqvist designed it and a pedestrian walkway was added in 2004. The release review moved the date to March 12.";
    let long_doc = long_technical_document();
    let long_reply = "Sections 1 through 16 specify exact capacity limits across admission, checkpoint planning, DeltaNet state snapshots, and protected retention caps up to 75 percent for designated documents.";
    let short_doc_policy = Some(PrefixCheckpointPolicy::with_document(
        PrefixDocumentSpan::MessageChars {
            message: 0,
            chars: CODE_EDIT.chars().count(),
        },
    ));
    let long_doc_policy = Some(PrefixCheckpointPolicy::with_document(
        PrefixDocumentSpan::Messages { count: 3 },
    ));

    vec![
        BenchPrompt::conversation(
            "short_turn1",
            PromptClass::Predictable,
            vec![
                Message::user(short_context.clone()),
                Message::assistant(short_reply),
                Message::user(
                    "List the exact dates mentioned for both projects in one short sentence.",
                ),
            ],
            Some(PrefixCheckpointPolicy::auto()),
        ),
        BenchPrompt::conversation(
            "short_turn1_edited",
            PromptClass::Predictable,
            vec![
                Message::user(short_context),
                Message::assistant(short_reply),
                Message::user("Instead name only the people mentioned above, separated by commas."),
            ],
            Some(PrefixCheckpointPolicy::auto()),
        ),
        BenchPrompt::conversation(
            "short_doc_q1",
            PromptClass::Predictable,
            vec![Message::user(format!(
                "{CODE_EDIT}\n\nWhat struct fields does Item define? Answer concisely."
            ))],
            short_doc_policy,
        ),
        BenchPrompt::conversation(
            "short_doc_q2",
            PromptClass::Predictable,
            vec![Message::user(format!(
                "{CODE_EDIT}\n\nWhat does `average` return when `items` is empty? Answer concisely."
            ))],
            short_doc_policy,
        ),
        BenchPrompt::conversation(
            "long_turn1",
            PromptClass::Predictable,
            vec![
                Message::user(long_doc.clone()),
                Message::assistant(long_reply),
                Message::user(
                    "Which section defines protected document eviction and what percent cap applies?",
                ),
            ],
            Some(PrefixCheckpointPolicy::auto()),
        ),
        BenchPrompt::conversation(
            "long_turn1_edited",
            PromptClass::Predictable,
            vec![
                Message::user(long_doc.clone()),
                Message::assistant(long_reply),
                Message::user(
                    "Actually list only the subsystem names from Sections 1, 4, and 5 in one line.",
                ),
            ],
            Some(PrefixCheckpointPolicy::auto()),
        ),
        BenchPrompt::conversation(
            "long_doc_q1",
            PromptClass::Predictable,
            vec![
                Message::user(
                    "Use the architecture reference below to answer concise factual questions.",
                ),
                Message::assistant("Understood. Share the reference."),
                Message::user(long_doc.clone()),
                Message::assistant("Ready for the first question."),
                Message::user(
                    "What is the ceiling limit and unit for the `deltanet` subsystem in Section 5?",
                ),
            ],
            long_doc_policy,
        ),
        BenchPrompt::conversation(
            "long_doc_q2",
            PromptClass::Predictable,
            vec![
                Message::user(
                    "Use the architecture reference below to answer concise factual questions.",
                ),
                Message::assistant("Understood. Share the reference."),
                Message::user(long_doc),
                Message::assistant("Ready for the next question."),
                Message::user(
                    "What retry backoff and circuit-breaker error threshold apply to Section 9?",
                ),
            ],
            long_doc_policy,
        ),
    ]
}

fn production_describer_sampling() -> Sampling {
    Sampling {
        temperature: 0.4,
        top_p: 0.9,
        ..Sampling::greedy()
    }
}

fn production_h3_expand_sampling() -> Sampling {
    Sampling {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        ..Sampling::greedy()
    }
}

const DESCRIBER_SYSTEM: &str = "You are a meticulous visual scene describer. Observe only visible facts. Return one JSON object and no other text with these seven keys in order: description, style, camera, composition, lighting, environment, pose. Use consistent person labels such as man_1 and woman_1.";

const DESCRIBER_SCENE_USER: &str = "Produce the JSON scene description for a photograph in which woman_1 stands beside a wet tram stop bench under cool evening rain reflections, wearing a wool coat and holding an amber umbrella while blurred streetlamps glow behind damp brick arcades.";

const DESCRIBER_PORTRAIT_USER: &str = "Produce the JSON scene description for a studio portrait where man_1 leans forward on a wooden drafting stool beside a tall window, resting one forearm on an oak table under soft diffused north light with warm plaster behind him.";

/// Production batch-describer JSON+sampled prompts (`temperature=0.4, top_p=0.9,
/// Constraint::Json, thinking=off`, SW-7352).
pub fn describer_json_prompt_set() -> Vec<BenchPrompt> {
    let sampling = production_describer_sampling();
    vec![
        BenchPrompt::conversation(
            "describer_json_scene",
            PromptClass::OpenEnded,
            vec![
                Message::system(DESCRIBER_SYSTEM),
                Message::user(DESCRIBER_SCENE_USER),
            ],
            None,
        )
        .with_sampling(sampling)
        .with_constraint(Constraint::Json)
        .with_thinking(BenchThinking::Off),
        BenchPrompt::conversation(
            "describer_json_portrait",
            PromptClass::OpenEnded,
            vec![
                Message::system(DESCRIBER_SYSTEM),
                Message::user(DESCRIBER_PORTRAIT_USER),
            ],
            None,
        )
        .with_sampling(sampling)
        .with_constraint(Constraint::Json)
        .with_thinking(BenchThinking::Off),
    ]
}

const CONDENSE_SYSTEM: &str = "Rewrite the seven labelled scene fields (Description, Pose, Style, Camera, Composition, Lighting, Environment) into one flowing image-generation prompt of at most 90 words. Keep every person label such as man_1 and woman_1 verbatim, keep pose mechanics accurate, and emit plain prose only without headings or lists.";

const CONDENSE_SCENE_USER: &str = "Description: A calm woman, woman_1, pauses at an evening tram platform looking right while rain beads along the umbrella rim.\nPose: woman_1 — Body line: upright slight lean; Stance: standing weight on left foot; Facing: torso angled frame-right, head level; Left arm: lowered gripping bag strap; Right arm: raised holding umbrella handle.\nStyle: Documentary candid color photograph.\nCamera: Medium three-quarter shot, shallow focus.\nComposition: woman_1 positioned frame-left with glowing tram shelter frame-right.\nLighting: Cool overcast dusk balanced by warm sodium awning bulbs.\nEnvironment: Rain-slicked cobblestone platform, iron railing, damp brick arches.";

const CONDENSE_PORTRAIT_USER: &str = "Description: A focused craftsman, man_1, inspects brass calipers beside paper blueprints.\nPose: man_1 — Body line: seated forward lean; Stance: seated on stool; Facing: chest three-quarters frame-left; Left arm: forearm resting on bench; Right arm: hand lifting calipers.\nStyle: Natural editorial portrait photography.\nCamera: Eye-level medium close-up, 50mm framing.\nComposition: Subject centered behind workbench diagonal.\nLighting: Soft diffused north window key light.\nEnvironment: Warm timber workshop with shelves, brass gauges, plaster wall.";

/// Production 7-field condense sampled prompts (`temperature=0.4, top_p=0.9, thinking=off`,
/// SW-7352).
pub fn condense_prompt_set() -> Vec<BenchPrompt> {
    let sampling = production_describer_sampling();
    vec![
        BenchPrompt::conversation(
            "condense_scene",
            PromptClass::Predictable,
            vec![
                Message::system(CONDENSE_SYSTEM),
                Message::user(CONDENSE_SCENE_USER),
            ],
            None,
        )
        .with_sampling(sampling)
        .with_thinking(BenchThinking::Off),
        BenchPrompt::conversation(
            "condense_portrait",
            PromptClass::Predictable,
            vec![
                Message::system(CONDENSE_SYSTEM),
                Message::user(CONDENSE_PORTRAIT_USER),
            ],
            None,
        )
        .with_sampling(sampling)
        .with_thinking(BenchThinking::Off),
    ]
}

const PROMPT_EDIT_SYSTEM: &str = "Apply the requested targeted edit to the existing image-generation prompt. Keep every unaffected sentence, person label (such as man_1 and woman_1), pose detail, camera framing, composition, and environment clause verbatim. Return only the edited prompt as plain prose.";

const PROMPT_EDIT_LIGHTING_USER: &str = "Existing prompt:\nDocumentary candid color photograph, medium three-quarter shot with shallow focus. woman_1 pauses at an evening tram platform looking right while rain beads along the umbrella rim. She stands upright with a slight lean, weight on her left foot, torso angled frame-right, head level, left arm lowered gripping a bag strap, and right arm raised holding the umbrella handle. woman_1 is positioned frame-left with a glowing tram shelter frame-right. Cool overcast dusk balanced by warm sodium awning bulbs illuminates the rain-slicked cobblestone platform, iron railing, and damp brick arches.\n\nEdit instruction:\nChange the lighting from cool overcast dusk with warm sodium awning bulbs to bright golden-hour late afternoon sunlight casting long warm shadows, and remove the rain so the cobblestone platform is dry. Keep all other details verbatim.";

const PROMPT_EDIT_WARDROBE_USER: &str = "Existing prompt:\nNatural editorial portrait photography, eye-level medium close-up with 50mm framing. man_1 sits on a wooden drafting stool behind a workbench diagonal, leaning forward with chest three-quarters frame-left, left forearm resting on the bench, and right hand lifting brass calipers beside paper blueprints. He wears a faded navy work shirt with rolled sleeves over a gray canvas apron. Soft diffused north window key light fills the warm timber workshop with shelves, brass gauges, and a plaster wall.\n\nEdit instruction:\nReplace his faded navy work shirt and gray canvas apron with a tailored olive wool jacket over a crisp white linen shirt. Keep every other detail verbatim.";

/// Production high-overlap prompt-edit sampled prompts (`temperature=0.4, top_p=0.9,
/// thinking=off`, SW-7360).
pub fn prompt_edit_prompt_set() -> Vec<BenchPrompt> {
    let sampling = production_describer_sampling();
    vec![
        BenchPrompt::conversation(
            "prompt_edit_lighting",
            PromptClass::Predictable,
            vec![
                Message::system(PROMPT_EDIT_SYSTEM),
                Message::user(PROMPT_EDIT_LIGHTING_USER),
            ],
            None,
        )
        .with_sampling(sampling)
        .with_thinking(BenchThinking::Off),
        BenchPrompt::conversation(
            "prompt_edit_wardrobe",
            PromptClass::Predictable,
            vec![
                Message::system(PROMPT_EDIT_SYSTEM),
                Message::user(PROMPT_EDIT_WARDROBE_USER),
            ],
            None,
        )
        .with_sampling(sampling)
        .with_thinking(BenchThinking::Off),
    ]
}

const H3_EXPAND_SYSTEM: &str = "You expand a brief visual idea into a detailed scene caption and pick the best matching aspect ratio. Return compact JSON with fields expanded_caption and aspect_ratio chosen from 16:9, 4:3, 1:1, 3:4, 9:16, 2:3, 3:2, or 21:9.";

const H3_EXPAND_T2I_USER: &str = "Expand into an atmospheric cinematic visual prompt and choose its framing aspect ratio: A lone cyclist pauses on a high mountain pass above drifting mist at sunrise.";

const H3_EXPAND_EDITORIAL_USER: &str = "Expand into a richly detailed editorial visual prompt and choose its framing aspect ratio: A glass conservatory filled with ferns and terracotta pots during golden afternoon sunbeams.";

/// H3 prompt-expander T2I structured-output sampled prompts
/// (`temperature=1.0, top_p=0.95, top_k=20, Constraint::JsonSchema`, SW-7352).
///
/// Uses clean non-MiniMax instructions targeting [`h3_expand_t2i_schema`].
pub fn h3_expand_prompt_set() -> Vec<BenchPrompt> {
    let sampling = production_h3_expand_sampling();
    let schema = h3_expand_t2i_schema().expect("h3_expand_t2i_schema must compile");
    vec![
        BenchPrompt::conversation(
            "h3_expand_t2i",
            PromptClass::OpenEnded,
            vec![
                Message::system(H3_EXPAND_SYSTEM),
                Message::user(H3_EXPAND_T2I_USER),
            ],
            None,
        )
        .with_sampling(sampling)
        .with_constraint(Constraint::JsonSchema(schema.clone()))
        .with_thinking(BenchThinking::On),
        BenchPrompt::conversation(
            "h3_expand_editorial",
            PromptClass::OpenEnded,
            vec![
                Message::system(H3_EXPAND_SYSTEM),
                Message::user(H3_EXPAND_EDITORIAL_USER),
            ],
            None,
        )
        .with_sampling(sampling)
        .with_constraint(Constraint::JsonSchema(schema))
        .with_thinking(BenchThinking::On),
    ]
}

/// Combined Qwen3.8 BF16/Q8 production benchmark suite covering text-greedy (`code_edit`, `chat`),
/// JSON+sampled describer (`describer_json`), 7-field condensation (`condense`), and H3 prompt
/// expansion (`h3_expand`) in one campaign document (SW-7352).
pub fn qwen38_production_prompt_set() -> Vec<BenchPrompt> {
    let describer = describer_json_prompt_set().into_iter().next().unwrap();
    let mut describer = describer;
    describer.id = "describer_json".into();

    let mut condense = condense_prompt_set().into_iter().next().unwrap();
    condense.id = "condense".into();

    let mut h3_expand = h3_expand_prompt_set().into_iter().next().unwrap();
    h3_expand.id = "h3_expand".into();

    vec![
        BenchPrompt::user("code_edit", PromptClass::Predictable, CODE_EDIT),
        BenchPrompt::user("chat", PromptClass::OpenEnded, CHAT),
        describer,
        condense,
        h3_expand,
    ]
}

/// A request over `prompt` under `sampling` with `speculative` set explicitly (never the legacy
/// field), seed pinned — the request the parity suite (greedy) and the benchmark (its configured
/// [`BenchConfig::sampling`]) send.
pub fn bench_request(
    prompt: &BenchPrompt,
    speculative: Speculative,
    sampling: &Sampling,
    max_new_tokens: u32,
) -> TextLlmRequest {
    TextLlmRequest {
        messages: prompt.messages.clone(),
        sampling: *sampling,
        max_new_tokens,
        seed: Some(0),
        constraint: prompt.constraint.clone(),
        speculative: Some(speculative),
        prefix_checkpoints: prompt.prefix_checkpoints,
        ..Default::default()
    }
}

/// An `f32` knob as the JSON number of its shortest decimal form (`0.7`, not `0.699999988…`).
fn f32_json(x: f32) -> Value {
    x.to_string()
        .parse::<f64>()
        .ok()
        .and_then(serde_json::Number::from_f64)
        .map_or(Value::Null, Value::Number)
}

/// The benchmark document's record of a [`Sampling`]: every knob, by its field name.
pub fn sampling_json(sampling: &Sampling) -> Value {
    json!({
        "temperature": f32_json(sampling.temperature),
        "top_p": f32_json(sampling.top_p),
        "top_k": sampling.top_k,
        "presence_penalty": f32_json(sampling.presence_penalty),
        "repetition_penalty": f32_json(sampling.repetition_penalty),
        "repetition_context": sampling.repetition_context,
    })
}

/// Parse a benchmark sampling spec: `"greedy"`, or a JSON object of [`sampling_json`]'s keys, each
/// optional over [`Sampling::greedy`] (so `{"temperature": 0.7, "top_p": 0.9}` is a seeded
/// stochastic run). An unknown key or a mistyped value is an error, never ignored.
pub fn parse_bench_sampling(spec: &str) -> Result<Sampling, String> {
    let value: Value =
        serde_json::from_str(spec).map_err(|e| format!("sampling `{spec}` is not JSON: {e}"))?;
    let mut sampling = Sampling::greedy();
    if value == json!("greedy") {
        return Ok(sampling);
    }
    let object = value
        .as_object()
        .ok_or_else(|| format!("sampling `{spec}` is neither \"greedy\" nor an object"))?;
    for (key, v) in object {
        let float = || {
            v.as_f64()
                .map(|x| x as f32)
                .ok_or_else(|| format!("sampling `{key}` must be a number, got {v}"))
        };
        let count = || {
            v.as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| format!("sampling `{key}` must be a non-negative integer, got {v}"))
        };
        match key.as_str() {
            "temperature" => sampling.temperature = float()?,
            "top_p" => sampling.top_p = float()?,
            "top_k" => sampling.top_k = count()?,
            "presence_penalty" => sampling.presence_penalty = float()?,
            "repetition_penalty" => sampling.repetition_penalty = float()?,
            "repetition_context" => sampling.repetition_context = count()?,
            other => return Err(format!("sampling has no knob `{other}`")),
        }
    }
    Ok(sampling)
}

/// The observable result of one generation: the streamed token events, the output text, the
/// generated-token count, the finish reason and the decode report.
pub(crate) struct Observed {
    pub(crate) tokens: Vec<(u32, String)>,
    pub(crate) text: String,
    pub(crate) thinking: Option<String>,
    pub(crate) tool_calls: Vec<core_llm::ToolCall>,
    generated: u32,
    pub(crate) finish: Option<FinishReason>,
    pub(crate) report: Option<DecodeReport>,
    ttft: Option<Duration>,
    wall: Duration,
    pub(crate) prompt_tokens: u32,
    timings: Option<core_llm::GenerationTimings>,
    memory: MemoryReading,
}

/// What a [`BenchMemory`] read around one generation (both `None` without a reader).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MemoryReading {
    /// Bytes in use as the request began.
    before: Option<u64>,
    /// The most bytes in use while it ran.
    peak: Option<u64>,
}

/// A backend's memory reader for the benchmark's per-request peak (SW-7200), handed in by the
/// entry point. The readings include the resident weights (and, on a device, whatever else holds
/// it), so a row's peak minus its `memory_before_bytes` is what the request itself added.
pub struct BenchMemory<'a> {
    /// What the readings are, recorded verbatim (`mlx_allocator`, `cuda_device_used_without_idle_pool`).
    pub source: &'static str,
    /// The bytes in use now, or `None` when the device cannot say.
    pub used: &'a dyn Fn() -> Option<u64>,
    /// The backend's own high-water mark, when it keeps one: `reset` restarts it before a
    /// request and `read` returns it after. Without one the bench takes the largest `used`
    /// reading at the request's start, at every streamed token and at its end — a lower bound on
    /// a transient between tokens.
    pub peak: Option<BenchHighWater<'a>>,
}

/// A backend's own memory high-water mark ([`BenchMemory::peak`]): restart it, then read it.
pub type BenchHighWater<'a> = (&'a dyn Fn(), &'a dyn Fn() -> Option<u64>);

impl BenchMemory<'_> {
    /// The document's `memory` object: the reader's source and how its peak is taken.
    pub(crate) fn to_json(&self) -> Value {
        json!({
            "source": self.source,
            "peak": if self.peak.is_some() { "backend_high_water" } else { "max_at_tokens" },
        })
    }
}

fn observe(provider: &dyn TextLlm, req: &TextLlmRequest) -> Result<Observed, String> {
    observe_with(provider, req, None)
}

pub(crate) fn observe_with(
    provider: &dyn TextLlm,
    req: &TextLlmRequest,
    memory: Option<&BenchMemory<'_>>,
) -> Result<Observed, String> {
    provider
        .validate(req)
        .map_err(|e| format!("validate refused the request: {e}"))?;
    let mut tokens = Vec::new();
    let mut ttft = None;
    if let Some((reset, _)) = memory.and_then(|m| m.peak) {
        reset();
    }
    let before = memory.and_then(|m| (m.used)());
    let mut sampled = before;
    // Only a reader without its own high-water mark is read per token.
    let per_token = memory.filter(|m| m.peak.is_none());
    let started = Instant::now();
    let out = provider
        .generate(req, &mut |event| {
            if let StreamEvent::Token { id, text, .. } = event {
                ttft.get_or_insert_with(|| started.elapsed());
                tokens.push((id, text));
                if let Some(used) = per_token.and_then(|m| (m.used)()) {
                    sampled = Some(sampled.map_or(used, |s| s.max(used)));
                }
            }
        })
        .map_err(|e| format!("generate failed: {e}"))?;
    let wall = started.elapsed();
    let peak = match memory {
        Some(BenchMemory {
            peak: Some((_, read)),
            ..
        }) => read(),
        Some(m) => (m.used)().map_or(sampled, |end| Some(sampled.map_or(end, |s| s.max(end)))),
        None => None,
    };
    Ok(Observed {
        tokens,
        text: out.text,
        thinking: out.thinking,
        tool_calls: out.tool_calls,
        generated: out.usage.generated_tokens,
        finish: out.finish_reason,
        report: out.decode,
        ttft,
        wall,
        prompt_tokens: out.usage.prompt_tokens,
        timings: out.timings,
        memory: MemoryReading { before, peak },
    })
}

/// One row of a parity case table: a speculative option and the proposer its report must name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParityCase {
    /// The option under test.
    pub speculative: Speculative,
    /// The proposer [`DecodeReport::proposer`] must name for it on this provider.
    pub expect_proposer: ProposerKind,
}

/// One passing parity row (for the caller's own assertions: that drafting actually happened).
#[derive(Clone, Debug, PartialEq)]
pub struct ParityRow {
    /// The prompt's id.
    pub prompt_id: String,
    /// The option run.
    pub speculative: Speculative,
    /// The report of the speculative run.
    pub report: DecodeReport,
    /// Tokens generated (identical to the `off` run's).
    pub generated_tokens: u32,
}

/// The greedy parity check (epic sc-24432 E1/E3): each `case` on each prompt emits exactly the
/// `off` run's stream — every token event, the text, the generated count and the finish reason —
/// and its report names `case.expect_proposer`; the `off` run's report names `none`. Returns every
/// row when all hold; otherwise one message listing every failure.
pub fn check_speculative_greedy_parity(
    provider: &dyn TextLlm,
    prompts: &[BenchPrompt],
    cases: &[ParityCase],
    max_new_tokens: u32,
) -> Result<Vec<ParityRow>, String> {
    let mut rows = Vec::new();
    let mut failures = Vec::new();
    for prompt in prompts {
        let off = match observe(
            provider,
            &bench_request(
                prompt,
                Speculative::Off,
                &Sampling::greedy(),
                max_new_tokens,
            ),
        ) {
            Ok(off) => off,
            Err(e) => {
                failures.push(format!("[{}] off: {e}", prompt.id));
                continue;
            }
        };
        let off_proposer = off.report.as_ref().map(|r| r.proposer);
        if off_proposer.is_some_and(|p| p != ProposerKind::None) {
            failures.push(format!(
                "[{}] off: the report names proposer {off_proposer:?}, not none",
                prompt.id
            ));
        }
        for case in cases {
            let tag = format!(
                "[{}] {}",
                prompt.id,
                serde_json::to_string(&case.speculative).unwrap_or_default()
            );
            let run = match observe(
                provider,
                &bench_request(
                    prompt,
                    case.speculative,
                    &Sampling::greedy(),
                    max_new_tokens,
                ),
            ) {
                Ok(run) => run,
                Err(e) => {
                    failures.push(format!("{tag}: {e}"));
                    continue;
                }
            };
            let Some(report) = run.report.clone() else {
                failures.push(format!("{tag}: the provider returned no decode report"));
                continue;
            };
            if report.proposer != case.expect_proposer {
                failures.push(format!(
                    "{tag}: the report names proposer `{}`, expected `{}`",
                    report.proposer.label(),
                    case.expect_proposer.label()
                ));
            }
            if run.tokens != off.tokens
                || run.text != off.text
                || run.generated != off.generated
                || run.finish != off.finish
            {
                let first = run
                    .tokens
                    .iter()
                    .zip(&off.tokens)
                    .position(|(a, b)| a != b)
                    .unwrap_or(run.tokens.len().min(off.tokens.len()));
                failures.push(format!(
                    "{tag}: greedy output differs from off (first differing token event @{first}; \
                     generated {} vs {}, finish {:?} vs {:?})",
                    run.generated, off.generated, run.finish, off.finish
                ));
                continue;
            }
            rows.push(ParityRow {
                prompt_id: prompt.id.clone(),
                speculative: case.speculative,
                report,
                generated_tokens: run.generated,
            });
        }
    }
    if failures.is_empty() {
        Ok(rows)
    } else {
        Err(failures.join("\n"))
    }
}

/// The parity rows for every proposer `caps` advertises (epic sc-24432 AT1): depths 1, 3 (at most
/// the maximum) and the advertised maximum — read from the capabilities, never assumed — each
/// expected to run that proposer.
pub fn advertised_parity_cases(caps: &TextLlmCapabilities) -> Vec<ParityCase> {
    SpeculativeProposer::ALL
        .into_iter()
        .filter_map(|proposer| caps.proposer(proposer))
        .flat_map(|advertised| {
            let mut depths = vec![1, 3.min(advertised.max_depth), advertised.max_depth];
            depths.dedup();
            depths.into_iter().map(move |depth| ParityCase {
                speculative: Speculative::proposer(advertised.proposer, depth),
                expect_proposer: advertised.proposer.into(),
            })
        })
        .collect()
}

/// Tokens generated per row when a run does not say (`SPECULATIVE_BENCH_NEW_TOKENS`).
pub const BENCH_DEFAULT_NEW_TOKENS: u32 = 256;

/// Measured repeats per row when a run does not say (`SPECULATIVE_BENCH_REPEATS`): enough for a
/// standard deviation, so the run-to-run noise E6 compares against is measured, not assumed.
pub const BENCH_DEFAULT_REPEATS: u32 = 3;

/// The prompt the untimed warm-up runs when the loaded provider holds a cross-turn prefix cache
/// (its [`LoadReport::prefix_cache_bytes`] is non-zero). Its content shares no leading token with
/// any [`speculative_prompt_set`] prompt, so the warm-up's cached entry can lend a measured row at
/// most the chat template's fixed lead-in (none on a hybrid decoder, whose entries are only reused
/// whole), never the measured prompt itself. With the cache off the warm-up runs the measured
/// request itself — the closest warm-up, and nothing for it to leak.
pub const BENCH_WARMUP_PROMPT: &str = "Count from one to ten in words, one number per line.";

/// A [`BenchOption`]'s value that may name what the loaded model advertises: a number, `"max"` —
/// the proposer's `max_depth` / the tree's `max_rows` — or, for a depth, `"recommended"` — the
/// proposer's `recommended_depth`, the depth `auto` runs it at (SW-7200).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchBound {
    /// Exactly this value.
    Fixed(u32),
    /// The loaded model's advertised maximum.
    Max,
    /// The loaded model's advertised recommended depth (a depth only).
    Recommended,
}

impl BenchBound {
    fn from_wire(value: &Value, key: &str) -> Result<Self, String> {
        match value {
            Value::String(s) if s == "max" => Ok(Self::Max),
            Value::String(s) if s == "recommended" && key == "depth" => Ok(Self::Recommended),
            v => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n >= 1)
                .map(Self::Fixed)
                .ok_or_else(|| format!("`{key}` must be a positive integer or \"max\", got {v}")),
        }
    }

    fn to_wire(self) -> Value {
        match self {
            Self::Fixed(n) => json!(n),
            Self::Max => json!("max"),
            Self::Recommended => json!("recommended"),
        }
    }

    /// The value, with `Max` / `Recommended` read as the advertised `(max, recommended)`
    /// (`fallback` when nothing is advertised — the request then falls back with the reason
    /// named, never a failure).
    fn resolve(self, advertised: Option<(u32, u32)>, fallback: u32) -> u32 {
        match self {
            Self::Fixed(n) => n,
            Self::Max => advertised.map_or(fallback, |(max, _)| max).max(1),
            Self::Recommended => advertised.map_or(fallback, |(_, rec)| rec).max(1),
        }
    }
}

/// One option a benchmark runs every prompt under (`SPECULATIVE_BENCH_OPTIONS`): either a
/// speculative option exactly as the request wire spells it (`"off"`, `"auto"`,
/// `{"proposer", "depth": N}`), verified linearly — every pre-SW-7200 option — an adaptive `auto`
/// option with an explicit verify layout `{"mode": "auto", "verify": "linear" | {"tree":
/// {"max_rows": N | "max"}}}` (SW-7430: exercises SW-7354's adaptive tree resizing under
/// [`Speculative::Auto`]), or a **path** (SW-7200) `{"proposer", "depth": N | "max" |
/// "recommended", "verify": "linear" | {"tree": {"max_rows": N | "max"}}}` whose `"max"` reads the
/// loaded model's advertised bound and `"recommended"` its recommended depth, so a campaign row
/// asks for the verify bound — or the depth `auto` runs — on each backend without naming it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchOption {
    /// A request-wire speculative option, verified linearly.
    Plain(Speculative),
    /// Adaptive `auto` speculation paired with a verify layout (SW-7430).
    Auto {
        /// `None` verifies linearly; `Some` asks for an adaptive tree bounded by this many rows.
        tree_rows: Option<BenchBound>,
    },
    /// A proposer at a depth, under a verify layout.
    Path {
        /// The proposal source.
        proposer: SpeculativeProposer,
        /// Drafts per verify pass.
        depth: BenchBound,
        /// `None` verifies linearly; `Some` asks for a tree of at most this many rows.
        tree_rows: Option<BenchBound>,
    },
}

impl From<Speculative> for BenchOption {
    fn from(speculative: Speculative) -> Self {
        Self::Plain(speculative)
    }
}

impl PartialEq<Speculative> for BenchOption {
    fn eq(&self, other: &Speculative) -> bool {
        *self == Self::Plain(*other)
    }
}

fn parse_verify_wire(value: Option<&Value>) -> Result<Option<BenchBound>, String> {
    match value {
        None => Ok(None),
        Some(Value::String(s)) if s == "linear" => Ok(None),
        Some(Value::Object(verify)) if verify.len() == 1 && verify.contains_key("tree") => {
            let tree = verify["tree"]
                .as_object()
                .filter(|t| t.len() == 1 && t.contains_key("max_rows"))
                .ok_or("`verify.tree` must be {\"max_rows\": N | \"max\"}")?;
            Ok(Some(BenchBound::from_wire(&tree["max_rows"], "max_rows")?))
        }
        Some(other) => Err(format!(
            "`verify` must be \"linear\" or {{\"tree\": {{\"max_rows\": N | \"max\"}}}}, got {other}"
        )),
    }
}

impl BenchOption {
    /// Parse one option (see the type docs), naming what was wrong on a refusal.
    pub fn from_wire(value: &Value) -> Result<Self, String> {
        if let Some(map) = value
            .as_object()
            .filter(|map| map.contains_key("mode") && map.contains_key("verify"))
        {
            if let Some(extra) = map
                .keys()
                .find(|k| !["mode", "verify"].contains(&k.as_str()))
            {
                return Err(format!("unexpected option field `{extra}`"));
            }
            if map.get("mode").and_then(Value::as_str) != Some("auto") {
                return Err(format!(
                    "`verify` with `mode` requires `mode: \"auto\"`, got {}",
                    map["mode"]
                ));
            }
            let tree_rows = parse_verify_wire(map.get("verify"))?;
            return Ok(Self::Auto { tree_rows });
        }
        let path = value.as_object().filter(|map| {
            map.contains_key("verify") || map.get("depth").is_some_and(Value::is_string)
        });
        let Some(map) = path else {
            return serde_json::from_value(value.clone())
                .map(Self::Plain)
                .map_err(|e| e.to_string());
        };
        if let Some(extra) = map
            .keys()
            .find(|k| !["proposer", "depth", "verify"].contains(&k.as_str()))
        {
            return Err(format!("unexpected option field `{extra}`"));
        }
        let proposer = map
            .get("proposer")
            .and_then(Value::as_str)
            .ok_or("an option path needs a string `proposer`")?
            .parse::<SpeculativeProposer>()
            .map_err(|e| e.to_string())?;
        let depth = BenchBound::from_wire(map.get("depth").unwrap_or(&Value::Null), "depth")?;
        let tree_rows = parse_verify_wire(map.get("verify"))?;
        Ok(Self::Path {
            proposer,
            depth,
            tree_rows,
        })
    }

    /// The option as written (a plain option in the request wire form).
    pub fn to_wire(&self) -> Value {
        match *self {
            Self::Plain(speculative) => json!(speculative),
            Self::Auto { tree_rows } => json!({
                "mode": "auto",
                "verify": tree_rows.map_or(json!("linear"), |rows| {
                    json!({"tree": {"max_rows": rows.to_wire()}})
                }),
            }),
            Self::Path {
                proposer,
                depth,
                tree_rows,
            } => json!({
                "proposer": proposer,
                "depth": depth.to_wire(),
                "verify": tree_rows.map_or(json!("linear"), |rows| {
                    json!({"tree": {"max_rows": rows.to_wire()}})
                }),
            }),
        }
    }

    /// The speculative option and verify layout a request under this option carries on a model
    /// advertising `caps`: `"max"` reads the advertised bound; a proposer or tree the model does
    /// not advertise is still requested (at depth 1 / [`core_llm::MAX_TREE_ROWS`]), so the
    /// request falls back with the reason named in its report instead of the row going missing.
    pub fn request(&self, caps: &TextLlmCapabilities) -> (Speculative, SpeculativeVerify) {
        let resolve_verify = |tree_rows: Option<BenchBound>| {
            tree_rows.map_or(SpeculativeVerify::Linear, |rows| SpeculativeVerify::Tree {
                max_rows: rows.resolve(
                    caps.tree_verify.map(|t| (t.max_rows, t.max_rows)),
                    core_llm::MAX_TREE_ROWS,
                ),
            })
        };
        match *self {
            Self::Plain(speculative) => (speculative, SpeculativeVerify::Linear),
            Self::Auto { tree_rows } => (Speculative::Auto, resolve_verify(tree_rows)),
            Self::Path {
                proposer,
                depth,
                tree_rows,
            } => {
                let advertised = caps
                    .proposer(proposer)
                    .map(|c| (c.max_depth, c.recommended_depth));
                let depth = depth.resolve(advertised, 1);
                (
                    Speculative::proposer(proposer, depth),
                    resolve_verify(tree_rows),
                )
            }
        }
    }
}

/// FNV-1a (64-bit) over the little-endian bytes of each streamed token id, as 16 hex digits plus
/// the count (`<hex>:<n>`): a compact token-stream identity for comparing bench rows across
/// campaign rows (a kernel switch on/off, MTP off/on). Not a cryptographic digest.
pub fn token_stream_digest(tokens: &[(u32, String)]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for (id, _) in tokens {
        for byte in id.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}:{}", tokens.len())
}

/// The row keys the harness writes beyond the pre-epic schema (SW-7200/SW-F356/SW-F357/SW-7352
/// per-path telemetry): the baseline driver predates them, so a schema comparison leaves them out.
pub const BENCH_PATH_ROW_KEYS: [&str; 17] = [
    "speculative",
    "verify",
    "wall_ms",
    "draft_ms",
    "target_verify_ms",
    "decide_host_ms",
    "commit_ms",
    "sampler_path",
    "sampling",
    "constraint",
    "draft",
    "draft_time",
    "tree_verify",
    "peak_memory_bytes",
    "prefix_checkpoints",
    "adaptive_speculative",
    "token_digest",
];

/// The document keys the harness writes beyond the pre-epic schema (SW-7200/SW-7352/SW-7430).
pub const BENCH_PATH_DOCUMENT_KEYS: [&str; 4] = [
    "memory",
    "prompt_set",
    "constraint",
    "draft_lm_head_quantize",
];

/// What a benchmark run measures and labels.
#[derive(Clone, Debug)]
pub struct BenchConfig {
    /// The model label recorded verbatim (a snapshot name, a fixture name).
    pub model: String,
    /// The backend label recorded verbatim (`candle-cpu`, `candle-cuda`, `mlx`).
    pub backend: String,
    /// Tokens generated per row.
    pub max_new_tokens: u32,
    /// The sampling every row runs under (seed pinned to 0): [`Sampling::greedy`] for the
    /// greedy baseline, or a seeded stochastic setting — the product's `auto` + temperature path.
    pub sampling: Sampling,
    /// Whether `sampling` was explicitly specified (`SPECULATIVE_BENCH_SAMPLING`) and should
    /// override prompt-set sampling defaults (SW-7352).
    pub sampling_override: bool,
    /// Optional output constraint override (`SPECULATIVE_BENCH_CONSTRAINT`, SW-7352).
    pub constraint: Option<BenchConstraint>,
    /// The options each prompt runs under, in row order.
    pub options: Vec<BenchOption>,
    /// Run each (prompt, option) once untimed before its measured repeats (see
    /// [`BENCH_WARMUP_PROMPT`] for which request the warm-up sends).
    pub warmup: bool,
    /// Measured repeats per (prompt, option), at least one.
    pub repeats: u32,
    /// The reasoning setting every request (warm-ups included) carries.
    pub thinking: BenchThinking,
    /// Which prompt set this benchmark config targets (`SPECULATIVE_BENCH_PROMPT_SET`).
    pub prompt_set: BenchPromptSet,
    /// Optional policy override applied to every request (`SPECULATIVE_BENCH_PREFIX_CHECKPOINTS`).
    pub prefix_checkpoints: Option<PrefixCheckpointMode>,
}

/// One measured repeat of a [`BenchRow`].
#[derive(Clone, Debug, PartialEq)]
pub struct BenchSample {
    /// Wall time from the `generate` call to the first streamed token.
    pub ttft_ms: Option<f64>,
    /// Prefill time.
    pub prefill_ms: f64,
    /// Decode time.
    pub decode_ms: f64,
    /// `generated_tokens / decode` seconds.
    pub decode_tok_s: Option<f64>,
    /// Tokens generated.
    pub generated_tokens: u32,
    /// Prompt tokens this repeat restored from the cross-turn prefix cache (`None` without a
    /// decode report).
    pub prefix_hit_tokens: Option<u64>,
    /// Wall time of the whole request, from the `generate` call to its return (SW-7200).
    pub wall_ms: Option<f64>,
    /// The proposer's summed wall time ([`DecodeReport::draft_time`]); `None` when no proposer
    /// call ran or the backend does not time it.
    pub draft_ms: Option<f64>,
    /// Summed target verify/decode forward wall time ([`DecodeReport::target_verify_ms`], SW-7352).
    pub target_verify_ms: Option<f64>,
    /// Summed host-side decision/transfer wall time ([`DecodeReport::decide_host_ms`], SW-7352).
    pub decide_host_ms: Option<f64>,
    /// Summed proposer/rollback/tree-commit wall time ([`DecodeReport::commit_ms`], SW-7352).
    pub commit_ms: Option<f64>,
    /// Bytes in use as the request began ([`BenchMemory`]); `None` without a reader.
    pub memory_before_bytes: Option<u64>,
    /// The most bytes in use while it ran; `None` without a reader.
    pub peak_memory_bytes: Option<u64>,
}

impl BenchSample {
    /// The sample as its JSON object (keys as in the [`BenchRow`] schema's `samples`).
    pub fn to_json(&self) -> Value {
        json!({
            "ttft_ms": self.ttft_ms,
            "decode_tok_s": self.decode_tok_s,
            "prefill_ms": self.prefill_ms,
            "decode_ms": self.decode_ms,
            "generated_tokens": self.generated_tokens,
            "prefix_hit_tokens": self.prefix_hit_tokens,
            "wall_ms": self.wall_ms,
            "draft_ms": self.draft_ms,
            "target_verify_ms": self.target_verify_ms,
            "decide_host_ms": self.decide_host_ms,
            "commit_ms": self.commit_ms,
            "memory_before_bytes": self.memory_before_bytes,
            "peak_memory_bytes": self.peak_memory_bytes,
        })
    }
}

/// Summary of one measured series across a row's repeats.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchStats {
    /// Values summarized (repeats that produced the value).
    pub n: usize,
    /// Arithmetic mean.
    pub mean: f64,
    /// Smallest value.
    pub min: f64,
    /// Largest value.
    pub max: f64,
    /// Sample standard deviation (Bessel-corrected, `n - 1`); `None` for a single value.
    pub stddev: Option<f64>,
}

impl BenchStats {
    /// The summary of `values`, or `None` when there are none.
    pub fn of(values: &[f64]) -> Option<Self> {
        let n = values.len();
        if n == 0 {
            return None;
        }
        let mean = values.iter().sum::<f64>() / n as f64;
        let variance = |n: usize| values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        Some(Self {
            n,
            mean,
            min: values.iter().copied().fold(f64::INFINITY, f64::min),
            max: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            stddev: (n > 1).then(|| variance(n - 1).sqrt()),
        })
    }

    /// `{"n", "mean", "min", "max", "stddev"}` for `values`, or `null` when there are none.
    pub fn json_of(values: &[f64]) -> Value {
        Self::of(values).map_or(
            Value::Null,
            |s| json!({"n": s.n, "mean": s.mean, "min": s.min, "max": s.max, "stddev": s.stddev}),
        )
    }
}

/// One benchmarked (prompt, option): its telemetry and every measured repeat. Timings come from
/// the provider's own [`GenerationTimings`](core_llm::GenerationTimings) when it reports them
/// (`timing_source = backend`), else from the wall clock around `generate` (`wall`).
///
/// # JSON schema ([`BENCH_SCHEMA`])
///
/// This is the one place the row schema is defined; [`BenchDocument::to_json`] wraps the rows, and
/// both backends' entry points (and the pre-epic baseline driver, which copies it) emit exactly
/// these keys. A field the provider does not report is `null`.
///
/// | key | meaning |
/// |-----|---------|
/// | `prompt_id`, `class` | the prompt and `predictable` / `open_ended` |
/// | `requested` | the option sent (`"off"`, `"auto"`, `{"proposer", "depth"}`) |
/// | `thinking` | the reasoning setting the request carried ([`BenchThinking::label`]) |
/// | `proposer`, `path`, `draft_tokens` | [`DecodeReport`]'s proposer label, decode path and depth |
/// | `prompt_tokens`, `generated_tokens` | token counts |
/// | `token_digest` | [`token_stream_digest`] of the first repeat's streamed token ids (`<fnv1a64 hex>:<count>`); greedy rows of one prompt that differ only in a kernel switch or `off` vs `mtp` carry the same digest |
/// | `repeats` | measured repeats (the length of `samples`) |
/// | `ttft_ms`, `decode_tok_s`, `prefill_ms`, `decode_ms` | [`BenchStats`] over the repeats: `{"n", "mean", "min", "max", "stddev"}` (`stddev` `null` for one repeat; the whole object `null` when no repeat produced the value) |
/// | `timing_source` | `backend` or `wall` |
/// | `target_forwards`, `prefill_forwards`, `verify_steps`, `replay_forwards`, `discarded_forwards` | [`DecodeReport`] forward counts |
/// | `proposed_tokens`, `accepted_tokens`, `mean_accepted_length` | draft accounting ([`DecodeReport::mean_accepted_length`]) |
/// | `speculative_demoted_at` | tokens generated when `auto` stopped drafting for the rest of the request ([`DecodeReport::speculative_demoted_at`]); `null` when the request ended drafting |
/// | `speculative_monitor` | the last window `auto`'s monitor judged ([`DecodeReport::speculative_monitor`]): `{"window", "basis", "demoted", "verifies", "accepted", "mean_accepted_length", "timed_steps", "plain_step_ms", "verify_step_ms", "verify_cost_ratio", "gain"}` (`plain_step_ms` … `gain` `null` when not measured); `null` when no window was judged |
/// | `prefix_cache` | `{"path", "reason"}` — [`DecodeReport::prefix_cache`] |
/// | `prefix_hit_tokens` | prompt tokens restored from the prefix cache |
/// | `sampler`, `kv_cache`, `attention` | [`DecodeReport`] labels |
/// | `cuda_graphs` | [`CudaGraphsReport::path`](core_llm::CudaGraphsReport::path) |
/// | `graph_path` | [`DecodeReport::graph_path`] |
/// | `fused` | `{"path", "reason"}` — [`DecodeReport::fused_primitives`] |
/// | `fallbacks` | [`DecodeReport::fallbacks`] |
/// | `samples` | one object per repeat: `ttft_ms`, `decode_tok_s`, `prefill_ms`, `decode_ms`, `generated_tokens`, `prefix_hit_tokens`, and (SW-7200) `wall_ms`, `draft_ms`, `memory_before_bytes`, `peak_memory_bytes` |
///
/// SW-7200 adds the per-path keys ([`BENCH_PATH_ROW_KEYS`]; the pre-epic driver writes none of
/// them):
///
/// | key | meaning |
/// |-----|---------|
/// | `speculative`, `verify` | the speculative option and verify layout the request carried — `requested` with any `"max"` read from the advertised bound |
/// | `wall_ms` | [`BenchStats`] of the whole request's wall time (`generate` call to return) |
/// | `draft_ms` | [`BenchStats`] of the proposer's summed wall time per repeat ([`DecodeReport::draft_time`]) |
/// | `draft` | `{"source", "format", "precision"}` — [`DecodeReport::draft`] — or `null` |
/// | `draft_time` | the first repeat's `{"calls", "host_synchronized_calls", "total_ms", "per_call_ms"}`; `null` when no proposer call ran or the backend does not time it |
/// | `tree_verify` | [`TreeVerifyReport`](core_llm::TreeVerifyReport)'s counters plus `rows_per_pass`, `accepted_per_pass`, `rows_per_tree_pass`, `accepted_per_tree_pass`; `null` unless the tree ran |
/// | `peak_memory_bytes` | [`BenchStats`] of each repeat's peak bytes in use ([`BenchMemory`]); `null` without a reader |
///
/// Every key above `samples` but the timing statistics is the **first** measured repeat's (the
/// repeat the warm-up isolation covers, [`BENCH_WARMUP_PROMPT`]). With a prefix cache on, later
/// repeats restore the earlier repeats' prompt — each sample's `prefix_hit_tokens` shows it — so a
/// cold-prefill TTFT comes from a run with `prefix_cache_bytes` 0 (the entry points' default).
#[derive(Clone, Debug, PartialEq)]
pub struct BenchRow {
    /// The prompt's id.
    pub prompt_id: String,
    /// Its class.
    pub class: PromptClass,
    /// The option requested.
    pub requested: BenchOption,
    /// The speculative option the request carried (`requested` with `"max"` resolved).
    pub speculative: Speculative,
    /// The verify layout the request carried.
    pub verify: SpeculativeVerify,
    /// The reasoning setting the request carried.
    pub thinking: BenchThinking,
    /// The effective sampling setting the request carried (SW-7352).
    pub sampling: Sampling,
    /// The effective constraint label (`"none"`, `"json"`, `"json_schema"`, SW-7352).
    pub constraint: &'static str,
    /// Prompt tokens.
    pub prompt_tokens: u32,
    /// Tokens the first repeat generated.
    pub generated_tokens: u32,
    /// `backend` or `wall` (the first repeat's).
    pub timing_source: &'static str,
    /// [`token_stream_digest`] of the first repeat's streamed token ids (SW-6139): two rows of one
    /// prompt under greedy sampling that differ only in a kernel switch (or in `off` vs `mtp`)
    /// must carry the same digest.
    pub token_digest: String,
    /// The first repeat's decode report (`None` when the provider reports none).
    pub report: Option<DecodeReport>,
    /// Every measured repeat, in run order.
    pub samples: Vec<BenchSample>,
}

impl BenchRow {
    /// The row as its JSON object (the schema above).
    pub fn to_json(&self) -> Value {
        let report = self.report.as_ref();
        let series = |f: fn(&BenchSample) -> Option<f64>| {
            BenchStats::json_of(&self.samples.iter().filter_map(f).collect::<Vec<_>>())
        };
        let path_json = |p: &core_llm::PathReport| json!({"path": p.path, "reason": p.reason});
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let peaks: Vec<f64> = self
            .samples
            .iter()
            .filter_map(|s| s.peak_memory_bytes.map(|b| b as f64))
            .collect();
        let mut row = json!({
            "prompt_id": self.prompt_id,
            "class": self.class.label(),
            "requested": self.requested.to_wire(),
            "thinking": self.thinking.label(),
            "proposer": report.map(|r| r.proposer.label()),
            "path": report.map(|r| r.path.clone()),
            "draft_tokens": report.and_then(|r| r.draft_tokens),
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "token_digest": self.token_digest,
            "repeats": self.samples.len(),
            "ttft_ms": series(|s| s.ttft_ms),
            "decode_tok_s": series(|s| s.decode_tok_s),
            "prefill_ms": series(|s| Some(s.prefill_ms)),
            "decode_ms": series(|s| Some(s.decode_ms)),
            "timing_source": self.timing_source,
            "target_forwards": report.map(|r| r.target_forwards),
            "prefill_forwards": report.map(|r| r.prefill_forwards),
            "verify_steps": report.map(|r| r.verify_steps),
            "replay_forwards": report.map(|r| r.replay_forwards),
            "discarded_forwards": report.map(|r| r.discarded_forwards),
            "speculative_demoted_at": report.and_then(|r| r.speculative_demoted_at),
            "speculative_monitor": report.and_then(|r| r.speculative_monitor).map(monitor_json),
            "proposed_tokens": report.map(|r| r.proposed_tokens),
            "accepted_tokens": report.map(|r| r.accepted_tokens),
            "mean_accepted_length": report.and_then(DecodeReport::mean_accepted_length),
            "prefix_cache": report.map(|r| path_json(&r.prefix_cache)),
            "prefix_hit_tokens": report.map(|r| r.prefix_hit_tokens),
            "sampler": report.map(|r| r.sampler.clone()),
            "kv_cache": report.map(|r| r.kv_cache.clone()),
            "attention": report.map(|r| r.attention.clone()),
            "cuda_graphs": report.map(|r| r.cuda_graphs.path.clone()),
            "graph_path": report.map(|r| r.graph_path.clone()),
            "fused": report.map(|r| path_json(&r.fused_primitives)),
            "fallbacks": report.map(|r| r.fallbacks.clone()),
            "samples": self.samples.iter().map(BenchSample::to_json).collect::<Vec<_>>(),
        });
        let tree = report.and_then(|r| r.tree_verify).map(|t| {
            json!({
                "max_rows": t.max_rows,
                "passes": t.passes,
                "tree_passes": t.tree_passes,
                "rows_verified": t.rows_verified,
                "tree_rows_verified": t.tree_rows_verified,
                "tree_accepted_tokens": t.tree_accepted_tokens,
                "max_rows_per_pass": t.max_rows_per_pass,
                "accepted_tokens": t.accepted_tokens,
                "peak_workspace_bytes": t.peak_workspace_bytes,
                "rows_per_pass": t.rows_per_pass(),
                "accepted_per_pass": t.accepted_per_pass(),
                "rows_per_tree_pass": t.rows_per_tree_pass(),
                "accepted_per_tree_pass": t.accepted_per_tree_pass(),
            })
        });
        let draft_time = report.and_then(|r| r.draft_time).map(|t| {
            json!({
                "calls": t.calls,
                "host_synchronized_calls": t.host_synchronized_calls,
                "total_ms": ms(t.total),
                "per_call_ms": t.per_call().map(ms),
            })
        });
        let draft = report
            .and_then(|r| r.draft.as_ref())
            .map(|d| json!({"source": d.source, "format": d.format, "precision": d.precision}));
        let prefix_checkpoints = report
            .and_then(|r| r.prefix_checkpoints.as_ref())
            .map(|pc| {
                json!({
                    "policy": pc.policy,
                    "reused_tokens": pc.reused_tokens,
                    "reread_tokens": pc.reread_tokens,
                    "matched_kind": pc.matched_kind,
                    "checkpoints_captured": pc.checkpoints_captured,
                    "captured_bytes": pc.captured_bytes,
                    "restore_ms": ms(pc.restore_time),
                    "capture_ms": ms(pc.capture_time),
                    "resident_bytes": pc.resident_bytes,
                    "protected_bytes": pc.protected_bytes,
                    "evicted_entries": pc.evicted_entries,
                    "fallbacks": pc.fallbacks,
                })
            });
        let adaptive_speculative = report
            .and_then(|r| r.adaptive_speculative.as_ref())
            .map(core_llm::AdaptiveSpeculativeReport::to_wire_json);
        // The SW-7200/SW-F356/SW-F357/SW-7352 per-path keys (`BENCH_PATH_ROW_KEYS`), added beside
        // the pre-epic schema.
        let path_keys = [
            ("speculative", json!(self.speculative)),
            ("verify", json!(self.verify)),
            ("wall_ms", series(|s| s.wall_ms)),
            ("draft_ms", series(|s| s.draft_ms)),
            ("target_verify_ms", series(|s| s.target_verify_ms)),
            ("decide_host_ms", series(|s| s.decide_host_ms)),
            ("commit_ms", series(|s| s.commit_ms)),
            (
                "sampler_path",
                json!(report.map(DecodeReport::sampler_path)),
            ),
            ("sampling", sampling_json(&self.sampling)),
            ("constraint", json!(self.constraint)),
            ("draft", draft.unwrap_or(Value::Null)),
            ("draft_time", draft_time.unwrap_or(Value::Null)),
            ("tree_verify", tree.unwrap_or(Value::Null)),
            ("peak_memory_bytes", BenchStats::json_of(&peaks)),
            (
                "prefix_checkpoints",
                prefix_checkpoints.unwrap_or(Value::Null),
            ),
            (
                "adaptive_speculative",
                adaptive_speculative.unwrap_or(Value::Null),
            ),
        ];
        if let Some(object) = row.as_object_mut() {
            for (key, value) in path_keys {
                object.insert(key.into(), value);
            }
        }
        row
    }
}

/// A monitor decision as its bench-row object (see [`BenchRow`]'s `speculative_monitor`).
fn monitor_json(d: core_llm::MonitorDecision) -> Value {
    let ms = |ns: u64| ns as f64 / 1e6;
    json!({
        "window": d.window,
        "basis": d.basis.label(),
        "demoted": d.demoted,
        "verifies": d.verifies,
        "accepted": d.accepted,
        "mean_accepted_length": d.mean_accepted_length(),
        "timed_steps": d.timed_steps,
        "plain_step_ms": d.plain_step_ns.map(ms),
        "verify_step_ms": (d.timed_steps > 0).then(|| ms(d.timed_ns) / f64::from(d.timed_steps)),
        "verify_cost_ratio": d.verify_cost_ratio(),
        "gain": d.gain(),
    })
}

/// A finished benchmark run: the configuration, what the load settled, and every row.
#[derive(Clone, Debug)]
pub struct BenchDocument {
    /// What was measured.
    pub config: BenchConfig,
    /// The provider's [`TextLlm::load_report`] (`None` when it reports none).
    pub load: Option<LoadReport>,
    /// The provider's capabilities (the `thinking` block records its reasoning support).
    pub capabilities: TextLlmCapabilities,
    /// The checkout and runtime switches the run measured ([`BenchProvenance`]).
    pub provenance: BenchProvenance,
    /// One row per (prompt, option), prompt-major.
    pub rows: Vec<BenchRow>,
    /// The memory reader's `{"source", "peak"}` (SW-7200), or `null` without one.
    pub memory: Value,
    /// Optional load-time shadow `lm_head` quantization (`LoadSpec::draft_lm_head_quantize`,
    /// `SPECULATIVE_BENCH_DRAFT_LM_HEAD_QUANTIZE`, SW-7430); `None` when disabled or unset.
    pub draft_lm_head_quantize: Option<Quantize>,
}

/// The `load` object of a benchmark document ([`BenchDocument::to_json`]).
pub(crate) fn load_report_json(report: &LoadReport) -> Value {
    json!({
        "prefix_cache_bytes": report.prefix_cache_bytes,
        "draft": report.draft.as_ref().map(|d| json!({"source": d.source, "refusal": d.refusal})),
        "cuda_graphs": report.cuda_graphs,
        "fallbacks": report.fallbacks,
    })
}

fn bench_quantize_label(q: Quantize) -> &'static str {
    match q {
        Quantize::Q4 => "q4",
        Quantize::Q8 => "q8",
        Quantize::Nvfp4 => "nvfp4",
    }
}

impl BenchDocument {
    /// The baseline-format JSON document ([`BENCH_SCHEMA`]): `schema`, `model`, `backend`,
    /// `max_new_tokens`, `sampling` ([`sampling_json`]), `thinking` ([`BenchThinking::to_json`]),
    /// `warmup`, `repeats`, `options`, `load` (`{"prefix_cache_bytes", "draft": {"source",
    /// "refusal"} | null, "cuda_graphs", "fallbacks"}` from the load report — the settled
    /// prefix-cache budget and what became of a named draft / MTP head — or `null`), `provenance`
    /// ([`BenchProvenance::to_json`]), `rows` ([`BenchRow`]'s schema), `memory`, `prompt_set`,
    /// `constraint`, and `draft_lm_head_quantize` (`"q8"`, `"q4"`, or `null`).
    pub fn to_json(&self) -> Value {
        let load = self.load.as_ref().map(load_report_json);
        json!({
            "schema": BENCH_SCHEMA,
            "model": self.config.model,
            "backend": self.config.backend,
            "max_new_tokens": self.config.max_new_tokens,
            "sampling": sampling_json(&self.config.sampling),
            "thinking": self.config.thinking.to_json(&self.capabilities),
            "warmup": self.config.warmup,
            "repeats": self.config.repeats,
            "options": self.config.options.iter().map(BenchOption::to_wire).collect::<Vec<_>>(),
            "load": load,
            "provenance": self.provenance.to_json(),
            "rows": self.rows.iter().map(BenchRow::to_json).collect::<Vec<_>>(),
            "memory": self.memory,
            "prompt_set": self.config.prompt_set.label(),
            "constraint": self.config.constraint.map(BenchConstraint::label),
            "draft_lm_head_quantize": self.draft_lm_head_quantize.map(bench_quantize_label),
        })
    }

    /// Write the document to `path`, refusing to overwrite an existing file (a sealed baseline is
    /// never replaced by accident).
    pub fn write_new(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        let text = serde_json::to_string_pretty(&self.to_json()).map_err(std::io::Error::other)?;
        file.write_all(text.as_bytes())?;
        file.write_all(b"\n")
    }
}

/// One measured generation as a [`BenchSample`], with its timing source.
pub(crate) fn bench_sample(run: &Observed) -> (BenchSample, &'static str) {
    let (prefill, decode, timing_source) = match run.timings {
        Some(t) => (t.prefill, t.decode, "backend"),
        None => {
            let ttft = run.ttft.unwrap_or(run.wall);
            (ttft, run.wall.saturating_sub(ttft), "wall")
        }
    };
    let decode_s = decode.as_secs_f64();
    let sample = BenchSample {
        ttft_ms: run.ttft.map(|d| d.as_secs_f64() * 1e3),
        prefill_ms: prefill.as_secs_f64() * 1e3,
        decode_ms: decode_s * 1e3,
        decode_tok_s: (decode_s > 0.0).then(|| f64::from(run.generated) / decode_s),
        generated_tokens: run.generated,
        prefix_hit_tokens: run.report.as_ref().map(|r| r.prefix_hit_tokens),
        wall_ms: Some(run.wall.as_secs_f64() * 1e3),
        draft_ms: run.report.as_ref().and_then(DecodeReport::draft_ms),
        target_verify_ms: run.report.as_ref().and_then(DecodeReport::target_verify_ms),
        decide_host_ms: run.report.as_ref().and_then(DecodeReport::decide_host_ms),
        commit_ms: run.report.as_ref().and_then(DecodeReport::commit_ms),
        memory_before_bytes: run.memory.before,
        peak_memory_bytes: run.memory.peak,
    };
    (sample, timing_source)
}

/// Run the benchmark: every prompt under every option in `config.options`, under
/// `config.sampling` and `config.thinking` — an untimed warm-up (when `config.warmup`;
/// [`BENCH_WARMUP_PROMPT`] says which request) and then `config.repeats` measured runs — one
/// [`BenchRow`] each. Fails on the first request the provider refuses or cannot generate — a
/// benchmark row that silently went missing would read as coverage. The document's provenance
/// records the checkout and environment with no backend switches; an entry point replaces it with
/// its backend's ([`run_speculative_bench_from_env`]).
pub fn run_speculative_bench(
    provider: &dyn TextLlm,
    prompts: &[BenchPrompt],
    config: &BenchConfig,
) -> Result<BenchDocument, String> {
    run_speculative_bench_with(provider, prompts, config, None)
}

/// [`run_speculative_bench`] with a backend memory reader (SW-7200): every measured repeat records
/// the bytes in use as it began and its peak ([`BenchMemory`]); the warm-up is not read.
pub fn run_speculative_bench_with(
    provider: &dyn TextLlm,
    prompts: &[BenchPrompt],
    config: &BenchConfig,
    memory: Option<&BenchMemory<'_>>,
) -> Result<BenchDocument, String> {
    if config.repeats == 0 {
        return Err("a benchmark row needs at least one measured repeat".into());
    }
    let load = provider.load_report();
    let isolated_warmup = load
        .as_ref()
        .and_then(|r| r.prefix_cache_bytes)
        .is_some_and(|bytes| bytes > 0);
    let warmup_prompt = BenchPrompt::user("warmup", PromptClass::OpenEnded, BENCH_WARMUP_PROMPT);
    let capabilities = provider.descriptor().capabilities.clone();
    let config_constraint = match config.constraint {
        Some(c) => Some(c.into_constraint()?),
        None => None,
    };
    let resolve_thinking = |prompt: &BenchPrompt| -> BenchThinking {
        if config.thinking != BenchThinking::Default {
            return config.thinking;
        }
        match prompt.thinking {
            Some(BenchThinking::On) if !capabilities.supports_thinking => BenchThinking::Default,
            Some(BenchThinking::Effort(_)) if !capabilities.supports_reasoning_effort => {
                if capabilities.supports_thinking {
                    BenchThinking::On
                } else {
                    BenchThinking::Default
                }
            }
            Some(thinking) => thinking,
            None => BenchThinking::Default,
        }
    };
    let request = |prompt: &BenchPrompt, option: &BenchOption, is_isolated_warmup: bool| {
        let (speculative, verify) = option.request(&capabilities);
        let sampling = if is_isolated_warmup || config.sampling_override {
            config.sampling
        } else {
            prompt.sampling.unwrap_or(config.sampling)
        };
        let mut req = bench_request(prompt, speculative, &sampling, config.max_new_tokens);
        req.speculative_verify = verify;
        req.constraint = if is_isolated_warmup {
            None
        } else {
            match &config_constraint {
                Some(override_constraint) => override_constraint.clone(),
                None => prompt.constraint.clone(),
            }
        };
        req.prefix_checkpoints = match config.prefix_checkpoints {
            Some(PrefixCheckpointMode::Off) => Some(PrefixCheckpointPolicy::off()),
            Some(PrefixCheckpointMode::Auto) => Some(
                prompt
                    .prefix_checkpoints
                    .unwrap_or_else(PrefixCheckpointPolicy::auto),
            ),
            None => prompt.prefix_checkpoints,
        };
        let thinking = resolve_thinking(prompt);
        thinking.apply(&mut req);
        (req, thinking, sampling)
    };
    let mut rows = Vec::with_capacity(prompts.len() * config.options.len());
    if config.prompt_set == BenchPromptSet::PrefixCheckpoints {
        struct Cell {
            req: TextLlmRequest,
            thinking: BenchThinking,
            sampling: Sampling,
            first: Option<(Observed, &'static str)>,
            samples: Vec<BenchSample>,
        }
        let mut cells: Vec<Vec<Cell>> = prompts
            .iter()
            .map(|prompt| {
                config
                    .options
                    .iter()
                    .map(|option| {
                        let (req, thinking, sampling) = request(prompt, option, false);
                        Cell {
                            req,
                            thinking,
                            sampling,
                            first: None,
                            samples: Vec::with_capacity(config.repeats as usize),
                        }
                    })
                    .collect()
            })
            .collect();
        for (o_idx, option) in config.options.iter().enumerate() {
            let opt_tag = option.to_wire();
            if config.warmup {
                let (warm, _, _) = request(&warmup_prompt, option, true);
                observe(provider, &warm).map_err(|e| format!("{opt_tag} warm-up: {e}"))?;
            }
            for repeat in 0..config.repeats {
                // Start every repeat and option from a clean prefix cache so multi-turn sequences
                // (`turn1 -> turn1_edited`, `doc_q1 -> doc_q2`) never contaminate later repeats.
                provider.clear_prefix_cache();
                for (p_idx, prompt) in prompts.iter().enumerate() {
                    let cell = &mut cells[p_idx][o_idx];
                    let tag = format!("[{}] {}", prompt.id, opt_tag);
                    let run = observe_with(provider, &cell.req, memory)
                        .map_err(|e| format!("{tag} repeat {repeat}: {e}"))?;
                    let (sample, timing_source) = bench_sample(&run);
                    cell.samples.push(sample);
                    cell.first.get_or_insert((run, timing_source));
                }
            }
        }
        for (p_idx, prompt) in prompts.iter().enumerate() {
            for (o_idx, option) in config.options.iter().enumerate() {
                let cell = &mut cells[p_idx][o_idx];
                let (run, timing_source) = cell.first.take().expect("at least one repeat ran");
                rows.push(BenchRow {
                    prompt_id: prompt.id.clone(),
                    class: prompt.class,
                    requested: *option,
                    speculative: cell.req.speculative_mode(),
                    verify: cell.req.speculative_verify,
                    thinking: cell.thinking,
                    sampling: cell.sampling,
                    constraint: constraint_label(cell.req.constraint.as_ref()),
                    prompt_tokens: run.prompt_tokens,
                    generated_tokens: run.generated,
                    timing_source,
                    token_digest: token_stream_digest(&run.tokens),
                    report: run.report,
                    samples: std::mem::take(&mut cell.samples),
                });
            }
        }
    } else {
        for prompt in prompts {
            for option in &config.options {
                let (req, thinking, sampling) = request(prompt, option, false);
                let tag = format!("[{}] {}", prompt.id, option.to_wire());
                if config.warmup {
                    let warm = if isolated_warmup {
                        request(&warmup_prompt, option, true).0
                    } else {
                        req.clone()
                    };
                    observe(provider, &warm).map_err(|e| format!("{tag} warm-up: {e}"))?;
                }
                let mut first = None;
                let mut samples = Vec::with_capacity(config.repeats as usize);
                for repeat in 0..config.repeats {
                    let run = observe_with(provider, &req, memory)
                        .map_err(|e| format!("{tag} repeat {repeat}: {e}"))?;
                    let (sample, timing_source) = bench_sample(&run);
                    samples.push(sample);
                    first.get_or_insert((run, timing_source));
                }
                let (run, timing_source) = first.expect("at least one repeat ran");
                rows.push(BenchRow {
                    prompt_id: prompt.id.clone(),
                    class: prompt.class,
                    requested: *option,
                    speculative: req.speculative_mode(),
                    verify: req.speculative_verify,
                    thinking,
                    sampling,
                    constraint: constraint_label(req.constraint.as_ref()),
                    prompt_tokens: run.prompt_tokens,
                    generated_tokens: run.generated,
                    timing_source,
                    token_digest: token_stream_digest(&run.tokens),
                    report: run.report,
                    samples,
                });
            }
        }
    }
    Ok(BenchDocument {
        config: config.clone(),
        load,
        capabilities,
        provenance: BenchProvenance::collect(Vec::new(), &bench_env)?,
        rows,
        memory: memory.map_or(Value::Null, BenchMemory::to_json),
        draft_lm_head_quantize: None,
    })
}

/// One benchmark knob from the process environment: `None` when unset or blank.
pub fn bench_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// A `SPECULATIVE_BENCH_FORMAT` as the load's `quantize`: `bf16` is the dense load, `q8` / `q4`
/// the backend's 8- / 4-bit load path, `nvfp4` the at-load NVFP4 quantization (refused off CUDA
/// sm_120+ with the typed capability error, never a fallback).
pub fn parse_bench_format(format: &str) -> Result<Option<Quantize>, String> {
    match format {
        "bf16" => Ok(None),
        "q8" => Ok(Some(Quantize::Q8)),
        "q4" => Ok(Some(Quantize::Q4)),
        "nvfp4" => Ok(Some(Quantize::Nvfp4)),
        other => Err(format!(
            "SPECULATIVE_BENCH_FORMAT must be bf16, q8, q4 or nvfp4, got {other}"
        )),
    }
}

fn parse_bench_draft_quantize(
    name: &str,
    value: Option<String>,
) -> Result<Option<Quantize>, String> {
    match value.as_deref() {
        None | Some("") | Some("none") | Some("off") => Ok(None),
        Some("q8") => Ok(Some(Quantize::Q8)),
        Some("q4") => Ok(Some(Quantize::Q4)),
        Some(other) => Err(format!("{name} must be none, q8 or q4, got {other}")),
    }
}

/// The load an entry point benchmarks: `snapshot` with the `SPECULATIVE_BENCH_FORMAT`,
/// `SPECULATIVE_BENCH_DRAFT`, `SPECULATIVE_BENCH_DRAFT_QUANTIZE`,
/// `SPECULATIVE_BENCH_DRAFT_LM_HEAD_QUANTIZE`, `SPECULATIVE_BENCH_MTP_HEAD` and
/// `SPECULATIVE_BENCH_PREFIX_CACHE_BYTES` knobs read through `var` (see
/// [`run_speculative_bench_from_env`]). The prefix cache defaults to **off** (`Some(0)`), so a row's
/// TTFT is a cold prefill comparable with the pre-epic baseline; `default` asks for the backend
/// default budget (`None`).
pub fn bench_load_spec(
    snapshot: &str,
    var: &dyn Fn(&str) -> Option<String>,
) -> Result<LoadSpec, String> {
    let format = var("SPECULATIVE_BENCH_FORMAT").unwrap_or_else(|| "bf16".into());
    let prefix_cache_bytes = match var("SPECULATIVE_BENCH_PREFIX_CACHE_BYTES").as_deref() {
        None => Some(0),
        Some("default") => None,
        Some(bytes) => Some(bytes.parse().map_err(|_| {
            format!("SPECULATIVE_BENCH_PREFIX_CACHE_BYTES must be a byte count or `default`, got {bytes}")
        })?),
    };
    Ok(LoadSpec {
        quantize: parse_bench_format(&format)?,
        mtp_head_source: var("SPECULATIVE_BENCH_MTP_HEAD"),
        draft_source: var("SPECULATIVE_BENCH_DRAFT"),
        draft_quantize: parse_bench_draft_quantize(
            "SPECULATIVE_BENCH_DRAFT_QUANTIZE",
            var("SPECULATIVE_BENCH_DRAFT_QUANTIZE"),
        )?,
        draft_lm_head_quantize: parse_bench_draft_quantize(
            "SPECULATIVE_BENCH_DRAFT_LM_HEAD_QUANTIZE",
            var("SPECULATIVE_BENCH_DRAFT_LM_HEAD_QUANTIZE"),
        )?,
        prefix_cache_bytes,
        ..LoadSpec::dense(snapshot)
    })
}

/// What an entry point measures over `snapshot`, from the knobs read through `var` (see
/// [`run_speculative_bench_from_env`]); `default_backend` labels the rows unless
/// `SPECULATIVE_BENCH_BACKEND` does.
pub fn bench_config(
    snapshot: &str,
    default_backend: &str,
    var: &dyn Fn(&str) -> Option<String>,
) -> Result<BenchConfig, String> {
    let count = |name: &str, default: u32| -> Result<u32, String> {
        var(name).map_or(Ok(default), |v| {
            v.parse()
                .map_err(|_| format!("{name} must be a non-negative integer, got {v}"))
        })
    };
    let format = var("SPECULATIVE_BENCH_FORMAT").unwrap_or_else(|| "bf16".into());
    let model = var("SPECULATIVE_BENCH_MODEL").unwrap_or_else(|| {
        let name = std::path::Path::new(snapshot).file_name().map_or_else(
            || snapshot.to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        if format == "bf16" {
            name
        } else {
            format!("{name}@{format}")
        }
    });
    let prompt_set = match var("SPECULATIVE_BENCH_PROMPT_SET") {
        Some(value) => BenchPromptSet::parse(&value)?,
        None => BenchPromptSet::Default,
    };
    let options = match var("SPECULATIVE_BENCH_OPTIONS") {
        Some(json) => serde_json::from_str::<Vec<Value>>(&json)
            .map_err(|e| e.to_string())
            .and_then(|list| list.iter().map(BenchOption::from_wire).collect())
            .map_err(|e| format!("SPECULATIVE_BENCH_OPTIONS is not a JSON option list: {e}"))?,
        None if prompt_set == BenchPromptSet::PrefixCheckpoints => {
            vec![Speculative::Off.into()]
        }
        None => vec![Speculative::Off.into(), Speculative::Auto.into()],
    };
    let (sampling, sampling_override) = match var("SPECULATIVE_BENCH_SAMPLING") {
        Some(spec) => (
            parse_bench_sampling(&spec).map_err(|e| format!("SPECULATIVE_BENCH_SAMPLING: {e}"))?,
            true,
        ),
        None => (Sampling::greedy(), false),
    };
    let constraint = bench_constraint(var)?;
    let default_repeats = if prompt_set == BenchPromptSet::PrefixCheckpoints {
        1
    } else {
        BENCH_DEFAULT_REPEATS
    };
    let prefix_checkpoints = match var("SPECULATIVE_BENCH_PREFIX_CHECKPOINTS").as_deref() {
        None => None,
        Some("off") => Some(PrefixCheckpointMode::Off),
        Some("auto") => Some(PrefixCheckpointMode::Auto),
        Some(other) => {
            return Err(format!(
                "SPECULATIVE_BENCH_PREFIX_CHECKPOINTS must be off or auto, got {other}"
            ))
        }
    };
    Ok(BenchConfig {
        model,
        backend: var("SPECULATIVE_BENCH_BACKEND").unwrap_or_else(|| default_backend.into()),
        max_new_tokens: count("SPECULATIVE_BENCH_NEW_TOKENS", BENCH_DEFAULT_NEW_TOKENS)?,
        sampling,
        sampling_override,
        constraint,
        options,
        warmup: var("SPECULATIVE_BENCH_WARMUP").as_deref() != Some("0"),
        repeats: count("SPECULATIVE_BENCH_REPEATS", default_repeats)?,
        thinking: bench_thinking(var)?,
        prompt_set,
        prefix_checkpoints,
    })
}

/// The real-weight benchmark entry both backends' `#[ignore]`d `speculative_bench` tests call
/// (epic sc-24432 acceptance test 3 / E6): load `SPECULATIVE_BENCH_SNAPSHOT` through `load`, run
/// [`run_speculative_bench`] over the selected prompt set ([`BenchConfig::prompt_set`]), and write
/// the document to `SPECULATIVE_BENCH_OUTPUT` (never over an existing file). Returns the path and
/// the document.
/// Every input is passed in; nothing is derived from a cache:
///
/// | variable | meaning |
/// |----------|---------|
/// | `SPECULATIVE_BENCH_SNAPSHOT` | snapshot directory (config.json, tokenizer*.json, shards) |
/// | `SPECULATIVE_BENCH_OUTPUT` | JSON path to write (must not exist) |
/// | `SPECULATIVE_BENCH_OPTIONS` | JSON array of [`BenchOption`]s (default `["off","auto"]`), e.g. `["off",{"proposer":"prompt_lookup","depth":4},{"proposer":"block_draft","depth":"max","verify":{"tree":{"max_rows":"max"}}}]` |
/// | `SPECULATIVE_BENCH_SAMPLING` | JSON sampling spec (default `"greedy"`; [`parse_bench_sampling`]), e.g. `{"temperature":0.7,"top_p":0.9}` (seed pinned to 0) |
/// | `SPECULATIVE_BENCH_FORMAT` | projection format quantized at load ([`parse_bench_format`]): `bf16` (default), `q8`, `q4`, `nvfp4` |
/// | `SPECULATIVE_BENCH_DRAFT` | draft model snapshot (`LoadSpec::draft_source`; default none) |
/// | `SPECULATIVE_BENCH_DRAFT_QUANTIZE` | block-draft load precision (`LoadSpec::draft_quantize`): `none` (default, backend loads block draft at `q8`), `q8`, `q4` |
/// | `SPECULATIVE_BENCH_DRAFT_LM_HEAD_QUANTIZE` | draft-only shadow `lm_head` quantization beside a dense BF16 target (`LoadSpec::draft_lm_head_quantize`): `none` (default), `q8`, `q4` |
/// | `SPECULATIVE_BENCH_MTP_HEAD` | companion MTP head artifact (`LoadSpec::mtp_head_source`; default none) |
/// | `SPECULATIVE_BENCH_PREFIX_CACHE_BYTES` | prefix-cache budget (`LoadSpec::prefix_cache_bytes`): default `0` (off — a cold-prefill TTFT), a byte count, or `default` for the backend default |
/// | `SPECULATIVE_BENCH_PROMPT_SET` | prompt suite (`default` for [`speculative_prompt_set`], `prefix_checkpoints` for [`prefix_checkpoint_prompt_set`]) |
/// | `SPECULATIVE_BENCH_PREFIX_CHECKPOINTS` | checkpoint mode override (`off` or `auto`) |
/// | `SPECULATIVE_BENCH_NEW_TOKENS` | tokens generated per run (default [`BENCH_DEFAULT_NEW_TOKENS`]) |
/// | `SPECULATIVE_BENCH_REPEATS` | measured repeats per row (default [`BENCH_DEFAULT_REPEATS`]) |
/// | `SPECULATIVE_BENCH_MODEL` | model label recorded verbatim (default: the snapshot's directory name, `@<format>` appended unless bf16) |
/// | `SPECULATIVE_BENCH_BACKEND` | backend label recorded verbatim (default: the entry point's) |
/// | `SPECULATIVE_BENCH_WARMUP` | `0` skips the untimed warm-up per row (default on) |
/// | `SPECULATIVE_BENCH_THINKING` | reasoning setting of every request ([`BenchThinking::parse`]): `default` (the template's; the default), `off`, `on`, or a `reasoning_effort` level `xhigh` / `high` / `medium` / `low` (thinking on at that effort) |
/// | `SPECULATIVE_BENCH_GIT_SHA` | the operator's SHA, only with `SPECULATIVE_BENCH_ALLOW_SHA_OVERRIDE=1` and no compile-time SHA ([`BENCH_GIT_SHA_ENV`]) |
///
/// At **compile time** `SPECULATIVE_BENCH_BUILD_GIT_SHA` / `SPECULATIVE_BENCH_BUILD_GIT_DIRTY`
/// stamp the binary ([`bench_build_stamp`]). The document's `provenance` ([`BenchProvenance`])
/// records the checkout's `HEAD` and tree state now and the stamp, the effective state of
/// `switches` (the backend's runtime switches, read after the run) and the raw
/// [`BENCH_SWITCHES`] / [`BENCH_ENV`] variables. The provenance is collected once before the load
/// too, so a binary that is not the checkout's ([`reconcile_git_provenance`]) is refused before it
/// measures anything. `memory` is the backend's reader for each repeat's peak bytes in use
/// ([`BenchMemory`]; `None` records `null`).
pub fn run_speculative_bench_from_env(
    default_backend: &str,
    load: DraftLoader<'_>,
    switches: BenchSwitches<'_>,
    memory: Option<&BenchMemory<'_>>,
) -> Result<(PathBuf, BenchDocument), String> {
    let snapshot =
        bench_env("SPECULATIVE_BENCH_SNAPSHOT").ok_or("set SPECULATIVE_BENCH_SNAPSHOT")?;
    let output =
        PathBuf::from(bench_env("SPECULATIVE_BENCH_OUTPUT").ok_or("set SPECULATIVE_BENCH_OUTPUT")?);
    if output.exists() {
        return Err(format!(
            "{} exists; a baseline is never overwritten",
            output.display()
        ));
    }
    let spec = bench_load_spec(&snapshot, &bench_env)?;
    let config = bench_config(&snapshot, default_backend, &bench_env)?;
    let prompts = [BenchPrompt::user(
        "short",
        PromptClass::OpenEnded,
        "Write a very long story about a lighthouse.",
    )];
    BenchProvenance::collect(Vec::new(), &bench_env)?;
    let provider = load(&spec).map_err(|e| format!("load {snapshot}: {e}"))?;
    let mut doc = run_speculative_bench_with(provider.as_ref(), &prompts, &config, memory)?;
    doc.provenance = BenchProvenance::collect(switches(), &bench_env)?;
    doc.draft_lm_head_quantize = spec.draft_lm_head_quantize;
    doc.write_new(&output)
        .map_err(|e| format!("write {}: {e}", output.display()))?;
    Ok((output, doc))
}

/// The weights-free run of the benchmark both backends' `speculative_bench` tests make, on the
/// shared draft-model fixture's target ([`write_draft_model_fixture`], written under `root`) loaded
/// through `load`:
///
/// * with the entry points' default load ([`bench_load_spec`] with no knobs: the prefix cache off),
///   two repeats of `off`, prompt lookup and `auto` over the fixture prompts give one row per
///   (prompt, option) with every schema field, the timing statistics over both repeats, and no
///   prefix-cache hit anywhere;
/// * with a prefix-cache budget, the warm-up does not lend the measured prompt to its first
///   repeat: that repeat restores exactly the template lead-in a different prompt run first would
///   (measured on a separately loaded control), and the second repeat's sample records its own,
///   larger hit;
/// * the document records the `default` reasoning setting on every row, and `switches` — the
///   entry point's switch reader — reports at least one switch, each a recorded
///   [`BENCH_SWITCHES`] variable with a non-null effective state, which the provenance block
///   carries; a request for thinking the fixture does not advertise is refused, never run as the
///   default.
pub fn check_speculative_bench_on_fixture(
    root: &Path,
    backend: &str,
    load: DraftLoader<'_>,
    switches: BenchSwitches<'_>,
) -> Result<(), String> {
    let fixture = write_draft_model_fixture(root).map_err(|e| format!("write the fixture: {e}"))?;
    let target = fixture.target.to_string_lossy().into_owned();
    let prompts = draft_model_prompts();
    let config = BenchConfig {
        model: "draft-fixture-target".into(),
        backend: backend.into(),
        max_new_tokens: 8,
        sampling: Sampling::greedy(),
        sampling_override: false,
        constraint: None,
        options: vec![
            Speculative::Off.into(),
            Speculative::proposer(SpeculativeProposer::PromptLookup, 3).into(),
            Speculative::Auto.into(),
        ],
        warmup: true,
        repeats: 2,
        thinking: bench_thinking(&|_| None)?,
        prompt_set: BenchPromptSet::Default,
        prefix_checkpoints: None,
    };
    let mut failures = Vec::new();

    let cold = load(&bench_load_spec(&target, &|_| None)?)?;
    let mut doc = run_speculative_bench(cold.as_ref(), &prompts, &config)?;
    let reported = switches();
    if reported.is_empty() || reported.iter().any(|(_, v)| v.is_null()) {
        failures.push(format!("the switch reader reported {reported:?}"));
    }
    doc.provenance = BenchProvenance::collect(reported.clone(), &bench_env)?;
    let json = doc.to_json();
    if json["load"]["prefix_cache_bytes"] != json!(0) {
        failures.push(format!("the default load settled {}", json["load"]));
    }
    if json["thinking"]["setting"] != "default"
        || json["thinking"]["enable_thinking"] != Value::Null
    {
        failures.push(format!(
            "the default reasoning setting is {}",
            json["thinking"]
        ));
    }
    let recorded = json["provenance"]["switches"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    if recorded.len() != BENCH_SWITCHES.len() {
        failures.push(format!(
            "the provenance records {} switches",
            recorded.len()
        ));
    }
    for (name, value) in &reported {
        if recorded.get(*name).map(|s| &s["effective"]) != Some(value) {
            failures.push(format!("the provenance lost switch {name}: {recorded:?}"));
        }
    }
    let refused = run_speculative_bench(
        cold.as_ref(),
        &prompts[..1],
        &BenchConfig {
            thinking: BenchThinking::On,
            ..config.clone()
        },
    );
    if !cold.descriptor().capabilities.supports_thinking && refused.is_ok() {
        failures.push("thinking `on` ran on a provider without a thinking mode".into());
    }
    let rows = json["rows"].as_array().cloned().unwrap_or_default();
    if rows.len() != prompts.len() * config.options.len() {
        failures.push(format!("{} rows", rows.len()));
    }
    for row in &rows {
        let tag = format!("[{}] {}", row["prompt_id"], row["requested"]);
        if row["thinking"] != "default" {
            failures.push(format!("{tag}: thinking {}", row["thinking"]));
        }
        for key in [
            "graph_path",
            "attention",
            "fused",
            "prefix_cache",
            "target_forwards",
            "prefill_forwards",
            "verify_steps",
            "replay_forwards",
            "discarded_forwards",
        ] {
            if row[key].is_null() {
                failures.push(format!("{tag}: `{key}` is null"));
            }
        }
        if row["repeats"] != 2 || row["samples"].as_array().map(Vec::len) != Some(2) {
            failures.push(format!("{tag}: not two repeats: {}", row["samples"]));
        }
        for key in ["ttft_ms", "decode_tok_s"] {
            let s = &row[key];
            let ordered =
                s["min"].as_f64() <= s["mean"].as_f64() && s["mean"].as_f64() <= s["max"].as_f64();
            if s["n"] != 2 || !s["stddev"].is_number() || !ordered {
                failures.push(format!("{tag}: `{key}` is not a two-repeat summary: {s}"));
            }
        }
        let hits: Vec<_> = row["samples"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|s| s["prefix_hit_tokens"].clone())
            .chain([row["prefix_hit_tokens"].clone()])
            .collect();
        if hits.iter().any(|h| h != &json!(0)) || row["prefix_cache"]["path"] != "off" {
            failures.push(format!(
                "{tag}: the cache-off run reused a prefix: {hits:?}, {}",
                row["prefix_cache"]
            ));
        }
    }
    let proposers: Vec<_> = rows.iter().take(2).map(|r| r["proposer"].clone()).collect();
    if proposers != [json!("none"), json!("prompt_lookup")] {
        failures.push(format!("proposers {proposers:?}"));
    }

    // The warm-up isolation, with the cache on.
    let cache_on = |name: &str| {
        (name == "SPECULATIVE_BENCH_PREFIX_CACHE_BYTES").then(|| (64u64 << 20).to_string())
    };
    let spec = bench_load_spec(&target, &cache_on)?;
    let control = load(&spec)?;
    let off = |p: &BenchPrompt| bench_request(p, Speculative::Off, &Sampling::greedy(), 8);
    observe(control.as_ref(), &off(&prompts[1]))?;
    let lead_in = observe(control.as_ref(), &off(&prompts[0]))?
        .report
        .map(|r| r.prefix_hit_tokens)
        .ok_or("the control run reported no decode report")?;
    let warm = load(&spec)?;
    if warm
        .load_report()
        .and_then(|r| r.prefix_cache_bytes)
        .is_none_or(|b| b == 0)
    {
        return Err("a 64 MiB prefix-cache load settled no cache; the check needs one".into());
    }
    let doc = run_speculative_bench(
        warm.as_ref(),
        &prompts[..1],
        &BenchConfig {
            options: vec![Speculative::Off.into()],
            ..config
        },
    )?;
    let row = &doc.rows[0];
    if lead_in + 1 >= u64::from(row.prompt_tokens) {
        failures.push(format!(
            "the control's lead-in ({lead_in}) spans the {} prompt tokens; the fixture prompts \
             must diverge after the template",
            row.prompt_tokens
        ));
    }
    let first = row.report.as_ref().map(|r| r.prefix_hit_tokens);
    let second = row.samples.get(1).and_then(|s| s.prefix_hit_tokens);
    if first != Some(lead_in) || row.samples[0].prefix_hit_tokens != first {
        failures.push(format!(
            "the first measured repeat restored {first:?} tokens; a prompt other than the \
             measured one, run first, lends only the template lead-in ({lead_in}) of the {} \
             prompt tokens",
            row.prompt_tokens
        ));
    }
    if second.is_none_or(|s| s <= lead_in) {
        failures.push(format!(
            "the second repeat's sample records {second:?} restored tokens; it re-runs the \
             measured prompt, so it restores more than the lead-in ({lead_in})"
        ));
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_llm::{
        Channel, ProposerCapabilities, Result as CoreResult, TextLlmCapabilities,
        TextLlmDescriptor, TextLlmOutput, Usage,
    };
    use std::cell::RefCell;

    /// A deterministic provider that resolves the speculative option like a backend does and
    /// reports it; `diverge` corrupts the stream whenever a proposer runs, `mislabel` reports the
    /// wrong proposer. It records each request's prompt text (`seen`) and reports the prefix-cache
    /// budget `prefix_cache_bytes` in its load report.
    struct SpeculativeStub {
        descriptor: TextLlmDescriptor,
        diverge: bool,
        mislabel: bool,
        prefix_cache_bytes: Option<u64>,
        seen: RefCell<Vec<String>>,
        /// Each request's reasoning controls, in request order.
        seen_thinking: RefCell<Vec<(ThinkingMode, Option<ReasoningEffort>)>>,
        /// Each request's speculative option and verify layout, in request order.
        seen_speculative: RefCell<Vec<(Speculative, SpeculativeVerify)>>,
        /// Each request's prefix checkpoint policy, in request order.
        seen_prefix_checkpoints: RefCell<Vec<Option<PrefixCheckpointPolicy>>>,
        /// Each request's sampling settings, in request order.
        seen_sampling: RefCell<Vec<Sampling>>,
        /// Each request's output constraint, in request order.
        seen_constraints: RefCell<Vec<Option<Constraint>>>,
        /// Number of `clear_prefix_cache` resets requested by the harness.
        prefix_clears: std::cell::Cell<usize>,
    }

    fn stub(diverge: bool, mislabel: bool) -> SpeculativeStub {
        SpeculativeStub {
            descriptor: TextLlmDescriptor {
                id: "spec-stub".into(),
                family: "stub".into(),
                backend: "test".into(),
                capabilities: TextLlmCapabilities {
                    // The backends' finite ceiling (sc-24438: 8 verify rows = 7 drafts).
                    speculative: vec![ProposerCapabilities {
                        proposer: SpeculativeProposer::PromptLookup,
                        max_depth: 7,
                        recommended_depth: 4,
                    }],
                    prefix_checkpoints: Some(core_llm::PrefixCheckpointCapabilities {
                        max_checkpoints_per_request: core_llm::MAX_CHECKPOINTS_PER_REQUEST as u32,
                        supports_document_span: true,
                        supports_hybrid_boundaries: true,
                    }),
                    ..Default::default()
                },
            },
            diverge,
            mislabel,
            prefix_cache_bytes: Some(0),
            seen: RefCell::default(),
            seen_thinking: RefCell::default(),
            seen_speculative: RefCell::default(),
            seen_prefix_checkpoints: RefCell::default(),
            seen_sampling: RefCell::default(),
            seen_constraints: RefCell::default(),
            prefix_clears: std::cell::Cell::new(0),
        }
    }

    impl TextLlm for SpeculativeStub {
        fn descriptor(&self) -> &TextLlmDescriptor {
            &self.descriptor
        }

        fn clear_prefix_cache(&self) {
            self.prefix_clears.set(self.prefix_clears.get() + 1);
        }

        fn load_report(&self) -> Option<LoadReport> {
            Some(LoadReport {
                prefix_cache_bytes: self.prefix_cache_bytes,
                ..LoadReport::default()
            })
        }

        fn validate(&self, req: &TextLlmRequest) -> CoreResult<()> {
            self.descriptor
                .capabilities
                .validate_request("spec-stub", req)
        }

        fn generate(
            &self,
            req: &TextLlmRequest,
            on_event: &mut dyn FnMut(StreamEvent),
        ) -> CoreResult<TextLlmOutput> {
            let plan = core_llm::resolve_speculative(
                req.speculative_mode(),
                &self.descriptor.capabilities,
            )
            .plan;
            self.seen.borrow_mut().push(req.messages[0].text_content());
            self.seen_thinking
                .borrow_mut()
                .push((req.thinking, req.reasoning_effort));
            self.seen_speculative
                .borrow_mut()
                .push((req.speculative_mode(), req.speculative_verify));
            self.seen_prefix_checkpoints
                .borrow_mut()
                .push(req.prefix_checkpoints);
            self.seen_sampling.borrow_mut().push(req.sampling);
            self.seen_constraints
                .borrow_mut()
                .push(req.constraint.clone());
            let speculating = plan.proposer() != ProposerKind::None;
            let mut text = String::new();
            for i in 0..req.max_new_tokens as usize {
                let id = if self.diverge && speculating && i == 2 {
                    99
                } else {
                    (i % 3) as u32
                };
                let piece = format!("t{id} ");
                text.push_str(&piece);
                on_event(StreamEvent::Token {
                    id,
                    text: piece,
                    index: i,
                    channel: Channel::Content,
                });
            }
            let usage = Usage {
                prompt_tokens: 4,
                generated_tokens: req.max_new_tokens,
            };
            on_event(StreamEvent::Done {
                finish_reason: FinishReason::Length,
                usage,
            });
            let proposer = if self.mislabel && speculating {
                ProposerKind::Mtp
            } else {
                plan.proposer()
            };
            Ok(TextLlmOutput {
                text,
                usage,
                decode: Some(DecodeReport {
                    path: if speculating {
                        "prompt_lookup"
                    } else {
                        "step_model"
                    }
                    .into(),
                    proposer,
                    draft_tokens: plan.depth(),
                    // What the stub was asked to sample with, so the bench's threading of
                    // `BenchConfig::sampling` into the request is observable.
                    sampler: if req.sampling.is_greedy() {
                        "none"
                    } else {
                        "host:stub"
                    }
                    .into(),
                    verify_steps: if speculating { 4 } else { 0 },
                    proposed_tokens: if speculating { 8 } else { 0 },
                    accepted_tokens: if speculating { 6 } else { 0 },
                    speculative_monitor: speculating.then_some(core_llm::MonitorDecision {
                        window: 1,
                        verifies: 16,
                        accepted: 12,
                        timed_steps: 13,
                        timed_tokens: 25,
                        timed_ns: 312_000_000,
                        plain_step_ns: Some(10_000_000),
                        basis: core_llm::DemotionBasis::Measured,
                        demoted: true,
                    }),
                    draft_time: speculating.then_some(core_llm::DraftTime {
                        calls: 4,
                        host_synchronized_calls: 4,
                        total: Duration::from_millis(8),
                    }),
                    phase_timings: Some(core_llm::DecodePhaseTimings {
                        target_verify: Duration::new(0, 14_000_000),
                        decide_host: Duration::new(0, 3_000_000),
                        commit: Duration::new(0, if speculating { 1_500_000 } else { 0 }),
                    }),
                    prefix_checkpoints: req.prefix_checkpoints.map(|policy| {
                        core_llm::PrefixCheckpointReport {
                            policy: policy.label().to_string(),
                            reused_tokens: 2,
                            reread_tokens: 2,
                            matched_kind: Some("shared_root".into()),
                            checkpoints_captured: 1,
                            captured_bytes: 512,
                            restore_time: Duration::from_millis(1),
                            capture_time: Duration::from_millis(2),
                            resident_bytes: 512,
                            protected_bytes: if policy.document.is_some() { 512 } else { 0 },
                            evicted_entries: 0,
                            fallbacks: Vec::new(),
                        }
                    }),
                    ..Default::default()
                }),
                finish_reason: Some(FinishReason::Length),
                ..Default::default()
            })
        }
    }

    fn cases() -> Vec<ParityCase> {
        vec![
            ParityCase {
                speculative: Speculative::proposer(SpeculativeProposer::PromptLookup, 4),
                expect_proposer: ProposerKind::PromptLookup,
            },
            ParityCase {
                speculative: Speculative::Auto,
                expect_proposer: ProposerKind::PromptLookup,
            },
        ]
    }

    #[test]
    fn the_parity_suite_passes_an_exact_provider_and_names_every_failure_otherwise() {
        let prompts = speculative_prompt_set();
        let rows = check_speculative_greedy_parity(&stub(false, false), &prompts, &cases(), 6)
            .expect("an exact provider passes");
        assert_eq!(rows.len(), prompts.len() * 2);
        assert!(rows
            .iter()
            .all(|r| r.report.proposer == ProposerKind::PromptLookup));

        let err =
            check_speculative_greedy_parity(&stub(true, false), &prompts, &cases(), 6).unwrap_err();
        assert_eq!(err.lines().count(), prompts.len() * 2, "{err}");
        assert!(err.contains("first differing token event @2"), "{err}");
        let err = check_speculative_greedy_parity(&stub(false, true), &prompts[..1], &cases(), 6)
            .unwrap_err();
        assert!(err.contains("expected `prompt_lookup`"), "{err}");
        // An option that cannot run (an unadvertised proposer decodes plainly, E2) is a
        // failure, never a skipped row.
        let refused = [ParityCase {
            speculative: Speculative::proposer(SpeculativeProposer::DraftModel, 2),
            expect_proposer: ProposerKind::DraftModel,
        }];
        let err = check_speculative_greedy_parity(&stub(false, false), &prompts[..1], &refused, 6)
            .unwrap_err();
        assert!(err.contains("expected `draft_model`"), "{err}");
    }

    #[test]
    fn the_prompt_set_is_three_predictable_and_two_open_ended_prompts() {
        let set = speculative_prompt_set();
        let ids: Vec<_> = set.iter().map(|p| (p.id.as_str(), p.class)).collect();
        assert_eq!(
            ids,
            [
                ("code_edit", PromptClass::Predictable),
                ("rag_answer", PromptClass::Predictable),
                ("summary", PromptClass::Predictable),
                ("chat", PromptClass::OpenEnded),
                ("creative", PromptClass::OpenEnded),
            ]
        );
    }

    /// An object's keys, sorted (independent of `serde_json`'s map ordering feature).
    fn sorted_keys(value: &Value) -> Vec<&str> {
        let mut keys: Vec<_> = value
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, _)| k.as_str())
            .collect();
        keys.sort_unstable();
        keys
    }

    fn stub_config() -> BenchConfig {
        BenchConfig {
            model: "spec-stub".into(),
            backend: "test".into(),
            max_new_tokens: 5,
            options: vec![
                Speculative::Off.into(),
                Speculative::proposer(SpeculativeProposer::PromptLookup, 4).into(),
            ],
            warmup: true,
            sampling: Sampling::greedy(),
            sampling_override: false,
            constraint: None,
            repeats: 3,
            thinking: BenchThinking::Default,
            prompt_set: BenchPromptSet::Default,
            prefix_checkpoints: None,
        }
    }

    #[test]
    fn the_bench_writes_one_baseline_row_per_prompt_and_option_and_never_overwrites() {
        let config = stub_config();
        let prompts = speculative_prompt_set();
        let doc = run_speculative_bench(&stub(false, false), &prompts, &config).unwrap();
        assert_eq!(doc.rows.len(), 10);
        let json = doc.to_json();
        assert_eq!(json["schema"], BENCH_SCHEMA);
        assert_eq!(json["repeats"], 3);
        assert_eq!(json["load"]["prefix_cache_bytes"], 0);
        assert_eq!(
            json["options"][1],
            json!({"proposer": "prompt_lookup", "depth": 4})
        );
        assert_eq!(json["sampling"], sampling_json(&Sampling::greedy()));
        assert_eq!(json["sampling"]["temperature"], 0.0);
        assert_eq!(
            json["thinking"],
            json!({"setting": "default", "enable_thinking": null, "reasoning_effort": null,
                   "supports_thinking": false, "supports_reasoning_effort": false})
        );
        assert_eq!(
            sorted_keys(&json),
            [
                "backend",
                "constraint",
                "draft_lm_head_quantize",
                "load",
                "max_new_tokens",
                "memory",
                "model",
                "options",
                "prompt_set",
                "provenance",
                "repeats",
                "rows",
                "sampling",
                "schema",
                "thinking",
                "warmup"
            ]
        );
        let switches = json["provenance"]["switches"].as_object().unwrap();
        assert_eq!(sorted_keys(&json["provenance"]["switches"]), {
            let mut names = BENCH_SWITCHES.to_vec();
            names.sort_unstable();
            names
        });
        // `run_speculative_bench` alone knows no backend: every effective state is unreported.
        assert!(switches.values().all(|s| s["effective"].is_null()));
        assert_eq!(
            sorted_keys(&json["provenance"]["env"]),
            ["CANDLE_LLM_DEVICE", "CUDA_VISIBLE_DEVICES"]
        );
        let off = &json["rows"][0];
        assert_eq!(off["thinking"], "default");
        assert_eq!(off["prompt_id"], "code_edit");
        assert_eq!(off["sampler"], "none");
        assert_eq!(off["class"], "predictable");
        assert_eq!(off["requested"], "off");
        assert_eq!(off["proposer"], "none");
        assert_eq!(off["mean_accepted_length"], Value::Null);
        assert_eq!(off["speculative_monitor"], Value::Null);
        let lookup = &json["rows"][1];
        // sc-24446: the monitor's decision inputs and the quantities derived from them.
        let monitor = &lookup["speculative_monitor"];
        assert_eq!(
            (&monitor["basis"], &monitor["demoted"], &monitor["window"]),
            (&json!("measured"), &json!(true), &json!(1))
        );
        assert_eq!(monitor["mean_accepted_length"], 0.75);
        // The stub's fake timings (no wall clock): 10 ms plain steps, 24 ms verify steps.
        for (key, want) in [("plain_step_ms", 10.0), ("verify_step_ms", 24.0)] {
            assert_eq!(monitor[key], want, "{key}");
        }
        let close = |key: &str, want: f64| (monitor[key].as_f64().unwrap() - want).abs() < 1e-9;
        assert!(
            close("verify_cost_ratio", 2.4) && close("gain", 250.0 / 312.0),
            "{monitor}"
        );
        assert_eq!(lookup["proposer"], "prompt_lookup");
        assert_eq!(lookup["draft_tokens"], 4);
        assert_eq!(lookup["mean_accepted_length"], 1.5);
        assert_eq!(lookup["verify_steps"], 4);
        assert_eq!(lookup["generated_tokens"], 5);
        assert_eq!(lookup["repeats"], 3);
        assert_eq!(lookup["samples"].as_array().unwrap().len(), 3);
        assert_eq!(lookup["decode_tok_s"]["n"], 3);
        assert_eq!(lookup["prefix_cache"], json!({"path": "", "reason": null}));
        assert_eq!(lookup["fused"], json!({"path": "", "reason": null}));
        for key in [
            "decode_tok_s",
            "ttft_ms",
            "prefill_ms",
            "decode_ms",
            "fallbacks",
            "sampler",
            "graph_path",
            "attention",
            "prefill_forwards",
            "replay_forwards",
            "discarded_forwards",
            "prefix_hit_tokens",
        ] {
            assert!(!lookup[key].is_null(), "row lacks `{key}`: {lookup}");
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("baseline.json");
        doc.write_new(&path).unwrap();
        let back: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        // Field for field (the float timings round-trip to within an ULP, not bit for bit).
        assert_eq!(back["schema"], json["schema"]);
        assert_eq!(back["options"], json["options"]);
        assert_eq!(back["rows"].as_array().unwrap().len(), 10);
        assert_eq!(back["rows"][1]["proposer"], "prompt_lookup");
        assert!(
            doc.write_new(&path).is_err(),
            "a sealed baseline is never overwritten"
        );

        // A seeded stochastic run: the document records the knobs, and every request carried them.
        let stochastic = parse_bench_sampling(r#"{"temperature": 0.7, "top_p": 0.9}"#).unwrap();
        let doc = run_speculative_bench(
            &stub(false, false),
            &prompts[..1],
            &BenchConfig {
                sampling: stochastic,
                ..config.clone()
            },
        )
        .unwrap();
        let json = doc.to_json();
        assert_eq!(
            json["sampling"],
            json!({"temperature": 0.7, "top_p": 0.9, "top_k": 0, "presence_penalty": 0.0,
                   "repetition_penalty": 1.0, "repetition_context": 0})
        );
        for row in json["rows"].as_array().unwrap() {
            assert_eq!(row["sampler"], "host:stub", "{row}");
        }
        let zero = BenchConfig {
            repeats: 0,
            ..config
        };
        assert!(run_speculative_bench(&stub(false, false), &prompts, &zero).is_err());
    }

    /// E6 noise: the row's statistics are the mean, extremes and Bessel-corrected standard
    /// deviation of its repeats.
    #[test]
    fn bench_stats_summarize_a_series() {
        let s = BenchStats::of(&[10.0, 12.0, 14.0]).unwrap();
        assert_eq!((s.n, s.mean, s.min, s.max), (3, 12.0, 10.0, 14.0));
        assert_eq!(s.stddev, Some(2.0));
        let s = BenchStats::of(&[3.0, 1.0, 2.0, 6.0]).unwrap();
        assert_eq!((s.mean, s.min, s.max), (3.0, 1.0, 6.0));
        assert!((s.stddev.unwrap() - (14.0f64 / 3.0).sqrt()).abs() < 1e-12);
        let one = BenchStats::of(&[7.5]).unwrap();
        assert_eq!(
            (one.mean, one.min, one.max, one.stddev),
            (7.5, 7.5, 7.5, None)
        );
        assert_eq!(BenchStats::of(&[]), None);
        assert_eq!(
            BenchStats::json_of(&[10.0, 12.0, 14.0]),
            json!({"n": 3, "mean": 12.0, "min": 10.0, "max": 14.0, "stddev": 2.0})
        );
        assert_eq!(BenchStats::json_of(&[]), Value::Null);
    }

    /// The warm-up sends the measured request when the load holds no prefix cache, and the
    /// separate warm-up prompt when it does, so it never lends a measured row its own prompt.
    #[test]
    fn the_warmup_runs_the_measured_request_unless_a_prefix_cache_could_carry_it_over() {
        let prompts = speculative_prompt_set();
        let config = BenchConfig {
            options: vec![Speculative::Off.into()],
            repeats: 2,
            ..stub_config()
        };
        for (budget, isolated) in [(Some(0), false), (None, false), (Some(1 << 20), true)] {
            let provider = SpeculativeStub {
                prefix_cache_bytes: budget,
                ..stub(false, false)
            };
            run_speculative_bench(&provider, &prompts[..2], &config).unwrap();
            let warm = if isolated {
                BENCH_WARMUP_PROMPT
            } else {
                CODE_EDIT
            };
            let warm2 = if isolated {
                BENCH_WARMUP_PROMPT
            } else {
                RAG_ANSWER
            };
            assert_eq!(
                *provider.seen.borrow(),
                [warm, CODE_EDIT, CODE_EDIT, warm2, RAG_ANSWER, RAG_ANSWER],
                "budget {budget:?}"
            );
        }
        // No measured prompt starts with the warm-up prompt's first word.
        let first = |s: &str| s.split_whitespace().next().unwrap().to_string();
        for prompt in &prompts {
            assert_ne!(
                first(&prompt.messages[0].text_content()),
                first(BENCH_WARMUP_PROMPT)
            );
        }
    }

    #[test]
    fn the_entry_knobs_build_the_load_and_config_with_the_prefix_cache_off_by_default() {
        let none = |_: &str| None;
        let spec = bench_load_spec("/snap/Model-7B", &none).unwrap();
        assert_eq!(spec.source, "/snap/Model-7B");
        assert_eq!(
            spec.prefix_cache_bytes,
            Some(0),
            "a cold prefill by default"
        );
        assert_eq!(
            (spec.quantize, spec.draft_source, spec.mtp_head_source),
            (None, None, None)
        );
        let config = bench_config("/snap/Model-7B", "candle", &none).unwrap();
        assert_eq!(config.model, "Model-7B");
        assert_eq!(config.backend, "candle");
        assert_eq!(config.max_new_tokens, BENCH_DEFAULT_NEW_TOKENS);
        assert_eq!(config.repeats, BENCH_DEFAULT_REPEATS);
        assert_eq!(config.options, [Speculative::Off, Speculative::Auto]);
        assert_eq!(config.sampling, Sampling::greedy());
        assert!(config.warmup);

        let set = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| v.to_string())
            }
        };
        let knobs = set(&[
            ("SPECULATIVE_BENCH_DRAFT", "/snap/draft"),
            ("SPECULATIVE_BENCH_MTP_HEAD", "/snap/head"),
            ("SPECULATIVE_BENCH_PREFIX_CACHE_BYTES", "1048576"),
            ("SPECULATIVE_BENCH_FORMAT", "q4"),
            ("SPECULATIVE_BENCH_REPEATS", "5"),
            ("SPECULATIVE_BENCH_NEW_TOKENS", "64"),
            ("SPECULATIVE_BENCH_WARMUP", "0"),
            ("SPECULATIVE_BENCH_BACKEND", "candle-cuda"),
            (
                "SPECULATIVE_BENCH_OPTIONS",
                r#"["off", {"proposer": "draft_model", "depth": 3}]"#,
            ),
            ("SPECULATIVE_BENCH_SAMPLING", r#"{"temperature": 0.7}"#),
        ]);
        let spec = bench_load_spec("/snap/Model-7B", &knobs).unwrap();
        assert_eq!(spec.draft_source.as_deref(), Some("/snap/draft"));
        assert_eq!(spec.mtp_head_source.as_deref(), Some("/snap/head"));
        assert_eq!(spec.prefix_cache_bytes, Some(1 << 20));
        assert_eq!(spec.quantize, Some(Quantize::Q4));
        let config = bench_config("/snap/Model-7B", "candle", &knobs).unwrap();
        assert_eq!(
            (config.model.as_str(), config.backend.as_str()),
            ("Model-7B@q4", "candle-cuda")
        );
        assert_eq!((config.repeats, config.max_new_tokens), (5, 64));
        assert!(!config.warmup);
        assert_eq!(
            config.options,
            [
                Speculative::Off,
                Speculative::proposer(SpeculativeProposer::DraftModel, 3)
            ]
        );
        assert_eq!(config.sampling.temperature, 0.7);

        let backend_default = set(&[("SPECULATIVE_BENCH_PREFIX_CACHE_BYTES", "default")]);
        assert_eq!(
            bench_load_spec("m", &backend_default)
                .unwrap()
                .prefix_cache_bytes,
            None
        );
        for bad in [
            set(&[("SPECULATIVE_BENCH_PREFIX_CACHE_BYTES", "1GiB")]),
            set(&[("SPECULATIVE_BENCH_FORMAT", "fp8")]),
        ] {
            assert!(bench_load_spec("m", &bad).is_err());
        }
        for bad in [
            set(&[("SPECULATIVE_BENCH_REPEATS", "three")]),
            set(&[("SPECULATIVE_BENCH_OPTIONS", r#"["sometimes"]"#)]),
        ] {
            assert!(bench_config("m", "candle", &bad).is_err());
        }
        assert_eq!(parse_bench_format("nvfp4").unwrap(), Some(Quantize::Nvfp4));
        assert_eq!(parse_bench_format("q8").unwrap(), Some(Quantize::Q8));
    }

    #[test]
    fn a_bench_sampling_spec_parses_over_greedy_and_refuses_what_it_cannot_read() {
        assert_eq!(
            parse_bench_sampling("\"greedy\"").unwrap(),
            Sampling::greedy()
        );
        let s = parse_bench_sampling(r#"{"temperature": 0.7, "top_p": 0.9, "top_k": 20}"#).unwrap();
        assert_eq!((s.temperature, s.top_p, s.top_k), (0.7, 0.9, 20));
        assert_eq!(s.repetition_penalty, 1.0, "unset knobs stay greedy's");
        for bad in [
            "greedy",
            r#""sample""#,
            r#"{"temp": 0.7}"#,
            r#"{"temperature": "hot"}"#,
            r#"{"top_k": -1}"#,
        ] {
            assert!(parse_bench_sampling(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_thinking_setting_parses_to_its_request_controls_and_refuses_anything_else() {
        let cases = [
            ("default", ThinkingMode::Auto, None, None),
            ("off", ThinkingMode::Disabled, None, Some(false)),
            ("on", ThinkingMode::Enabled, None, Some(true)),
            (
                "xhigh",
                ThinkingMode::Enabled,
                Some(ReasoningEffort::XHigh),
                Some(true),
            ),
            (
                "high",
                ThinkingMode::Enabled,
                Some(ReasoningEffort::High),
                Some(true),
            ),
            (
                "medium",
                ThinkingMode::Enabled,
                Some(ReasoningEffort::Medium),
                Some(true),
            ),
            (
                "low",
                ThinkingMode::Enabled,
                Some(ReasoningEffort::Low),
                Some(true),
            ),
        ];
        for (spelling, mode, effort, kwarg) in cases {
            let thinking = BenchThinking::parse(spelling).unwrap();
            assert_eq!(thinking.label(), spelling);
            assert_eq!(
                (thinking.mode(), thinking.reasoning_effort()),
                (mode, effort)
            );
            let mut req = TextLlmRequest::default();
            thinking.apply(&mut req);
            assert_eq!((req.thinking, req.reasoning_effort), (mode, effort));
            let json = thinking.to_json(&TextLlmCapabilities::default());
            assert_eq!(json["setting"], spelling);
            assert_eq!(json["enable_thinking"], json!(kwarg));
            assert_eq!(
                json["reasoning_effort"],
                json!(effort.map(ReasoningEffort::as_str))
            );
        }
        for bad in ["", "ON", "true", "maximum", "auto", "think"] {
            let err = BenchThinking::parse(bad).unwrap_err();
            assert!(err.contains("SPECULATIVE_BENCH_THINKING"), "{bad}: {err}");
        }
        let env = |value: &'static str| {
            move |name: &str| (name == "SPECULATIVE_BENCH_THINKING").then(|| value.to_string())
        };
        assert_eq!(bench_thinking(&|_| None).unwrap(), BenchThinking::Default);
        assert_eq!(
            bench_config("m", "candle", &env("low")).unwrap().thinking,
            BenchThinking::Effort(ReasoningEffort::Low)
        );
        assert!(bench_config("m", "candle", &env("maximum")).is_err());
    }

    /// Every request the bench sends — warm-up and measured — carries the configured reasoning
    /// setting, every row records it, and a provider that cannot honor it refuses the run.
    #[test]
    fn the_bench_sends_and_records_the_thinking_setting_and_a_refusal_fails_the_run() {
        let prompts = speculative_prompt_set();
        let mut provider = stub(false, false);
        provider.descriptor.capabilities.supports_thinking = true;
        provider.descriptor.capabilities.supports_reasoning_effort = true;
        let config = BenchConfig {
            options: vec![Speculative::Off.into()],
            repeats: 2,
            thinking: BenchThinking::Effort(ReasoningEffort::Medium),
            ..stub_config()
        };
        let json = run_speculative_bench(&provider, &prompts[..2], &config)
            .unwrap()
            .to_json();
        assert_eq!(
            *provider.seen_thinking.borrow(),
            [(ThinkingMode::Enabled, Some(ReasoningEffort::Medium)); 6],
            "two warm-ups and four measured repeats"
        );
        assert_eq!(
            json["thinking"],
            json!({"setting": "medium", "enable_thinking": true, "reasoning_effort": "medium",
                   "supports_thinking": true, "supports_reasoning_effort": true})
        );
        for row in json["rows"].as_array().unwrap() {
            assert_eq!(row["thinking"], "medium", "{row}");
        }

        // No thinking mode at all; a thinking mode without Qwen's effort control.
        let mut thinking_only = stub(false, false);
        thinking_only.descriptor.capabilities.supports_thinking = true;
        for (provider, thinking, needle) in [
            (&stub(false, false), BenchThinking::On, "thinking"),
            (
                &thinking_only,
                BenchThinking::Effort(ReasoningEffort::Low),
                "reasoning_effort",
            ),
        ] {
            let err = run_speculative_bench(
                provider,
                &prompts[..1],
                &BenchConfig {
                    thinking,
                    ..config.clone()
                },
            )
            .unwrap_err();
            assert!(err.contains(needle), "{thinking:?}: {err}");
        }
    }

    #[test]
    fn the_provenance_records_every_switch_and_refuses_an_unrecorded_one() {
        let var = |name: &str| match name {
            "CUDA_VISIBLE_DEVICES" => Some("1".to_string()),
            "CANDLE_LLM_CUDA_GRAPHS" => Some("0".to_string()),
            _ => None,
        };
        let provenance = BenchProvenance::collect(
            vec![
                ("CANDLE_LLM_CUDA_GRAPHS", json!(false)),
                ("CANDLE_LLM_CUDA_STREAM", json!("legacy")),
            ],
            &var,
        )
        .unwrap();
        let json = provenance.to_json();
        assert_eq!(
            json["switches"]["CANDLE_LLM_CUDA_GRAPHS"],
            json!({"env": "0", "effective": false})
        );
        assert_eq!(
            json["switches"]["CANDLE_LLM_CUDA_STREAM"],
            json!({"env": null, "effective": "legacy"})
        );
        assert_eq!(
            json["switches"]["MLX_LLM_PIPELINING"],
            json!({"env": null, "effective": null})
        );
        assert_eq!(
            json["env"],
            json!({"CUDA_VISIBLE_DEVICES": "1", "CANDLE_LLM_DEVICE": null})
        );
        assert_eq!(
            sorted_keys(&json["git"]),
            [
                "build_dirty",
                "build_sha",
                "changes",
                "dirty",
                "sha",
                "source"
            ]
        );
        // This crate is compiled from a checkout: `git` answers with the 40-hex `HEAD` when it is
        // installed (the fallback below covers a host without it).
        if provenance.git_source == Some("git") {
            let sha = provenance.git_sha.as_deref().unwrap();
            assert!(sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(provenance.git_dirty.is_some());
        }

        for bad in [
            vec![("CANDLE_LLM_CUDA_GRAPH", json!(true))],
            vec![
                ("MLX_LLM_PIPELINING", json!(true)),
                ("MLX_LLM_PIPELINING", json!(false)),
            ],
        ] {
            assert!(BenchProvenance::collect(bad, &var).is_err());
        }
    }

    #[test]
    fn git_provenance_falls_back_to_the_operator_sha_outside_a_checkout() {
        let outside = tempfile::tempdir().unwrap();
        let none = git_provenance(outside.path(), &|_| None);
        assert_eq!(none, BenchProvenance::default());
        let sha = "c1e8f8e023bf4e1fe94a61c4c39e08f881fdd8e6";
        let given = git_provenance(outside.path(), &|name: &str| {
            (name == BENCH_GIT_SHA_ENV).then(|| sha.to_string())
        });
        assert_eq!(given.git_sha.as_deref(), Some(sha));
        assert_eq!(given.git_source, Some(BENCH_GIT_SHA_ENV));
        assert_eq!(
            given.git_dirty, None,
            "the operator's SHA says nothing of the tree"
        );
    }

    /// The compile-time stamp and the run-time checkout must agree, and the operator's SHA stands
    /// only without a stamp and with the explicit permission.
    #[test]
    fn the_build_stamp_must_be_the_checkout_and_the_operator_sha_needs_permission() {
        let head = "c1e8f8e023bf4e1fe94a61c4c39e08f881fdd8e6";
        let other = "99f0717948b35b28b3cf8b8491c3297121c6508c";
        let checkout = |dirty: bool| BenchProvenance {
            git_sha: Some(head.into()),
            git_dirty: Some(dirty),
            git_source: Some("git"),
            ..BenchProvenance::default()
        };
        let none = |_: &str| None;
        let ok = reconcile_git_provenance(checkout(false), (Some(head), Some("0")), &none).unwrap();
        assert_eq!(
            (ok.build_sha.as_deref(), ok.build_dirty),
            (Some(head), Some(false))
        );
        assert_eq!(ok.to_json()["git"]["build_sha"], head);
        // A stale binary (built at another commit, or from a tree that has since changed).
        for (built, dirty, now_dirty) in [
            (other, "0", false),
            (head, "0", true),
            (head, "1", false),
            ("not-a-sha", "0", false),
            (head, "yes", false),
        ] {
            let err =
                reconcile_git_provenance(checkout(now_dirty), (Some(built), Some(dirty)), &none);
            assert!(err.is_err(), "{built} {dirty} {now_dirty}: {err:?}");
        }
        // No stamp: the run-time state stands, recorded as unstamped.
        let bare = reconcile_git_provenance(checkout(true), (None, None), &none).unwrap();
        assert_eq!((bare.build_sha, bare.build_dirty), (None, None));

        // The operator's SHA.
        let outside = BenchProvenance {
            git_sha: Some(head.into()),
            git_source: Some(BENCH_GIT_SHA_ENV),
            ..BenchProvenance::default()
        };
        let allowed = |name: &str| match name {
            BENCH_GIT_SHA_ENV => Some(head.to_string()),
            BENCH_ALLOW_SHA_OVERRIDE_ENV => Some("1".to_string()),
            _ => None,
        };
        let unpermitted = |name: &str| (name == BENCH_GIT_SHA_ENV).then(|| head.to_string());
        let accepted = reconcile_git_provenance(outside.clone(), (None, None), &allowed).unwrap();
        assert_eq!(accepted.git_source, Some(BENCH_GIT_SHA_ENV));
        assert!(reconcile_git_provenance(outside.clone(), (None, None), &unpermitted).is_err());
        assert!(
            reconcile_git_provenance(outside, (Some(head), None), &allowed).is_err(),
            "a stamped binary never takes the operator's SHA"
        );
        // Set beside a checkout that answers, it must name that checkout's HEAD.
        assert!(reconcile_git_provenance(checkout(false), (None, None), &allowed).is_ok());
        let wrong = |name: &str| match name {
            BENCH_GIT_SHA_ENV => Some(other.to_string()),
            BENCH_ALLOW_SHA_OVERRIDE_ENV => Some("1".to_string()),
            _ => None,
        };
        assert!(reconcile_git_provenance(checkout(false), (None, None), &wrong).is_err());
        assert!(reconcile_git_provenance(checkout(false), (None, None), &unpermitted).is_err());
    }

    /// SW-7200: a path option names a proposer, a depth and a verify layout, `"max"` reading the
    /// loaded model's advertised bound; a plain option keeps the request wire form it always had;
    /// a malformed option is refused, never run as something else.
    #[test]
    fn a_bench_option_resolves_its_depth_and_tree_against_the_advertised_bounds() {
        let parse = |text: &str| BenchOption::from_wire(&serde_json::from_str(text).unwrap());
        assert_eq!(parse(r#""off""#), Ok(Speculative::Off.into()));
        let lookup = Speculative::proposer(SpeculativeProposer::PromptLookup, 4);
        assert_eq!(
            parse(r#"{"proposer": "prompt_lookup", "depth": 4}"#),
            Ok(lookup.into())
        );
        let tree = parse(
            r#"{"proposer": "block_draft", "depth": "max", "verify": {"tree": {"max_rows": "max"}}}"#,
        )
        .unwrap();
        assert_eq!(
            tree,
            BenchOption::Path {
                proposer: SpeculativeProposer::BlockDraft,
                depth: BenchBound::Max,
                tree_rows: Some(BenchBound::Max),
            }
        );
        let linear = parse(r#"{"proposer": "mtp", "depth": 3, "verify": "linear"}"#).unwrap();
        let recommended =
            parse(r#"{"proposer": "block_draft", "depth": "recommended", "verify": "linear"}"#)
                .unwrap();
        // The wire form round-trips; a plain option is written as the request writes it.
        for option in [
            tree,
            linear,
            recommended,
            lookup.into(),
            Speculative::Auto.into(),
        ] {
            assert_eq!(BenchOption::from_wire(&option.to_wire()), Ok(option));
        }
        assert_eq!(BenchOption::from(lookup).to_wire(), json!(lookup));
        for bad in [
            r#"{"proposer": "block_draft", "depth": "most"}"#,
            r#"{"proposer": "block_draft", "depth": 0, "verify": "linear"}"#,
            r#"{"proposer": "block_draft", "depth": 4, "verify": "tree"}"#,
            r#"{"proposer": "block_draft", "depth": 4, "verify": {"tree": {}}}"#,
            r#"{"proposer": "block_draft", "depth": 4, "verify": {"tree": {"max_rows": "recommended"}}}"#,
            r#"{"proposer": "sometimes", "depth": "max"}"#,
            r#"{"proposer": "mtp", "depth": "max", "format": "dspine"}"#,
            r#""sometimes""#,
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }

        let caps = TextLlmCapabilities {
            speculative: vec![ProposerCapabilities {
                proposer: SpeculativeProposer::BlockDraft,
                max_depth: 4,
                recommended_depth: 3,
            }],
            tree_verify: Some(core_llm::TreeVerifyCapabilities { max_rows: 12 }),
            ..Default::default()
        };
        assert_eq!(
            recommended.request(&caps),
            (
                Speculative::proposer(SpeculativeProposer::BlockDraft, 3),
                SpeculativeVerify::Linear
            )
        );
        assert_eq!(
            tree.request(&caps),
            (
                Speculative::proposer(SpeculativeProposer::BlockDraft, 4),
                SpeculativeVerify::Tree { max_rows: 12 }
            )
        );
        assert_eq!(
            linear.request(&caps),
            (
                Speculative::proposer(SpeculativeProposer::Mtp, 3),
                SpeculativeVerify::Linear
            )
        );
        // Nothing advertised: the request still names the proposer and a tree, so the provider
        // falls back with the reason in its report.
        assert_eq!(
            tree.request(&TextLlmCapabilities::default()),
            (
                Speculative::proposer(SpeculativeProposer::BlockDraft, 1),
                SpeculativeVerify::Tree {
                    max_rows: core_llm::MAX_TREE_ROWS
                }
            )
        );
        // The env knob takes the path form beside the plain one.
        let knobs = |name: &str| {
            (name == "SPECULATIVE_BENCH_OPTIONS").then(|| {
                r#"["off", {"proposer": "block_draft", "depth": "max", "verify": {"tree": {"max_rows": 16}}}]"#
                    .to_string()
            })
        };
        let config = bench_config("/snap/m", "mlx", &knobs).unwrap();
        assert_eq!(config.options[0], Speculative::Off);
        assert_eq!(
            config.options[1],
            BenchOption::Path {
                proposer: SpeculativeProposer::BlockDraft,
                depth: BenchBound::Max,
                tree_rows: Some(BenchBound::Fixed(16)),
            }
        );
    }

    /// SW-7200: every row records the request it actually sent (`speculative`, `verify`), the
    /// whole-request wall time, the proposer's time and each repeat's memory — the backend's own
    /// high-water mark when it keeps one, else the largest reading at the streamed tokens.
    #[test]
    fn the_bench_records_each_paths_request_draft_time_and_memory() {
        let prompts = speculative_prompt_set();
        let path = BenchOption::Path {
            proposer: SpeculativeProposer::PromptLookup,
            depth: BenchBound::Max,
            tree_rows: Some(BenchBound::Fixed(3)),
        };
        let config = BenchConfig {
            options: vec![Speculative::Off.into(), path],
            repeats: 2,
            ..stub_config()
        };
        let provider = stub(false, false);

        // A reader without a high-water mark: one reading per token, rising by one each time.
        let used = std::cell::Cell::new(100u64);
        let next = || {
            used.set(used.get() + 1);
            Some(used.get())
        };
        let sampled = BenchMemory {
            source: "test_used",
            used: &next,
            peak: None,
        };
        let doc =
            run_speculative_bench_with(&provider, &prompts[..1], &config, Some(&sampled)).unwrap();
        // The stub advertises prompt lookup at max depth 7 and no tree: the path asked for both.
        assert_eq!(
            provider.seen_speculative.borrow()[3],
            (
                Speculative::proposer(SpeculativeProposer::PromptLookup, 7),
                SpeculativeVerify::Tree { max_rows: 3 }
            )
        );
        let json = doc.to_json();
        assert_eq!(
            json["memory"],
            json!({"source": "test_used", "peak": "max_at_tokens"})
        );
        let off = &json["rows"][0];
        assert_eq!(off["requested"], "off");
        assert_eq!(off["speculative"], "off");
        assert_eq!(off["verify"], "linear");
        assert_eq!(off["draft_time"], Value::Null);
        assert_eq!(off["draft_ms"], Value::Null);
        let lookup = &json["rows"][1];
        assert_eq!(lookup["requested"], path.to_wire());
        assert_eq!(
            lookup["speculative"],
            json!({"proposer": "prompt_lookup", "depth": 7})
        );
        assert_eq!(lookup["verify"], json!({"tree": {"max_rows": 3}}));
        assert_eq!(
            lookup["draft_time"],
            json!({"calls": 4, "host_synchronized_calls": 4, "total_ms": 8.0, "per_call_ms": 2.0})
        );
        assert_eq!(lookup["draft_ms"]["mean"], 8.0);
        assert_eq!(lookup["wall_ms"]["n"], 2);
        for row in [off, lookup] {
            for sample in row["samples"].as_array().unwrap() {
                // Five tokens: a reading before, one per token and one at the end.
                let before = sample["memory_before_bytes"].as_u64().unwrap();
                assert_eq!(
                    sample["peak_memory_bytes"].as_u64(),
                    Some(before + 6),
                    "{sample}"
                );
                assert!(sample["wall_ms"].is_number(), "{sample}");
            }
            assert_eq!(row["peak_memory_bytes"]["n"], 2);
        }

        // A reader with its own high-water mark: reset before, read after, no per-token reads.
        let resets = std::cell::Cell::new(0);
        let reset = || resets.set(resets.get() + 1);
        let reads = std::cell::Cell::new(0);
        let current = || {
            reads.set(reads.get() + 1);
            Some(7)
        };
        let high_water = || Some(42);
        let tracked = BenchMemory {
            source: "test_allocator",
            used: &current,
            peak: Some((&reset, &high_water)),
        };
        let doc =
            run_speculative_bench_with(&provider, &prompts[..1], &config, Some(&tracked)).unwrap();
        // Two options x two repeats; the warm-ups are not read.
        assert_eq!((resets.get(), reads.get()), (4, 4));
        let json = doc.to_json();
        assert_eq!(json["memory"]["peak"], "backend_high_water");
        let sample = &json["rows"][1]["samples"][0];
        assert_eq!(
            (&sample["memory_before_bytes"], &sample["peak_memory_bytes"]),
            (&json!(7), &json!(42))
        );

        // Without a reader nothing is invented.
        let json = run_speculative_bench(&provider, &prompts[..1], &config)
            .unwrap()
            .to_json();
        assert_eq!(json["memory"], Value::Null);
        assert_eq!(json["rows"][0]["peak_memory_bytes"], Value::Null);
        assert_eq!(
            json["rows"][0]["samples"][0]["peak_memory_bytes"],
            Value::Null
        );
        // Every SW-7200 / SW-F356 key is on every row.
        for row in json["rows"].as_array().unwrap() {
            for key in BENCH_PATH_ROW_KEYS {
                assert!(row.get(key).is_some(), "row lacks `{key}`");
            }
        }
    }

    #[test]
    fn prefix_checkpoint_prompt_set_knobs_and_telemetry_work_end_to_end_on_stub() {
        let prompts = prefix_checkpoint_prompt_set();
        let ids: Vec<_> = prompts.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "short_turn1",
                "short_turn1_edited",
                "short_doc_q1",
                "short_doc_q2",
                "long_turn1",
                "long_turn1_edited",
                "long_doc_q1",
                "long_doc_q2",
            ]
        );
        // Paired short document questions designate `MessageChars` and long document questions
        // designate `Messages { count: 3 }`.
        assert_eq!(
            prompts[2].prefix_checkpoints,
            Some(PrefixCheckpointPolicy::with_document(
                PrefixDocumentSpan::MessageChars {
                    message: 0,
                    chars: CODE_EDIT.chars().count(),
                }
            ))
        );
        assert_eq!(
            prompts[6].prefix_checkpoints,
            Some(PrefixCheckpointPolicy::with_document(
                PrefixDocumentSpan::Messages { count: 3 }
            ))
        );
        // Short & long prompts validate against Capabilities.
        let caps = TextLlmCapabilities {
            prefix_checkpoints: Some(core_llm::PrefixCheckpointCapabilities {
                max_checkpoints_per_request: 4,
                supports_document_span: true,
                supports_hybrid_boundaries: true,
            }),
            ..Default::default()
        };
        for prompt in &prompts {
            let req = bench_request(prompt, Speculative::Off, &Sampling::greedy(), 4);
            caps.validate_request("stub", &req).unwrap();
        }
        assert!(
            prompts[4].messages[0].text_content().len()
                > prompts[0].messages[0].text_content().len()
        );

        let knobs = |name: &str| match name {
            "SPECULATIVE_BENCH_PROMPT_SET" => Some("prefix_checkpoints".to_string()),
            "SPECULATIVE_BENCH_PREFIX_CHECKPOINTS" => Some("off".to_string()),
            _ => None,
        };
        let off_cfg = bench_config("/snap/Model-7B", "mlx", &knobs).unwrap();
        assert_eq!(off_cfg.prompt_set, BenchPromptSet::PrefixCheckpoints);
        assert_eq!(off_cfg.prefix_checkpoints, Some(PrefixCheckpointMode::Off));
        // Unset options/repeats default to ["off"] and 1 for paired checkpoint sequences.
        assert_eq!(off_cfg.options, vec![BenchOption::Plain(Speculative::Off)]);
        assert_eq!(off_cfg.repeats, 1);
        assert!(bench_config("/snap/Model-7B", "mlx", &|k| {
            (k == "SPECULATIVE_BENCH_PROMPT_SET").then(|| "unknown".to_string())
        })
        .is_err());
        assert!(bench_config("/snap/Model-7B", "mlx", &|k| {
            (k == "SPECULATIVE_BENCH_PREFIX_CHECKPOINTS").then(|| "always".to_string())
        })
        .is_err());

        // `off` override forces every request (even `short_doc_q1`) to `off`, runs one isolated
        // unrelated warmup before the timed sequence, and clears the prefix cache before repeat 0.
        let off_provider = stub(false, false);
        let off_doc = run_speculative_bench(&off_provider, &prompts, &off_cfg).unwrap();
        assert_eq!(off_provider.prefix_clears.get(), 1);
        assert_eq!(off_provider.seen_prefix_checkpoints.borrow().len(), 9);
        assert_eq!(off_provider.seen.borrow()[0], BENCH_WARMUP_PROMPT);
        assert!(off_provider
            .seen_prefix_checkpoints
            .borrow()
            .iter()
            .all(|p| *p == Some(PrefixCheckpointPolicy::off())));
        let off_json = off_doc.to_json();
        assert_eq!(off_json["rows"][2]["prefix_checkpoints"]["policy"], "off");

        // `auto` override with warmup off runs the 8-prompt sequence cleanly without a warmup.
        let auto_provider = stub(false, false);
        let auto_cfg = BenchConfig {
            prefix_checkpoints: Some(PrefixCheckpointMode::Auto),
            warmup: false,
            ..off_cfg.clone()
        };
        let auto_doc = run_speculative_bench(&auto_provider, &prompts, &auto_cfg).unwrap();
        assert_eq!(auto_provider.prefix_clears.get(), 1);
        assert_eq!(auto_provider.seen_prefix_checkpoints.borrow().len(), 8);
        assert_eq!(
            auto_provider.seen_prefix_checkpoints.borrow()[0],
            Some(PrefixCheckpointPolicy::auto())
        );
        assert_eq!(
            auto_provider.seen_prefix_checkpoints.borrow()[2],
            prompts[2].prefix_checkpoints
        );
        assert_eq!(
            auto_provider.seen_prefix_checkpoints.borrow()[6],
            prompts[6].prefix_checkpoints
        );
        let auto_json = auto_doc.to_json();
        assert_eq!(
            auto_json["rows"][2]["prefix_checkpoints"]["policy"],
            "document"
        );
        assert_eq!(
            auto_json["rows"][2]["prefix_checkpoints"]["protected_bytes"],
            512
        );
        for key in BENCH_PATH_ROW_KEYS {
            assert!(auto_json["rows"][2].get(key).is_some(), "lacks {key}");
        }

        // Multiple options and repeats execute per-option -> per-repeat full sequences with
        // prefix-cache resets in between, while returning rows in prompt-major order.
        let multi_provider = stub(false, false);
        let multi_cfg = BenchConfig {
            options: vec![Speculative::Off.into(), Speculative::Auto.into()],
            repeats: 2,
            warmup: true,
            ..off_cfg
        };
        let multi_doc = run_speculative_bench(&multi_provider, &prompts, &multi_cfg).unwrap();
        assert_eq!(multi_provider.prefix_clears.get(), 4);
        assert_eq!(multi_provider.seen.borrow().len(), 2 * (1 + 2 * 8));
        assert_eq!(multi_provider.seen.borrow()[0], BENCH_WARMUP_PROMPT);
        assert_eq!(multi_provider.seen.borrow()[1 + 2 * 8], BENCH_WARMUP_PROMPT);
        assert_eq!(
            multi_provider.seen.borrow()[1],
            prompts[0].messages[0].text_content()
        );
        assert_eq!(
            multi_provider.seen.borrow()[2],
            prompts[1].messages[0].text_content()
        );
        assert_eq!(
            multi_provider.seen.borrow()[9],
            prompts[0].messages[0].text_content()
        );
        assert_eq!(multi_doc.rows.len(), 16);
        assert_eq!(multi_doc.rows[0].prompt_id, "short_turn1");
        assert_eq!(multi_doc.rows[0].requested, Speculative::Off);
        assert_eq!(multi_doc.rows[1].prompt_id, "short_turn1");
        assert_eq!(multi_doc.rows[1].requested, Speculative::Auto);
        assert_eq!(multi_doc.rows[0].samples.len(), 2);
    }

    #[test]
    fn bench_row_serializes_adaptive_speculative_telemetry() {
        use core_llm::{
            AdaptiveCostSummary, AdaptiveEventKind, AdaptiveSpeculativeEvent,
            AdaptiveSpeculativeReport,
        };
        let report = DecodeReport {
            proposer: ProposerKind::Mtp,
            draft_tokens: Some(3),
            proposed_tokens: 40,
            accepted_tokens: 30,
            verify_steps: 16,
            adaptive_speculative: Some(AdaptiveSpeculativeReport {
                adaptive: true,
                candidates: vec![
                    ProposerKind::Mtp,
                    ProposerKind::PromptLookup,
                    ProposerKind::None,
                ],
                initial_proposer: ProposerKind::Mtp,
                initial_depth: 2,
                final_proposer: ProposerKind::PromptLookup,
                final_depth: 4,
                depth_changes: 1,
                proposer_switches: 1,
                plain_reason: None,
                events: vec![AdaptiveSpeculativeEvent {
                    token_offset: 32,
                    verify_step: 12,
                    kind: AdaptiveEventKind::ProposerSwitched,
                    from_proposer: ProposerKind::Mtp,
                    from_depth: 3,
                    to_proposer: ProposerKind::PromptLookup,
                    to_depth: 4,
                    reason: "probe beat incumbent".into(),
                }],
                cost: Some(AdaptiveCostSummary {
                    proposal_ns: 2_000_000,
                    verify_ns: 10_000_000,
                    rollback_ns: 500_000,
                    sync_ns: 500_000,
                    total_ns: 13_000_000,
                    host_syncs: 10,
                    committed_tokens: 26,
                }),
                lookup_cascade_steps: 2,
                lookup_cascade_accepted: 9,
            }),
            ..Default::default()
        };
        let row = BenchRow {
            prompt_id: "code_edit".into(),
            class: PromptClass::Predictable,
            requested: BenchOption::Plain(Speculative::Auto),
            speculative: Speculative::Auto,
            verify: SpeculativeVerify::Linear,
            thinking: BenchThinking::Default,
            sampling: Sampling::greedy(),
            constraint: "none",
            prompt_tokens: 64,
            generated_tokens: 26,
            timing_source: "backend",
            token_digest: token_stream_digest(&[(1, "a".into()), (2, "b".into())]),
            samples: vec![BenchSample {
                ttft_ms: Some(12.0),
                wall_ms: Some(42.0),
                draft_ms: Some(2.0),
                target_verify_ms: Some(20.0),
                decide_host_ms: Some(4.0),
                commit_ms: Some(1.5),
                prefill_ms: 10.0,
                decode_ms: 32.0,
                decode_tok_s: Some(80.0),
                generated_tokens: 26,
                prefix_hit_tokens: Some(0),
                memory_before_bytes: Some(1_000_000),
                peak_memory_bytes: Some(1_100_000),
            }],
            report: Some(report),
        };
        let v = row.to_json();
        let a = &v["adaptive_speculative"];
        assert_eq!(a["adaptive"], true);
        assert_eq!(a["initial_proposer"], "mtp");
        assert_eq!(a["final_proposer"], "prompt_lookup");
        assert_eq!(a["depth_changes"], 1);
        assert_eq!(a["proposer_switches"], 1);
        assert_eq!(a["events"][0]["kind"], "proposer_switched");
        let cost = &a["cost"];
        assert_eq!(cost["committed_tokens"], 26);
        assert_eq!(cost["host_syncs"], 10);
        let expected_cost = serde_json::json!({
            "proposal_ms": 2.0,
            "verify_ms": 10.0,
            "rollback_ms": 0.5,
            "sync_ms": 0.5,
            "total_ms": 13.0,
            "host_syncs": 10,
            "committed_tokens": 26,
            "ms_per_committed_token": 0.5,
        });
        assert_eq!(cost, &expected_cost);
    }

    #[test]
    fn qwen38_production_shapes_constraints_and_phase_timings_are_recorded_on_stub() {
        let h3_schema = h3_expand_t2i_schema().unwrap();
        assert!(h3_schema.accepts(r#"{"expanded_caption":"sunlit moss","aspect_ratio":"16:9"}"#));
        assert!(!h3_schema.accepts(r#"{"expanded_caption":"sunlit moss","aspect_ratio":"5:4"}"#));
        let desc_schema = describer_json_schema().unwrap();
        assert!(desc_schema.accepts(
            r#"{"description":"a","style":"b","camera":"c","composition":"d","lighting":"e","environment":"f","pose":"g"}"#
        ));

        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |key: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| (*v).to_string())
            }
        };
        let prod_cfg = bench_config(
            "/snap/qwen38",
            "mlx",
            &env(&[
                ("SPECULATIVE_BENCH_PROMPT_SET", "qwen38_production"),
                ("SPECULATIVE_BENCH_REPEATS", "2"),
                ("SPECULATIVE_BENCH_WARMUP", "0"),
            ]),
        )
        .unwrap();
        assert_eq!(prod_cfg.prompt_set, BenchPromptSet::Qwen38Production);
        assert!(!prod_cfg.sampling_override);
        assert_eq!(prod_cfg.constraint, None);

        let override_cfg = bench_config(
            "/snap/qwen38",
            "candle-cuda",
            &env(&[
                ("SPECULATIVE_BENCH_PROMPT_SET", "describer_json"),
                ("SPECULATIVE_BENCH_CONSTRAINT", "describer_schema"),
                (
                    "SPECULATIVE_BENCH_SAMPLING",
                    r#"{"temperature": 0.4, "top_p": 0.9}"#,
                ),
            ]),
        )
        .unwrap();
        assert_eq!(override_cfg.prompt_set, BenchPromptSet::DescriberJson);
        assert!(override_cfg.sampling_override);
        assert_eq!(
            override_cfg.constraint,
            Some(BenchConstraint::DescriberSchema)
        );
        assert!(bench_constraint(&env(&[("SPECULATIVE_BENCH_CONSTRAINT", "invalid")])).is_err());

        let mut provider = stub(false, false);
        provider.descriptor.capabilities.supports_system_prompt = true;
        provider.descriptor.capabilities.supports_thinking = true;
        provider.descriptor.capabilities.supported_constraints = vec![
            core_llm::ConstraintKind::Json,
            core_llm::ConstraintKind::JsonSchema,
        ];

        let prompts = qwen38_production_prompt_set();
        let doc = run_speculative_bench(&provider, &prompts, &prod_cfg).unwrap();
        let json = doc.to_json();
        assert_eq!(json["prompt_set"], "qwen38_production");
        assert_eq!(json["constraint"], Value::Null);
        let rows = json["rows"].as_array().unwrap();
        assert_eq!(rows.len(), prompts.len() * prod_cfg.options.len());

        // Check production shapes per prompt row (sampling, constraint, thinking, phase timings, sampler_path).
        let find = |id: &str, opt: &str| -> &Value {
            rows.iter()
                .find(|r| r["prompt_id"] == id && r["requested"] == opt)
                .unwrap_or_else(|| panic!("missing ({id}, {opt})"))
        };
        let desc_row = find("describer_json", "off");
        assert_eq!(desc_row["thinking"], "off");
        assert_eq!(desc_row["constraint"], "json");
        assert_eq!(desc_row["sampling"]["temperature"], 0.4);
        assert_eq!(desc_row["sampling"]["top_p"], 0.9);
        assert_eq!(desc_row["sampler_path"], "host:stub");

        let condense_row = find("condense", "off");
        assert_eq!(condense_row["thinking"], "off");
        assert_eq!(condense_row["constraint"], "none");
        assert_eq!(condense_row["sampling"]["temperature"], 0.4);
        assert_eq!(condense_row["sampling"]["top_p"], 0.9);

        let h3_row = find("h3_expand", "auto");
        assert_eq!(h3_row["thinking"], "on");
        assert_eq!(h3_row["constraint"], "json_schema");
        assert_eq!(h3_row["sampling"]["temperature"], 1.0);
        assert_eq!(h3_row["sampling"]["top_p"], 0.95);
        assert_eq!(h3_row["sampling"]["top_k"], 20);
        assert_eq!(h3_row["sampler_path"], "host:stub");

        let code_row = find("code_edit", "off");
        assert_eq!(code_row["thinking"], "default");
        assert_eq!(code_row["constraint"], "none");
        assert_eq!(code_row["sampling"]["temperature"], 0.0);
        assert_eq!(code_row["sampler_path"], "none");

        // Timing summary breakdown helper keeps clock-assertion static analyzer happy while
        // verifying all phase means and sample series are populated.
        let phase_means = |row: &Value| -> [Option<f64>; 4] {
            [
                row["draft_ms"]["mean"].as_f64(),
                row["target_verify_ms"]["mean"].as_f64(),
                row["decide_host_ms"]["mean"].as_f64(),
                row["commit_ms"]["mean"].as_f64(),
            ]
        };
        assert_eq!(
            phase_means(h3_row),
            [Some(8.0), Some(14.0), Some(3.0), Some(1.5)]
        );
        assert_eq!(
            phase_means(code_row),
            [None, Some(14.0), Some(3.0), Some(0.0)]
        );
        for key in BENCH_PATH_ROW_KEYS {
            assert!(h3_row.get(key).is_some(), "lacks {key}");
        }
        for key in BENCH_PATH_DOCUMENT_KEYS {
            assert!(json.get(key).is_some(), "doc lacks {key}");
        }
    }

    /// SW-7430: `SPECULATIVE_BENCH_DRAFT_LM_HEAD_QUANTIZE` parses into
    /// `LoadSpec::draft_lm_head_quantize`, rejects unsupported precisions, and is recorded on the
    /// benchmark JSON document (`draft_lm_head_quantize`).
    #[test]
    fn draft_lm_head_quantize_parses_validates_and_records_in_document() {
        let single = |name: &'static str, value: &'static str| {
            move |k: &str| (k == name).then(|| value.to_string())
        };
        assert_eq!(
            bench_load_spec("/snap/m", &|_| None)
                .unwrap()
                .draft_lm_head_quantize,
            None
        );
        for (raw, expected) in [
            ("", None),
            ("none", None),
            ("off", None),
            ("q8", Some(Quantize::Q8)),
            ("q4", Some(Quantize::Q4)),
        ] {
            let spec = bench_load_spec(
                "/snap/m",
                &single("SPECULATIVE_BENCH_DRAFT_LM_HEAD_QUANTIZE", raw),
            )
            .unwrap();
            assert_eq!(spec.draft_lm_head_quantize, expected, "raw={raw:?}");
            let draft_spec =
                bench_load_spec("/snap/m", &single("SPECULATIVE_BENCH_DRAFT_QUANTIZE", raw))
                    .unwrap();
            assert_eq!(draft_spec.draft_quantize, expected, "draft raw={raw:?}");
        }
        for bad in ["bf16", "nvfp4", "q2", "Q8", "true"] {
            let err = bench_load_spec(
                "/snap/m",
                &single("SPECULATIVE_BENCH_DRAFT_LM_HEAD_QUANTIZE", bad),
            )
            .unwrap_err();
            assert!(
                err.contains("SPECULATIVE_BENCH_DRAFT_LM_HEAD_QUANTIZE"),
                "{bad}: {err}"
            );
        }

        // Document serialization records `null`, `"q8"`, and `"q4"`.
        let prompts = &speculative_prompt_set()[..1];
        let config = BenchConfig {
            options: vec![Speculative::Off.into()],
            repeats: 1,
            warmup: false,
            ..stub_config()
        };
        let mut doc = run_speculative_bench(&stub(false, false), prompts, &config).unwrap();
        assert_eq!(doc.to_json()["draft_lm_head_quantize"], Value::Null);
        doc.draft_lm_head_quantize = Some(Quantize::Q8);
        assert_eq!(doc.to_json()["draft_lm_head_quantize"], json!("q8"));
        doc.draft_lm_head_quantize = Some(Quantize::Q4);
        assert_eq!(doc.to_json()["draft_lm_head_quantize"], json!("q4"));
    }

    /// SW-7430: `{"mode": "auto", "verify": ...}` parses as `BenchOption::Auto`, round-trips its
    /// wire form, and resolves to `(Speculative::Auto, SpeculativeVerify::Tree { max_rows })` so
    /// CI probes can measure SW-7354 adaptive tree verification directly.
    #[test]
    fn auto_verify_bench_option_round_trips_and_resolves_adaptive_tree() {
        let parse = |text: &str| BenchOption::from_wire(&serde_json::from_str(text).unwrap());
        let auto_tree_max =
            parse(r#"{"mode": "auto", "verify": {"tree": {"max_rows": "max"}}}"#).unwrap();
        assert_eq!(
            auto_tree_max,
            BenchOption::Auto {
                tree_rows: Some(BenchBound::Max),
            }
        );
        let auto_tree_8 =
            parse(r#"{"mode": "auto", "verify": {"tree": {"max_rows": 8}}}"#).unwrap();
        let auto_linear = parse(r#"{"mode": "auto", "verify": "linear"}"#).unwrap();
        for option in [auto_tree_max, auto_tree_8, auto_linear] {
            assert_eq!(BenchOption::from_wire(&option.to_wire()), Ok(option));
        }
        // Legacy `{"mode": "auto"}` without `verify` remains a plain option.
        assert_eq!(
            parse(r#"{"mode": "auto"}"#),
            Ok(BenchOption::Plain(Speculative::Auto))
        );

        let caps = TextLlmCapabilities {
            tree_verify: Some(core_llm::TreeVerifyCapabilities { max_rows: 12 }),
            ..Default::default()
        };
        assert_eq!(
            auto_tree_max.request(&caps),
            (Speculative::Auto, SpeculativeVerify::Tree { max_rows: 12 })
        );
        assert_eq!(
            auto_tree_8.request(&caps),
            (Speculative::Auto, SpeculativeVerify::Tree { max_rows: 8 })
        );
        assert_eq!(
            auto_linear.request(&caps),
            (Speculative::Auto, SpeculativeVerify::Linear)
        );
        assert_eq!(
            auto_tree_max.request(&TextLlmCapabilities::default()),
            (
                Speculative::Auto,
                SpeculativeVerify::Tree {
                    max_rows: core_llm::MAX_TREE_ROWS,
                }
            )
        );

        for bad in [
            r#"{"mode": "off", "verify": {"tree": {"max_rows": "max"}}}"#,
            r#"{"mode": "enabled", "draft_tokens": 3, "verify": "linear"}"#,
            r#"{"mode": "auto", "verify": "tree"}"#,
            r#"{"mode": "auto", "verify": {"tree": {"max_rows": 0}}}"#,
            r#"{"mode": "auto", "verify": "linear", "extra": 1}"#,
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
}
