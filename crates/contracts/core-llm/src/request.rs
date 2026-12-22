//! The request model, sampling policy, and provider load spec.

use crate::cancel::CancelFlag;
use crate::constraint::Constraint;
use crate::message::Message;

/// Reasoning budgets for Glimmer 1.5 (all four levels) and Qwen. Qwen3.8 takes `xhigh` (its default),
/// `medium` and `low`; Qwen4 takes `xhigh`, `high` (its default) and `low`. Which of them a loaded
/// model offers is [`reasoning_efforts`](crate::TextLlmCapabilities::reasoning_efforts), and its
/// template refuses the others.
///
/// The spellings deliberately match the template kwargs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// The most thorough reasoning budget.
    XHigh,
    /// Qwen4's default budget.
    High,
    /// Qwen3.8's middle reasoning budget (no extra budget instruction is injected).
    Medium,
    /// The brief, focused reasoning budget.
    Low,
}

impl ReasoningEffort {
    /// The exact `reasoning_effort` chat-template kwarg.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Medium => "medium",
            Self::Low => "low",
        }
    }
}

/// Legacy request policy for an in-checkpoint multi-token predictor (MTP) — the pre-sc-24432
/// form of [`Speculative`], still honoured through [`TextLlmRequest::mtp`]. It maps onto the
/// proposer-agnostic option one-to-one ([`From<MtpMode> for Speculative`](Speculative)): `Off` is
/// `off`, `Auto` is `auto`, and `Enabled { draft_tokens }` is `{proposer: mtp, depth}`.
///
/// MTP is an optional speculative decoder: the base autoregressive distribution remains valid
/// without it, while enabled runs use target-model verification to preserve that distribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MtpMode {
    /// Use the ordinary autoregressive path. This is the compatibility-preserving default.
    #[default]
    Off,
    /// Use MTP when the loaded model advertises it, otherwise use ordinary autoregressive decode.
    Auto,
    /// Require MTP and propose at most `draft_tokens` tokens per target verification pass.
    Enabled {
        /// Number of speculative draft tokens (`>= 1`). Above the provider's advertised limit it
        /// runs at that limit, the clamp named in the decode report (sc-24438).
        draft_tokens: u32,
    },
}

/// A proposal source a speculative request can name (epic sc-24432 E4). The wire and label
/// spellings are `mtp`, `prompt_lookup`, `draft_model` and `block_draft`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeculativeProposer {
    /// The checkpoint's own multi-token-prediction head.
    Mtp,
    /// Prompt lookup: drafts copied from the most recent earlier occurrence of the context's
    /// trailing n-gram ([`ngram_propose`](crate::speculative::ngram_propose)). Needs no extra
    /// weights, so every backend that runs the speculative engine can offer it.
    PromptLookup,
    /// A separate, smaller draft model sharing the target's vocabulary.
    DraftModel,
    /// A block draft (SW-F360): a small draft model that reads the target's hidden rows at its
    /// configured layers and proposes a whole block of tokens in one forward (DSpine;
    /// [`BlockDraftFormat`](crate::BlockDraftFormat)).
    BlockDraft,
}

impl SpeculativeProposer {
    /// Every proposer, in declaration order; [`Speculative::Auto`] considers only `mtp` then
    /// `prompt_lookup` ([`resolve_speculative`](crate::resolve_speculative)).
    pub const ALL: [SpeculativeProposer; 4] = [
        SpeculativeProposer::Mtp,
        SpeculativeProposer::PromptLookup,
        SpeculativeProposer::DraftModel,
        SpeculativeProposer::BlockDraft,
    ];

    /// The stable lower-case wire / evidence label (`mtp`, `prompt_lookup`, `draft_model`,
    /// `block_draft`).
    pub const fn label(self) -> &'static str {
        match self {
            SpeculativeProposer::Mtp => "mtp",
            SpeculativeProposer::PromptLookup => "prompt_lookup",
            SpeculativeProposer::DraftModel => "draft_model",
            SpeculativeProposer::BlockDraft => "block_draft",
        }
    }
}

impl std::fmt::Display for SpeculativeProposer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

impl std::str::FromStr for SpeculativeProposer {
    type Err = crate::Error;

    fn from_str(value: &str) -> crate::Result<Self> {
        SpeculativeProposer::ALL
            .into_iter()
            .find(|p| p.label() == value)
            .ok_or_else(|| {
                crate::Error::InvalidRequest(format!(
                    "unknown speculative proposer `{value}`; expected mtp, prompt_lookup, \
                     draft_model or block_draft"
                ))
            })
    }
}

/// The one proposer-agnostic speculative-decoding option (epic sc-24432 E4):
/// `off | auto | {proposer: mtp|prompt_lookup|draft_model|block_draft, depth}`.
///
/// Speculation changes the speed, never the output: greedy output is the plain path's, and a
/// stochastic run keeps the target distribution through exact rejection sampling. What a request
/// actually ran is reported per generation in
/// [`DecodeReport`](crate::DecodeReport) (`proposer`, `draft_tokens`, `fallbacks`).
///
/// **Wire form.** Serializes as `"off"`, `"auto"` or `{"proposer": "<label>", "depth": N}`.
/// Deserialization also accepts the legacy `mtp` request shape (`{"mode": "off" | "auto"}`,
/// `{"mode": "enabled", "draft_tokens": N}`), so a consumer DTO can keep reading an old `mtp` field
/// with `#[serde(alias = "mtp")]` on its `speculative` field: `enabled` maps to
/// `{proposer: mtp, depth: draft_tokens}`, `off` / `auto` to themselves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Speculative {
    /// Plain token-at-a-time decoding.
    #[default]
    Off,
    /// The best proposer the loaded model advertises, at its recommended depth: MTP where the
    /// model has a head, else prompt lookup; plain decoding (with the reason named) when the
    /// backend offers neither ([`resolve_speculative`](crate::speculative::resolve_speculative)).
    Auto,
    /// Exactly this proposer, proposing up to `depth` tokens per target verification pass. A
    /// proposer the model does not advertise, or a zero depth, is refused by
    /// [`TextLlmCapabilities::validate_request`](crate::TextLlmCapabilities::validate_request); a
    /// depth above the advertised maximum runs at that maximum, the clamp named in
    /// [`DecodeReport::fallbacks`](crate::DecodeReport::fallbacks) (sc-24438).
    Proposer {
        /// The proposal source.
        proposer: SpeculativeProposer,
        /// Draft tokens per verification pass (`>= 1`).
        depth: u32,
    },
}

impl Speculative {
    /// `{proposer, depth}`.
    pub const fn proposer(proposer: SpeculativeProposer, depth: u32) -> Self {
        Speculative::Proposer { proposer, depth }
    }
}

/// How a speculative verify pass lays out its candidates (feature SW-F328): one proposed
/// continuation (`linear`, the default and every pre-SW-F328 request's behaviour), or a bounded
/// **tree** of candidate continuations verified in one target forward with ancestor-only
/// visibility, keeping only the accepted branch's state.
///
/// The tree is an explicit opt-in: [`Speculative::Auto`] never turns it on. It runs only when a
/// proposer runs and the loaded model advertises it
/// ([`TextLlmCapabilities::tree_verify`](crate::TextLlmCapabilities::tree_verify)); otherwise the
/// request verifies linearly and [`DecodeReport::fallbacks`](crate::DecodeReport::fallbacks) says
/// why ([`resolve_tree_verify`](crate::speculative::tree::resolve_tree_verify)). Like every
/// speculative option it changes the speed, never the output distribution.
///
/// **Wire form.** `"linear"` or `{"tree": {"max_rows": N}}`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeculativeVerify {
    /// One proposed continuation per verify pass.
    #[default]
    Linear,
    /// A tree of at most `max_rows` candidate rows (beyond the anchor) per verify pass. Above
    /// the advertised bound it runs at that bound, the clamp named in the decode report; `0` is
    /// refused by [`TextLlmCapabilities::validate_request`](crate::TextLlmCapabilities::validate_request).
    Tree {
        /// Candidate rows per verify pass (`>= 1`).
        max_rows: u32,
    },
}

/// Exact multi-boundary prefix-checkpoint mode (feature SW-F356).
///
/// Wire form: `"off"` or `"auto"`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum PrefixCheckpointMode {
    /// Legacy single conversation-boundary behavior.
    #[default]
    Off,
    /// Capture reusable exact checkpoints at message, near-tail, shared-root, and any designated
    /// document-text boundaries within the per-model byte cap.
    Auto,
}

/// Explicitly designated reusable document/context prefix span whose checkpoint the cache protects
/// across intervening turns (feature SW-F356).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixDocumentSpan {
    /// Leading `count` messages of `messages`.
    Messages { count: usize },
    /// Leading `chars` UTF-8 scalar values of `messages[message]` (including preceding messages).
    MessageChars { message: usize, chars: usize },
    /// Leading `count` rendered prompt tokens.
    Tokens { count: usize },
}

/// Request-level exact prefix-checkpoint policy (feature SW-F356).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PrefixCheckpointPolicy {
    /// Checkpoint mode (`"off"` or `"auto"`).
    #[serde(default)]
    pub mode: PrefixCheckpointMode,
    /// Optional designated reusable document span to protect in the prefix store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<PrefixDocumentSpan>,
}

impl PrefixCheckpointPolicy {
    /// Disable multi-boundary prefix checkpoints (legacy single-boundary behavior).
    pub const fn off() -> Self {
        Self {
            mode: PrefixCheckpointMode::Off,
            document: None,
        }
    }

    /// Enable automatic message, near-tail, and shared-root prefix checkpoints.
    pub const fn auto() -> Self {
        Self {
            mode: PrefixCheckpointMode::Auto,
            document: None,
        }
    }

    /// Enable prefix checkpoints and protect a designated document-text span.
    pub const fn with_document(span: PrefixDocumentSpan) -> Self {
        Self {
            mode: PrefixCheckpointMode::Auto,
            document: Some(span),
        }
    }

    /// Whether multi-boundary checkpointing or document protection is requested.
    pub const fn is_active(&self) -> bool {
        matches!(self.mode, PrefixCheckpointMode::Auto) || self.document.is_some()
    }

    /// Stable lower-case policy label (`"off"`, `"auto"`, or `"document"`).
    pub const fn label(&self) -> &'static str {
        if self.document.is_some() {
            "document"
        } else {
            match self.mode {
                PrefixCheckpointMode::Off => "off",
                PrefixCheckpointMode::Auto => "auto",
            }
        }
    }
}

impl From<MtpMode> for Speculative {
    fn from(mode: MtpMode) -> Self {
        match mode {
            MtpMode::Off => Speculative::Off,
            MtpMode::Auto => Speculative::Auto,
            MtpMode::Enabled { draft_tokens } => {
                Speculative::proposer(SpeculativeProposer::Mtp, draft_tokens)
            }
        }
    }
}

impl serde::Serialize for Speculative {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        match self {
            Speculative::Off => serializer.serialize_str("off"),
            Speculative::Auto => serializer.serialize_str("auto"),
            Speculative::Proposer { proposer, depth } => {
                let mut s = serializer.serialize_struct("Speculative", 2)?;
                s.serialize_field("proposer", proposer)?;
                s.serialize_field("depth", depth)?;
                s.end()
            }
        }
    }
}

impl<'de> serde::Deserialize<'de> for Speculative {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        Speculative::from_wire(&value).map_err(serde::de::Error::custom)
    }
}

impl Speculative {
    /// Parse one wire value (see the type docs), naming what was wrong on a refusal.
    fn from_wire(value: &serde_json::Value) -> std::result::Result<Self, String> {
        use serde_json::Value;
        const EXPECTED: &str = "expected \"off\", \"auto\", {\"proposer\": \"mtp\" | \
                                \"prompt_lookup\" | \"draft_model\" | \"block_draft\", \"depth\": N} or the legacy \
                                mtp form {\"mode\": \"off\" | \"auto\" | \"enabled\", \
                                \"draft_tokens\": N}";
        let mode = |s: &str| match s {
            "off" => Ok(Speculative::Off),
            "auto" => Ok(Speculative::Auto),
            other => Err(format!("unknown speculative mode `{other}`; {EXPECTED}")),
        };
        let depth = |v: Option<&Value>, key: &str| -> std::result::Result<u32, String> {
            let v = v.ok_or_else(|| format!("speculative `{key}` is missing"))?;
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| format!("speculative `{key}` must be an unsigned 32-bit integer"))
        };
        let only = |map: &serde_json::Map<String, Value>, keys: &[&str]| match map
            .keys()
            .find(|k| !keys.contains(&k.as_str()))
        {
            Some(extra) => Err(format!(
                "unexpected speculative field `{extra}`; {EXPECTED}"
            )),
            None => Ok(()),
        };
        match value {
            Value::String(s) => mode(s),
            Value::Object(map) if map.contains_key("proposer") => {
                only(map, &["proposer", "depth"])?;
                let proposer = map["proposer"]
                    .as_str()
                    .ok_or_else(|| "speculative `proposer` must be a string".to_string())?
                    .parse::<SpeculativeProposer>()
                    .map_err(|e| e.to_string())?;
                Ok(Speculative::proposer(
                    proposer,
                    depth(map.get("depth"), "depth")?,
                ))
            }
            Value::Object(map) if map.contains_key("mode") => {
                // The legacy `mtp` request shape.
                match map["mode"].as_str() {
                    Some("enabled") => {
                        only(map, &["mode", "draft_tokens"])?;
                        Ok(Speculative::proposer(
                            SpeculativeProposer::Mtp,
                            depth(map.get("draft_tokens"), "draft_tokens")?,
                        ))
                    }
                    Some(other) => {
                        only(map, &["mode"])?;
                        mode(other)
                    }
                    None => Err(format!("speculative `mode` must be a string; {EXPECTED}")),
                }
            }
            _ => Err(format!("invalid speculative option; {EXPECTED}")),
        }
    }
}

impl std::str::FromStr for ReasoningEffort {
    type Err = crate::Error;

    fn from_str(value: &str) -> crate::Result<Self> {
        match value {
            "xhigh" => Ok(Self::XHigh),
            "high" => Ok(Self::High),
            "medium" => Ok(Self::Medium),
            "low" => Ok(Self::Low),
            unsupported => Err(crate::Error::InvalidRequest(format!(
                "unsupported reasoning_effort `{unsupported}`; expected xhigh, high, medium, or low"
            ))),
        }
    }
}

/// Backend-neutral sampling policy. The backend's sampler consumes these knobs; `core-llm` owns the
/// policy so it is identical across MLX and Candle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// Softmax temperature; `<= 0` ⇒ greedy.
    pub temperature: f32,
    /// Nucleus (top-p) threshold in `(0, 1]`; `>= 1` disables it.
    pub top_p: f32,
    /// Keep only the `top_k` highest-logit tokens; `0` disables it.
    pub top_k: usize,
    /// OpenAI/HF presence penalty: subtract this value once from every token logit whose token has
    /// appeared in the prompt or generated history. `0.0` disables it. Like
    /// [`repetition_penalty`](Self::repetition_penalty) it applies once per distinct id; it differs
    /// in being additive and in covering the full history rather than a recent window.
    pub presence_penalty: f32,
    /// Penalize only generated tokens (vLLM semantics), not prompt ids. Defaults to `false`,
    /// preserving the historical prompt-plus-generation policy. The backend resolves the actual
    /// expanded multimodal prompt boundary per request, not a caller-estimated text length.
    /// This does not change the independent repetition-penalty window.
    pub presence_penalty_generated_only: bool,
    /// CTRL/HF repetition penalty; `1.0` disables it. Multiplicative (a positive logit is divided by
    /// it, a negative one multiplied) and applied once per distinct id among the last
    /// [`repetition_context`](Self::repetition_context) tokens, however often the id occurs there.
    pub repetition_penalty: f32,
    /// History window the repetition penalty looks back over.
    pub repetition_context: usize,
}

impl Default for Sampling {
    fn default() -> Self {
        // Mild defaults suitable for chat; callers override per request.
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: false,
            repetition_penalty: 1.0,
            repetition_context: 0,
        }
    }
}

/// Whether a model's reasoning ("thinking") mode is requested for a generation.
///
/// Reasoning models (e.g. Qwen3) gate an internal `<think>…</think>` chain on an `enable_thinking`
/// chat-template kwarg. This enum is the backend-neutral control: it maps 1:1 to the
/// `transformers` `chat_template_kwargs={"enable_thinking": …}` semantics via
/// [`enable_thinking_kwarg`](TextLlmRequest::enable_thinking_kwarg). A provider only honors it when
/// it advertises [`supports_thinking`](crate::TextLlmCapabilities::supports_thinking).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThinkingMode {
    /// Use the model/template default — omit the kwarg entirely (the template decides).
    #[default]
    Auto,
    /// Request reasoning **on** (`enable_thinking=true`).
    Enabled,
    /// Request reasoning **off** — "no-think" (`enable_thinking=false`).
    Disabled,
}

impl ThinkingMode {
    /// The `enable_thinking` chat-template kwarg this mode maps to: `None` for [`Auto`](Self::Auto)
    /// (omit it, so the template's `is defined` test is false), else `Some(bool)`.
    pub fn enable_thinking_kwarg(self) -> Option<bool> {
        match self {
            ThinkingMode::Auto => None,
            ThinkingMode::Enabled => Some(true),
            ThinkingMode::Disabled => Some(false),
        }
    }
}

impl Sampling {
    /// Deterministic greedy decoding.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: false,
            repetition_penalty: 1.0,
            repetition_context: 0,
        }
    }

    /// Whether these knobs describe greedy decoding.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Whether a history-dependent logit penalty (repetition or presence) is requested. Penalties
    /// read the token history, so a backend applies them on the host.
    pub fn is_penalized(&self) -> bool {
        self.repetition_penalty != 1.0 || self.presence_penalty != 0.0
    }

    /// The backend-neutral sampler routing policy (epic sc-24128, story sc-24133; updated SW-7356):
    /// temperature, top-k, top-p, constraint bitmasks and history penalties are all expressible on
    /// accelerators with device sampler support, so the canonical policy is [`SamplerPath::Device`].
    /// A backend that has no device kernels for the requested features (CPU, or a fallback
    /// device) overrides to [`host_fallback_path`](Self::host_fallback_path) /
    /// [`HostSampleReason::DeviceUnavailable`], and degenerate temperatures take
    /// [`HostSampleReason::DegenerateTemperature`] — never silently: the chosen path is what it
    /// reports.
    pub fn sampler_path(&self, _constrained: bool) -> SamplerPath {
        SamplerPath::Device
    }

    /// Fallback host reason when the active backend device has no on-device kernels for a
    /// constraint or history penalty (e.g. CPU).
    pub fn host_fallback_path(&self, constrained: bool) -> SamplerPath {
        if constrained {
            SamplerPath::Host(HostSampleReason::Constraint)
        } else if self.is_penalized() {
            SamplerPath::Host(HostSampleReason::Penalty)
        } else {
            SamplerPath::Device
        }
    }
}

/// Where a backend drew a token (epic sc-24128, story sc-24133). Telemetry, never a silent
/// downgrade: a request that ran on the host says so and says why.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplerPath {
    /// Sampled on the accelerator; only the chosen token id crosses to the host.
    Device,
    /// The logits row was copied to the host and sampled there.
    Host(HostSampleReason),
}

impl SamplerPath {
    /// `"device"` or `"host"`.
    pub fn label(&self) -> &'static str {
        match self {
            SamplerPath::Device => "device",
            SamplerPath::Host(_) => "host",
        }
    }

    /// Why the host path ran, or `None` on the device path.
    pub fn host_reason(&self) -> Option<HostSampleReason> {
        match self {
            SamplerPath::Device => None,
            SamplerPath::Host(reason) => Some(*reason),
        }
    }
}

impl std::fmt::Display for SamplerPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SamplerPath::Device => f.write_str("device"),
            SamplerPath::Host(reason) => write!(f, "host:{}", reason.label()),
        }
    }
}

/// Why a token was sampled on the host rather than on the accelerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostSampleReason {
    /// A repetition or presence penalty reads the token history.
    Penalty,
    /// A grammar / JSON constraint mask is applied on the host.
    Constraint,
    /// The backend has no device sampler for this device (CPU, a build without the accelerator
    /// feature, a shape the device kernel does not serve, or a sampler kernel that failed to
    /// compile or load on this device).
    DeviceUnavailable,
    /// The temperature is positive but its reciprocal is not a usable finite scale (a subnormal
    /// temperature, `+inf`, or NaN): the device kernel cannot shape weights from it, so the host
    /// reference handles the request.
    DegenerateTemperature,
    /// Speculative acceptance needs the full shaped distribution on the host.
    SpeculativeDistribution,
    /// The caller forced the host reference sampler (parity checks and benchmarks).
    Reference,
    /// A min-p filter shapes the row; the device sampler has no min-p threshold.
    MinP,
}

impl HostSampleReason {
    /// Stable lower-case label for logs and evidence rows.
    pub fn label(&self) -> &'static str {
        match self {
            HostSampleReason::Penalty => "penalty",
            HostSampleReason::Constraint => "constraint",
            HostSampleReason::DeviceUnavailable => "device_unavailable",
            HostSampleReason::DegenerateTemperature => "degenerate_temperature",
            HostSampleReason::SpeculativeDistribution => "speculative_distribution",
            HostSampleReason::Reference => "reference",
            HostSampleReason::MinP => "min_p",
        }
    }
}

/// Optional rollout metadata carried on a [`TextLlmRequest`] when
/// [`TextLlmRequest::capture_policy_trace`] is enabled (`SW-7298`).
///
/// Binds captured native policy samples to the caller's rollout turn, context epoch, attempt,
/// policy version, and optional template/tool metadata so [`PolicySampleTrace::to_rollout_turn`](crate::PolicySampleTrace::to_rollout_turn)
/// can emit validated `devworks.rollout_interchange.v1` turns directly.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PolicyTraceContext {
    /// Policy version label for the active policy weights/adapter (e.g., `"pol-v1"`).
    /// When `None`, defaults to a deterministic runtime label (`"base"` or `"adapter:<digest>"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_version: Option<String>,
    /// Rollout attempt identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt_id: Option<String>,
    /// Zero-based turn index within the episode.
    #[serde(default)]
    pub turn_index: u32,
    /// Monotonic context epoch incremented on compaction or context rewrite.
    #[serde(default)]
    pub context_epoch: u32,
    /// Optional explicit tokenizer/chat-template/renderer identity override. When `None`, the
    /// provider populates digests observed from its loaded snapshot and active chat template.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<crate::training::TemplateIdentity>,
    /// Tool execution receipts observed for this turn.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_receipts: Vec<crate::training::ToolReceiptRef>,
}

/// A request to generate text.
///
/// Cancellation is in-band on [`TextLlmRequest::cancel`]; an already-cancelled request must error
/// before inference (see [`crate::cancel`]).
#[derive(Clone, Debug, Default)]
pub struct TextLlmRequest {
    /// The conversation so far (system / user / assistant / tool turns, text and images).
    pub messages: Vec<Message>,
    /// Sampling policy.
    pub sampling: Sampling,
    /// Maximum new tokens to generate.
    pub max_new_tokens: u32,
    /// RNG seed; `None` ⇒ a fresh per-call seed (non-reproducible). Greedy is seed-independent.
    pub seed: Option<u64>,
    /// Optional output constraint (e.g. valid JSON).
    pub constraint: Option<Constraint>,
    /// Reasoning ("thinking") mode. Honored only by providers advertising
    /// [`supports_thinking`](crate::TextLlmCapabilities::supports_thinking); [`ThinkingMode::Auto`]
    /// (the default) leaves the model's template default in place.
    pub thinking: ThinkingMode,
    /// Optional Qwen `reasoning_effort` passed only to providers advertising
    /// [`supports_reasoning_effort`](crate::TextLlmCapabilities::supports_reasoning_effort).
    /// `None` omits the kwarg and preserves the model's own default (Qwen3.8 resolves that to `xhigh`).
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Qwen `preserve_thinking` control for retaining prior assistant reasoning during history
    /// rendering. Honored only by providers advertising
    /// [`supports_preserve_thinking`](crate::TextLlmCapabilities::supports_preserve_thinking).
    /// `None` omits the kwarg and preserves the model's default (Qwen3.8 defaults to `true`).
    pub preserve_thinking: Option<bool>,
    /// The speculative-decoding option (epic sc-24432 E4). `None` (the default) defers to the
    /// legacy [`mtp`](Self::mtp) field, and when that is unset too the request runs the
    /// **backend's default** ([`DecodeDefaults::speculative`](crate::DecodeDefaults::speculative),
    /// applied by the provider through [`speculative_or`](Self::speculative_or)); `Some` is the
    /// request's explicit choice, including an explicit `Some(Speculative::Off)`.
    pub speculative: Option<Speculative>,
    /// Legacy in-checkpoint multi-token prediction policy, kept so pre-sc-24432 callers still
    /// behave: `Some(mode)` maps onto [`speculative`](Self::speculative) through
    /// [`From<MtpMode> for Speculative`](Speculative) whenever that field is `None` — so an
    /// explicit `Some(MtpMode::Off)` is an explicit off — and `None` (the default) leaves the
    /// choice to the backend default. Setting both (a `Some` speculative option and a non-`Off`
    /// legacy mode) is refused by
    /// [`TextLlmCapabilities::validate_request`](crate::TextLlmCapabilities::validate_request)
    /// rather than silently preferring one.
    pub mtp: Option<MtpMode>,
    /// How a speculative verify pass lays out its candidates (feature SW-F328): linear (the
    /// default) or an explicitly requested tree. Inert when no proposer runs.
    pub speculative_verify: SpeculativeVerify,
    /// Tools / functions offered to the model (matching `transformers` `tools=`). Rendered into the
    /// prompt by the chat template and used to type-coerce the model's parsed tool calls. Honored only
    /// by providers advertising [`supports_tools`](crate::TextLlmCapabilities::supports_tools); a
    /// non-empty `tools` on a provider without that capability is rejected by
    /// [`validate`](crate::TextLlm::validate). Empty ⇒ no tool section, behavior unchanged.
    pub tools: Vec<crate::tool::ToolSpec>,
    /// Extra stop strings (beyond the model's own EOS tokens).
    pub stop: Vec<String>,
    /// Cooperative cancellation handle.
    pub cancel: CancelFlag,
    /// Optional request-scoped observations from actual tokenization and prefill/decode seams.
    /// Callbacks must enqueue/coalesce; `None` clears activity at completion or failure.
    pub progress: Option<crate::GenerationProgressObserver>,
    /// Opt-in for the compressed KV cache (sc-20679). [`KvCompressionPolicy::Off`] (the default)
    /// keeps every generation dense; [`KvCompressionPolicy::Qualified`] runs compressed only where
    /// [`crate::KV_COMPRESSION_QUALIFICATIONS`] admits the request. Either way a reporting provider
    /// says what ran in [`TextLlmOutput::kv_cache`](crate::TextLlmOutput::kv_cache).
    ///
    /// [`KvCompressionPolicy::Off`]: crate::KvCompressionPolicy::Off
    /// [`KvCompressionPolicy::Qualified`]: crate::KvCompressionPolicy::Qualified
    pub kv_compression: crate::kv_compression::KvCompressionPolicy,
    /// Exact multi-boundary prefix-checkpoint policy (feature SW-F356). `None` defers to the
    /// backend's [`DecodeDefaults::prefix_checkpoints`](crate::DecodeDefaults::prefix_checkpoints).
    pub prefix_checkpoints: Option<PrefixCheckpointPolicy>,
    /// Requested image soft-token budget (SW-F397 E2: `70`, `140`, `280`, `560`, or `1120` for
    /// Gemma 4). `None` uses the loaded vision processor's default (`280` for images).
    pub image_soft_token_budget: Option<crate::gemma4::ImageSoftTokenBudget>,
    /// Opt-in capture of native RL policy sampling traces (`SW-7298`).
    ///
    /// Defaults to `false` so ordinary serving pays zero host-transfer, synchronization, or
    /// allocation overhead. When `true`, providers attach [`TextLlmOutput::policy_trace`](crate::TextLlmOutput::policy_trace)
    /// recording exact prompt token IDs, sampled token IDs, exact processed log-probabilities,
    /// [`SamplingSupport`](crate::training::SamplingSupport), `action_mask`, and
    /// [`PolicyIdentity`](crate::training::PolicyIdentity).
    pub capture_policy_trace: bool,
    /// Optional rollout metadata context bound to [`TextLlmOutput::policy_trace`](crate::TextLlmOutput::policy_trace)
    /// when [`capture_policy_trace`](Self::capture_policy_trace) is enabled (`SW-7298`).
    pub policy_trace_context: Option<PolicyTraceContext>,
}

impl TextLlmRequest {
    /// A request over the given messages with the default sampling policy (temperature `0.7`, top-p
    /// `0.9`), which is stochastic rather than greedy.
    pub fn new(messages: Vec<Message>, max_new_tokens: u32) -> Self {
        Self {
            messages,
            max_new_tokens,
            ..Default::default()
        }
    }

    /// Whether any message carries image content (vision input).
    pub fn has_image(&self) -> bool {
        self.messages.iter().any(crate::message::Message::has_image)
    }

    /// Whether any message carries video content.
    pub fn has_video(&self) -> bool {
        self.messages.iter().any(crate::message::Message::has_video)
    }

    /// Whether any message carries audio content.
    pub fn has_audio(&self) -> bool {
        self.messages.iter().any(crate::message::Message::has_audio)
    }

    /// The `enable_thinking` chat-template kwarg for this request's [`thinking`](Self::thinking)
    /// mode (`None` ⇒ omit it / use the template default). Feed into
    /// [`RenderOptions`](crate::template::RenderOptions).
    pub fn enable_thinking_kwarg(&self) -> Option<bool> {
        self.thinking.enable_thinking_kwarg()
    }

    /// The speculative option the request itself asks for: [`speculative`](Self::speculative)
    /// when set, else the legacy [`mtp`](Self::mtp) mapped onto it, else `None` — the request
    /// leaves the choice to the backend's default.
    pub fn requested_speculative(&self) -> Option<Speculative> {
        self.speculative.or_else(|| self.mtp.map(Speculative::from))
    }

    /// The effective speculative option on a backend whose default is `default`
    /// ([`DecodeDefaults::speculative`](crate::DecodeDefaults::speculative)): the request's own
    /// choice ([`requested_speculative`](Self::requested_speculative)), else `default`. Every
    /// provider resolves a request through this, with its own backend's row.
    pub fn speculative_or(&self, default: Speculative) -> Speculative {
        self.requested_speculative().unwrap_or(default)
    }

    /// [`speculative_or`](Self::speculative_or) with [`Speculative::Off`] for an unset option —
    /// the request's choice read with no backend default applied (a backend-agnostic check, such
    /// as [`validate_request`](crate::TextLlmCapabilities::validate_request)'s depth refusal,
    /// which only an explicit proposer can trip).
    pub fn speculative_mode(&self) -> Speculative {
        self.speculative_or(Speculative::Off)
    }

    /// Effective exact prefix-checkpoint policy on a backend whose default is `default`.
    pub fn prefix_checkpoints_or(&self, default: PrefixCheckpointMode) -> PrefixCheckpointPolicy {
        self.prefix_checkpoints.unwrap_or(PrefixCheckpointPolicy {
            mode: default,
            document: None,
        })
    }

    /// Opt in (or out) of native RL policy sample trace capture (`SW-7298`).
    pub fn with_capture_policy_trace(mut self, capture: bool) -> Self {
        self.capture_policy_trace = capture;
        self
    }

    /// Attach rollout metadata context for policy trace capture (`SW-7298`).
    pub fn with_policy_trace_context(mut self, context: PolicyTraceContext) -> Self {
        self.policy_trace_context = Some(context);
        self
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sampler_path_policy_routes_device_and_host_fallbacks() {
        let mut s = Sampling {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 40,
            ..Sampling::default()
        };
        assert_eq!(s.sampler_path(false), SamplerPath::Device);
        assert_eq!(s.sampler_path(true), SamplerPath::Device);
        assert_eq!(
            s.host_fallback_path(true),
            SamplerPath::Host(HostSampleReason::Constraint)
        );
        assert_eq!(Sampling::greedy().sampler_path(false), SamplerPath::Device);
        s.presence_penalty = 0.5;
        assert_eq!(s.sampler_path(false), SamplerPath::Device);
        assert_eq!(
            s.host_fallback_path(false),
            SamplerPath::Host(HostSampleReason::Penalty)
        );
        s.presence_penalty = 0.0;
        s.repetition_penalty = 1.1;
        assert_eq!(
            s.host_fallback_path(false).to_string(),
            "host:penalty",
            "telemetry names the reason on host fallback"
        );
        assert_eq!(
            s.host_fallback_path(true),
            SamplerPath::Host(HostSampleReason::Constraint),
            "a constraint outranks a penalty on host fallback"
        );
        assert_eq!(SamplerPath::Device.to_string(), "device");
        assert_eq!(SamplerPath::Device.host_reason(), None);
        assert_eq!(
            SamplerPath::Host(HostSampleReason::DeviceUnavailable).label(),
            "host"
        );
        assert_eq!(
            SamplerPath::Host(HostSampleReason::DegenerateTemperature).to_string(),
            "host:degenerate_temperature"
        );
    }

    use super::*;

    #[test]
    fn new_uses_the_documented_default_sampling() {
        let request = TextLlmRequest::new(Vec::new(), 32);

        assert_eq!(request.sampling.temperature, 0.7);
        assert_eq!(request.sampling.top_p, 0.9);
        assert_eq!(request.sampling.presence_penalty, 0.0);
        assert!(!request.sampling.is_greedy());
        assert_eq!(request.reasoning_effort, None);
        assert_eq!(request.preserve_thinking, None);
        assert_eq!(request.mtp, None);
        assert_eq!(request.speculative, None);
        assert_eq!(
            request.requested_speculative(),
            None,
            "unset: the backend decides"
        );
        assert_eq!(request.speculative_mode(), Speculative::Off);
    }

    /// sc-24433 AC2: the proposer-agnostic option round-trips through its wire form, and the
    /// legacy `mtp` shape deserializes onto it — `enabled` as `{proposer: mtp, depth}`.
    #[test]
    fn speculative_option_round_trips_and_reads_the_legacy_mtp_shape() {
        let cases = [
            (Speculative::Off, serde_json::json!("off")),
            (Speculative::Auto, serde_json::json!("auto")),
            (
                Speculative::proposer(SpeculativeProposer::PromptLookup, 4),
                serde_json::json!({"proposer": "prompt_lookup", "depth": 4}),
            ),
            (
                Speculative::proposer(SpeculativeProposer::Mtp, 3),
                serde_json::json!({"proposer": "mtp", "depth": 3}),
            ),
            (
                Speculative::proposer(SpeculativeProposer::DraftModel, 2),
                serde_json::json!({"proposer": "draft_model", "depth": 2}),
            ),
            (
                Speculative::proposer(SpeculativeProposer::BlockDraft, 4),
                serde_json::json!({"proposer": "block_draft", "depth": 4}),
            ),
        ];
        for (option, wire) in cases {
            assert_eq!(serde_json::to_value(option).unwrap(), wire);
            assert_eq!(serde_json::from_value::<Speculative>(wire).unwrap(), option);
        }

        // The legacy `mtp` request shape (ChatWorks' `{"mode": …}` form).
        let legacy = |v| serde_json::from_value::<Speculative>(v).unwrap();
        assert_eq!(
            legacy(serde_json::json!({"mode": "enabled", "draft_tokens": 3})),
            Speculative::proposer(SpeculativeProposer::Mtp, 3)
        );
        assert_eq!(
            legacy(serde_json::json!({"mode": "auto"})),
            Speculative::Auto
        );
        assert_eq!(legacy(serde_json::json!({"mode": "off"})), Speculative::Off);

        // A consumer DTO keeps reading an old `mtp` field through a serde alias.
        #[derive(serde::Deserialize)]
        struct Dto {
            #[serde(default, alias = "mtp")]
            speculative: Option<Speculative>,
        }
        let dto: Dto =
            serde_json::from_str(r#"{"mtp": {"mode": "enabled", "draft_tokens": 3}}"#).unwrap();
        assert_eq!(
            dto.speculative,
            Some(Speculative::proposer(SpeculativeProposer::Mtp, 3))
        );
        let dto: Dto = serde_json::from_str(r#"{"speculative": "auto"}"#).unwrap();
        assert_eq!(dto.speculative, Some(Speculative::Auto));
        let dto: Dto = serde_json::from_str("{}").unwrap();
        assert_eq!(dto.speculative, None);

        // Refusals name what was wrong.
        for (bad, needle) in [
            (
                serde_json::json!("sometimes"),
                "unknown speculative mode `sometimes`",
            ),
            (
                serde_json::json!({"proposer": "medusa", "depth": 2}),
                "unknown speculative proposer `medusa`",
            ),
            (serde_json::json!({"proposer": "mtp"}), "`depth` is missing"),
            (
                serde_json::json!({"proposer": "mtp", "depth": -1}),
                "`depth` must be an unsigned",
            ),
            (
                serde_json::json!({"proposer": "mtp", "depth": 2, "k": 1}),
                "unexpected speculative field `k`",
            ),
            (
                serde_json::json!({"mode": "enabled"}),
                "`draft_tokens` is missing",
            ),
            (serde_json::json!(3), "invalid speculative option"),
        ] {
            let err = serde_json::from_value::<Speculative>(bad.clone())
                .unwrap_err()
                .to_string();
            assert!(err.contains(needle), "{bad}: {err}");
        }
    }

    /// The legacy `mtp` request field maps onto the option whenever `speculative` is unset; an
    /// explicit `speculative` (even `Off`) is the request's choice.
    #[test]
    fn the_legacy_mtp_field_maps_onto_the_speculative_option() {
        let mut request = TextLlmRequest::new(Vec::new(), 8);
        request.mtp = Some(MtpMode::Enabled { draft_tokens: 3 });
        assert_eq!(
            request.speculative_mode(),
            Speculative::proposer(SpeculativeProposer::Mtp, 3)
        );
        request.mtp = Some(MtpMode::Auto);
        assert_eq!(request.speculative_mode(), Speculative::Auto);
        request.mtp = Some(MtpMode::Off);
        request.speculative = Some(Speculative::proposer(SpeculativeProposer::PromptLookup, 4));
        assert_eq!(
            request.speculative_mode(),
            Speculative::proposer(SpeculativeProposer::PromptLookup, 4)
        );
        request.speculative = Some(Speculative::Off);
        assert_eq!(request.speculative_mode(), Speculative::Off);
        assert_eq!(
            "prompt_lookup".parse::<SpeculativeProposer>().unwrap(),
            SpeculativeProposer::PromptLookup
        );
        assert_eq!(SpeculativeProposer::DraftModel.to_string(), "draft_model");
    }

    /// sc-24446 (E5): a request that leaves the option unset — `speculative` and the legacy `mtp`
    /// both `None` — runs the backend's default; anything the request sets, including an explicit
    /// legacy `Some(MtpMode::Off)` or `Some(Speculative::Off)`, wins over it.
    #[test]
    fn an_unset_option_takes_the_backend_default_and_an_explicit_off_does_not() {
        let backend_default = Speculative::Auto;
        let mut request = TextLlmRequest::new(Vec::new(), 8);
        assert_eq!(request.speculative_or(backend_default), backend_default);
        request.mtp = Some(MtpMode::Off);
        assert_eq!(request.requested_speculative(), Some(Speculative::Off));
        assert_eq!(request.speculative_or(backend_default), Speculative::Off);
        request.mtp = None;
        request.speculative = Some(Speculative::Off);
        assert_eq!(request.speculative_or(backend_default), Speculative::Off);
        request.speculative = Some(Speculative::proposer(SpeculativeProposer::DraftModel, 2));
        assert_eq!(
            request.speculative_or(backend_default),
            Speculative::proposer(SpeculativeProposer::DraftModel, 2)
        );
    }

    #[test]
    fn reasoning_effort_accepts_only_the_template_spellings() {
        use std::str::FromStr;

        for effort in [
            ReasoningEffort::XHigh,
            ReasoningEffort::High,
            ReasoningEffort::Medium,
            ReasoningEffort::Low,
        ] {
            assert_eq!(ReasoningEffort::from_str(effort.as_str()).unwrap(), effort);
        }
        // Turning thinking off is `ThinkingMode::Disabled`, not an effort.
        let err = ReasoningEffort::from_str("off").unwrap_err();
        assert!(matches!(err, crate::Error::InvalidRequest(_)));
        assert!(err
            .to_string()
            .contains("expected xhigh, high, medium, or low"));
    }

    #[test]
    fn projector_association_is_explicit() {
        let spec = LoadSpec::dense("model.gguf").with_projector("projector.gguf");
        assert_eq!(spec.source, "model.gguf");
        assert_eq!(spec.projector_source.as_deref(), Some("projector.gguf"));
        assert!(spec.quantize.is_none());
        assert!(
            spec.cuda_graphs.is_none(),
            "a dense load keeps the backend's graph default"
        );
        assert!(
            spec.mtp_head_source.is_none(),
            "no companion head unless asked"
        );
        let spec = spec.with_mtp_head("head");
        assert_eq!(spec.mtp_head_source.as_deref(), Some("head"));
        assert_eq!(spec.projector_source.as_deref(), Some("projector.gguf"));
        assert!(spec.draft_source.is_none(), "no draft unless one is named");
        let spec = spec.with_draft("draft-dir");
        assert_eq!(spec.draft_source.as_deref(), Some("draft-dir"));
        assert_eq!(spec.source, "model.gguf", "naming a draft keeps the target");
        assert!(spec.adapter.is_none());
        let adapted = spec.with_adapter("/tmp/pi-adapter");
        assert_eq!(
            adapted.adapter.as_ref().map(|a| a.source.as_str()),
            Some("/tmp/pi-adapter")
        );
    }

    #[test]
    fn prefix_checkpoint_policy_round_trips_and_resolves_defaults() {
        for (policy, expected_active, expected_label) in [
            (PrefixCheckpointPolicy::off(), false, "off"),
            (PrefixCheckpointPolicy::auto(), true, "auto"),
            (
                PrefixCheckpointPolicy::with_document(PrefixDocumentSpan::Messages { count: 2 }),
                true,
                "document",
            ),
            (
                PrefixCheckpointPolicy::with_document(PrefixDocumentSpan::MessageChars {
                    message: 1,
                    chars: 42,
                }),
                true,
                "document",
            ),
            (
                PrefixCheckpointPolicy::with_document(PrefixDocumentSpan::Tokens { count: 128 }),
                true,
                "document",
            ),
            (
                PrefixCheckpointPolicy {
                    mode: PrefixCheckpointMode::Off,
                    document: Some(PrefixDocumentSpan::Tokens { count: 16 }),
                },
                true,
                "document",
            ),
        ] {
            let encoded = serde_json::to_value(policy).unwrap();
            let decoded: PrefixCheckpointPolicy = serde_json::from_value(encoded).unwrap();
            assert_eq!(decoded, policy);
            assert_eq!(policy.is_active(), expected_active);
            assert_eq!(policy.label(), expected_label);
        }

        let mut req = TextLlmRequest::new(Vec::new(), 8);
        assert_eq!(req.prefix_checkpoints, None);
        assert_eq!(
            req.prefix_checkpoints_or(PrefixCheckpointMode::Off),
            PrefixCheckpointPolicy::off()
        );
        assert_eq!(
            req.prefix_checkpoints_or(PrefixCheckpointMode::Auto),
            PrefixCheckpointPolicy::auto()
        );
        req.prefix_checkpoints = Some(PrefixCheckpointPolicy::off());
        assert_eq!(
            req.prefix_checkpoints_or(PrefixCheckpointMode::Auto),
            PrefixCheckpointPolicy::off()
        );
    }

    #[test]
    fn load_spec_unifies_weights_source_cancel_and_source_pins() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.gguf");
        std::fs::write(&file, b"synthetic-gguf-header").unwrap();

        let ws = crate::WeightsSource::File(file.clone());
        let mut spec = LoadSpec::from_weights_source(ws.clone());
        assert_eq!(spec.resolved_weights_source(), ws);
        assert_eq!(spec.source_path(), file.as_path());
        assert!(spec.verify_source_pins().is_ok());

        // Mismatched `source` and `weights_source` fails closed.
        let mismatched = LoadSpec::dense("/other/path").with_weights_source(ws.clone());
        assert!(matches!(
            mismatched.verify_source_pins(),
            Err(crate::Error::InvalidRequest(_))
        ));

        // Prepare file pins and verify pre-tamper pass, cancel refusal, and post-tamper refusal.
        spec.prepare_file_sources().unwrap();
        assert!(spec.prepared_pins.as_ref().unwrap().is_finalized());
        assert!(spec.verify_source_pins().is_ok());

        let cancel = CancelFlag::new();
        let cancel_spec = spec.clone().with_cancel(cancel.clone());
        cancel.cancel();
        assert!(matches!(
            cancel_spec.verify_source_pins(),
            Err(crate::Error::Canceled)
        ));

        let seal = crate::SourceSeal::pin(&file).unwrap();
        let sealed_spec = LoadSpec::from_weights_source(ws).with_source_seal(seal);
        assert!(sealed_spec.verify_source_pins().is_ok());

        // Tamper file on disk -> both `source_seal` and `prepared_pins` fail closed.
        std::fs::write(&file, b"tampered-gguf-payload-bytes").unwrap();
        assert!(matches!(
            sealed_spec.verify_source_pins(),
            Err(crate::Error::Unsupported(_))
        ));
        assert!(matches!(
            spec.verify_source_pins(),
            Err(crate::Error::Unsupported(_))
        ));
    }

    #[test]
    fn deleted_and_dangling_companion_files_fail_closed_in_prepared_pins() {
        let dir = tempfile::tempdir().unwrap();
        let primary = dir.path().join("model.gguf");
        let projector = dir.path().join("mmproj.gguf");
        let draft_dir = dir.path().join("draft_snapshot");
        std::fs::write(&primary, b"primary-weights").unwrap();
        std::fs::write(&projector, b"projector-weights").unwrap();
        std::fs::create_dir(&draft_dir).unwrap();

        let mut spec = LoadSpec::dense(primary.to_string_lossy())
            .with_projector(projector.to_string_lossy())
            .with_draft(draft_dir.to_string_lossy());
        // Existing directory companion is excluded; single-file primary + projector are included.
        assert_eq!(
            spec.configured_file_sources(),
            vec![primary.clone(), projector.clone()]
        );

        spec.prepare_file_sources().unwrap();
        assert!(spec.verify_source_pins().is_ok());

        // Deleting the companion file must keep it in `configured_file_sources()` and fail closed.
        std::fs::remove_file(&projector).unwrap();
        assert_eq!(
            spec.configured_file_sources(),
            vec![primary.clone(), projector.clone()]
        );
        assert!(
            spec.verify_source_pins().is_err(),
            "deleted companion file must fail closed instead of dropping out of required pins"
        );

        // A missing companion path added after pinning must also fail closed (not be ignored).
        let missing_mtp = dir.path().join("missing-mtp.safetensors");
        let mut with_missing = LoadSpec::dense(primary.to_string_lossy());
        with_missing.prepare_file_sources().unwrap();
        let with_missing = with_missing.with_mtp_head(missing_mtp.to_string_lossy());
        assert!(
            with_missing
                .configured_file_sources()
                .contains(&missing_mtp),
            "missing companion file must stay in configured_file_sources"
        );
        assert!(matches!(
            with_missing.verify_source_pins(),
            Err(crate::Error::Unsupported(_))
        ));

        #[cfg(unix)]
        {
            let dangling = dir.path().join("dangling-adapter.safetensors");
            std::os::unix::fs::symlink(dir.path().join("nonexistent-target"), &dangling).unwrap();
            let mut dangling_spec =
                LoadSpec::dense(primary.to_string_lossy()).with_adapter(dangling.to_string_lossy());
            assert!(
                dangling_spec.configured_file_sources().contains(&dangling),
                "dangling symlink companion must stay in configured_file_sources"
            );
            assert!(
                dangling_spec.prepare_file_sources().is_err(),
                "dangling symlink companion must fail closed during prepare_file_sources"
            );
        }
    }

    #[test]
    fn mid_prepare_error_and_cancellation_leave_sticky_unfinalized_fail_closed_state() {
        let dir = tempfile::tempdir().unwrap();
        let primary = dir.path().join("model.gguf");
        let missing_projector = dir.path().join("missing-mmproj.gguf");
        std::fs::write(&primary, b"primary-weights").unwrap();

        // Scenario 1: mid-prepare error (first file pins, second companion file is missing).
        let mut errored = LoadSpec::dense(primary.to_string_lossy())
            .with_projector(missing_projector.to_string_lossy());
        assert!(errored.prepare_file_sources().is_err());
        let pins = errored
            .prepared_pins
            .as_ref()
            .expect("mid-prepare error must leave sticky unfinalized prepared_pins, never None");
        assert!(pins.is_prepared());
        assert!(!pins.is_finalized());
        assert_eq!(pins.len(), 1, "first file pin should remain recorded");
        assert!(
            matches!(
                errored.verify_source_pins(),
                Err(crate::Error::Unsupported(_))
            ),
            "unfinalized sticky pins must fail closed in verify_source_pins"
        );

        // Scenario 2: cancellation during prepare leaves sticky unfinalized fail-closed state
        // even if the cancel flag is later cleared.
        let cancel = CancelFlag::new();
        cancel.cancel();
        let mut canceled = LoadSpec::dense(primary.to_string_lossy()).with_cancel(cancel.clone());
        assert!(matches!(
            canceled.prepare_file_sources(),
            Err(crate::Error::Canceled)
        ));
        let pins = canceled
            .prepared_pins
            .as_ref()
            .expect("canceled prepare must leave sticky unfinalized prepared_pins, never None");
        assert!(pins.is_prepared());
        assert!(!pins.is_finalized());
        cancel.reset();
        assert!(
            matches!(
                canceled.verify_source_pins(),
                Err(crate::Error::Unsupported(_))
            ),
            "clearing cancel after failed prepare must still fail closed until finalized"
        );
    }

    #[cfg(unix)]
    #[test]
    fn structured_load_spec_constructors_preserve_non_utf8_paths() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        use std::path::PathBuf;

        let raw = PathBuf::from(OsString::from_vec(b"/tmp/model-\xff\xfe.gguf".to_vec()));
        assert!(raw.to_str().is_none(), "fixture must be non-UTF-8");

        let from_ctor = LoadSpec::from_weights_source(crate::WeightsSource::File(raw.clone()));
        assert!(from_ctor.source.is_empty());
        assert_eq!(from_ctor.source_path(), raw.as_path());
        assert_eq!(
            from_ctor.resolved_weights_source(),
            crate::WeightsSource::File(raw.clone())
        );
        assert!(from_ctor.verify_source_pins().is_ok());

        let with_builder =
            LoadSpec::default().with_weights_source(crate::WeightsSource::Dir(raw.clone()));
        assert!(with_builder.source.is_empty());
        assert_eq!(with_builder.source_path(), raw.as_path());
        assert_eq!(
            with_builder.resolved_weights_source(),
            crate::WeightsSource::Dir(raw)
        );
        assert!(with_builder.verify_source_pins().is_ok());
    }

    #[test]
    fn load_spec_offload_policy_defaults_resident_and_supports_sequential() {
        let default_spec = LoadSpec::dense("/tmp/model");
        assert_eq!(default_spec.offload_policy, crate::OffloadPolicy::Resident);
        assert!(!default_spec.offload_policy.is_sequential());
        assert_eq!(default_spec.layer_residency, crate::OffloadPolicy::Resident);
        assert!(!default_spec.layer_residency.is_sequential());

        let seq_spec = default_spec
            .clone()
            .with_offload_policy(crate::OffloadPolicy::Sequential);
        assert_eq!(seq_spec.offload_policy, crate::OffloadPolicy::Sequential);
        assert!(seq_spec.offload_policy.is_sequential());
        assert_eq!(
            seq_spec.layer_residency,
            crate::OffloadPolicy::Resident,
            "vision-tower offload_policy must remain independent of layer_residency"
        );

        let layer_seq_spec = default_spec.with_layer_residency(crate::LayerResidency::Sequential);
        assert_eq!(
            layer_seq_spec.offload_policy,
            crate::OffloadPolicy::Resident
        );
        assert_eq!(
            layer_seq_spec.layer_residency,
            crate::OffloadPolicy::Sequential
        );
        assert!(layer_seq_spec.layer_residency.is_sequential());

        let both = layer_seq_spec.with_offload_policy(crate::OffloadPolicy::Sequential);
        assert!(both.offload_policy.is_sequential());
        assert!(both.layer_residency.is_sequential());
    }
}

/// How a provider should load a model. Backend-neutral: the provider interprets `source` (a
/// snapshot directory path or a model id) and applies any load-time quantization.
#[derive(Clone, Debug, Default)]
pub struct LoadSpec {
    /// A snapshot directory path or a model identifier the provider understands.
    pub source: String,
    /// Optional explicitly-associated multimodal projector artifact. GGUF language files do not
    /// embed this association and a directory may contain several valid projectors, so providers
    /// must never guess between siblings. `None` keeps a separable model text-only.
    pub projector_source: Option<String>,
    /// Optional load-time **weight** quantization (the model projection weights).
    pub quantize: Option<Quantize>,
    /// Load-time CUDA-graph decode policy (sc-24139): `Some(true)` / `Some(false)` turn the
    /// backend's CUDA-graph runner on / off for every generation on this loaded model; `None`
    /// keeps the backend's default (candle-llm: `CANDLE_LLM_CUDA_GRAPHS`, off unless set). It is a
    /// **load** option because a CUDA backend settles the model's stream at load — graph capture
    /// needs a dedicated stream, which the eager path does not use — so changing it means
    /// reloading. A hint, never a requirement: a backend that cannot capture graphs loads and
    /// decodes eagerly and names why — before the load in
    /// [`BackendCapabilities::cuda_graphs`](crate::BackendCapabilities::cuda_graphs), and per
    /// generation in [`DecodeReport::cuda_graphs`](crate::DecodeReport::cuda_graphs) where the
    /// backend reports one. Backends without CUDA ignore it.
    pub cuda_graphs: Option<bool>,
    /// Optional companion multi-token-prediction head (epic sc-24432, story sc-24444): a separate
    /// artifact holding only a predictor layer — e.g. `EigenLabs/Qwen3.8-27B-MTP-4bit` for a Ternary
    /// Bonsai 2 27B Prism target, whose packed checkpoint ships no MTP head — that the provider
    /// attaches to the target so `{proposer: mtp}` can run. The head borrows the target's
    /// embedding and LM head. `None` loads the target alone. An accelerator, never a requirement
    /// (E2): a head the backend cannot attach (mismatched geometry by the shared
    /// [`CompanionMtpGeometry`](crate::CompanionMtpGeometry) check, unreadable, over the admission
    /// budget, a target outside the Qwen3.5/3.8 family including SenseNova-Loop) leaves the target loaded without it, and the
    /// general text providers (MLX and Candle `LlamaProvider`) name the reason in
    /// [`LoadReport::fallbacks`](crate::LoadReport::fallbacks); a head attached is advertised as the
    /// `mtp` proposer. Task-specific providers (captioners, SVG generators) ignore it. Distinct from
    /// a separate draft *model*, which is a whole decoder with its own embeddings.
    pub mtp_head_source: Option<String>,
    /// Byte budget of the cross-turn prefix cache (story sc-24437): the KV (and, for a hybrid
    /// decoder, recurrent state) of earlier requests' prefixes, reused when a later prompt
    /// extends one. `None` asks for the backend's default
    /// ([`DecodeDefaults::prefix_cache_bytes`](crate::DecodeDefaults::prefix_cache_bytes));
    /// `Some(0)` turns the cache off. The load admits it: the settled budget is this clamped to
    /// the headroom the load's own admission leaves ([`prefix_cache_budget`](crate::prefix_cache_budget)).
    pub prefix_cache_bytes: Option<u64>,
    /// An optional **draft model** for [`SpeculativeProposer::DraftModel`] speculation (epic
    /// sc-24432, story sc-24436): a snapshot directory (or other source the provider loads) of a
    /// smaller model sharing the target's tokenizer. The provider loads it beside the target as a
    /// second resident model with its own decode cache, applying the same load-time
    /// [`quantize`](Self::quantize) tier, and counts its weights in load admission and its cache
    /// in request admission. `None` (the default) loads no draft, exactly as before.
    ///
    /// A draft never fails the load: one the provider cannot use — a tokenizer vocabulary that is
    /// not the target's, logits over more ids than the target's, an unreadable source, or no room
    /// beside the target — is refused with the reason named in
    /// [`LoadReport::draft`](crate::LoadReport::draft), the target loads alone, and `draft_model`
    /// is not advertised. `draft_model` is advertised in
    /// [`TextLlmCapabilities::speculative`](crate::TextLlmCapabilities::speculative) only while a
    /// compatible draft is resident.
    pub draft_source: Option<String>,
    /// An optional dedicated **block draft** source (e.g. `RedHatAI/gemma-4-31B-it-speculator.dflash2`)
    /// loaded alongside [`draft_source`](Self::draft_source) so a model with both a separate
    /// assistant (`draft_model`) and a block draft (`block_draft`) can advertise both proposers
    /// simultaneously and let [`Speculative::Auto`] select the faster one per backend and tier
    /// (SW-7413 AC2). When `None`, [`draft_source`](Self::draft_source) continues to accept either
    /// an ordinary draft/assistant model or a block draft.
    pub block_draft_source: Option<String>,
    /// The load-time precision of a **block draft** named by [`draft_source`](Self::draft_source)
    /// or [`block_draft_source`](Self::block_draft_source)
    /// (SW-F360 E8): `None` or [`Quantize::Q8`] quantizes its projections to 8-bit (the default),
    /// [`Quantize::Q4`] to 4-bit. Independent of the target's [`quantize`](Self::quantize) tier,
    /// which a prequantized target snapshot leaves unset. Any other value refuses the draft by
    /// name; a draft model (not a block draft) ignores it.
    pub draft_quantize: Option<Quantize>,
    /// Optional load-time quantization of a **draft-only shadow LM head** (SW-7353 AC2): when a
    /// dense BF16 target runs with a block draft, [`Quantize::Q8`] or [`Quantize::Q4`] builds a
    /// quantized draft-only copy of the target's `lm_head` (respecting `tie_word_embeddings`), so
    /// block-draft scoring avoids streaming the full BF16 head while target verification keeps the
    /// unmodified BF16 `lm_head` (lossless to target output semantics) and whole-decoder
    /// quantization state (`is_quantized()`) stays untouched. Any other value (`Nvfp4`) refuses
    /// the draft by name; quantized or Prism targets and non-block-draft loads ignore it.
    pub draft_lm_head_quantize: Option<Quantize>,
    /// Optional validated external PEFT LoRA adapter load specification (SW-F382). `None` loads
    /// the base checkpoint unadapted; `Some(...)` requires an unquantized dense base and fails
    /// closed on config, geometry, or completeness errors prior to native allocation.
    pub adapter: Option<crate::adapter::LlmAdapterSpec>,
    /// Optional structured local weight source unified with `gen_core::WeightsSource` (XL-2 axis 4).
    /// `None` preserves legacy [`source`](Self::source) string classification; `Some(...)` carries
    /// an explicit `Dir` / `File` path while keeping `source` populated for source compatibility.
    pub weights_source: Option<crate::source::WeightsSource>,
    /// Optional cooperative load-time cancellation flag unified with `gen_core::CancelFlag`
    /// (XL-2 axis 1). When set and cancelled, weight loaders abort with [`crate::Error::Canceled`]
    /// before reading weights or at shard/tensor boundaries.
    pub cancel: Option<CancelFlag>,
    /// Optional portable single-file source seal (XL-2 axis 5) binding [`source`](Self::source) to
    /// its exact lexical/target stat fingerprint and SHA-256 digest before and after weight reads.
    pub source_seal: Option<crate::seal::SourceSeal>,
    /// Optional caller-prepared multi-file pin set unified with `gen_core::PreparedFilePins`
    /// (XL-2 axis 5). When present in prepared mode, loads enforce finalization, coverage of
    /// configured single-file sources, and pre/post-read stat integrity before serving weights.
    pub prepared_pins: Option<crate::seal::PreparedSourcePins>,
    /// Component-residency strategy for this load (`SW-7429`, `OPT-2`).
    ///
    /// [`OffloadPolicy::Resident`](crate::OffloadPolicy::Resident) (the default) keeps default
    /// residency semantics while still permitting tight-memory release and `SmallPieces` fallback.
    /// [`OffloadPolicy::Sequential`](crate::OffloadPolicy::Sequential) selects optimized staged
    /// residency: VLM vision towers stay unloaded until an image/video request needs them, drop
    /// immediately after visual encoding before autoregressive decode, and run `SmallPieces`
    /// chunked prefill and bounded vision attention.
    pub offload_policy: crate::source::OffloadPolicy,
    /// Decoder-layer residency strategy for this load (`SW-7428`, `OPT-1`).
    ///
    /// [`OffloadPolicy::Resident`](crate::OffloadPolicy::Resident) (the default) keeps every
    /// decoder layer resident on device for the lifetime of the loaded model.
    /// [`OffloadPolicy::Sequential`](crate::OffloadPolicy::Sequential) streams decoder layers in
    /// bounded windows (`SequentialStack` / layer-window materialization), reducing decoder weight
    /// peak residency from all N layers to a bounded layer window plus resident trunk (embeddings,
    /// final norm, LM head) while preserving numerically equivalent output. Independent of
    /// [`offload_policy`](Self::offload_policy), so callers can enable vision-tower staging alone
    /// or combine it with decoder layer streaming.
    pub layer_residency: crate::source::LayerResidency,
    /// Optional tensor-parallel world size (`SW-7362` / `E4`).
    ///
    /// `None` or `Some(1)` loads on a single device (the default). `Some(2)` shards eligible
    /// decoder layers across two CUDA GPUs (Candle/CUDA `Qwen35Model`, covering both dense
    /// Qwen3.5/3.8 and Qwen4 MoE checkpoints). Unsupported values (`Some(0)`, `Some(n > 2)`),
    /// backends, architectures, or incompatible options (`Sequential` residency, LoRA adapters)
    /// fail closed with [`Error::Unsupported`](crate::Error::Unsupported) before allocating weights.
    pub tensor_parallel: Option<usize>,
}

/// Load-time quantization request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantize {
    /// 4-bit group-wise affine.
    Q4,
    /// 8-bit group-wise affine.
    Q8,
    /// NVFP4 (sc-24135): E2M1 4-bit elements with one FP8-E4M3 scale per 16-element block and an
    /// FP32 per-tensor scale (~4.5 bits/weight), quantized **at load** and served by a native FP4
    /// GEMM. A hardware capability, not a storage format: a provider whose device cannot run it must
    /// refuse the load with [`Error::Unsupported`](crate::Error::Unsupported) naming the capability
    /// rather than fall back to another representation, and snapshot preparation never persists it.
    Nvfp4,
}

impl LoadSpec {
    /// A dense (non-quantized) load from `source`.
    pub fn dense(source: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            ..Default::default()
        }
    }

    /// Construct a dense load from a structured [`crate::WeightsSource`], populating
    /// [`weights_source`](Self::weights_source) and mirroring valid UTF-8 paths into
    /// [`source`](Self::source) (leaving `source` empty for non-UTF-8 paths).
    pub fn from_weights_source(source: crate::source::WeightsSource) -> Self {
        let source_str = source
            .as_path()
            .to_str()
            .map(str::to_owned)
            .unwrap_or_default();
        Self {
            source: source_str,
            weights_source: Some(source),
            ..Self::default()
        }
    }

    /// Associate a structured [`crate::WeightsSource`] with this load spec. When
    /// [`source`](Self::source) is empty and `source.as_path()` is valid UTF-8, `source` is
    /// populated from it; non-UTF-8 paths leave `source` empty.
    pub fn with_weights_source(mut self, source: crate::source::WeightsSource) -> Self {
        if self.source.is_empty() {
            self.source = source
                .as_path()
                .to_str()
                .map(str::to_owned)
                .unwrap_or_default();
        }
        self.weights_source = Some(source);
        self
    }

    /// Attach a cooperative load-time [`CancelFlag`] (unified with `gen_core::CancelFlag`).
    pub fn with_cancel(mut self, cancel: CancelFlag) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Attach a portable single-file [`crate::SourceSeal`] for [`source`](Self::source).
    pub fn with_source_seal(mut self, seal: crate::seal::SourceSeal) -> Self {
        self.source_seal = Some(seal);
        self
    }

    /// Attach a caller-prepared [`crate::PreparedSourcePins`] set for this load.
    pub fn with_prepared_pins(mut self, pins: crate::seal::PreparedSourcePins) -> Self {
        self.prepared_pins = Some(pins);
        self
    }

    /// Select the component-residency [`crate::OffloadPolicy`] for this load.
    pub fn with_offload_policy(mut self, policy: crate::source::OffloadPolicy) -> Self {
        self.offload_policy = policy;
        self
    }

    /// Select the decoder-layer residency [`crate::LayerResidency`] for this load (`SW-7428`).
    pub fn with_layer_residency(mut self, policy: crate::source::LayerResidency) -> Self {
        self.layer_residency = policy;
        self
    }

    /// Return the effective local source path: [`weights_source`](Self::weights_source) when set,
    /// otherwise [`source`](Self::source).
    pub fn source_path(&self) -> &std::path::Path {
        self.weights_source
            .as_ref()
            .map(crate::source::WeightsSource::as_path)
            .unwrap_or_else(|| std::path::Path::new(&self.source))
    }

    /// Return the resolved structured [`crate::WeightsSource`]: explicit
    /// [`weights_source`](Self::weights_source) when present, otherwise classified from
    /// [`source`](Self::source) via [`crate::WeightsSource::from_path`].
    pub fn resolved_weights_source(&self) -> crate::source::WeightsSource {
        self.weights_source
            .clone()
            .unwrap_or_else(|| crate::source::WeightsSource::from_path(&self.source))
    }

    /// Return `Err(Error::Canceled)` when [`cancel`](Self::cancel) has been tripped.
    #[inline]
    pub fn check_canceled(&self) -> crate::Result<()> {
        if let Some(cancel) = &self.cancel {
            cancel.check()?;
        }
        Ok(())
    }

    /// Collect all configured single-file local paths on this load spec (primary `source` when it
    /// is a file, plus any file-shaped `projector_source`, `mtp_head_source`, `draft_source`, or
    /// `adapter` source).
    pub fn configured_file_sources(&self) -> Vec<std::path::PathBuf> {
        let mut files = Vec::new();
        let primary = self.resolved_weights_source();
        if let crate::source::WeightsSource::File(path) = primary {
            if !path.as_os_str().is_empty() && !path.is_dir() {
                files.push(path);
            }
        }
        for opt in [
            self.projector_source.as_deref(),
            self.mtp_head_source.as_deref(),
            self.draft_source.as_deref(),
            self.block_draft_source.as_deref(),
            self.adapter.as_ref().map(|a| a.source.as_str()),
        ]
        .into_iter()
        .flatten()
        {
            let p = std::path::Path::new(opt);
            if !opt.is_empty() && !p.is_dir() {
                files.push(p.to_path_buf());
            }
        }
        files
    }

    /// Pin every configured single-file source on this load spec and finalize
    /// [`prepared_pins`](Self::prepared_pins), polling [`cancel`](Self::cancel).
    pub fn prepare_file_sources(&mut self) -> crate::Result<()> {
        let required = self.configured_file_sources();
        let cancel = self.cancel.clone();
        // Enter prepared (unfinalized) state in place so any cancellation or mid-prepare error
        // leaves `prepared = true, finalized = false` sticky instead of reverting to `None`.
        let pins = self
            .prepared_pins
            .get_or_insert_with(crate::seal::PreparedSourcePins::prepared);
        if !pins.is_prepared() {
            *pins = crate::seal::PreparedSourcePins::prepared();
        }
        if let Some(flag) = &cancel {
            flag.check()?;
        }
        if pins.is_finalized() {
            pins.validate_for_files(&required, cancel.as_ref())?;
            return Ok(());
        }
        for file in required {
            let abs = std::path::absolute(&file)?;
            if let Some(existing) = pins.get(&abs) {
                existing.verify_unchanged_with_cancel(cancel.as_ref())?;
            } else {
                let seal = crate::seal::SourceSeal::pin_with_cancel(&file, cancel.as_ref())?;
                pins.insert(seal)?;
            }
        }
        pins.finalize();
        Ok(())
    }

    /// Validate `self.tensor_parallel` against the globally supported world sizes (`1` or `2`).
    ///
    /// Returns the normalized world size (`1` for `None | Some(1)`, `2` for `Some(2)`) and fails
    /// closed with [`Error::Unsupported`](crate::Error::Unsupported) on `Some(0)` or `Some(n > 2)`.
    pub fn validate_tensor_parallel_world_size(&self) -> crate::Result<usize> {
        match self.tensor_parallel {
            None | Some(1) => Ok(1),
            Some(2) => Ok(2),
            Some(other) => Err(crate::Error::Unsupported(format!(
                "unsupported tensor_parallel={other}: only 1 (single-device) and 2 (TP=2) are supported"
            ))),
        }
    }

    /// Fail closed before allocating weights for providers that only support single-device loading.
    pub fn reject_tensor_parallel(&self, provider: &str) -> crate::Result<()> {
        let world_size = self.validate_tensor_parallel_world_size()?;
        if world_size > 1 {
            return Err(crate::Error::Unsupported(format!(
                "{provider}: tensor_parallel={world_size} is not supported"
            )));
        }
        Ok(())
    }

    /// Enforce load-time cancellation, `source`/`weights_source` consistency, and any attached
    /// [`source_seal`](Self::source_seal) or [`prepared_pins`](Self::prepared_pins) before or after
    /// weight reads.
    pub fn verify_source_pins(&self) -> crate::Result<()> {
        self.check_canceled()?;
        self.validate_tensor_parallel_world_size()?;
        if let Some(ws) = &self.weights_source {
            if !self.source.is_empty() && std::path::Path::new(&self.source) != ws.as_path() {
                return Err(crate::Error::InvalidRequest(format!(
                    "LoadSpec source mismatch: source=`{}` disagrees with weights_source=`{}`",
                    self.source,
                    ws.as_path().display()
                )));
            }
        }
        if let Some(seal) = &self.source_seal {
            let expected = std::path::absolute(self.source_path())?;
            if seal.loader_path() != expected {
                return Err(crate::Error::Unsupported(format!(
                    "source_seal path mismatch: LoadSpec names {}, seal names {}",
                    expected.display(),
                    seal.loader_path().display()
                )));
            }
            seal.verify_unchanged_with_cancel(self.cancel.as_ref())?;
        }
        if let Some(pins) = &self.prepared_pins {
            let required = self.configured_file_sources();
            pins.validate_for_files(&required, self.cancel.as_ref())?;
        }
        Ok(())
    }

    /// Associate an exact multimodal projector artifact with this model load.
    pub fn with_projector(mut self, source: impl Into<String>) -> Self {
        self.projector_source = Some(source.into());
        self
    }

    /// Attach a companion MTP head artifact to this model load
    /// ([`mtp_head_source`](Self::mtp_head_source)).
    pub fn with_mtp_head(mut self, source: impl Into<String>) -> Self {
        self.mtp_head_source = Some(source.into());
        self
    }

    /// Name a draft model to load beside the target for `draft_model` speculation
    /// ([`draft_source`](Self::draft_source)).
    pub fn with_draft(mut self, source: impl Into<String>) -> Self {
        self.draft_source = Some(source.into());
        self
    }

    /// Name a block draft (e.g. DFlash2) to load beside the target for `block_draft` speculation,
    /// optionally alongside [`draft_source`](Self::draft_source)
    /// ([`block_draft_source`](Self::block_draft_source)).
    pub fn with_block_draft(mut self, source: impl Into<String>) -> Self {
        self.block_draft_source = Some(source.into());
        self
    }

    /// Load a named block draft at `precision` ([`draft_quantize`](Self::draft_quantize)).
    pub fn with_draft_quantize(mut self, precision: Quantize) -> Self {
        self.draft_quantize = Some(precision);
        self
    }

    /// Build a quantized draft-only shadow `lm_head` at `precision` (`Q8` or `Q4`) beside a dense
    /// BF16 target ([`draft_lm_head_quantize`](Self::draft_lm_head_quantize)).
    pub fn with_draft_lm_head_quantize(mut self, precision: Quantize) -> Self {
        self.draft_lm_head_quantize = Some(precision);
        self
    }

    /// Attach an external PEFT LoRA adapter directory or `.safetensors` path to this model load.
    pub fn with_adapter(mut self, source: impl Into<String>) -> Self {
        self.adapter = Some(crate::adapter::LlmAdapterSpec::from_source(source));
        self
    }

    /// Attach an explicit [`LlmAdapterSpec`](crate::adapter::LlmAdapterSpec) to this model load.
    pub fn with_adapter_spec(mut self, spec: crate::adapter::LlmAdapterSpec) -> Self {
        self.adapter = Some(spec);
        self
    }

    /// Request a tensor-parallel world size (`1` for single device, `2` for dual-GPU TP=2;
    /// `SW-7362`).
    pub fn with_tensor_parallel(mut self, tp_size: usize) -> Self {
        self.tensor_parallel = Some(tp_size);
        self
    }

    /// Effective tensor-parallel world size (`1` when [`tensor_parallel`](Self::tensor_parallel)
    /// is unset).
    pub fn effective_tensor_parallel(&self) -> usize {
        self.tensor_parallel.unwrap_or(1)
    }

    /// Validate [`tensor_parallel`](Self::tensor_parallel), returning the resolved world size
    /// (`1` or `2`) or [`Error::Unsupported`](crate::Error::Unsupported) for any other value.
    pub fn validate_tensor_parallel(&self) -> crate::Result<usize> {
        match self.effective_tensor_parallel() {
            1 => Ok(1),
            2 => Ok(2),
            other => Err(crate::Error::Unsupported(format!(
                "unsupported tensor_parallel={other}; expected 1 or 2"
            ))),
        }
    }
}

#[cfg(test)]
mod load_spec_tp_tests {
    use super::*;

    #[test]
    fn tensor_parallel_defaults_to_one_and_validates_bounds() {
        let default_spec = LoadSpec::dense("model");
        assert_eq!(default_spec.tensor_parallel, None);
        assert_eq!(default_spec.effective_tensor_parallel(), 1);
        assert_eq!(default_spec.validate_tensor_parallel().unwrap(), 1);

        let tp1 = LoadSpec::dense("model").with_tensor_parallel(1);
        assert_eq!(tp1.validate_tensor_parallel().unwrap(), 1);

        let tp2 = LoadSpec::dense("model").with_tensor_parallel(2);
        assert_eq!(tp2.effective_tensor_parallel(), 2);
        assert_eq!(tp2.validate_tensor_parallel().unwrap(), 2);

        for bad in [0usize, 3, 4, 8] {
            let err = LoadSpec::dense("model")
                .with_tensor_parallel(bad)
                .validate_tensor_parallel()
                .unwrap_err();
            assert!(
                matches!(err, crate::Error::Unsupported(_)),
                "expected Unsupported for tp={bad}, got {err:?}"
            );
        }
    }
}
