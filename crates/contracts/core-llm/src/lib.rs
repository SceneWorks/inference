//! `core-llm` — the backend-neutral contract, host policy, and explicit provider registry for an on-device
//! LLM serving engine.
//!
//! This crate is deliberately **tensor-free** and **gen-ai-free**: it builds standalone on Linux,
//! Windows, and macOS, and depends on nothing from any tensor backend or image-generation stack.
//! Tensor backends — [`mlx-llm`](https://github.com/SceneWorks/mlx-llm) (Apple MLX) and
//! [`candle-llm`](https://github.com/SceneWorks/candle-llm) (Candle) — implement [`TextLlm`] and
//! expose registrations that a runtime bundle composes through the [`registry`]; consumers select a
//! provider and stream a generation entirely through this contract.
//!
//! The contract was **extracted from the working mlx-llm engine** (epic 7153, story 7154), not
//! designed in a vacuum, and is provisional until `candle-llm` validates it.
//!
//! # Surface
//! - [`TextLlm`] — the streaming, cancellable, multimodal (text + vision) provider trait.
//! - [`TextLlmRequest`] / [`Message`] / [`Content`] — the multimodal, multi-turn request model.
//! - [`StreamEvent`] / [`TextLlmOutput`] / [`Usage`] / [`FinishReason`] — streaming + result types.
//! - [`Sampling`] — backend-neutral sampling policy.
//! - [`Constraint`] + [`JsonState`] — constrained-decoding policy (generic JSON grammar).
//! - [`Tokenizer`] + [`ChatTemplate`] — host-side text policy.
//! - [`StopMatcher`] — backend-neutral request stop-string matching over decoded text.
//! - [`IncrementalDetok`] — backend-neutral streaming-detokenization delta guard (holds back
//!   lossy U+FFFD placeholders for multi-byte characters split across BPE tokens).
//! - [`ThinkingSegmenter`] — backend-neutral reasoning/answer segmentation (`<think>…</think>`),
//!   paired with the [`ThinkingMode`] request control and `supports_thinking` capability. Qwen-specific
//!   `reasoning_effort` and `preserve_thinking` controls require their own advertised capabilities.
//! - [`ToolSpec`] / [`ToolCall`] / [`ToolCallSegmenter`] — backend-neutral tool ("function") calling:
//!   offered tools render into the chat template (`tools` context), and the model's `<tool_call>`
//!   output (Qwen3.6 XML or JSON/Hermes) is parsed back into structure; paired with the request
//!   [`tools`](TextLlmRequest::tools) field and the `supports_tools` capability.
//! - [`qwen4`] — the tensor-free half of Qwen4 (`qwen4_moe`): its config, its n-gram hash and the
//!   memory-mapped reader of its lookup table, and its chat format.
//! - [`Scheduler`] — backend-neutral continuous-batching policy (admission + per-sequence retire).
//! - [`PrefixIndex`] — backend-neutral shared-prefix KV-reuse policy (longest-match + LRU).
//! - [`BlockAllocator`] — backend-neutral paged-KV block allocation policy (refcounts + free list).
//! - [`defaults`] — the per-backend decode defaults table (epic sc-24432 E5): every decode
//!   optimization's default on MLX / Candle CUDA / Candle Metal / Candle CPU, with its
//!   justification; [`switch`] is the process switch the backends' runtime toggles share.
//! - [`speculative`] — backend-neutral speculative-decoding policy (n-gram proposer + distribution-
//!   preserving acceptance sampler).
//! - [`report`] — backend-neutral evidence a product renders: [`DecodeReport`] (which decode path
//!   served a generation, on [`TextLlmOutput::decode`]), [`LoadReport`] (what a load produced, via
//!   [`TextLlm::load_report`]) and [`BackendCapabilities`] (what the host can serve — NVFP4, CUDA
//!   graphs — with the refusal reason when it cannot).
//! - [`kv_compression`] — the opt-in compressed-KV policy ([`KvCompressionPolicy`] on
//!   [`TextLlmRequest::kv_compression`]), its one qualification table
//!   ([`KV_COMPRESSION_QUALIFICATIONS`]) and the per-generation [`KvCacheReport`] on
//!   [`TextLlmOutput::kv_cache`], with a [`KvCacheFallbackReason`] whenever the cache ran dense.
//! - [`registry`] — explicit provider composition, id-based routing, and **model-first** resolution
//!   ([`TextLlmRegistry::load_for_model`] / [`ModelRequirements`] over a weightless `can_load`
//!   probe).
//! - [`SnapshotPreparerRegistry::prepare_snapshot`] — persisted, backend-neutral snapshot
//!   preparation: turn a downloaded HF-safetensors or GGUF source into a loadable,
//!   optionally-quantized snapshot, delegating tensor work to a selected backend.

#[cfg(feature = "model-inference-proof")]
pub mod math_record;
#[path = "../../gen-core/src/model_input_macros.rs"]
mod model_input_macros;
#[cfg(feature = "model-inference-proof")]
#[path = "../../gen-core/src/model_input_proof.rs"]
pub mod model_input_proof;

pub mod adapter;
pub mod block_draft;
pub mod cancel;
pub mod capabilities;
pub mod constraint;
pub mod defaults;
pub mod detok;
pub mod error;
pub mod execution_identity;
pub mod gemma4;
pub mod glimmer;
pub mod json_schema;
pub mod kv_compression;
/// Shared request-local I/O progress contract (`sceneworks-load-progress`, XL-2 axis 3).
pub mod load_activity {
    pub use load_progress::*;
}
pub mod message;
pub mod minimax_h3_image_pe;
pub mod model_config;
pub mod modelopt;
pub mod mtp_head;
pub mod output;
pub mod paging;
pub mod prefix;
pub mod prepare;
pub mod prism;
pub mod progress;
pub mod qwen4;
pub mod registry;
pub mod report;
pub mod request;
pub mod resource;
pub mod rope_config;
pub mod schedule;
pub mod seal;
pub mod sensenova_loop;
pub mod source;
pub mod speculative;
pub mod starvector;
pub mod stop;
pub mod switch;
pub mod tap;
pub mod template;
pub mod text_llm;
pub mod thinking;
pub mod token_execution;
pub mod tokenizer;
pub mod tool;
pub mod training;
pub mod vision_preprocess;

pub use adapter::{
    canonical_adapter_digest, inspect_safetensors_header, inspect_safetensors_header_bytes,
    lora_scale, normalize_model_id, reject_quantized_adapter_load, resolve_adapter_paths,
    resolve_base_config_path, validate_qwen_adapter_load, validate_qwen_peft_adapter,
    validate_qwen_peft_dir_for_geometry, AdapterIdentity, LlmAdapterSpec, PeftLoraConfig,
    QwenAdapterGeometry, QwenLayerKind, QwenLoraProjection, ResolvedLoraProjection,
    SafetensorsDType, SafetensorsHeader, SafetensorsTensorMeta, ValidatedLlmAdapter,
    MAX_SAFETENSORS_HEADER_BYTES, QWEN38_PI_ADAPTER_CONFIG_SHA256, QWEN38_PI_ADAPTER_REPOSITORY,
    QWEN38_PI_ADAPTER_REVISION, QWEN38_PI_ADAPTER_WEIGHTS_SHA256, QWEN38_PI_BASE_CONFIG_SHA256,
    QWEN38_PI_BASE_MODEL_ID, QWEN38_PI_BASE_REVISION,
};
pub use block_draft::{
    block_draft_capabilities, block_draft_capabilities_for_tier, block_draft_refusal_reason,
    measured_block_draft_capabilities, measured_block_draft_depth, BlockDraftConfig,
    BlockDraftFamily, BlockDraftFormat, BlockDraftHead, BlockDraftLoadGroup, BlockDraftPrecision,
    BlockDraftRefusal, BlockDraftTarget, BLOCK_DRAFT_BF16_MAX_RECOMMENDED_DEPTH,
    BLOCK_DRAFT_BF16_MIN_RECOMMENDED_DEPTH, BLOCK_DRAFT_BF16_RECOMMENDED_DEPTH,
    BLOCK_DRAFT_GROUP_SIZE, BLOCK_DRAFT_RECOMMENDED_DEPTH, BLOCK_DRAFT_SHADOW_HEAD_CHUNK_ROWS,
    DFLASH2_CONVS,
};
pub use cancel::{
    active_load_cancel, check_load_canceled, install_load_cancel, CancelFlag, LoadCancelGuard,
};
pub use capabilities::{
    ModelSamplingDefaults, MtpCapabilities, PrefixCheckpointCapabilities, ProposerCapabilities,
    TextLlmCapabilities, TextLlmDescriptor, TreeVerifyCapabilities,
};
pub use constraint::{
    mask_has_any_allowed, pack_allow_mask, pack_allow_mask_into, Constraint, ConstraintDecodeTable,
    ConstraintKind, JsonConstraint, JsonState, ReasoningJsonMask,
};
pub use defaults::{speculative_default, DecodeBackend, DecodeDefaults, RecommendedDepths};
pub use detok::IncrementalDetok;
pub use error::{Error, FileUnreadable, LoadRetirementFailed, RequestResourceExhausted, Result};
pub use execution_identity::{
    ExecutionDraw, ExecutionFact, ExecutionIdentity, ExecutionRandomness, ExecutionReplaySupport,
    ExecutionUnavailable, NumericScheduleDigest, ResolvedExecutionIdentity,
    EXECUTION_IDENTITY_VERSION,
};
pub use gemma4::{
    Gemma4ChatTemplate, Gemma4DecoderConfig, Gemma4Descriptor, Gemma4MoeConfig,
    Gemma4SpecialTokens, Gemma4VisionConfig, Gemma4VisionRopeType, ImageSoftTokenBudget,
};
pub use json_schema::{JsonSchema, SchemaState};
pub use kv_compression::{
    compressed_kv_cache_bytes, kv_model_family, plan_kv_cache, plan_kv_cache_without_reader,
    qualified_kv_model_family, qualify_kv_compression, CompressedKvAllocation, KvAttentionGeometry,
    KvCacheCounters, KvCacheFallbackReason, KvCachePlan, KvCacheReport, KvCacheRequest,
    KvCacheShape, KvCompressionFormat, KvCompressionPolicy, KvModelArchitecture, KvModelFamily,
    KvQualification, KV_CACHE_FORMAT_VERSION, KV_COMPRESSION_QUALIFICATIONS,
    KV_FUSED_READER_HEAD_DIMS, LLAMA_3_2_3B_ARCHITECTURE, QWEN3_1_7B_ARCHITECTURE,
};
pub use load_activity::{
    LoadActivity, LoadActivityContext, LoadActivityFile, LoadActivityObserver, LoadActivityPhase,
    LoadActivityScope,
};
pub use message::{merged_frame_timestamps, AudioRef, Content, ImageRef, Message, Role, VideoRef};
pub use mtp_head::{
    admit_companion_head, check_companion_unused, companion_head_fallback,
    companion_head_payload_bytes, companion_head_weight_source, companion_mtp_prefix,
    native_mtp_left_out, native_mtp_not_admitted, native_mtp_plan, read_companion_mtp_config,
    CompanionMtpGeometry, NativeMtp, COMPANION_MTP_ALREADY_NATIVE, COMPANION_MTP_DROPPED,
    COMPANION_MTP_FAMILY_REFUSAL, COMPANION_MTP_MODEL_TYPE, COMPANION_MTP_MOE_REFUSAL,
};
pub use output::{
    Channel, FinishReason, GenerationTimings, MtpStats, PolicySampleTrace, StreamEvent,
    TextLlmOutput, Usage,
};
pub use paging::BlockAllocator;
pub use prefix::{
    plan_prefix_boundaries, plan_prefix_boundaries_with_exact, pre_vision_lookup_key,
    pre_vision_split_point, prefix_cache_budget, prefix_path_before_lookup, render_prefix_boundary,
    requested_prefix_cache_bytes, resolve_boundary_candidates, resolve_document_boundary,
    valid_pre_vision_mrope_prefix, BoundaryCandidates, BoundaryPlan, CheckpointTelemetry,
    InsertOutcome, NearTailConfig, PlannedAdmission, PlannedBoundary, PrefixAdmission, PrefixHit,
    PrefixId, PrefixIndex, PrefixInsert, PrefixInsertOutcome, PrefixKind, PrefixLookup,
    PrefixMatch, PrefixPlannedContext, PrefixReuse, PrefixStats, PrefixStore, PrefixStoreOutcome,
    MAX_CHECKPOINTS_PER_REQUEST, PREFIX_CANCELLED_NOT_STORED, PREFIX_COMPRESSED_IMPORT_DECLINED,
    PREFIX_COMPRESSED_NOT_STORED, PREFIX_COPY_FAILED, PREFIX_DOCUMENT_UNALIGNED,
    PREFIX_MULTIMODAL_BYPASS, PREFIX_NOT_ADMITTED, PREFIX_PAGED_NOT_SNAPSHOTTED,
    PREFIX_PARTIAL_ADMISSION_TRIMMED, PREFIX_PROPOSER_INCOMPATIBLE, PREFIX_PROTECTED_CAP_DEMOTED,
    PREFIX_PROTECTED_PRESERVED,
};
pub use prepare::{
    check_prepare_output, detect_format, ModelFormat, PrepareReport, PrepareSpec,
    SnapshotPreparerRegistration, SnapshotPreparerRegistry, SnapshotPreparerRegistryBuilder,
};
pub use prism::{
    apply_hadamard_forward_in_place, apply_hadamard_inverse_in_place, decode_block_into,
    gdn_reorder_last_axis_in_place, gguf_weight_name, is_gdn_ssm_out_weight,
    normalized_fwht_in_place, transcode_block_to_affine, GdnLayout, PrismError,
    PrismHadamardMetadata, PrismPackedKind, PrismPackedMatrixRef, PrismTransformRole,
    PrismWeightTransform, PRISM_AFFINE_WORDS_PER_BLOCK, PRISM_GROUP_SIZE, PRISM_PQ2_0_GGML_TYPE,
    PRISM_PTQ1_0_GGML_TYPE,
};
pub use progress::{
    install_generation_batch_progress, report_generation_phase, report_generation_phase_for,
    GenerationBatchProgressGuard, GenerationPhase, GenerationProgressGuard,
    GenerationProgressObserver, GenerationProgressScope, LoadPhase,
};
pub use registry::{
    ModelRequirements, TextLlmRegistration, TextLlmRegistry, TextLlmRegistryBuilder,
};
pub use report::{
    prefix_budget_fallback, AdaptiveCostSummary, AdaptiveEventKind, AdaptiveSpeculativeEvent,
    AdaptiveSpeculativeReport, BackendCapabilities, CudaGraphsReport, DecodeDraft,
    DecodePhaseTimings, DecodeReport, DraftReport, DraftTime, FeatureSupport, FusedTally,
    LoadReport, PathReport, PrefixCheckpointReport, ProjectionReport, TreeVerifyReport,
};
pub use request::{
    HostSampleReason, LoadSpec, MtpMode, PolicyTraceContext, PrefixCheckpointMode,
    PrefixCheckpointPolicy, PrefixDocumentSpan, Quantize, ReasoningEffort, SamplerPath, Sampling,
    Speculative, SpeculativeProposer, SpeculativeVerify, TextLlmRequest, ThinkingMode,
};
pub use resource::{
    admit_draft_load, admit_load_memory, admit_request_memory, admit_request_memory_with_geometry,
    admit_working_room, available_host_memory_bytes, checkpoint_payload_bytes,
    checkpoint_staging_bytes, effective_memory_budget, estimate_chunked_request_bytes,
    estimate_chunked_request_bytes_with_recurrent_copies, estimate_request_bytes,
    estimate_request_bytes_with_recurrent_copies, estimate_tiled_request_bytes_with_kv_bytes,
    estimate_tiled_request_bytes_with_recurrent_copies, operational_memory_override,
    tiled_prefill_activation_bytes, LlmMemoryGeometry, AVAILABLE_MEMORY_OVERRIDE,
    DESCRIBED_PICTURE_SIDE, DESCRIBE_REQUEST_TOKENS,
};
pub use schedule::{Scheduler, SeqId, SeqSpec};
pub use seal::{
    ArtifactDigestAttestation, ArtifactIdentityAttestation, ArtifactSeal, ArtifactSealAcquisition,
    ArtifactSealProgress, ArtifactSealProgressState, PreparedFilePins, PreparedSourcePins,
    SingleFlight, SingleFlightGuard, SourceSeal,
};
pub use source::{
    FileStatFingerprint, LayerResidency, OffloadPolicy, ResolvedFileIdentity, StreamObservation,
    WeightsSource,
};
pub use speculative::tree::{
    build_lattice_tree, ngram_propose_tree, resolve_tree_verify, resolve_tree_verify_with,
    select_tree_graph_bucket, tree_workspace_rows, DraftLattice, DraftTree, LatticeSampler,
    LatticeTreeError, TreePlan, TreeResolution, TreeWalk, MAX_TREE_ROWS, TREE_GRAPH_BUCKETS,
};
pub use speculative::{
    accept_greedy_run, accept_token, auto_block_draft_decision, auto_block_draft_tier,
    auto_block_draft_verify, auto_depth_not_admitted, auto_prefers_block_draft, decode_clock,
    demotion_threshold, draft_compatibility, draft_load_refusal, draft_model_capabilities,
    draft_refusal, draft_tokenizer_refusal, draft_unpriced_refusal, fit_draft_context,
    gemma4_31b_draft_preference, gemma4_31b_preferred_proposer,
    gemma4_speculative_batch_physical_gen_cap, greedy_commit, ngram_peek_match_len, ngram_propose,
    no_proposer_fallback, prompt_lookup_capabilities, propose_lookup_cascade,
    recommended_block_draft_verify, recommended_draft_lm_head_quantize, resolve_auto_candidates,
    resolve_speculative, resolve_speculative_with, settle_draft, verify_depth_bound,
    with_decode_clock, withdraws_auto_block_draft, withdraws_auto_draft_model, withdraws_mtp,
    Acceptance, AcceptanceMonitor, AdaptiveAction, AdaptiveSpeculativeController,
    AdaptiveStepInput, AdaptiveStepPlan, AutoBlockDraftDecision, AutoCandidate,
    AutoCandidateContext, AutoSpeculativePlan, DecodeClock, DemotionBasis, Gemma4DraftPreference,
    LookupCascadeBackoff, MonitorDecision, PlainDecode, ProposerKind, ResidentQuantization,
    SpeculativePlan, SpeculativeResolution, StepCost, StepObservation, SuffixAutomaton, WallClock,
    ACCEPTANCE_PROBE_VERIFIES, ADAPTIVE_COOLDOWN_VERIFIES, ADAPTIVE_GROW_ACCEPTANCE_RATIO,
    ADAPTIVE_LOOKUP_DRY_STEPS, ADAPTIVE_LOOKUP_TRIGGER_MATCHES, ADAPTIVE_MAX_DEPTH_CHANGES,
    ADAPTIVE_MAX_SWITCHES, ADAPTIVE_MAX_TREE_RESIZES, ADAPTIVE_PROBE_MIN_TIMED_STEPS,
    ADAPTIVE_PROBE_STEPS, ADAPTIVE_SHRINK_ACCEPTANCE_RATIO, ADAPTIVE_SWITCH_IMPROVEMENT_MARGIN,
    ADAPTIVE_TREE_DISABLE_ACCEPTANCE_RATIO, ADAPTIVE_TREE_GROW_ACCEPTANCE_RATIO,
    ADAPTIVE_TREE_SHRINK_ACCEPTANCE_RATIO, ADAPTIVE_UNTIMED_SWITCH_GAIN,
    AUTO_BLOCK_DRAFT_DECISIONS, AUTO_BLOCK_DRAFT_NOT_ADMITTED, AUTO_DRAFT_MODEL_NOT_ADMITTED,
    BATCH_DRAFT_MODEL_UNSUPPORTED, BATCH_SPECULATIVE_NOT_ADMITTED,
    CANDLE_MTP_DEMOTE_BELOW_PER_EXTRA_DRAFT, CANDLE_PROMPT_LOOKUP_DEMOTE_BELOW_AT_ONE_DRAFT,
    CANDLE_PROMPT_LOOKUP_DEMOTE_BELOW_PER_EXTRA_DRAFT, CAPTIONER_NO_PREFIX_CACHE,
    CAPTIONER_NO_PROPOSER, CLEAR_LOSS_CONFIDENCE_Z, CLEAR_LOSS_GAIN, CLEAR_LOSS_MIN_TIMED_STEPS,
    DRAFT_MODEL_NOT_LOADED, DRAFT_MODEL_RECOMMENDED_DEPTH, GEMMA4_31B_DRAFT_PREFERENCES,
    MAX_DRAFT_CATCHUP_TOKENS, MAX_MTP_CATCHUP_TOKENS, MEASURED_GAIN_MARGIN, MIN_TIMED_WINDOW_STEPS,
    MTP_DEMOTE_BELOW_AT_ONE_DRAFT, MTP_DEMOTE_BELOW_PER_EXTRA_DRAFT, MTP_NOT_ADMITTED,
    MTP_RECOMMENDED_DEPTH, NGRAM_PEEK_WINDOW_TOKENS, PLAIN_PROBE_MAX_STEPS, PLAIN_PROBE_STEPS,
    PROMPT_LOOKUP_CASCADE_MIN_MATCH, PROMPT_LOOKUP_DEMOTE_BELOW, PROMPT_LOOKUP_MAX_NGRAM,
    PROMPT_LOOKUP_NOT_ADMITTED, PROMPT_LOOKUP_RECOMMENDED_DEPTH, SHAPE_WARMUP_STEPS,
};
pub use starvector::{
    emit_svg_done, generated_token_budget, starvector_conditioning_image, svg_finish_reason,
    svg_text_output, validate_advertised_generated_token_cap, validate_generated_token_budget,
    validate_loaded_svg_context_cap, CompletedStarVector, DecoderArchitecture, ImagePreprocessing,
    ProjectionMetadata, StarVectorBoundedStream, StarVectorDescriptor, StarVectorFinishReason,
    StarVectorOutput, StarVectorProvider, StarVectorRequest, StarVectorStreamEvent,
    StarVectorStreamStatus, StarVectorTier, VisionEncoderArchitecture,
};
pub use stop::{StopChunk, StopMatcher};
pub use tap::{
    ComputePrecision, EncoderLoadOptions, FinalNormPolicy, ResolvedTapPlan, TapCombine, TapLayers,
    TapMaskMode, TapPolicy, TapPolicyError, TapSlot,
};
pub use template::{
    prompt_opens_thinking_segments, prompt_opens_thinking_str, ChatMlTemplate, ChatTemplate,
    JinjaChatTemplate, Llama3Template, PromptSegment, RenderOptions, ResolvedChatTemplate,
    DEFAULT_THINKING_MARKERS, GEMMA4_THINKING_MARKERS,
};
pub use text_llm::{CompletedTextLlm, StrictTextLlmOutput, TextLlm};
pub use thinking::{ThinkingSegmenter, ThinkingSpan};
pub use tokenizer::{Tokenizer, TokenizerDecodeStream};
pub use tool::{ToolCall, ToolCallCompletion, ToolCallFormat, ToolCallSegmenter, ToolSpec};
pub use training::{
    apply_penalties_and_mask, build_action_mask, build_grpo_filtered_support_plan,
    cancelled_resume_dir_for, checkpoint_artifact_dirs, clipped_surrogate_token_objective,
    compute_checkpoint_digest, compute_group_advantages, compute_grpo_reference_token_logprobs_f64,
    config_has_persisted_quantization, decode_adamw_state_safetensors, default_policy_version,
    encode_adamw_state_safetensors, encode_adamw_state_with_master_params_safetensors,
    encode_safetensors, ensure_disjoint_artifact_dirs,
    grade_devworks_episode_in_throwaway_workspace, grpo_logprob_temperature,
    grpo_reference_group_loss_f64, grpo_sequence_loss, grpo_support_requires_filtering,
    guard_grpo_log_delta, importance_ratio, kl_penalty_approx, kl_penalty_approx_guarded,
    next_grpo_policy_version, observe_glimmer_policy_base, observe_glimmer_policy_base_for_chat,
    observe_snapshot_policy_base, peft_expert_stem, peft_tensor_keys, processed_log_probs_f64,
    processed_token_logprob_f64, read_and_validate_resume, read_and_validate_resume_with_pins,
    read_committed_optimizer_bytes, read_committed_peft_weights_bytes,
    sample_processed_with_logprob, sha256_bytes_hex, sha256_file_hex,
    tensor_key_indicates_quantization, validate_grpo_group, validate_grpo_job_and_bundle,
    validate_grpo_job_spec, validate_grpo_resume_invariants, validate_grpo_sampling_support,
    validate_supervised_dataset_for_job, verify_committed_optimizer_bytes,
    verify_committed_peft_bytes, verify_committed_peft_identity, verify_master_matches_peft_values,
    verify_resume_peft_binding, write_cancelled_resume, write_committed_resume, write_peft_adapter,
    AdamWMomentEntry, CheckpointStatus, CommittedResumeReceipt, DataPermissionBinding,
    DatasetSplitKind, DecodedAdamWState, DevWorksGrpoTaskSpec, DevWorksRewardWitness,
    DevWorksRubricCheck, DevWorksRubricKind, EpisodeOutcomeKind, GrpoFilteredSupportPlan,
    GrpoGroupConfig, GrpoGroupEligibility, GrpoGroupStepRecord, GrpoJobOptions, GrpoJobReport,
    GrpoJobStatus, GrpoKlEvaluation, GrpoLogDeltaGuard, GrpoLossParams,
    GrpoNumericalGuardActivations, GrpoProvenanceAccumulator, GrpoProvenanceReport,
    GrpoReferenceLossBreakdown, GrpoResourceProvenance, GrpoRewardProvenance,
    GrpoSamplingProvenance, GrpoSequenceLossSummary, GrpoSpec, GrpoTokenObjective,
    GrpoTurnReferenceInput, LoraTrainingSpec, ManifestFileEntry, NativeTrainingJobIdentity,
    NativeTrainingJobSpec, ObservedBasePolicy, OptimizerSpec, PeftExportConfig, PeftExportReceipt,
    PeftTensorPayload, PolicyIdentity, PolicyResumeState, ResumeManifest, ResumeSource,
    ResumeState, ResumeWriteInput, RewardRecord, RngResumeState, RolloutEpisode,
    RolloutInterchangeBundle, RolloutTurn, SafetensorsWriteEntry, SamplingSupport,
    SamplingSupportKind, SupervisedDatasetBundle, SupervisedExample, SupervisedJobOptions,
    SupervisedJobPlan, SupervisedJobReport, SupervisedJobStatus, SupervisedStepRecord,
    SupervisedTrainingSample, TaskIdentity, TemplateIdentity, ToolReceiptRef, TrainingBaseFamily,
    TrainingBaseSpec, TrainingCancelFlag, TrainingContractError, TrainingDestinationKind,
    TrainingMetricsSnapshot, TrainingObjectiveKind, TrainingRngCursor,
    TrustedRolloutPermissionAuthority, ValidatedResumeBundle, ValidatedRolloutBundle,
    ValidatedSupervisedBundle, ValidatedSupervisedSequence, ADAMW_MASTER_PREFIX, ADAMW_M_PREFIX,
    ADAMW_V_PREFIX, DEVWORKS_REWARD_WITNESS_SCHEMA_VERSION, GRPO_LOG_RATIO_CLAMP,
    NATIVE_RESUME_STATE_SCHEMA_VERSION, NATIVE_TRAINING_JOB_SCHEMA_VERSION,
    QWEN38_OFFICIAL_BASE_CONFIG_SHA256, QWEN38_OFFICIAL_BASE_REPO, QWEN38_OFFICIAL_BASE_REVISION,
    QWEN4_OFFICIAL_BASE_CONFIG_SHA256, QWEN4_OFFICIAL_BASE_REPO, QWEN4_OFFICIAL_BASE_REVISION,
    RESUME_COMPLETE_FILENAME, RESUME_OPTIMIZER_FILENAME, RESUME_POLICY_FILENAME,
    RESUME_STATE_FILENAME, ROLLOUT_INTERCHANGE_SCHEMA_VERSION, TRAINING_RNG_STREAM_VERSION,
};

/// The crate version, surfaced in conformance / diagnostic messages.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

mod ios_build_identity;
#[doc(hidden)]
pub use ios_build_identity::IOS_ENGINEERING_FEATURES_SUPPORTED;
