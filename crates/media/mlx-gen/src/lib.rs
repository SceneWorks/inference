//! # mlx-gen
//!
//! Rust-native inference for generative **image and video** models on Apple
//! [MLX](https://github.com/ml-explore/mlx), built on top of `mlx-rs`.
//!
//! **Status: active** — multiple merged, parity-validated provider crates spanning image,
//! video, identity, and understanding models, consumed in-process as a Rust library.
//!
//! Families: FLUX.1 / FLUX.2, Chroma, Qwen-Image (+ Edit), SDXL, Kolors, Z-Image,
//! SenseNova-U1 (image); Wan2.2, LTX-2.3, SVD (video); PuLID-FLUX, InstantID (identity);
//! JoyCaption, SAM2 (understanding). Adapters: LoRA, LoKr (with stacking), ControlNet,
//! IP-Adapter. Plus native MLX LoRA/LoKr training and group-wise Q4/Q8 quantization.
//!
//! Architecture: a *disciplined hybrid* of the frozen Python mflux fork — see
//! [`ARCHITECTURE.md`](https://github.com/michaeltrefry/mlx-gen/blob/main/ARCHITECTURE.md).

// The backend-neutral contract layer (epic 3720). gen-core owns the contracts, registry, request/
// output types, and pure policy math; mlx-gen re-exports them at the historical `mlx_gen::…` paths
// below so every downstream `use mlx_gen::…` keeps compiling. Re-exported as a module too, so
// `mlx_gen::gen_core::{Error, Result}` (the neutral contract error) is reachable by name.
pub use ::gen_core;
pub extern crate mlx_layers;
pub use gen_core::{
    impl_generator, register_captioner, register_generators, register_image_embedder,
    register_text_embedder, register_trainer,
};
pub use mlx_layers::{Linear, MlxWeightSource, OpMode, OpModeGuard, ScaleContext};

#[inline]
pub(crate) fn ensure_exact_epilogue_hooks() {
    mlx_layers::register_exact_epilogue_hooks(
        || crate::capability::enabled(crate::capability::PipelineCapability::ExactEpilogues),
        |op| {
            crate::diagnostics::record_exact_epilogue(
                op,
                crate::diagnostics::ToggleDisposition::Applied,
                None,
            );
        },
        |op| {
            crate::diagnostics::record_exact_epilogue(
                op,
                crate::diagnostics::ToggleDisposition::Fallback,
                Some("unsupported_dtype_shape_or_dispatch"),
            );
        },
    );
    mlx_layers::register_compile_diagnostic_hooks(
        || crate::capability::enabled(crate::capability::PipelineCapability::RetainedCompilation),
        |site, disp| {
            let mapped = match disp {
                mlx_layers::CompileDisposition::OneShot => {
                    crate::diagnostics::CompileDisposition::OneShot
                }
                mlx_layers::CompileDisposition::RetainedMiss => {
                    crate::diagnostics::CompileDisposition::RetainedMiss
                }
                mlx_layers::CompileDisposition::RetainedHit => {
                    crate::diagnostics::CompileDisposition::RetainedHit
                }
            };
            crate::diagnostics::record_compile(site, mapped);
        },
        crate::diagnostics::record_fallback,
        |toggle, disp| {
            let mapped = match disp {
                mlx_layers::ToggleDisposition::Applied => {
                    crate::diagnostics::ToggleDisposition::Applied
                }
                mlx_layers::ToggleDisposition::Fallback => {
                    crate::diagnostics::ToggleDisposition::Fallback
                }
                mlx_layers::ToggleDisposition::Unavailable => {
                    crate::diagnostics::ToggleDisposition::Unavailable
                }
            };
            crate::diagnostics::record_toggle(toggle, mapped);
        },
    );
}

// Local MLX modules (tensor ops, weights, quant, samplers' tensor application, error w/ mlx variants).
pub use mlx_layers::{
    adaln, exec_policy, fp8::METAL_FP8_HEADER, mlp, norm, op_mode, patchify, rope,
    source::metal_available, timestep, weight_plan, NativeProjection,
};

pub mod adapters;
// Narrowing helpers for the provider-declared architecture axes (epic SC-22657): shared so a
// fabricated or zeroed axis cannot appear in one family and not another.
pub mod architecture_facts;
pub mod array;
pub mod asset_facts;
// Query-row bounded attention (SC-15615): the MLX half of ladder rung 3, shared so no family forks it.
pub mod attention;
// Bounded transformer residency (SC-15750): ladder rung 4, likewise shared — see the module docs for
// the lazy-graph trap that makes a hand-rolled version silently save nothing.
pub mod block_residency;
// Shared declarative transformer BlockStack driver & hooks (SW-7007 / COMP-3).
pub mod block_stack;
// Production capability switches for the shared optimization surface (sc-18316/sc-18318): P1
// retained compilation and P3 exact epilogues default ON in production, with the benchmark keeping
// A/B authority and a truthful opt-out for any path that cannot run one.
pub mod capability;
// Shared backend latent codec contract & parametric KL-2D implementation (ENG-10 / COMP-2).
pub mod codecs;
pub mod coherence;
// Shared grid-aligned & geometry-free conditioning modules (SW-7008 / ENG-12 / COMP-5).
pub mod conditioning;
pub mod convrot_int8;
pub mod driver;
pub mod error;
pub mod image_execution;
pub mod img2img;
pub mod int8_gemm;
pub mod ios_anchor_law;
pub mod ios_pricing;
pub mod ios_quantum;
pub mod logical_weights;
pub mod memory;
pub mod mllm;
pub mod nn;
pub mod preview;
pub mod pth;
pub mod quant;
// The parameterized QK-norm + RoPE + layout primitive and the adapter/quant-aware fused QKV
// projection (SC-18319, epic 18304 P4). Shared so the ~10 expressible families stop open-coding the
// same attention prologue; the ~11 structural exemptions are enumerated in `qkv::EXEMPTIONS`.
pub mod nag;
pub mod qkv;
pub mod request_scope;
pub mod residency;
pub mod safetensors_stream;
pub mod sampler;
pub mod sc20686;
pub mod scheduler;
pub mod step_cache;
pub mod text_sample;
// Shared L2 text & vision encoder towers (SW-7004): T5/UMT5, CLIP text, and CLIP/OpenCLIP vision.
pub mod towers;
// Shared test-only comparison helpers (sc-27323); opt-in via the `test-support` feature.
#[cfg(any(test, feature = "test-support"))]
pub mod testing;
// Native packed W4A8 (asym_w4a8_int8) projections (sc-26685): the descriptor-driven consume side of
// the frozen Comfy Kitchen PR#90 dialect, sharing the S4 ConvRot activation kernels.
pub mod w4a8_int8;
pub mod weights;

// Split modules: contract types in gen-core, MLX impls + lifts local (caption→joycaption,
// train→kernels, tokenizer→to_arrays, image→decoded_to_image).
pub mod caption;
pub mod decoder;
pub mod diagnostics;
pub mod image;
pub mod tokenizer;
pub mod train;

// Moved-verbatim contract modules — re-exported from gen-core at their old paths.
pub mod control {
    pub use gen_core::control::*;
}
pub mod generator {
    pub use gen_core::generator::*;
}
pub mod media {
    pub use gen_core::media::*;
}
pub mod registry {
    pub use gen_core::registry::*;
}
pub mod runtime {
    pub use gen_core::runtime::*;
}
pub mod tiling {
    pub use gen_core::tiling::*;
}
pub mod transform {
    pub use gen_core::transform::*;
}
// Array-level tiled-decode blend loop (sc-11747): the MLX half of the gen-core tiling seam, shared by
// every VAE that tiles a decode (Wan z16/z48, Qwen-Image). gen-core carries the pure geometry
// ([`tiling::TilePlan`]); this carries the tensor loop.
pub mod memory_probe;
// The video VAEs' fused `pad(silu(norm(x)))` conv input (SW-6142): Wan z16 + LTX.
pub mod vae_norm_silu_pad;
pub mod vae_tiling;
pub mod video_execution;

pub use attention::{
    sdpa_budgeted_bhsd, AttentionBudget, AttentionPlan, CONSTRAINED_ATTN_SCORES_BUDGET,
};
pub use caption::{
    CaptionCapabilities, CaptionFinishReason, CaptionOptions, CaptionOutput, CaptionRequest,
    CaptionSampling, Captioner, CaptionerDescriptor,
};
pub use codecs::{AutoencoderKl2d, Kl2dConfig, LatentCodec, WanCausal3d, WanCausal3dConfig};
pub use control::{
    require_base_dir, require_base_snapshot, require_component_file, require_control,
    AcceptedControlKinds, ControlBranch,
};
pub use decoder::{ensure_decoder_compatible, ensure_decoder_layout, LatentDecoder};
pub use driver::{
    acquire_global_rng_trajectory, run_mlx_driver_slices, with_global_rng_trajectory,
    DriverEvaluationKind, DriverHistoryPolicy, DriverRefusalReasons, DriverRunState,
    DriverStepInfo, DriverSupport, FamilyDriver, GlobalRngTrajectoryGate, GlobalRngTrajectoryLease,
    MultiStreamStepInfo, SliceInput, SliceSpec, SliceTransition, StepHooks, StreamId,
    StreamObserveHook, StreamStepSigma,
};
pub use error::{Error, Result};
pub use gen_core::sampling::{
    flow_capture_plan, schedule_sigmas, vp_capture_plan, vp_sigma_from_edm, CapturePlan,
    DiscreteModelSampling, EdmModelSampling, ModelSampling, PredictionType, Scheduler, Solver,
    TimestepConvention, VpCapturePlan,
};
pub use gen_core::weightsmeta::{safetensors_dir_bytes, safetensors_path_bytes};
pub use generator::{
    default_seed, ActivationMemoryAnchor, Capabilities, Conditioning, ConditioningKind,
    ControlClipRef, ControlKind, GenerationOutput, GenerationPhase, GenerationRequest, Generator,
    KeyframeRef, Modality, ModelDescriptor, OutputChannels, PhaseAdapter, ReplacementMode,
    SizeFloor, StagedResidencyAvailability, StepSupport, VideoClipRef,
};
pub use media::{AudioTrack, Image, RgbaImage};
pub use registry::{
    CaptionerRegistration, ModelRegistration, PerComponentBytes, ProviderRegistry,
    ProviderRegistryBuilder, TrainerRegistration, TransformRegistration,
};
pub use residency::{ComponentLifetimes, Residency, ResidencyStageDriver, StagedHeavy};
pub use runtime::{
    AdapterApplyReport, AdapterKind, AdapterSpec, CancelFlag, IdentityWeights, LoadPhase,
    LoadShape, LoadSpec, MoeExpert, OffloadPolicy, PidWeights, PinnedWeightsFile, Precision,
    PreparedFilePins, PreviewFrame, PreviewSink, Progress, Quant, WeightsSource,
    BASE_SNAPSHOT_COMPONENT, COMFYUI_TEXT_ENCODER_COMPONENT, COMFYUI_VAE_COMPONENT, VAE_COMPONENT,
};
pub use sampler::{
    active_chained_pass_guidance, active_pass_guidance_operator, combine_guidance_operator,
    combine_pass_guidance, curated_sampler_names, curated_scheduler_names,
    resample_mlx_latent_bilinear, resample_mlx_latent_bilinear_with_geometry,
    resolve_active_chained_pass_guidance, resolve_flow_schedule, resolve_flow_schedule_with_shift,
    resolve_schedule, run_av_curated_sampler, run_cfgpp_sampler,
    run_cfgpp_sampler_with_latent_hook, run_cfgpp_sampler_with_phase_transition_spans,
    run_curated_sampler, run_curated_sampler_with_latent_hook,
    run_curated_sampler_with_phase_transition_spans, run_flow_sampler,
    run_flow_sampler_with_latent_hook, run_flow_sampler_with_latent_hook_spans,
    run_flow_sampler_with_phase_transition_spans, run_mlx_chained_denoise_plan,
    run_mlx_planned_denoise, with_chained_pass_guidance, with_pass_guidance_operator,
    AlphaSchedule, AvLatents, DiffusionSampler, FlowMatchSampler, LcmSampler, LightningSampler,
    MlxAvLatentOps, MlxChainedPassCallbacks, MlxCuratedPassDriver, MlxLatentOps,
    MlxPhaseTransitionFn, NoopMlxChainedPassCallbacks, SamplerRun, TcdSampler,
};
pub use scheduler::FlowMatchEuler;
pub use tiling::{TilingConfig, VaeTiling, VideoDecodeMemoryProfile};
pub use train::{
    LrSchedule, NetworkType, TrainOptimizer, Trainer, TrainerDescriptor, TrainingConfig,
    TrainingItem, TrainingOutput, TrainingProgress, TrainingReport, TrainingRequest,
};
pub use transform::{
    InputBudget, InputSizing, TargetSize, Transform, TransformCapabilities, TransformDescriptor,
    TransformRequest,
};

#[cfg(feature = "backend")]
pub mod backend;

#[cfg(test)]
pub(crate) mod model_inference_device;

mod ios_build_identity;
#[doc(hidden)]
pub use ios_build_identity::{IosCompiledDependencyAnchor, IOS_ENGINEERING_FEATURES_SUPPORTED};
