//! # candle-gen-qwen-image
//!
//! The **Qwen-Image** provider crate for [`candle-gen`](candle_gen) — the candle (Windows/CUDA)
//! sibling of `mlx-gen-qwen-image`. Qwen-Image has **no** `candle-transformers` reference: the
//! 60-layer dual-stream MMDiT ([`transformer`]), the causal-Conv3d VAE ([`vae`]), and the Qwen2.5-VL
//! prompt-embeds path ([`text_encoder`]) are all ported here from the macOS provider.
//!
//! **txt2img (sc-3696):** [`QwenImageGenerator::generate`] runs Qwen2.5-VL (last normed hidden state,
//! 34 template tokens dropped → 3584-wide `prompt_embeds`) → the MMDiT (interleaved 3-axis RoPE,
//! dynamic-μ flow-match Euler, **true CFG** with norm-rescale) → the AutoencoderKLQwenImage decoder,
//! registered under `"qwen_image"`. Deterministic CPU-seeded noise (sc-3673); tokenization reuses
//! gen-core's [`TextTokenizer`] with [`ChatTemplate::QwenImage`](gen_core_tokenizer::ChatTemplate::QwenImage).
//!
//! **Dtypes:** the Qwen2.5-VL encoder runs in **f32** (the fork rounds only the embeds to bf16) and
//! the 20B MMDiT in **bf16** (its native checkpoint dtype) — ~74 GB resident, which fits the 96 GB
//! Blackwell where an all-f32 load (~113 GB) would not.
//!
//! **Inference surface:** txt2img, Edit/Lightning, strict control, and ComfyUI DiT sources share the
//! same LoRA/LoKr-capable MMDiT loader, including packed additive residuals. On-the-fly quantization
//! and unsupported request overlays still fail closed. `backend = "candle"`, `mac_only = false`.

// Qwen-Image-Edit inference adapter merge (sc-6220, epic 5480): fold a LoRA/LoKr `.safetensors` delta
// into the dense MMDiT weights at load — the Qwen-Image-Edit-2511-Lightning few-step distill, plus
// general Qwen-family LoRA/LoKr. Consumed by `edit::QwenEdit::load`.
// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod adapters;
pub mod config;
mod route_wrappers;
// Shared scaffolding for the control lane (`control_fun`): the component loader, prompt encoder,
// control-image preprocessor, and VAE-output converter, parameterized by an error `label` (sc-9011,
// F-074). De-duplicates what used to be verbatim copies; the lane's outputs are preserved exactly.
mod control_common;
// Qwen-Image **2512-Fun-Controlnet-Union** (VACE) control — the candle structural-control lane
// (sc-8350, mirrors mlx sc-8267). A `control_img_in` patch embedder feeds a control state threaded
// through 5 VACE control blocks (seeded by `before_proj`), each emitting a zero-init `after_proj` hint
// the base 2512 MMDiT adds at `control_layers = [0, 12, 24, 36, 48]`. Input-agnostic (pose/canny/depth
// share one path, no mode index). A bespoke provider the worker drives directly. This is the sole Qwen
// control engine — the retired InstantX ControlNet lane (`control`) was removed in sc-9868 (its MLX
// twin was retired in sc-8267 and the worker repointed InstantX→2512-Fun in sc-8350).
pub mod control_fun;
// Qwen-Image-Edit (img2img / reference) — the candle edit lane (sc-5487, epic 5480). The Qwen2.5-VL
// vision tower + image processor + VL splice turn a reference image + edit prompt into vision-
// conditioned prompt embeds (Slice A); the dual-latent `QwenEdit` provider (Slice B) VAE-encodes each
// reference, concatenates it after the noise, and denoises with the reference grids in the RoPE.
pub mod edit;
pub mod image_processor;
#[cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]
mod memory_strategy;
pub mod pipeline;
// The QwenVae latent→RGB preview fit (epic 16948, sc-16950) — the epic-16624 least-squares constants,
// REUSED rather than refitted, plus the spatial projection that applies them. Owned here because the
// fit belongs to the VAE: `candle-gen-krea` reuses `vae::QwenVae` wholesale and therefore this fit too.
pub mod preview;
// ComfyUI single-file Qwen-Image → in-memory remap seam (epic 10451 Phase 2b): strip the
// `model.diffusion_model.` prefix + upcast the plain `fp8_e4m3fn` DiT to bf16 (sc-10670), and remap the
// native WAN-VAE keys of the tree's `vae/qwen_image_vae.safetensors` to the diffusers schema (sc-10830)
// — making a user's existing ComfyUI Qwen-Image DiT + VAE loadable in place via
// `VarBuilder::from_tensors`. The Qwen2.5-VL text encoder (scaled-fp8, sc-10671) and tokenizer still
// come from a resident Qwen-Image diffusers snapshot. Entry point: [`load_from_comfyui_dit`].
mod comfyui;
// Qwen-Image DiT packed-load seam (sc-9415, sc-9089 umbrella): route every DiT `Linear` through the
// shared `candle_gen::quant` packed-detect so the pre-quantized MLX tiers (`SceneWorks/qwen-image-mlx`
// + `qwen-image-edit-2511-mlx` q4/q8) load straight from the packed parts. The fused Qwen2.5-VL text
// encoder (LM + vision tower) and the VAE stay dense in every tier (see the module docs).
pub mod quant;
pub mod rope;
pub mod text_encoder;
pub mod transformer;
pub mod vae;
pub mod vision_language;
pub mod vl_tokenizer;
pub mod weight_plan;

pub const TOKENIZER_CONTRACT: gen_core::EncoderTokenizerContract =
    gen_core::EncoderTokenizerContract {
        family: "qwen2_5_vl",
        binding: gen_core::EncoderTokenizerBinding::RetainBase,
        artifact_candidates: &["tokenizer/tokenizer.json", "processor/tokenizer.json"],
        required_tokens: &[
            gen_core::EncoderRequiredToken {
                role: "qwen_endoftext",
                literal: "<|endoftext|>",
                id: 151_643,
                config_field: Some("bos_token_id"),
            },
            gen_core::EncoderRequiredToken {
                role: "qwen_im_start",
                literal: "<|im_start|>",
                id: 151_644,
                config_field: None,
            },
            gen_core::EncoderRequiredToken {
                role: "qwen_im_end",
                literal: "<|im_end|>",
                id: 151_645,
                config_field: Some("eos_token_id"),
            },
            gen_core::EncoderRequiredToken {
                role: "qwen_vision_start",
                literal: "<|vision_start|>",
                id: 151_652,
                config_field: Some("vision_start_token_id"),
            },
            gen_core::EncoderRequiredToken {
                role: "qwen_vision_end",
                literal: "<|vision_end|>",
                id: 151_653,
                config_field: Some("vision_end_token_id"),
            },
            gen_core::EncoderRequiredToken {
                role: "qwen_image_pad",
                literal: "<|image_pad|>",
                id: 151_655,
                config_field: Some("image_token_id"),
            },
        ],
    };

pub const PROMPT_EXECUTIONS: &[gen_core::EncoderPromptExecutionContract] = &[
    gen_core::EncoderPromptExecutionContract {
        purpose: "qwen_image_t2i",
        template: gen_core::EncoderPromptTemplate::QwenImage,
        add_special_tokens: true,
        length: gen_core::EncoderPromptLengthPolicy::RightTruncate { max_tokens: 1058 },
        padding: gen_core::EncoderPromptPadding::None,
        prefix_trim: 34,
    },
    gen_core::EncoderPromptExecutionContract {
        purpose: "qwen_image_edit",
        template: gen_core::EncoderPromptTemplate::QwenImageEdit,
        add_special_tokens: true,
        length: gen_core::EncoderPromptLengthPolicy::RightTruncate { max_tokens: 1058 },
        padding: gen_core::EncoderPromptPadding::None,
        prefix_trim: 64,
    },
];

pub const ENCODER_CONTRACT: gen_core::EncoderContract = gen_core::EncoderContract {
    architecture: "qwen2_5_vl_text",
    hidden_size: 3584,
    intermediate_size: 18_944,
    num_hidden_layers: 28,
    num_attention_heads: 28,
    num_key_value_heads: 4,
    head_dim: 128,
    vocab_size: 152_064,
    output_width: 3584,
    loaded_hidden_layers: 28,
    requires_final_norm: true,
    requires_lm_head: false,
    hidden_activation: "silu",
    attention_dropout: gen_core::EncoderConfigFloat::new(0.0),
    rms_norm_eps: gen_core::EncoderConfigFloat::new(1e-6),
    qk_norm_eps: None,
    rope_theta: gen_core::EncoderConfigFloat::new(1_000_000.0),
    max_position_embeddings: 128_000,
    attention_bias: gen_core::EncoderConfigBool::Optional(true),
    tie_word_embeddings: gen_core::EncoderConfigBool::Required(false),
    tokenizer: TOKENIZER_CONTRACT,
    prompt_executions: PROMPT_EXECUTIONS,
    bos_token_id: Some(151_643),
    eos_token_id: Some(151_645),
    image_token_id: Some(151_655),
    vision_start_token_id: Some(151_652),
    vision_end_token_id: Some(151_653),
    mrope_section: &[16, 24, 24],
    mrope_interleaved: None,
    selected_hidden_layers: &[28],
    packing: None,
    dense_storage_dtype_probe: None,
};

pub const VISION_ENCODER_CONTRACT: gen_core::VisionEncoderContract =
    gen_core::VisionEncoderContract {
        architecture: gen_core::VisionEncoderArchitecture::Qwen2_5Vl,
        hidden_size: 1280,
        intermediate_size: 3420,
        num_hidden_layers: 32,
        num_attention_heads: 16,
        output_width: 3584,
        hidden_activation: "silu",
        rope_theta: gen_core::EncoderConfigFloat::new(10_000.0),
        normalization_eps: gen_core::EncoderConfigFloat::new(1e-6),
        patch_size: 14,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        in_channels: 3,
        num_position_embeddings: None,
        deepstack_visual_indexes: &[],
        window_size: Some(112),
        full_attention_block_indexes: &[7, 15, 23, 31],
    };

pub use control_fun::{
    QwenFunControl, QwenFunControlPaths, QwenFunControlRequest, CONTROL_IN_DIM, CONTROL_LAYERS,
    DEFAULT_CONTROL_SCALE,
};
pub use edit::{QwenEdit, QwenEditPaths, QwenEditRequest};
pub use memory_strategy::CALIBRATION_FINGERPRINT as MEMORY_CALIBRATION_FINGERPRINT;
pub use vision_language::{load_vision_language_encoder, QwenVisionLanguageEncoder};

/// Qwen-Image 2512-Fun-Controlnet-Union (VACE) real-weight GPU validation (sc-8350) — env-driven,
/// `#[ignore]`d.
#[cfg(test)]
mod control_fun_validate;

/// Qwen-Image-Edit vision-language encoder real-weight GPU validation (sc-5487) — env-driven, `#[ignore]`d.
#[cfg(test)]
mod vision_validate;

/// Qwen-Image-Edit full provider real-weight GPU validation (sc-5487) — env-driven, `#[ignore]`d.
#[cfg(test)]
mod edit_validate;

/// In-place ComfyUI Qwen-Image VAE (native WAN-VAE keys) real-weight GPU validation (sc-10830) —
/// env-driven, `#[ignore]`d.
#[cfg(test)]
mod comfyui_vae_validate;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::tiling::TilingConfig;
use candle_gen::gen_core::{
    self, GenerationOutput, GenerationRequest, Generator, Image, LoadSpec, Modality,
    ModelDescriptor, PidWeights, Progress, Quant, WeightsSource, BASE_SNAPSHOT_COMPONENT,
    COMFYUI_VAE_COMPONENT,
};
use candle_gen::{CandleError, LatentDecoder, Result as CResult};
use candle_gen_pid::PidEngine;
use gen_core_tokenizer::TextTokenizer;

/// The PiD backbone (latent-space) tag for the Qwen-Image VAE — resolves to the `qwenimage` `2kto4k`
/// student + 4× SR (`candle_gen_pid::registry`). Shared with Krea (which reuses [`vae::QwenVae`]).
const PID_BACKBONE: &str = "qwenimage";

/// The pinned image-lane stride (16), re-exported at the crate root so the SceneWorks worker can tie
/// each advertised Qwen-Image bucket to the real engine stride instead of a hand-copied literal
/// (sc-12612). `validate` enforces exactly this value, so the const cannot drift from the check.
pub use config::SIZE_MULTIPLE;
use config::{
    TextEncoderConfig, TransformerConfig, DEFAULT_GUIDANCE, DEFAULT_STEPS, MODEL_ID,
    NEGATIVE_FALLBACK,
};
use text_encoder::QwenTextEncoder;
use transformer::QwenTransformer;
use vae::QwenVae;

/// The transformer is the 20B bottleneck — keep it bf16 (native dtype). The encoder + VAE run f32.
const DIT_DTYPE: DType = DType::BF16;
const ENC_DTYPE: DType = DType::F32;

pub(crate) fn observe_component_precision(component: &str, device: &Device, dtype: DType) {
    candle_gen::execution::runtime(device, dtype);
    candle_gen::execution::policy(
        "qwen_image/component_precision",
        serde_json::json!({
            "component": component,
            "device": format!("{:?}", device.location()),
            "compute_dtype": format!("{dtype:?}"),
        }),
    );
}

#[derive(Clone)]
struct Components {
    te: Arc<QwenTextEncoder>,
    transformer: Arc<QwenTransformer>,
    vae: Arc<QwenVae>,
    /// Qwen tokenizer, loaded+parsed **once** at component load and reused across every prompt/branch
    /// encode (sc-8991 / F-011) instead of re-parsing `tokenizer.json` per request.
    tokenizer: Arc<TextTokenizer>,
    /// Optional NVIDIA PiD super-resolving decoder (epic 7840 / sc-7853), loaded once when the model
    /// was loaded with `LoadSpec::pid`. `None` ⇒ the native `QwenVae` decode (the default path).
    pid: Option<Arc<PidEngine>>,
}

/// The just-loaded heavy phase owned by the sequential path — the DiT + VAE + the optional PiD engine,
/// loaded together AFTER the text encoder was dropped so they reuse that freed pool. Bundled into one
/// value because it is the `Heavy` of [`candle_gen::run_sequential`] (sc-12089), which loads the phase
/// through a single closure. Not `Arc`-shared: the sequential path deliberately drops each component
/// after its phase rather than keeping the cross-request cache.
struct SeqHeavy {
    transformer: QwenTransformer,
    vae: QwenVae,
    /// The optional PiD engine — `None` both when the caller never opted in via `LoadSpec::pid` and when
    /// THIS request will not decode through it (F-177, [`Pipeline::pid_to_load`]).
    pid: Option<Arc<PidEngine>>,
}

enum TextPhase {
    Resident(Components),
    Sequential(Box<(QwenTextEncoder, TextTokenizer)>),
}

enum HeavyPhase {
    Resident(Components),
    Sequential(Box<SeqHeavy>),
}

type QwenResidency = candle_gen::Residency<TextPhase, HeavyPhase>;

#[derive(Clone)]
enum TextEncoderSource {
    Trusted(WeightsSource),
    Validated(Box<gen_core::ValidatedEncoderSource>),
}

impl From<WeightsSource> for TextEncoderSource {
    fn from(source: WeightsSource) -> Self {
        Self::Trusted(source)
    }
}

impl From<gen_core::ValidatedEncoderSource> for TextEncoderSource {
    fn from(source: gen_core::ValidatedEncoderSource) -> Self {
        Self::Validated(Box::new(source))
    }
}

impl TextEncoderSource {
    fn read_unchanged<T>(&self, read: impl FnOnce(&WeightsSource) -> CResult<T>) -> CResult<T> {
        match self {
            Self::Trusted(source) => read(source),
            Self::Validated(source) => source.read_unchanged(read),
        }
    }

    fn validated(&self) -> CResult<&gen_core::ValidatedEncoderSource> {
        match self {
            Self::Validated(source) => Ok(source),
            Self::Trusted(_) => Err(CandleError::Msg(
                "qwen-image tokenizer parsing requires a validated encoder-source receipt".into(),
            )),
        }
    }
}

#[cfg(test)]
type ComfyuiDitLoadTestHook = Box<dyn FnMut(&VarBuilder) -> CResult<()>>;

#[cfg(test)]
thread_local! {
    /// Deterministic barrier inside the real ComfyUI DiT loader after its provider remap/cast has
    /// consumed the file payload and before model assembly/synchronization returns to the pin check.
    static COMFYUI_DIT_LOAD_TEST_HOOK: std::cell::RefCell<Option<ComfyuiDitLoadTestHook>> =
        std::cell::RefCell::new(None);
}

#[cfg(test)]
fn run_comfyui_dit_load_test_hook(tensors: &VarBuilder) -> CResult<()> {
    COMFYUI_DIT_LOAD_TEST_HOOK.with(|slot| match slot.borrow_mut().as_mut() {
        Some(hook) => hook(tensors),
        None => Ok(()),
    })
}

#[derive(Clone)]
struct Pipeline {
    te_cfg: TextEncoderConfig,
    dit_cfg: TransformerConfig,
    root: PathBuf,
    text_encoder_source: TextEncoderSource,
    device: Device,
    /// The `LoadSpec::pid` component (converted PiD checkpoint + gemma dir), if the caller opted in.
    pid_spec: Option<PidWeights>,
    /// User-selected LoRA/LoKr stack applied to the Qwen MMDiT at component load.
    adapters: Vec<gen_core::AdapterSpec>,
    /// An in-place ComfyUI Qwen-Image DiT single-file (epic 10451 Phase 2b, sc-10670). When set, the
    /// transformer is built from this file (prefix-strip + fp8→bf16, see [`comfyui`]) instead of the
    /// snapshot's `transformer/` dir; the text encoder / tokenizer still come from `root`. `None`
    /// on the registry path (dense/packed snapshot transformer).
    comfyui_dit: Option<gen_core::PinnedWeightsFile>,
    /// An in-place ComfyUI Qwen-Image VAE single-file (epic 10451 Phase 2b, sc-10830, `vae/
    /// qwen_image_vae.safetensors`, native WAN-VAE keys). When set, the VAE is built from this file
    /// (key-remapped, see [`candle_gen::comfyui_vae::wan_vae_var_builder`]); when `None` the VAE falls back to
    /// the snapshot's `vae/` dir. Independent of `comfyui_dit` (either can be in place).
    comfyui_vae: Option<gen_core::PinnedWeightsFile>,
}

fn resolved_guidance(requested: Option<f32>) -> f32 {
    candle_gen::execution::f32_policy(
        "qwen/effective_guidance",
        requested.unwrap_or(DEFAULT_GUIDANCE),
    )
}

impl Pipeline {
    fn load<S: Into<TextEncoderSource>>(
        root: &Path,
        text_encoder_source: S,
        device: &Device,
        pid_spec: Option<PidWeights>,
        adapters: Vec<gen_core::AdapterSpec>,
    ) -> Self {
        Self {
            te_cfg: TextEncoderConfig::qwen_image(),
            dit_cfg: TransformerConfig::qwen_image(),
            root: root.to_path_buf(),
            text_encoder_source: text_encoder_source.into(),
            device: device.clone(),
            pid_spec,
            adapters,
            comfyui_dit: None,
            comfyui_vae: None,
        }
    }

    /// Same as [`load`](Self::load) but with the transformer (and, when `comfyui_vae` is set, the VAE)
    /// sourced from in-place ComfyUI single-files (sc-10670 / sc-10830). `root` is the resident
    /// Qwen-Image diffusers snapshot that supplies the text encoder / tokenizer (and the VAE when
    /// `comfyui_vae` is `None`).
    fn load_comfyui<S: Into<TextEncoderSource>>(
        root: &Path,
        device: &Device,
        comfyui_dit: gen_core::PinnedWeightsFile,
        comfyui_vae: Option<gen_core::PinnedWeightsFile>,
        text_encoder_source: S,
        pid_spec: Option<PidWeights>,
        adapters: Vec<gen_core::AdapterSpec>,
    ) -> gen_core::Result<Self> {
        Ok(Self {
            te_cfg: TextEncoderConfig::qwen_image(),
            dit_cfg: TransformerConfig::qwen_image(),
            root: root.to_path_buf(),
            text_encoder_source: text_encoder_source.into(),
            device: device.clone(),
            pid_spec,
            adapters,
            comfyui_dit: Some(comfyui_dit),
            comfyui_vae,
        })
    }

    fn component_vb(&self, sub: &str, dtype: DType) -> CResult<VarBuilder<'static>> {
        let dir = self.root.join(sub);
        if !dir.is_dir() {
            return Err(CandleError::Msg(format!(
                "qwen-image snapshot is missing the {sub}/ dir (expected a Qwen-Image diffusers \
                 snapshot at {})",
                self.root.display()
            )));
        }
        // Shared sorted-`.safetensors` → mmap (sc-8999 / F-019); the crafted "missing dir" message
        // above stays local (it names the expected Qwen-Image snapshot).
        let files = candle_gen::sorted_safetensors(&dir, "qwen-image")?;
        candle_gen::mmap_var_builder(&files, dtype, &self.device)
    }

    fn load_text_encoder(&self) -> CResult<QwenTextEncoder> {
        self.text_encoder_source.read_unchanged(|source| {
            let plan = crate::weight_plan::text_encoder_load_plan();
            let cancel = gen_core::CancelFlag::default();
            let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
            let (te, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
                &plan,
                "text_encoder",
                source,
                None,
                None,
                &cancel,
                &mut hooks,
                |_compiled| {
                    let files = match source {
                        WeightsSource::Dir(path) => {
                            candle_gen::sorted_safetensors(path, "qwen-image")?
                        }
                        WeightsSource::File(path) => vec![path.clone()],
                    };
                    candle_gen::mmap_var_builder(&files, ENC_DTYPE, &self.device)
                },
                |_compiled, vb| Ok(vb),
                |_compiled, vb| Ok(vb),
                |_compiled, vb| Ok(vb),
                |_compiled, vb| Ok(QwenTextEncoder::new(&self.te_cfg, vb)?),
                |_compiled, te| Ok(te),
                |te, receipt| Ok((te, receipt)),
            )?;
            Ok(te)
        })
    }

    fn load_components(&self) -> CResult<Components> {
        // The fused Qwen2.5-VL text encoder (LM + vision tower) ships DENSE bf16 in every tier — the
        // MLX convert job quantizes only the transformer — so the TE loader is unchanged (it guards
        // against an unexpected `.scales`; see `text_encoder`). The DiT packed-detects: read the packed
        // `group_size` from `transformer/config.json` (default 64 when dense/absent, never silent dense
        // — `candle_gen::quant::PackedConfig` resolves a missing group_size to 64).
        let te = self.load_text_encoder()?;
        // Warm and request-staged loads share these source-aware component loaders so a ComfyUI
        // generator cannot switch back to snapshot weights when a constrained request arrives.
        let transformer = self.load_transformer_seq()?;
        let vae = self.load_vae_seq()?;
        let tokenizer = control_common::load_tokenizer(
            self.text_encoder_source.validated()?,
            &self.te_cfg,
            "qwen-image",
        )?;
        // Load the optional PiD super-resolving decoder once (epic 7840 / sc-7853) when the caller
        // opted in via `LoadSpec::pid`; otherwise `None` and the render path uses the native QwenVae.
        // Resident: this set is cached across requests, so the overlay must be loaded for whichever later
        // request asks for it (F-177 — only the `Sequential` path gates this on `req.use_pid`).
        let pid = self.load_pid(true)?;
        Ok(Components {
            te: Arc::new(te),
            transformer: Arc::new(transformer),
            vae: Arc::new(vae),
            tokenizer: Arc::new(tokenizer),
            pid,
        })
    }

    /// Tokenize + encode `prompt` → `prompt_embeds` `[1, seq, 3584]` at the DiT dtype (bf16). `tok` is
    /// the cached component tokenizer (sc-8991 / F-011) — parsed once at load, reused across encodes.
    fn encode(&self, te: &QwenTextEncoder, tok: &TextTokenizer, prompt: &str) -> CResult<Tensor> {
        let out = tok
            .tokenize(prompt)
            .map_err(|e| CandleError::Msg(format!("qwen-image: tokenize: {e}")))?;
        let len = out.ids.len();
        let ids: Vec<u32> = out.ids.iter().map(|&i| i as u32).collect();
        let input_ids = Tensor::from_vec(ids, (1, len), &self.device)?;
        Ok(te.prompt_embeds(&input_ids)?.to_dtype(DIT_DTYPE)?)
    }

    /// Resolve the CFG negative prompt. An absent, empty, or whitespace-only negative falls back to
    /// [`NEGATIVE_FALLBACK`] (a single space) rather than reaching `tokenize("")`, whose pre-chat-
    /// template short-circuit to zero-length ids underflows `QwenTextEncoder::prompt_embeds`'
    /// `hidden.narrow(1, 34, s - 34)` (the sc-8646 class; sc-11187 / F-085). `Some("")` from a cleared
    /// UI field would otherwise slip past `unwrap_or`. Shared by the resident + sequential paths so both
    /// build a byte-identical negative branch.
    fn resolve_negative(negative: Option<&str>) -> &str {
        match negative {
            Some(n) if !n.trim().is_empty() => n,
            _ => NEGATIVE_FALLBACK,
        }
    }

    fn encode_phase(
        &self,
        phase: &TextPhase,
        req: &GenerationRequest,
    ) -> CResult<(Tensor, Option<Tensor>, f32)> {
        let guidance = resolved_guidance(req.guidance);
        let encode = |te: &QwenTextEncoder, tok: &TextTokenizer| -> CResult<_> {
            let pos = self.encode(te, tok, &req.prompt)?;
            let neg = if guidance > 1.0 {
                let negative = Self::resolve_negative(req.negative_prompt.as_deref());
                Some(self.encode(te, tok, negative)?)
            } else {
                None
            };
            Ok((pos, neg, guidance))
        };
        match phase {
            TextPhase::Resident(comps) => encode(&comps.te, &comps.tokenizer),
            TextPhase::Sequential(text) => {
                let (te, tok) = text.as_ref();
                encode(te, tok)
            }
        }
    }

    #[allow(dead_code)]
    fn render_phase(
        &self,
        phase: &HeavyPhase,
        req: &GenerationRequest,
        encoded: (Tensor, Option<Tensor>, f32),
        resolved_pag: Option<&gen_core::PagResolved>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        self.render_phase_with_run(phase, req, encoded, resolved_pag, None, on_progress)
    }

    fn render_phase_with_run(
        &self,
        phase: &HeavyPhase,
        req: &GenerationRequest,
        encoded: (Tensor, Option<Tensor>, f32),
        resolved_pag: Option<&gen_core::PagResolved>,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        let (pos, neg, guidance) = encoded;
        let (transformer, vae, pid) = match phase {
            HeavyPhase::Resident(comps) => (
                comps.transformer.as_ref(),
                comps.vae.as_ref(),
                comps.pid.as_deref(),
            ),
            HeavyPhase::Sequential(heavy) => (&heavy.transformer, &heavy.vae, heavy.pid.as_deref()),
        };
        self.denoise_and_decode_with_run(
            req,
            transformer,
            vae,
            pid,
            &pos,
            neg.as_ref(),
            guidance,
            resolved_pag,
            run,
            on_progress,
        )
    }

    /// The shared denoise + decode tail (epic 10765 Phase 1c, sc-10867): given already-encoded prompt
    /// embeds and the just-resident DiT / VAE / optional PiD decoder, run the per-image flow sampler and
    /// decode. Both residency variants feed this same tail; only the load/free schedule differs. The
    /// borrows (`&QwenTransformer` / `&QwenVae` / `Option<&PidEngine>`) let both an `Arc`-resident and
    /// an owned sequential component feed the same loop.
    #[allow(clippy::too_many_arguments)]
    fn denoise_and_decode_with_run(
        &self,
        req: &GenerationRequest,
        transformer: &QwenTransformer,
        vae: &QwenVae,
        pid: Option<&PidEngine>,
        pos_embeds: &Tensor,
        neg_embeds: Option<&Tensor>,
        guidance: f32,
        resolved_pag: Option<&gen_core::PagResolved>,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        let steps = resolve_steps(req.steps);
        let base_seed = run.map_or_else(
            || req.seed.unwrap_or_else(gen_core::default_seed),
            |r| r.plan().base_seed(),
        );
        let (lat_h, lat_w) = pipeline::latent_dims(req.width, req.height);
        let (phase0_w, phase0_h) = run
            .map(|r| r.plan().phase_output_size(0))
            .unwrap_or((req.width, req.height));
        let num_blocks = transformer.block_count();
        let memory = req.memory.unwrap_or_default();
        let attention_budget = if memory.chunk_attention {
            gen_core::attention_budget::AttentionBudget::CONSTRAINED
        } else {
            gen_core::attention_budget::AttentionBudget::from_score_elements(
                candle_gen::ATTN_SCORES_BUDGET as u64,
                false,
            )
        };
        let attention_plan = gen_core::attention_budget::AttentionPlan::budgeted(attention_budget)
            .with_cancel(&req.cancel);
        let transformer_window = memory
            .transformer_window_size
            .map(|value| value as usize)
            .unwrap_or(memory_strategy::TRANSFORMER_BLOCKS as usize);

        // Routed through the unified curated sampler/scheduler framework (epic 7114 P4, sc-7123): the
        // `scheduler` axis picks the σ schedule over the production dynamic-μ shift (`native` = the
        // legacy `qwen_sigmas`), the `sampler` axis picks the integrator. The DEFAULT (`euler` over the
        // native schedule) is the N1 no-op — algebraically the legacy `euler_step` loop. The model is
        // fed the raw sigma (`Sigma` convention), and Qwen-Image is **true CFG** (a positive + negative
        // forward + norm-rescaled blend per step), so the whole pos/neg/blend lives inside the `predict`
        // closure — a multi-eval solver re-runs the whole closure.
        let native = pipeline::qwen_sigmas(steps, req.width, req.height);
        let mu = pipeline::qwen_mu(req.width, req.height);
        let sigmas = candle_gen::resolve_flow_schedule_with_shift(
            req.scheduler.as_deref(),
            req.scheduler_shift,
            mu,
            steps,
            &native,
        )?;
        let total_steps = sigmas.len().saturating_sub(1);
        let canonical_solver =
            candle_gen::gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());

        // Resolve the decode seam once for the whole batch (epic 7840 / sc-7853): a per-generation PiD
        // decoder bound to this prompt when `req.use_pid` is set (errors if requested but not loaded),
        // else `None` → the native QwenVae decode. Built before the loop so all `count` images share it
        // (same prompt), mirroring the MLX `decode_and_collect` seam.
        let pid_decoder = candle_gen_pid::resolve_pid_decoder(pid, req, base_seed, MODEL_ID)?;
        if let Some(run) = run {
            run.begin_rendering()?;
        }

        let images = candle_gen::for_each_image_seed(base_seed, req.count, |seed| {
            if let Some(run) = run {
                run.reset_image_denoise_phases();
            }
            let mut eval_idx = 0usize;
            let latents = pipeline::create_noise(seed, phase0_w, phase0_h, &self.device)?
                .to_dtype(DIT_DTYPE)?;

            // Per-step latent preview (epic 16948, sc-16952). Built per image so each seed's
            // trajectory numbers from frame 1, and bound to the request dimensions because the
            // sampler's running latent is PACKED `[1, seq, 64]` — the projector unpacks to
            // `[1, 16, H/8, W/8]` before applying the QwenVae fit. True CFG lives entirely inside the
            // predict closure below, so the hook only ever sees the single conditional trajectory.
            let preview = match run {
                Some(run) => crate::preview::hook_for_plan(&req.preview, run.plan()),
                None => crate::preview::hook(&req.preview, req.width, req.height),
            };

            let mut predict = |latents: &Tensor, sigma: f32| -> CResult<Tensor> {
                let (step_lat_h, step_lat_w, is_phase0_latent) = match run {
                    Some(run) => {
                        let (p0_w, p0_h) = run.plan().phase_output_size(0);
                        let (p0_lh, p0_lw) = pipeline::latent_dims(p0_w, p0_h);
                        let is_p0 = (p0_w, p0_h) != (req.width, req.height)
                            && latents.dims().get(1).copied() == Some(p0_lh * p0_lw);
                        if is_p0 {
                            (p0_lh, p0_lw, true)
                        } else {
                            (lat_h, lat_w, false)
                        }
                    }
                    None => (lat_h, lat_w, false),
                };
                let pos = transformer.forward_with_memory(
                    latents,
                    pos_embeds,
                    sigma,
                    step_lat_h,
                    step_lat_w,
                    attention_plan,
                    transformer_window,
                    &req.cancel,
                )?;
                let guided = match neg_embeds {
                    Some(neg) => {
                        let neg = transformer.forward_with_memory(
                            latents,
                            neg,
                            sigma,
                            step_lat_h,
                            step_lat_w,
                            attention_plan,
                            transformer_window,
                            &req.cancel,
                        )?;
                        pipeline::compute_guided_noise(&pos, &neg, guidance)?
                    }
                    None => pos.clone(),
                };
                let candidate_step = candle_gen::gen_core::sampling::step_index_for_eval(
                    canonical_solver,
                    eval_idx,
                    total_steps,
                );
                let low_res_plan = run.and_then(|r| r.plan().low_res_start().copied());
                let is_boundary_endpoint_eval =
                    low_res_plan.is_some_and(|lr| is_phase0_latent && candidate_step >= lr.k);
                let step_idx = if is_boundary_endpoint_eval {
                    low_res_plan.map_or(candidate_step, |lr| lr.k)
                } else {
                    eval_idx += 1;
                    candidate_step
                };
                let pag_scale = resolved_pag.map_or(0.0, |p| p.step_scale(step_idx, total_steps));
                if pag_scale > 0.0 {
                    if let Some(perturb_mask) = pipeline::pag_perturb_block_flags(
                        resolved_pag,
                        num_blocks,
                        step_idx,
                        total_steps,
                    ) {
                        let perturbed = transformer.forward_with_memory_pag(
                            latents,
                            pos_embeds,
                            sigma,
                            step_lat_h,
                            step_lat_w,
                            attention_plan,
                            transformer_window,
                            &req.cancel,
                            Some(&perturb_mask),
                        )?;
                        return Ok(pipeline::combine_pag_guidance(
                            &guided, &pos, &perturbed, pag_scale,
                        )?);
                    }
                }
                Ok(guided)
            };

            let latents = match run {
                Some(run) => candle_gen::run_flow_sampler_with_phase_transition_spans(
                    Some(run.plan().sampler()),
                    gen_core::sampling::TimestepConvention::Sigma,
                    run.plan().denoise_sigmas(),
                    &run.plan().denoise_spans(),
                    Some(run),
                    false,
                    latents,
                    seed,
                    &req.cancel,
                    on_progress,
                    Some(&preview),
                    &mut predict,
                    None,
                )?,
                None => candle_gen::run_flow_sampler(
                    req.sampler.as_deref(),
                    gen_core::sampling::TimestepConvention::Sigma,
                    &sigmas,
                    latents,
                    seed,
                    &req.cancel,
                    on_progress,
                    Some(&preview),
                    |latents, sigma| predict(latents, sigma),
                )?,
            };
            if let Some(run) = run {
                run.finish_image_denoise_phases()?;
            }

            on_progress(Progress::Decoding);
            let decode_body = || -> CResult<Image> {
                let lat = pipeline::unpack_latents(&latents, req.width, req.height)?;
                // PiD (super-resolving) decode when the toggle resolved one; else the native VAE. Both
                // consume the same normalized `[1,16,H/8,W/8]` latent (QwenVae de-normalizes internally,
                // and PiD is trained on that normalized latent) — a zero-transform seam. PiD returns a
                // larger `[1,3,4H,4W]` tensor; `to_image` reads the size from it.
                let decoded = decode_final_latents(
                    vae,
                    pid_decoder
                        .as_ref()
                        .map(|decoder| decoder as &dyn LatentDecoder),
                    &lat,
                    memory,
                    &req.cancel,
                )?;
                control_common::to_image(&decoded)
            };
            match run {
                Some(run) => run.decode_phase(decode_body),
                None => decode_body(),
            }
        })?;
        if let Some(run) = run {
            run.finish_rendering();
        }
        Ok((images, total_steps as u32))
    }

    /// Load ONLY the Qwen2.5-VL text encoder + its tokenizer for the sequential-residency path (epic
    /// 10765 Phase 1c, sc-10867) — dropped right after the encode so the ~8 GB encoder frees before the
    /// DiT loads. Same loads as [`load_components`](Self::load_components), minus the DiT / VAE / PiD.
    fn load_te_seq(&self) -> CResult<(QwenTextEncoder, TextTokenizer)> {
        let te = self.load_text_encoder()?;
        let tokenizer = control_common::load_tokenizer(
            self.text_encoder_source.validated()?,
            &self.te_cfg,
            "qwen-image",
        )?;
        Ok((te, tokenizer))
    }

    /// Load ONLY the DiT for the sequential path (sc-10867) — loaded after the text encoder was dropped,
    /// so it reuses the encoder's freed allocator pool (capping peak at DiT+VAE, not TE+DiT+VAE). Same
    /// packed-detect load (`transformer_group_size` → `QwenTransformer::new_gs`) as
    /// [`load_components`](Self::load_components).
    fn load_transformer_seq(&self) -> CResult<QwenTransformer> {
        self.load_transformer_seq_with_memory(false, &gen_core::CancelFlag::default())
    }

    fn load_transformer_seq_with_memory(
        &self,
        stream_transformer_blocks: bool,
        cancel: &gen_core::CancelFlag,
    ) -> CResult<QwenTransformer> {
        match &self.comfyui_dit {
            Some(dit_file) => {
                if stream_transformer_blocks {
                    return Err(CandleError::Msg(
                        "qwen-image transformer streaming is unavailable for bespoke ComfyUI weights"
                            .into(),
                    ));
                }
                dit_file.read_unchanged(|path| {
                    let vb = comfyui::transformer_builder(path, DIT_DTYPE, &self.device)?;
                    #[cfg(test)]
                    run_comfyui_dit_load_test_hook(&vb)?;
                    let additive = self.adapters.is_empty()
                        || crate::adapters::adapters_additive_capable(&self.adapters)?;
                    let dit_vb = if additive {
                        vb
                    } else {
                        crate::adapters::fold_checkpoint(vb, &self.adapters)?
                    };
                    let mut dit = QwenTransformer::new_gs(
                        &self.dit_cfg,
                        dit_vb,
                        candle_gen::quant::MLX_GROUP_SIZE,
                    )?;
                    if !self.adapters.is_empty() && additive {
                        crate::adapters::install_additive(&mut dit, &self.adapters)?;
                    }
                    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                        &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                    )?;
                    Ok(dit)
                })
            }
            None => crate::edit::load_transformer(
                &self.root,
                &self.adapters,
                DIT_DTYPE,
                &self.device,
                stream_transformer_blocks,
                cancel,
            ),
        }
    }

    /// Load ONLY the VAE for the sequential path (sc-10867). Small relative to the DiT, so it stays
    /// co-resident with the DiT through decode (splitting them further buys ~nothing).
    fn load_vae_seq(&self) -> CResult<QwenVae> {
        let plan = crate::weight_plan::vae_load_plan();
        let cancel = gen_core::CancelFlag::default();
        let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
        match &self.comfyui_vae {
            Some(vae_file) => vae_file.read_unchanged(|path| {
                let source = WeightsSource::File(path.to_path_buf());
                let (vae, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
                    &plan,
                    "vae",
                    &source,
                    None,
                    None,
                    &cancel,
                    &mut hooks,
                    |_compiled| {
                        candle_gen::comfyui_vae::wan_vae_var_builder(path, ENC_DTYPE, &self.device)
                    },
                    |_compiled, vb| Ok(vb),
                    |_compiled, vb| Ok(vb),
                    |_compiled, vb| Ok(vb),
                    |_compiled, vae_vb| Ok(QwenVae::new(vae_vb)?),
                    |_compiled, vae| {
                        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                        )?;
                        Ok(vae)
                    },
                    |vae, receipt| Ok((vae, receipt)),
                )?;
                Ok(vae)
            }),
            None => {
                let source = WeightsSource::Dir(self.root.join("vae"));
                let (vae, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
                    &plan,
                    "vae",
                    &source,
                    None,
                    None,
                    &cancel,
                    &mut hooks,
                    |_compiled| self.component_vb("vae", ENC_DTYPE),
                    |_compiled, vb| Ok(vb),
                    |_compiled, vb| Ok(vb),
                    |_compiled, vb| Ok(vb),
                    |_compiled, vb| Ok(QwenVae::new(vb)?),
                    |_compiled, vae| Ok(vae),
                    |vae, receipt| Ok((vae, receipt)),
                )?;
                Ok(vae)
            }
        }
    }

    /// Which PiD spec [`load_pid`](Self::load_pid) should actually load: the spec the caller opted into
    /// via `LoadSpec::pid`, but only when this load will use it (F-177).
    ///
    /// [`resolve_pid_decoder`](candle_gen_pid::resolve_pid_decoder) already gates the *decode* on
    /// `req.use_pid`, so an engine loaded for a request that did not ask for it is never read — under
    /// `Resident` that is a harmless one-time cost amortized across every later request, but under
    /// `Sequential` it is paid on EVERY generate and sits resident through the whole denoise, inside the
    /// very peak that path exists to bound.
    ///
    /// Pure, so the rule is unit-testable without weights or a GPU (krea's `pid_to_load` idiom).
    fn pid_to_load(&self, use_pid: bool) -> Option<&PidWeights> {
        self.pid_spec.as_ref().filter(|_| use_pid)
    }

    /// Load the optional PiD super-resolving decoder (epic 7840 / sc-7853) when the caller opted in via
    /// `LoadSpec::pid` AND this load will actually use it ([`pid_to_load`](Self::pid_to_load)); else
    /// `None` (the native [`QwenVae`] decode).
    ///
    /// **`use_pid` (F-177).** [`load_components`](Self::load_components) passes `true` — the resident set
    /// is cached across requests, so the overlay must be there for whichever later request wants it. The
    /// `Sequential` path passes `req.use_pid`, because there this load runs on EVERY generate.
    fn load_pid(&self, use_pid: bool) -> CResult<Option<Arc<PidEngine>>> {
        Ok(match self.pid_to_load(use_pid) {
            Some(spec) => Some(Arc::new(PidEngine::from_spec(
                spec,
                PID_BACKBONE,
                &self.device,
            )?)),
            None => None,
        })
    }

    /// Load the whole heavy phase for the sequential path (sc-12089) — the DiT, then the VAE, then the
    /// optional PiD engine, in that order (the order the pre-seam code loaded them, kept so the tier
    /// routing and any load-time error surface identically). Runs AFTER the text encoder was dropped, so
    /// it reuses that freed allocator pool.
    ///
    /// **`use_pid` (F-177).** Threaded straight to [`load_pid`](Self::load_pid): this whole fn runs per
    /// generate, so a PiD engine loaded for a request that never asked for it would sit inside the peak
    /// this path exists to bound — while `resolve_pid_decoder` goes on to return `None` for it, so not a
    /// byte of it is read.
    fn load_heavy_seq_with_memory(
        &self,
        use_pid: bool,
        stream_transformer_blocks: bool,
        cancel: &gen_core::CancelFlag,
    ) -> CResult<SeqHeavy> {
        Ok(SeqHeavy {
            transformer: self
                .load_transformer_seq_with_memory(stream_transformer_blocks, cancel)?,
            vae: self.load_vae_seq()?,
            pid: self.load_pid(use_pid)?,
        })
    }
}

/// Engine-level Qwen decoder route. Keeping selection, native tiling translation, and cancellation
/// in one callable seam lets the exact default/no-override behavior be tested without constructing
/// the 20B transformer aggregate.
fn decode_final_latents(
    native: &dyn LatentDecoder,
    decoder: Option<&dyn LatentDecoder>,
    latents: &Tensor,
    memory: gen_core::GenerationMemory,
    cancel: &gen_core::CancelFlag,
) -> CResult<Tensor> {
    if cancel.is_cancelled() {
        return Err(CandleError::Canceled);
    }
    let selected_pid = decoder.is_some();
    let decoder = decoder.unwrap_or(native);
    candle_gen::ensure_decoder_compatible(
        Some(&candle_gen::gen_core::QWEN_KREA_Z16_LATENT_SPACE),
        decoder,
    )?;
    let tiling = memory
        .tile_vae_decode
        .then(|| {
            let edge = memory
                .decode_tile_edge
                .unwrap_or(memory_strategy::DECODE_TILE_EDGE);
            let overlap = memory
                .decode_overlap
                .unwrap_or(memory_strategy::DECODE_OVERLAP);
            Ok::<_, CandleError>(TilingConfig::spatial_only(
                edge.try_into().map_err(|_| {
                    CandleError::Msg(format!("Qwen decode tile edge {edge} exceeds i32"))
                })?,
                overlap.try_into().map_err(|_| {
                    CandleError::Msg(format!("Qwen decode overlap {overlap} exceeds i32"))
                })?,
            ))
        })
        .transpose()?;
    let output = match tiling.as_ref() {
        Some(tiling) if !selected_pid => decoder.decode_tiled(latents, tiling, Some(cancel)),
        _ => decoder.decode(latents),
    }?;
    if selected_pid {
        observe_component_precision("pid_decoder", output.device(), output.dtype());
    }
    Ok(output)
}

/// The MLX packed `group_size` for the DiT, read from `transformer/config.json`'s `quantization`
/// block (a packed tier — `SceneWorks/qwen-image-mlx` + `qwen-image-edit-2511-mlx` ship group 64).
/// Absent config / no `quantization` block (a dense diffusers snapshot) ⇒ the shared default 64
/// ([`candle_gen::quant::PackedConfig`] already resolves a missing/absent `group_size` to 64, so a
/// packed tier with only `bits` still loads packed — never a silent dense read of u32 codes). The
/// group size is inert on the dense path, so a dense snapshot is byte-identical regardless.
pub(crate) fn transformer_group_size(dit_dir: &Path) -> usize {
    candle_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(dit_dir.join("config.json")),
"crates/media/candle-gen/candle-gen-qwen-image/src/lib.rs::transformer_group_size::std::fs::read_to_string@41053",
ArtifactInput,
dit_dir.join("config.json"),
|__model_input_path| std::fs::read_to_string(__model_input_path)
)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| candle_gen::quant::PackedConfig::from_config(&v))
        .map(|pc| pc.group_size as usize)
        .unwrap_or(candle_gen::quant::MLX_GROUP_SIZE)
}

pub(crate) fn transformer_packed_config(dit_dir: &Path) -> Option<candle_gen::quant::PackedConfig> {
    candle_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(dit_dir.join("config.json")),
"crates/media/candle-gen/candle-gen-qwen-image/src/lib.rs::transformer_packed_config::std::fs::read_to_string@41470",
ArtifactInput,
dit_dir.join("config.json"),
|__model_input_path| std::fs::read_to_string(__model_input_path)
)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| candle_gen::quant::PackedConfig::from_config(&v))
}

/// Whether the DiT tier is MLX-**packed** (q4/q8), read from `transformer/config.json`'s `quantization`
/// block — the MLX convert job stamps it on every quantized tier (`SceneWorks/qwen-image-*-mlx`), and a
/// dense diffusers snapshot has none. Gates the edit lane's adapter route (sc-11091): a packed base
/// attaches LoRA/LoKr as forward-time additive residuals (base kept packed, no dense reload), while a
/// dense base folds `W += δ` bit-exactly. A misread is safe by construction — the additive path is
/// correct on a dense base too (it just isn't bit-identical to the fold there), and per-projection
/// packed-detect (`.scales`) still governs the actual weight load.
pub(crate) fn transformer_is_packed(dit_dir: &Path) -> bool {
    candle_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(dit_dir.join("config.json")),
"crates/media/candle-gen/candle-gen-qwen-image/src/lib.rs::transformer_is_packed::std::fs::read_to_string@42439",
ArtifactInput,
dit_dir.join("config.json"),
|__model_input_path| std::fs::read_to_string(__model_input_path)
)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| candle_gen::quant::PackedConfig::from_config(&v))
        .is_some()
}

pub struct QwenImageGenerator {
    descriptor: ModelDescriptor,
    pipe: Pipeline,
    residency: QwenResidency,
    lifecycle: Mutex<()>,
    stream_cancel: Arc<Mutex<gen_core::CancelFlag>>,
    loaded_quant: Option<Quant>,
    /// Executable shared-memory contract for registry-loaded CUDA snapshots. Bespoke ComfyUI
    /// sources remain resident-only because their in-memory remap is not block-addressable.
    memory_strategy: Option<gen_core::MemoryProviderContract>,
    loaded_spec: LoadSpec,
}

pub(crate) fn record_pag_policy(
    key: &str,
    resolved_pag: Option<&candle_gen::gen_core::PagResolved>,
) {
    candle_gen::execution::policy(
        key,
        serde_json::to_value(resolved_pag).unwrap_or(serde_json::Value::Null),
    );
}

impl QwenImageGenerator {
    fn observe_loaded(&self) {
        candle_gen::execution::unobserved_adapters(
            self.pipe.adapters.len(),
            "candle-gen-qwen-image/src/lib.rs",
        );
        candle_gen::execution::policy(
            "loaded/loaded_quant",
            format!("{:?}", self.loaded_quant).into(),
        );
    }

    fn generate_planned_inner(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.validate(req)?;
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&self.loaded_spec))?;
        let effective_memory = execution
            .and_then(|exec| exec.effective_memory_for(req))
            .or(req.memory);
        let merged_req;
        let req = if effective_memory != req.memory {
            merged_req = {
                let mut cloned = req.clone();
                cloned.memory = effective_memory;
                cloned
            };
            &merged_req
        } else {
            req
        };
        let resolved_pag = self.descriptor.capabilities.resolve_pag(MODEL_ID, req)?;
        crate::record_pag_policy("qwen_image/pag", resolved_pag.as_ref());
        let _lifecycle = candle_gen::lock_recover(&self.lifecycle);
        *candle_gen::lock_recover(&self.stream_cancel) = req.cancel.clone();
        let stage_residency = req
            .memory
            .as_ref()
            .is_some_and(|memory| memory.stage_residency);
        let stream_transformer_blocks = req
            .memory
            .as_ref()
            .is_some_and(|memory| memory.stream_transformer_blocks);
        if req.memory.as_ref().is_some_and(|memory| {
            memory.tile_vae_decode || memory.chunk_attention || memory.stream_transformer_blocks
        }) && !stage_residency
        {
            return Err(gen_core::Error::Unsupported(
                "qwen_image: bounded decode, attention, and transformer residency require request-scoped staged residency"
                    .into(),
            ));
        }
        if stream_transformer_blocks && self.memory_strategy.is_none() {
            return Err(gen_core::Error::Unsupported(
                "qwen_image: transformer streaming is unavailable for bespoke ComfyUI component loads"
                    .into(),
            ));
        }
        if req.use_pid()
            && req.memory.is_some_and(|memory| {
                memory.tile_vae_decode || memory.chunk_attention || memory.stream_transformer_blocks
            })
        {
            return Err(gen_core::Error::Unsupported(
                "qwen_image: optimized native-VAE memory strategies do not support PiD decode"
                    .into(),
            ));
        }
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(
                exec.observer()
                    .with_decode_validator(memory_strategy::qwen_decode_validator(MODEL_ID)),
            ),
            _ => None,
        };
        let active_observer: Option<&mut dyn gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn gen_core::PhaseObserver),
        };
        let run = gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer);
        let driver = self.residency.stage_driver(
            execution,
            memory_strategy::qwen_component_lifetimes(),
            stage_residency,
            stream_transformer_blocks,
        )?;
        let (images, actual_steps) = driver.run_two_phase(
            &req.cancel,
            req.use_pid(),
            on_progress,
            |text| run.encode(|| self.pipe.encode_phase(text, req)),
            |_| {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.pipe.device.clone()),
                )
            },
            |heavy, encoded, on_progress| {
                let result = self.pipe.render_phase_with_run(
                    heavy,
                    req,
                    encoded,
                    resolved_pag.as_ref(),
                    Some(&run),
                    on_progress,
                );
                candle_gen::synchronize_result(&self.pipe.device, result)
            },
        )?;
        Ok(gen_core::GenerationReport {
            pag: resolved_pag
                .as_ref()
                .map(|p| p.execution_report(actual_steps)),
            low_res_start: plan.low_res_start_execution_report("bf16", 2, "base_dit")?,
            ..gen_core::GenerationReport::from_output(GenerationOutput::Images(images))
        })
    }
}

impl Generator for QwenImageGenerator {
    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let plan = compile_trajectory_for(req)?;
        self.generate_planned_with_execution(req, &plan, None, None, on_progress)
    }

    fn generate_planned_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        plan: &gen_core::RenderPlan,
        scope: Option<&mut dyn gen_core::MemoryRequestScope>,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_planned_with(self, req, plan, scope, on_progress, || {
            self.observe_loaded();
        })
    }

    fn generate_planned_with_execution(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_planned_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || self.observe_loaded(),
        )
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory_strategy.as_ref()
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        let Some(contract) = self.memory_strategy.as_ref() else {
            return gen_core::MemorySafetyDecision::Accept;
        };
        memory_strategy::admission_safety_check(MODEL_ID, contract, context, self.loaded_quant)
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let Some(contract) = self.memory_strategy.as_ref() else {
            return Ok(None);
        };
        memory_strategy::prepare_qwen_execution(
            MODEL_ID,
            self.pipe.device.clone(),
            contract,
            context,
            self.loaded_quant,
        )
    }

    fn begin_memory_strategy_request(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope + '_>>> {
        let Some(contract) = self.memory_strategy.as_ref() else {
            return Ok(None);
        };
        memory_strategy::validate_context(MODEL_ID, contract, context, self.loaded_quant)?;
        memory_strategy::begin_qwen_legacy_scope(
            MODEL_ID,
            self.pipe.device.clone(),
            contract,
            context,
        )
        .map(Some)
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_request(req)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_report(req, on_progress)?
            .output
            .ok_or_else(|| {
                gen_core::Error::Msg(format!("{MODEL_ID}: the render produced no output"))
            })
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let plan = compile_trajectory_for(req)?;
        self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)
    }

    fn generate_planned(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        scope: Option<&mut dyn gen_core::MemoryRequestScope>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.validate(req)?;
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&self.loaded_spec))?;
        let resolved_pag = self.descriptor.capabilities.resolve_pag(MODEL_ID, req)?;
        crate::record_pag_policy("qwen_image/pag", resolved_pag.as_ref());
        let _lifecycle = candle_gen::lock_recover(&self.lifecycle);
        *candle_gen::lock_recover(&self.stream_cancel) = req.cancel.clone();
        let stage_residency = req
            .memory
            .as_ref()
            .is_some_and(|memory| memory.stage_residency);
        let stream_transformer_blocks = req
            .memory
            .as_ref()
            .is_some_and(|memory| memory.stream_transformer_blocks);
        if req.memory.as_ref().is_some_and(|memory| {
            memory.tile_vae_decode || memory.chunk_attention || memory.stream_transformer_blocks
        }) && !stage_residency
        {
            return Err(gen_core::Error::Unsupported(
                "qwen_image: bounded decode, attention, and transformer residency require request-scoped staged residency"
                    .into(),
            ));
        }
        if stream_transformer_blocks && self.memory_strategy.is_none() {
            return Err(gen_core::Error::Unsupported(
                "qwen_image: transformer streaming is unavailable for bespoke ComfyUI component loads"
                    .into(),
            ));
        }
        if req.use_pid()
            && req.memory.is_some_and(|memory| {
                memory.tile_vae_decode || memory.chunk_attention || memory.stream_transformer_blocks
            })
        {
            return Err(gen_core::Error::Unsupported(
                "qwen_image: optimized native-VAE memory strategies do not support PiD decode"
                    .into(),
            ));
        }
        let run = gen_core::RenderRun::new(plan, &req.cancel, scope);
        let (images, actual_steps) = self.residency.run_request_scoped(
            stage_residency,
            stream_transformer_blocks,
            &req.cancel,
            req.use_pid(),
            on_progress,
            |text| run.encode(|| self.pipe.encode_phase(text, req)),
            |_| {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.pipe.device.clone()),
                )
            },
            |heavy, encoded, on_progress| {
                let result = self.pipe.render_phase_with_run(
                    heavy,
                    req,
                    encoded,
                    resolved_pag.as_ref(),
                    Some(&run),
                    on_progress,
                );
                candle_gen::synchronize_result(&self.pipe.device, result)
            },
        )?;
        Ok(gen_core::GenerationReport {
            pag: resolved_pag
                .as_ref()
                .map(|p| p.execution_report(actual_steps)),
            low_res_start: plan.low_res_start_execution_report("bf16", 2, "base_dit")?,
            ..gen_core::GenerationReport::from_output(GenerationOutput::Images(images))
        })
    }

    fn generate_planned_with_memory_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        self.generate_planned_inner(req, plan, execution, observer, on_progress)
    }
}

pub(crate) fn validate_request(req: &GenerationRequest) -> gen_core::Result<()> {
    let desc = descriptor();
    desc.capabilities.validate_request(MODEL_ID, req)?;
    if req.prompt.is_empty() {
        return Err(gen_core::Error::Msg(
            "qwen_image: prompt must not be empty".into(),
        ));
    }
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg(
            "qwen_image: steps must be >= 1".into(),
        ));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "qwen_image: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    if let Some(low_res) = &req.features.low_res_start {
        let steps = resolve_steps(req.steps);
        let native = pipeline::qwen_sigmas(steps, req.width, req.height);
        let mu = pipeline::qwen_mu(req.width, req.height);
        let sigmas = candle_gen::resolve_flow_schedule_with_shift(
            req.scheduler.as_deref(),
            req.scheduler_shift,
            mu,
            steps,
            &native,
        )?;
        let executed_steps = sigmas.len().saturating_sub(1);
        low_res.resolve_for_descriptor(&desc, req, executed_steps, SIZE_MULTIPLE)?;
    }
    Ok(())
}

pub fn compile_trajectory_for(req: &GenerationRequest) -> gen_core::Result<gen_core::RenderPlan> {
    let desc = descriptor();
    validate_request(req)?;
    let steps = resolve_steps(req.steps);
    let native = pipeline::qwen_sigmas(steps, req.width, req.height);
    let mu = pipeline::qwen_mu(req.width, req.height);
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        mu,
        steps,
        &native,
    )?;
    let executed_steps = sigmas.len().saturating_sub(1);
    let solver = gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
    let guidance = req.true_cfg.or(req.guidance).unwrap_or(DEFAULT_GUIDANCE);
    let pass = gen_core::render::PackedImagePass {
        pixel_stride: SIZE_MULTIPLE,
        token_width: 64,
        sampler: solver.name(),
        guidance,
        sigmas,
        executed_steps,
        capture_sigma: 0.0,
    };
    gen_core::RenderPlan::base_image(&desc, req, pass)
}

fn validate_plan_load_spec(spec: &LoadSpec) -> gen_core::Result<()> {
    if matches!(spec.weights, WeightsSource::Dir(_)) {
        gen_core::reject_unknown_components(spec, &[], MODEL_ID)?;
    } else {
        if !spec.components.contains_key(BASE_SNAPSHOT_COMPONENT) {
            return Err(gen_core::Error::Msg(format!(
                "{MODEL_ID}: file weights require component '{BASE_SNAPSHOT_COMPONENT}'"
            )));
        }
        gen_core::reject_unknown_components(
            spec,
            &[BASE_SNAPSHOT_COMPONENT, COMFYUI_VAE_COMPONENT],
            MODEL_ID,
        )?;
    }
    if spec.quantize.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle qwen_image does not support on-the-fly Q4/Q8 quantization yet".into(),
        ));
    }
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle qwen_image does not support control / Edit yet (txt2img only)".into(),
        ));
    }
    if spec.identity.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle qwen_image does not support identity weights".into(),
        ));
    }
    Ok(())
}

pub fn compile_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    validate_plan_load_spec(spec)?;
    compile_trajectory_for(req).map(|plan| Some(plan.bind_load(spec)))
}

pub(crate) fn route_edit() -> gen_core::RouteRecord {
    let mut route = route_base();
    route.route_id = "qwen_image_edit";
    route.structure.conditioning.kinds = vec![
        gen_core::ConditioningKind::Reference,
        gen_core::ConditioningKind::MultiReference,
    ];
    route.structure.conditioning.pass0_requirement =
        gen_core::Pass0ConditioningRequirement::RequiresEdit;
    route.structure.conditioning.modules = vec!["qwen2_5_vl_vision"];
    route.structure.conditioning.module_specs =
        vec![crate::transformer::QwenTransformer::edit_ref_concat_module_spec()];
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("qwen_image_mmdit").with_pag(pag_capability()),
    );
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings =
        gen_core::RouteBindings::generator(edit_descriptor, route_wrappers::load_edit)
            .with_feature_route(Some(MODEL_ID), edit_descriptor)
            .with_render_plan(compile_edit_render_plan)
            .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
            .with_memory_runtime_facts(memory_strategy::runtime_facts)
            .with_memory_load_validation(memory_strategy::validate_load);
    #[cfg(feature = "cuda")]
    {
        bindings = bindings
            .with_memory_registration(QWEN_EDIT_MEMORY_REGISTRATION)
            .with_memory_behavior_registration(QWEN_EDIT_MEMORY_BEHAVIOR)
            .with_memory_execution_registration(QWEN_EDIT_MEMORY_EXECUTION);
    }
    route.bindings = bindings;
    route
}

pub fn edit_descriptor() -> ModelDescriptor {
    route_edit().compute_descriptor()
}

pub fn edit_2509_descriptor() -> ModelDescriptor {
    route_wrappers::route_edit_2509().compute_descriptor()
}

pub fn edit_2511_descriptor() -> ModelDescriptor {
    route_wrappers::route_edit_2511().compute_descriptor()
}

pub fn edit_2511_lightning_descriptor() -> ModelDescriptor {
    route_wrappers::route_edit_2511_lightning().compute_descriptor()
}

pub fn compile_edit_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    compile_edit_render_plan_for(edit_descriptor(), false, spec, req)
}

pub(crate) fn compile_edit_render_plan_for(
    desc: ModelDescriptor,
    lightning: bool,
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    let route_id = desc.id;
    if matches!(spec.weights, WeightsSource::File(_)) {
        return Err(gen_core::Error::Msg(format!(
            "{route_id} expects a snapshot directory"
        )));
    }
    desc.capabilities.validate_request(route_id, req)?;
    if req.prompt.is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{route_id}: prompt must not be empty"
        )));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "{route_id}: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    let has_ref = req.conditioning.iter().any(|c| {
        matches!(
            c,
            gen_core::Conditioning::Reference { .. }
                | gen_core::Conditioning::MultiReference { .. }
        )
    });
    if !has_ref {
        return Err(gen_core::Error::Msg(format!(
            "{route_id} requires a Reference or MultiReference conditioning image"
        )));
    }
    let steps = req.steps.map(|s| s as usize).unwrap_or_else(|| {
        if lightning {
            4
        } else {
            resolve_steps(None)
        }
    });
    let native = pipeline::qwen_sigmas(steps, req.width, req.height);
    let mu = pipeline::qwen_mu(req.width, req.height);
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        mu,
        steps,
        &native,
    )?;
    let executed_steps = sigmas.len().saturating_sub(1);
    let solver = gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
    let default_guidance = if lightning { 1.0 } else { DEFAULT_GUIDANCE };
    let guidance = req.true_cfg.or(req.guidance).unwrap_or(default_guidance);
    let pass = gen_core::render::PackedImagePass {
        pixel_stride: SIZE_MULTIPLE,
        token_width: 64,
        sampler: solver.name(),
        guidance,
        sigmas,
        executed_steps,
        capture_sigma: 0.0,
    };
    gen_core::RenderPlan::packed_image_trajectory(&desc, req, pass)
        .map(|plan| Some(plan.bind_load(spec)))
}

pub const EDIT_RENDER_PLAN_REGISTRATION: gen_core::RenderPlanRegistration =
    gen_core::RenderPlanRegistration {
        provider_id: "qwen_image_edit",
        compile: compile_edit_render_plan,
    };

pub const EDIT_FEATURE_ROUTE_REGISTRATION: gen_core::FeatureRouteRegistration =
    gen_core::FeatureRouteRegistration {
        route_id: "qwen_image_edit",
        parent_provider_id: Some(MODEL_ID),
        descriptor: edit_descriptor,
        render_plan: Some(EDIT_RENDER_PLAN_REGISTRATION),
    };

pub(crate) fn route_control() -> gen_core::RouteRecord {
    let mut route = route_base();
    route.route_id = "qwen_image_control";
    route.structure.conditioning.kinds = vec![gen_core::ConditioningKind::Control];
    route.structure.conditioning.control_kinds = Some(gen_core::AcceptedControlKinds::Only(vec![
        gen_core::ControlKind::Pose,
        gen_core::ControlKind::Canny,
        gen_core::ControlKind::Depth,
    ]));
    route.structure.conditioning.pass0_requirement =
        gen_core::Pass0ConditioningRequirement::RequiresControl;
    route.structure.conditioning.modules = vec!["qwen_fun_controlnet_union"];
    route.structure.conditioning.module_specs =
        vec![crate::transformer::QwenTransformer::controlnet_module_spec()];
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("qwen_image_mmdit").with_pag(pag_capability()),
    );
    route.structure.weight_plan.requires_control_overlay = true;
    route.structure.weight_plan.plan = Some(crate::weight_plan::qwen_image_control_weight_plan());
    route.structure.memory_contract = None;
    route.bindings =
        gen_core::RouteBindings::generator(control_descriptor, route_wrappers::load_control)
            .with_feature_route(Some(MODEL_ID), control_descriptor)
            .with_render_plan(compile_control_render_plan);
    route
}

pub fn control_descriptor() -> ModelDescriptor {
    route_control().compute_descriptor()
}

pub fn compile_control_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    if matches!(spec.weights, WeightsSource::File(_)) || spec.control.is_none() {
        return Err(gen_core::Error::Msg(
            "qwen_image_control requires a base snapshot directory and spec.control".into(),
        ));
    }
    let desc = control_descriptor();
    desc.capabilities.validate_request(desc.id, req)?;
    if req.prompt.is_empty() {
        return Err(gen_core::Error::Msg(
            "qwen_image_control: prompt must not be empty".into(),
        ));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "qwen_image_control: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    let has_control = req
        .conditioning
        .iter()
        .any(|c| matches!(c, gen_core::Conditioning::Control { .. }));
    if !has_control {
        return Err(gen_core::Error::Msg(
            "qwen_image_control requires a Control conditioning image".into(),
        ));
    }
    let steps = resolve_steps(req.steps);
    let native = pipeline::qwen_sigmas(steps, req.width, req.height);
    let mu = pipeline::qwen_mu(req.width, req.height);
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        mu,
        steps,
        &native,
    )?;
    let executed_steps = sigmas.len().saturating_sub(1);
    let solver = gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
    let guidance = req.true_cfg.or(req.guidance).unwrap_or(DEFAULT_GUIDANCE);
    let pass = gen_core::render::PackedImagePass {
        pixel_stride: SIZE_MULTIPLE,
        token_width: 64,
        sampler: solver.name(),
        guidance,
        sigmas,
        executed_steps,
        capture_sigma: 0.0,
    };
    gen_core::RenderPlan::packed_image_trajectory(&desc, req, pass)
        .map(|plan| Some(plan.bind_load(spec)))
}

pub const CONTROL_RENDER_PLAN_REGISTRATION: gen_core::RenderPlanRegistration =
    gen_core::RenderPlanRegistration {
        provider_id: "qwen_image_control",
        compile: compile_control_render_plan,
    };

pub const CONTROL_FEATURE_ROUTE_REGISTRATION: gen_core::FeatureRouteRegistration =
    gen_core::FeatureRouteRegistration {
        route_id: "qwen_image_control",
        parent_provider_id: Some(MODEL_ID),
        descriptor: control_descriptor,
        render_plan: Some(CONTROL_RENDER_PLAN_REGISTRATION),
    };

/// Resolve the sampling step count for a base txt2img render: honor a caller-supplied `steps`,
/// otherwise fall back to [`DEFAULT_STEPS`]. The base Qwen-Image is a non-distilled 20B flow-match
/// model, so the default is a production count (sc-9046 / F-076) — the few-step distilled/Lightning
/// count lives only on the gated Edit path.
fn resolve_steps(requested: Option<u32>) -> usize {
    requested
        .map(|s| s as usize)
        .unwrap_or(DEFAULT_STEPS as usize)
}

/// Shared PAG capability advertised by Qwen-Image 1.0 / Edit 2511 / Control (60 blocks,
/// default block `[30]`).
pub fn pag_capability() -> gen_core::PagCapability {
    gen_core::PagCapability {
        num_blocks: 60,
        block_domain: std::borrow::Cow::Borrowed("blocks"),
        default_layers: vec![30],
        default_start: 0.0,
        default_stop: 1.0,
        recommended_scale: 1.5,
        max_scale: gen_core::DEFAULT_PAG_MAX_SCALE,
    }
}

/// Primary typed route declaration for Candle Qwen-Image (`REG-1`, `AP5`).
pub(crate) fn route_base() -> gen_core::RouteRecord {
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings = gen_core::RouteBindings::generator(descriptor, load)
        .with_render_plan(compile_render_plan)
        .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
        .with_memory_runtime_facts(memory_strategy::runtime_facts)
        .with_memory_load_validation(memory_strategy::validate_load);
    #[cfg(feature = "cuda")]
    {
        bindings = bindings
            .with_memory_registration(QWEN_IMAGE_MEMORY_REGISTRATION)
            .with_memory_behavior_registration(QWEN_IMAGE_MEMORY_BEHAVIOR)
            .with_memory_execution_registration(QWEN_IMAGE_MEMORY_EXECUTION);
    }

    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "qwen-image",
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("qwen2_5_vl", None)],
                encoder_contract: Some(ENCODER_CONTRACT),
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                modules: vec![],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: candle_gen::curated_sampler_names(),
                schedulers: candle_gen::menu_with_aliases(
                    candle_gen::curated_scheduler_names(),
                    &["flow_match_euler"],
                ),
                guidance_methods: vec![],
                supports_guidance: true,
                supports_true_cfg: true,
                supports_cfg_interval: false,
                requires_sigma_shift: true,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("qwen_image_mmdit")
                    .with_low_res_start()
                    .with_pag(pag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("qwen_vae"),
                output_latent_space: Some(&candle_gen::gen_core::QWEN_KREA_Z16_LATENT_SPACE),
                tiling_law: Some(&candle_gen::gen_core::QWEN_IMAGE_TILING_LAW),
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: Some(64),
                supports_diffusion_decoder: false,
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface {
                components: vec!["pid_decoder"],
                max_temporal_upsample_rounds: 0,
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::ForwardResidual,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "qwen-image-candle",
                "transformer",
                gen_core::adapter_routing::families::qwen_image_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen2_5_vl"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["qwen_image_mmdit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["qwen_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::DirectoryOrFile,
                supported_quants: &[] as &[Quant],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::qwen_image_weight_plan()),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            memory_contract: Some(memory_strategy::memory_contract_spec()),
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 256,
            max_size: 2048,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 8,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(DEFAULT_STEPS),
            guidance: Some(DEFAULT_GUIDANCE),
            sampler: Some("euler"),
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings,
    }
}

pub(crate) fn route_for_id(provider_id: &str) -> gen_core::Result<gen_core::RouteRecord> {
    match provider_id {
        MODEL_ID => Ok(route_base()),
        "qwen_image_edit" => Ok(route_edit()),
        _ => Err(gen_core::Error::Unsupported(format!(
            "unknown Qwen-Image memory provider {provider_id}"
        ))),
    }
}

/// Qwen-Image txt2img descriptor — computed from `route_base`.
pub fn descriptor() -> ModelDescriptor {
    route_base().compute_descriptor()
}

fn generator_from_pipeline(
    pipe: Pipeline,
    loaded_quant: Option<Quant>,
    memory_strategy: Option<gen_core::MemoryProviderContract>,
    file_pin_spec: &LoadSpec,
) -> gen_core::Result<Box<dyn Generator>> {
    let resident_pipe = pipe.clone();
    let resident_file_spec = file_pin_spec.clone();
    let text_pipe = pipe.clone();
    let heavy_pipe = pipe.clone();
    let heavy_file_spec = file_pin_spec.clone();
    let stream_cancel = Arc::new(Mutex::new(gen_core::CancelFlag::default()));
    let heavy_cancel = stream_cancel.clone();
    let residency = QwenResidency::request_scoped_with_resident(
        move |_| {
            let comps = resident_file_spec
                .read_files_unchanged(resident_file_spec.file_source_paths(), || {
                    resident_pipe.load_components()
                })?;
            Ok((
                TextPhase::Resident(comps.clone()),
                HeavyPhase::Resident(comps),
            ))
        },
        move |_| Ok(TextPhase::Sequential(Box::new(text_pipe.load_te_seq()?))),
        move |use_pid, stream_transformer_blocks| {
            Ok(HeavyPhase::Sequential(Box::new(
                heavy_file_spec.read_files_unchanged(
                    heavy_file_spec.file_source_paths(),
                    || {
                        heavy_pipe.load_heavy_seq_with_memory(
                            use_pid,
                            stream_transformer_blocks,
                            &candle_gen::lock_recover(&heavy_cancel),
                        )
                    },
                )?,
            )))
        },
    );
    Ok(Box::new(QwenImageGenerator {
        descriptor: descriptor(),
        pipe,
        residency,
        lifecycle: Mutex::new(()),
        stream_cancel,
        loaded_quant,
        memory_strategy,
        loaded_spec: file_pin_spec.clone(),
    }))
}

/// Construct a lazy candle Qwen-Image generator. `spec.weights` must be a [`WeightsSource::Dir`]
/// pointing at a `Qwen/Qwen-Image` diffusers snapshot (`text_encoder/`, `transformer/`, `vae/`,
/// `tokenizer/`), or a [`WeightsSource::File`] ComfyUI DiT with the snapshot supplied under
/// [`BASE_SNAPSHOT_COMPONENT`]. Adapters use the same dense/packed installer as the Qwen Edit
/// provider (sc-18477); quantization / control overlays are still rejected (not wired).
pub(crate) fn validate_load_spec(spec: &LoadSpec) -> gen_core::Result<()> {
    spec.validate_prepared_file_pins()?;
    let _ = gen_core::require_base_snapshot(spec, MODEL_ID)?;
    if matches!(spec.weights, WeightsSource::Dir(_)) {
        gen_core::reject_unknown_components(spec, &[], MODEL_ID)?;
    }
    if spec.quantize.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle qwen_image does not support on-the-fly Q4/Q8 quantization yet".into(),
        ));
    }
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle qwen_image does not support control / Edit yet (txt2img only)".into(),
        ));
    }
    if spec.identity.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle qwen_image does not support identity weights".into(),
        ));
    }
    let root = gen_core::require_base_snapshot(spec, MODEL_ID)?;
    let selected = ENCODER_CONTRACT.source_for_load(spec, root)?;
    selected.load_time_quant_bits(None, MODEL_ID)?;
    let _ = memory_strategy::snapshot_quant_tier(spec, MODEL_ID)?;
    if matches!(spec.weights, WeightsSource::File(_)) {
        gen_core::reject_unknown_components(
            spec,
            &[BASE_SNAPSHOT_COMPONENT, COMFYUI_VAE_COMPONENT],
            MODEL_ID,
        )?;
        match spec.components.get(COMFYUI_VAE_COMPONENT) {
            Some(WeightsSource::File(_)) | None => {}
            Some(WeightsSource::Dir(path)) => {
                return Err(gen_core::Error::Msg(format!(
                    "{MODEL_ID}: component '{COMFYUI_VAE_COMPONENT}' must be a file, not {}",
                    path.display()
                )))
            }
        }
    }
    Ok(())
}

pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    validate_load_spec(spec)?;
    let root = gen_core::require_base_snapshot(spec, MODEL_ID)?.to_path_buf();
    let text_encoder_source = ENCODER_CONTRACT.source_for_load(spec, &root)?;
    text_encoder_source.load_time_quant_bits(None, MODEL_ID)?;
    let loaded_quant = memory_strategy::snapshot_quant_tier(spec, MODEL_ID)?;
    let device = candle_gen::default_device()?;
    let pipe = match &spec.weights {
        WeightsSource::Dir(_) => Pipeline::load(
            &root,
            text_encoder_source,
            &device,
            spec.pid.clone(),
            spec.adapters.clone(),
        ),
        WeightsSource::File(_) => {
            let dit = spec
                .weights_file_pin()?
                .expect("File weights must resolve to a pin");
            let vae = spec
                .components
                .get(COMFYUI_VAE_COMPONENT)
                .map(|source| match source {
                    WeightsSource::File(path) => spec.file_pin_for(path).map(Some),
                    WeightsSource::Dir(_) => Ok(None),
                })
                .transpose()?
                .flatten();
            Pipeline::load_comfyui(
                &root,
                &device,
                dit,
                vae,
                text_encoder_source,
                spec.pid.clone(),
                spec.adapters.clone(),
            )?
        }
    };
    #[cfg(any(feature = "cuda", test))]
    let memory_strategy = Some(memory_strategy::provider_contract(MODEL_ID, spec)?);
    #[cfg(not(any(feature = "cuda", test)))]
    let memory_strategy = None;
    generator_from_pipeline(pipe, loaded_quant, memory_strategy, spec)
}

/// Construct a lazy candle Qwen-Image generator that reads its **DiT** (and optionally its **VAE**) in
/// place from existing ComfyUI single-files (epic 10451 Phase 2b, sc-10670 / sc-10830) — no copy, no
/// re-download. `transformer_file` is the user's ComfyUI Qwen-Image DiT
/// (`diffusion_models/qwen_image_*_fp8_e4m3fn.safetensors`, keyed `model.diffusion_model.*`, plain
/// fp8); its keys are prefix-stripped and its weights upcast to bf16 in memory (`comfyui`) at
/// component build.
///
/// `vae_file`, when `Some`, is the tree's `vae/qwen_image_vae.safetensors` (native WAN-VAE keys,
/// remapped to the diffusers schema by [`candle_gen::comfyui_vae::wan_vae_var_builder`]); when `None` the VAE
/// comes from `snapshot_dir`'s `vae/`. `snapshot_dir` is a resident Qwen-Image diffusers snapshot
/// supplying the Qwen2.5-VL text encoder (still snapshot-sourced — it is scaled-fp8, sc-10671) and the
/// tokenizer (and the VAE when `vae_file` is `None`). txt2img only; adapters apply to the remapped
/// MMDiT, while control and PiD remain unavailable on this bespoke source path.
pub fn load_from_comfyui_dit(
    transformer_file: impl Into<PathBuf>,
    snapshot_dir: impl Into<PathBuf>,
    vae_file: Option<PathBuf>,
    adapters: Vec<gen_core::AdapterSpec>,
) -> gen_core::Result<Box<dyn Generator>> {
    let mut spec = LoadSpec::new(WeightsSource::File(transformer_file.into()))
        .with_component(
            BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(snapshot_dir.into()),
        )
        .with_adapters(adapters);
    if let Some(vae_file) = vae_file {
        spec = spec.with_component(COMFYUI_VAE_COMPONENT, WeightsSource::File(vae_file));
    }
    spec.prepare_file_sources()?;
    load(&spec)
}

/// Add the Candle Qwen-Image routes to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(route_base())
        .register_route(route_edit())
        .register_route(route_wrappers::route_edit_2509())
        .register_route(route_wrappers::route_edit_2511())
        .register_route(route_wrappers::route_edit_2511_lightning())
        .register_route(route_control())
        .register_checkpoint_adapter(gen_core::CheckpointAdapterRegistration {
            backend_bindings: &[gen_core::CheckpointBackendBindingRegistration {
                backend: gen_core::CheckpointBackend::Candle,
                source: gen_core::ImportedModelSource::ComfyUiTree,
                operation: gen_core::ImportedModelOperation::Generate,
                provider_id: MODEL_ID,
                required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
                inherit_adapters: true,
            }],
            ..gen_core::QWEN_IMAGE_CHECKPOINT_ADAPTER
        })
}

/// Register memory-strategy and lifecycle-behavior callbacks on non-CUDA builds.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(QWEN_IMAGE_MEMORY_REGISTRATION)
        .register_memory_behavior(QWEN_IMAGE_MEMORY_BEHAVIOR)
        .register_memory_execution(QWEN_IMAGE_MEMORY_EXECUTION)
        .register_memory_strategy(QWEN_EDIT_MEMORY_REGISTRATION)
        .register_memory_behavior(QWEN_EDIT_MEMORY_BEHAVIOR)
        .register_memory_execution(QWEN_EDIT_MEMORY_EXECUTION)
}

fn registered_qwen_image_memory_contract(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    memory_strategy::provider_contract(MODEL_ID, spec)
}

fn registered_qwen_edit_memory_contract(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    memory_strategy::provider_contract("qwen_image_edit", spec)
}

const QWEN_IMAGE_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID,
    contract: registered_qwen_image_memory_contract,
    safety_check: memory_strategy::registered_safety_check,
};

const QWEN_IMAGE_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: memory_strategy::registered_valid_fixture,
        begin_request: |spec, contract, context| {
            memory_strategy::registered_begin_request(MODEL_ID, spec, contract, context)
        },
    };

const QWEN_IMAGE_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            memory_strategy::registered_prepare_execution(MODEL_ID, spec, contract, context)
        },
    };

const QWEN_EDIT_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: "qwen_image_edit",
    contract: registered_qwen_edit_memory_contract,
    safety_check: memory_strategy::registered_safety_check,
};

const QWEN_EDIT_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: "qwen_image_edit",
        valid_fixtures: memory_strategy::registered_valid_fixture,
        begin_request: |spec, contract, context| {
            memory_strategy::registered_begin_request("qwen_image_edit", spec, contract, context)
        },
    };

const QWEN_EDIT_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: "qwen_image_edit",
        valid_fixtures: memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            memory_strategy::registered_prepare_execution(
                "qwen_image_edit",
                spec,
                contract,
                context,
            )
        },
    };

/// Build the complete explicit Candle Qwen-Image provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod explicit_registry_tests {
    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = super::provider_registry().unwrap();
        let explicit: Vec<String> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();

        assert_eq!(
            explicit,
            [
                "qwen_image",
                "qwen_image_edit",
                "qwen_image_edit_2509",
                "qwen_image_edit_2511",
                "qwen_image_edit_2511_lightning",
                "qwen_image_control",
            ]
        );
        for id in [
            "qwen_image",
            "qwen_image_edit",
            "qwen_image_edit_2509",
            "qwen_image_edit_2511",
            "qwen_image_edit_2511_lightning",
            "qwen_image_control",
        ] {
            assert_eq!(
                registry.provider_encoder_contract(id),
                Some(super::ENCODER_CONTRACT),
                "{id} must resolve through the provider-owned contract surface"
            );
        }
        assert_eq!(
            registry.provider_encoder_contract("qwen_image_unknown"),
            None
        );
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use candle_gen::gen_core::ConditioningKind;

    fn write_valid_text_encoder(root: &Path) {
        gen_core_testkit::write_encoder_contract_fixture(
            &root.join("text_encoder"),
            ENCODER_CONTRACT,
        )
        .unwrap();
    }

    fn valid_directory_spec(root: &Path) -> LoadSpec {
        write_valid_text_encoder(root);
        LoadSpec::new(WeightsSource::Dir(root.to_path_buf()))
    }

    #[test]
    fn qwen_authored_attention_bias_must_match_the_biasful_runtime() {
        let tmp = tempfile::tempdir().unwrap();
        let encoder = tmp.path().join("encoder");
        gen_core_testkit::write_encoder_contract_fixture(&encoder, ENCODER_CONTRACT).unwrap();
        ENCODER_CONTRACT
            .validate_source(&WeightsSource::Dir(encoder.clone()))
            .expect("omission must select the biasful runtime behavior");
        let config_path = encoder.join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        config["attention_bias"] = serde_json::json!(false);
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let error = ENCODER_CONTRACT
            .validate_source(&WeightsSource::Dir(encoder))
            .unwrap_err()
            .to_string();
        assert!(error.contains("attention_bias"), "{error}");
        assert!(error.contains("expected true"), "{error}");
    }

    #[test]
    fn comfyui_dit_entrypoint_postchecks_after_provider_payload_consumption() {
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};

        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("qwen-comfyui.safetensors");
        let replacement = tmp.path().join("qwen-comfyui.replacement.safetensors");
        for (path, value) in [(&source, 0.25_f32), (&replacement, -0.25_f32)] {
            candle_gen::candle_core::safetensors::save(
                &HashMap::from([(
                    "model.diffusion_model.img_in.weight".to_owned(),
                    Tensor::from_vec(vec![value; 64], (8, 8), &Device::Cpu).unwrap(),
                )]),
                path,
            )
            .unwrap();
        }
        let source_pin = gen_core::PinnedWeightsFile::pin(&source).unwrap();
        let pipeline = Pipeline::load_comfyui(
            tmp.path(),
            &Device::Cpu,
            source_pin,
            None,
            WeightsSource::Dir(tmp.path().join("text_encoder")),
            None,
            Vec::new(),
        )
        .unwrap();

        let payload_consumed = Arc::new(AtomicBool::new(false));
        let first_consumed = Arc::new(Barrier::new(2));
        let replacement_done = Arc::new(Barrier::new(2));
        let writer_first = Arc::clone(&first_consumed);
        let writer_done = Arc::clone(&replacement_done);
        let writer_source = source.clone();
        let writer = std::thread::spawn(move || {
            writer_first.wait();
            // A replacing rename, on every platform. The loader is holding `source` mmapped, and
            // Windows refuses to truncate or write a file with an open mapped section
            // (ERROR_USER_MAPPED_FILE, 1224), so the read+write swap this used off-Unix could only
            // ever fail here. Rename can do it, with the same meaning on both: the mapping keeps
            // consuming the original object while the pinned path comes to name a new one. The
            // fingerprint still catches it on Windows via the file id and change time, which differ
            // even when the two files share a size and mtime.
            let swapped = std::fs::rename(replacement, writer_source);
            // Release the loader whatever the swap did. A writer that returns — or panics — ahead
            // of this barrier strands the load hook on it and hangs the whole test binary; the
            // outcome is asserted on `join` instead, so a failed swap reads as a red test.
            writer_done.wait();
            swapped
        });

        let hook_consumed = Arc::clone(&payload_consumed);
        let hook_first = Arc::clone(&first_consumed);
        let hook_done = Arc::clone(&replacement_done);
        COMFYUI_DIT_LOAD_TEST_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move |tensors| {
                let first = tensors
                    .get_unchecked("img_in.weight")?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert!(first.iter().all(|value| *value == 0.25));
                hook_consumed.store(true, Ordering::SeqCst);
                hook_first.wait();
                hook_done.wait();
                Ok(())
            }));
        });

        let result = pipeline.load_transformer_seq();
        COMFYUI_DIT_LOAD_TEST_HOOK.with(|slot| *slot.borrow_mut() = None);
        writer
            .join()
            .unwrap()
            .expect("replace the pinned source mid-load");

        assert!(payload_consumed.load(Ordering::SeqCst));
        let error = result
            .err()
            .expect("mid-load replacement must invalidate the production Qwen File entrypoint");
        assert!(
            matches!(
                error,
                CandleError::Unsupported(ref reason)
                    if reason.starts_with("artifact seal mismatch after load: ")
            ),
            "unexpected: {error:?}"
        );
    }

    struct DecodeSpy {
        output: Tensor,
        calls: Cell<usize>,
    }

    impl DecodeSpy {
        fn new(output: Tensor) -> Self {
            Self {
                output,
                calls: Cell::new(0),
            }
        }
    }

    impl LatentDecoder for DecodeSpy {
        fn input_latent_space(&self) -> Option<&gen_core::LatentSpace> {
            Some(&gen_core::QWEN_KREA_Z16_LATENT_SPACE)
        }

        fn decode(&self, _latents: &Tensor) -> CResult<Tensor> {
            self.calls.set(self.calls.get() + 1);
            Ok(self.output.clone())
        }
    }

    fn legacy_decode(decoder: &dyn LatentDecoder, latents: &Tensor) -> Image {
        control_common::to_image(&decoder.decode(latents).unwrap()).unwrap()
    }

    /// SC-18309 N1: execute Qwen's real final-latent route and compare it byte-for-byte with the old
    /// native/PiD match arms. Asymmetric RGB values catch channel-order drift; the override returns a
    /// different output geometry so dispatch and dynamic-size handling cannot pass accidentally.
    #[test]
    fn final_decode_keeps_default_and_override_bytes_exact() {
        let device = Device::Cpu;
        let latents = Tensor::zeros((1, 16, 2, 3), DType::F32, &device).unwrap();
        let native_output = Tensor::from_vec(
            vec![
                -1.0f32, -0.5, 0.0, 0.5, 1.0, 0.25, 1.0, 0.5, 0.0, -0.5, -1.0, -0.25, -0.75, -0.25,
                0.25, 0.75, -1.0, 1.0,
            ],
            (1, 3, 2, 3),
            &device,
        )
        .unwrap();
        let legacy = DecodeSpy::new(native_output.clone());
        let expected = legacy_decode(&legacy, &latents);
        let native = DecodeSpy::new(native_output);
        let cancel = gen_core::CancelFlag::default();
        let decoded = decode_final_latents(
            &native,
            None,
            &latents,
            gen_core::GenerationMemory::default(),
            &cancel,
        )
        .unwrap();
        assert_eq!(control_common::to_image(&decoded).unwrap(), expected);
        assert_eq!(native.calls.get(), 1);

        let native = DecodeSpy::new(Tensor::zeros((1, 3, 2, 3), DType::F32, &device).unwrap());
        let pid_output = Tensor::ones((1, 3, 4, 5), DType::F32, &device).unwrap();
        let legacy_pid = DecodeSpy::new(pid_output.clone());
        let expected_pid = legacy_decode(&legacy_pid, &latents);
        let pid = DecodeSpy::new(pid_output);
        let memory = gen_core::GenerationMemory {
            tile_vae_decode: true,
            decode_tile_edge: Some(16),
            decode_overlap: Some(4),
            ..Default::default()
        };
        let decoded = decode_final_latents(&native, Some(&pid), &latents, memory, &cancel).unwrap();
        assert_eq!(control_common::to_image(&decoded).unwrap(), expected_pid);
        assert_eq!(native.calls.get(), 0);
        assert_eq!(pid.calls.get(), 1);
    }

    /// F-177 (sc-12089): the PiD student is loaded only when the request will actually decode through it,
    /// so a `Sequential` generate that never asked for PiD does not pay for it — per generate, resident
    /// through the whole denoise, inside the peak the path exists to bound.
    ///
    /// `load_components` passes `use_pid = true` unconditionally and that is correct, not an oversight:
    /// it builds one cached set BEFORE any request exists, so the overlay has to be there for whichever
    /// later request wants it. GPU- and weights-free (`Pipeline::load` does no I/O).
    #[test]
    fn pid_loads_only_when_the_request_uses_it() {
        let spec = PidWeights {
            checkpoint: WeightsSource::File("/pid.safetensors".into()),
            gemma: WeightsSource::Dir("/gemma".into()),
        };
        let root = Path::new("/nonexistent");
        let with = Pipeline::load(
            root,
            WeightsSource::Dir(root.join("text_encoder")),
            &Device::Cpu,
            Some(spec),
            Vec::new(),
        );
        let without = Pipeline::load(
            root,
            WeightsSource::Dir(root.join("text_encoder")),
            &Device::Cpu,
            None,
            Vec::new(),
        );

        // Opted in at load AND wanted by this request → load it.
        assert!(with.pid_to_load(true).is_some());
        // Opted in at load but NOT wanted by this request → skip it. This is the F-177 arm: before the
        // fix the sequential path loaded the engine and `resolve_pid_decoder` then returned `None` for it,
        // so not a byte was ever read.
        assert!(with.pid_to_load(false).is_none());
        // Never opted in → nothing to load, whatever the request asked for. (`use_pid` with no `pid` spec
        // is `resolve_pid_decoder`'s error to report, not a reason to load anything here.)
        assert!(without.pid_to_load(true).is_none());
        assert!(without.pid_to_load(false).is_none());
    }

    /// sc-11187 / F-085: the CFG negative must never reach `tokenize("")`. An absent, empty, or
    /// whitespace-only negative — including the `Some("")` a cleared UI field serializes to, which used
    /// to slip past `unwrap_or` — resolves to the non-empty [`NEGATIVE_FALLBACK`], so the chat template
    /// runs and `prompt_embeds`' `narrow(1, 34, s - 34)` never underflows. A real negative passes through.
    #[test]
    fn resolve_negative_guards_empty_to_fallback() {
        // The fallback must be a non-empty string, or `tokenize` would short-circuit to (1, 0) again.
        assert!(!NEGATIVE_FALLBACK.is_empty());
        assert_eq!(Pipeline::resolve_negative(None), NEGATIVE_FALLBACK);
        assert_eq!(Pipeline::resolve_negative(Some("")), NEGATIVE_FALLBACK);
        assert_eq!(Pipeline::resolve_negative(Some("   ")), NEGATIVE_FALLBACK);
        assert_eq!(Pipeline::resolve_negative(Some("\t\n")), NEGATIVE_FALLBACK);
        assert_eq!(
            Pipeline::resolve_negative(Some("blurry, low quality")),
            "blurry, low quality"
        );
    }

    #[test]
    fn registers_and_resolves_as_candle() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .expect("qwen_image is registered");
        assert_eq!(g.descriptor().id, MODEL_ID);
        assert_eq!(g.descriptor().family, "qwen-image");
        assert_eq!(g.descriptor().backend, "candle");
    }

    #[test]
    fn staged_comfyui_loaders_preserve_both_selected_single_files() {
        let dir = tempfile::tempdir().expect("temp dir");
        let dit = dir.path().join("qwen-comfyui-dit.safetensors");
        let vae = dir.path().join("qwen-comfyui-vae.safetensors");
        std::fs::write(&dit, b"not safetensors").expect("write dit fixture");
        std::fs::write(&vae, b"not safetensors").expect("write vae fixture");
        let pipe = Pipeline::load_comfyui(
            Path::new("/missing-snapshot"),
            &Device::Cpu,
            gen_core::PinnedWeightsFile::pin(&dit).unwrap(),
            Some(gen_core::PinnedWeightsFile::pin(&vae).unwrap()),
            WeightsSource::Dir(Path::new("/missing-snapshot/text_encoder").to_path_buf()),
            None,
            Vec::new(),
        )
        .expect("pin selected files");
        let dit_error = pipe
            .load_transformer_seq()
            .err()
            .expect("the selected DiT fixture path is deliberately absent")
            .to_string();
        assert!(
            dit_error.contains(&dit.display().to_string()),
            "request staging must read the selected ComfyUI DiT, got: {dit_error}"
        );
        let vae_error = pipe
            .load_vae_seq()
            .err()
            .expect("the selected VAE fixture path is deliberately absent")
            .to_string();
        assert!(
            vae_error.contains(&vae.display().to_string()),
            "request staging must read the selected ComfyUI VAE, got: {vae_error}"
        );
    }

    #[test]
    fn prepared_comfyui_vae_replacement_fails_before_provider_load() {
        let dir = tempfile::tempdir().expect("temp dir");
        let dit = dir.path().join("qwen-dit.safetensors");
        let vae = dir.path().join("qwen-vae.safetensors");
        std::fs::write(&dit, b"prepared dit").unwrap();
        std::fs::write(&vae, b"prepared vae").unwrap();
        let mut spec = LoadSpec::new(WeightsSource::File(dit))
            .with_component(
                BASE_SNAPSHOT_COMPONENT,
                WeightsSource::Dir(dir.path().join("snapshot")),
            )
            .with_component(COMFYUI_VAE_COMPONENT, WeightsSource::File(vae.clone()));
        spec.prepare_file_sources().unwrap();

        std::fs::write(&vae, b"replacement vae bytes").unwrap();
        let error =
            validate_load_spec(&spec).expect_err("provider must reject a changed prepared VAE");
        assert!(
            matches!(
                error,
                gen_core::Error::Unsupported(ref reason)
                    if reason.starts_with("artifact seal mismatch after load: ")
            ),
            "got: {error:?}"
        );
    }

    /// Sequential-residency GPU validation (epic 10765 Phase 1c, sc-10867). ONE probed generation whose
    /// mode is the request's `GenerationMemory::stage_residency`; prints the device peak VRAM and writes
    /// the raw RGB pixels to `QWEN_OUT`. Run it TWICE in SEPARATE processes (resident vs sequential) and
    /// compare: the pixel files must be byte-identical (parity) and the sequential peak materially lower
    /// (the ~8 GB Qwen2.5-VL encoder dropped before the DiT loads). Two processes are REQUIRED — candle's
    /// cudarc caching allocator never returns pages to the driver, so a second in-process run would reuse
    /// the first run's pool and read the same peak. Ignored by default; needs a real-file (hardlink-
    /// staged, not raw-HF-symlink) Qwen-Image snapshot in `QWEN_IMAGE_SNAPSHOT` + a CUDA device.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs QWEN_IMAGE_SNAPSHOT (a real-file Qwen-Image snapshot dir w/ tokenizer.json) + a CUDA GPU"]
    fn qwen_image_probed_generate_for_offload_ab() {
        let dir = std::env::var("QWEN_IMAGE_SNAPSHOT")
            .expect("set QWEN_IMAGE_SNAPSHOT to a real-file (hardlink-staged) Qwen-Image snapshot");
        let out = std::env::var("QWEN_OUT").expect("set QWEN_OUT to the pixel-dump path");
        let spec = LoadSpec::new(WeightsSource::Dir(dir.into()));
        let (registered_calibration, tier) =
            memory_strategy::evidence_identity_and_tier(MODEL_ID, &spec)
                .expect("resolve qwen_image executable evidence identity and tier");
        let stage_residency =
            std::env::var("QWEN_OFFLOAD_MODE").is_ok_and(|mode| mode == "request-staged");
        let req = GenerationRequest {
            prompt: "a rusty robot holding a lit candle, studio lighting".into(),
            width: 1024,
            height: 1024,
            steps: Some(8),
            seed: Some(42),
            count: 1,
            memory: Some(gen_core::GenerationMemory {
                stage_residency,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(
            candle_gen::testkit::reset_cuda_mempool_high_water(0),
            "reset CUDA live-allocation high-water"
        );
        let mut probe = candle_gen::testkit::VramProbe::start_rendered();
        let load_phase = probe.phase();
        let g = load(&spec).expect("load qwen_image");
        probe.end_load(load_phase);
        let observed_calibration = g
            .memory_strategy_contract()
            .and_then(|contract| contract.calibration.clone())
            .expect("loaded qwen_image executable contract calibration");
        assert_eq!(
            observed_calibration, registered_calibration,
            "loaded and registered qwen_image calibration identities diverged"
        );
        let evidence_load_shape = observed_calibration.load_shape;
        let generate_phase = probe.phase();
        let output = g.generate(&req, &mut |_| {}).expect("generate");
        probe.end_gen(generate_phase);
        let report = probe.report().assert_trustworthy(1.0);
        let live_peak_bytes = candle_gen::testkit::cuda_mempool_used_high_bytes(0)
            .expect("read CUDA live-allocation high-water");
        assert!(
            live_peak_bytes > 0,
            "CUDA live-allocation peak must be positive"
        );
        let img = match output {
            GenerationOutput::Images(mut v) => v.remove(0),
            other => panic!("expected images, got {other:?}"),
        };
        std::fs::write(&out, &img.pixels).expect("write pixels");
        let strategy = if stage_residency {
            gen_core::MemoryStrategy::StagedResidency
        } else {
            gen_core::MemoryStrategy::Resident
        };
        eprintln!(
            "{}",
            candle_gen::testkit::memory_evidence_v1_line(
                candle_gen::testkit::MemoryEvidenceProbe {
                    resolved_route: MODEL_ID,
                    declared_calibration: candle_gen::testkit::expected_memory_calibration(
                        evidence_load_shape,
                    ),
                    observed_calibration,
                    tier,
                    load_shape: evidence_load_shape,
                    mode: gen_core::MemoryMode::TextToImage,
                    overlay: None,
                    geometry: gen_core::MemoryGeometry {
                        width: req.width,
                        height: req.height,
                        batch: req.count,
                        frames: 1,
                        reference_count: 0,
                    },
                    strategy,
                    engaged_composition: if stage_residency {
                        vec![
                            gen_core::MemoryStrategy::Resident,
                            gen_core::MemoryStrategy::StagedResidency,
                        ]
                    } else {
                        vec![gen_core::MemoryStrategy::Resident]
                    },
                    parameters: gen_core::MemoryStrategyParameters::default(),
                    observed_peak_bytes: live_peak_bytes,
                    harness_version: "candle-qwen-image-residency-v1",
                    output_bytes: &img.pixels,
                }
            )
        );
        eprintln!(
            "MEMORY_EVIDENCE_DIAGNOSTIC gpu={} {report} bytes={} {}x{} out={out}",
            candle_gen::testkit::probe_gpu(),
            img.pixels.len(),
            img.width,
            img.height
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED tests::qwen_image_probed_generate_for_offload_ab"
        );
    }

    /// `transformer_group_size` reads the packed `transformer/config.json`'s `quantization.group_size`
    /// (the `SceneWorks/qwen-image-mlx` tiers ship 64), defaults a `bits`-only block to the shared 64
    /// (never a silent dense read of u32 codes), and defaults a dense/absent config to 64. This is the
    /// group size threaded into `QwenTransformer::new_gs` for the packed-detect load (sc-9415).
    #[test]
    fn transformer_group_size_reads_quantization_block() {
        let tmp_guard = tempfile::tempdir().unwrap();
        let tmp = tmp_guard.path().to_path_buf();

        // The real qwen-image-mlx tier: bits 4, group 64.
        std::fs::write(
            tmp.join("config.json"),
            r#"{ "num_layers": 60, "quantization": { "bits": 4, "group_size": 64 } }"#,
        )
        .unwrap();
        assert_eq!(transformer_group_size(&tmp), 64);

        // A non-64 packed tier is honored end to end.
        std::fs::write(
            tmp.join("config.json"),
            r#"{ "quantization": { "bits": 4, "group_size": 32 } }"#,
        )
        .unwrap();
        assert_eq!(transformer_group_size(&tmp), 32);

        // `bits`-only (no group_size) ⇒ the shared default 64 (PackedConfig resolves it), NOT a dense
        // read of packed nibbles.
        std::fs::write(
            tmp.join("config.json"),
            r#"{ "quantization": { "bits": 8 } }"#,
        )
        .unwrap();
        assert_eq!(transformer_group_size(&tmp), 64);

        // A dense snapshot (no `quantization` block) ⇒ default 64 (inert on the dense path).
        std::fs::write(tmp.join("config.json"), r#"{ "num_layers": 60 }"#).unwrap();
        assert_eq!(transformer_group_size(&tmp), 64);

        // A genuinely-absent config ⇒ default 64.
        assert_eq!(
            transformer_group_size(&tmp.join("missing")),
            candle_gen::quant::MLX_GROUP_SIZE
        );
    }

    #[test]
    fn descriptor_surface() {
        let d = descriptor();
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_true_cfg);
        assert!(d.capabilities.supports_negative_prompt);
        assert!(d.capabilities.requires_sigma_shift);
        assert!(!d.capabilities.mac_only);
        assert!(d.capabilities.conditioning.is_empty());
        assert!(!d.capabilities.accepts(ConditioningKind::Reference));
        assert!(d.capabilities.supports_lora);
        // Unified curated sampler/scheduler menu (epic 7114 P4, sc-7123): the full curated sampler menu,
        // and the curated scheduler menu plus the legacy `flow_match_euler` alias (N3 fallback).
        assert_eq!(
            d.capabilities.samplers,
            candle_gen::curated_sampler_names(),
            "samplers expose the curated menu"
        );
        assert!(
            d.capabilities.schedulers.contains(&"flow_match_euler"),
            "schedulers keep the legacy alias"
        );
        for s in candle_gen::curated_scheduler_names() {
            assert!(
                d.capabilities.schedulers.contains(&s),
                "scheduler menu missing {s}"
            );
        }
    }

    #[test]
    fn validate_accepts_txt2img_and_rejects_unsupported() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();
        let ok = GenerationRequest {
            prompt: "a rusty robot holding a lit candle".into(),
            guidance: Some(4.0),
            negative_prompt: Some("blurry".into()),
            ..Default::default()
        };
        assert!(g.validate(&ok).is_ok());
        for bad in [
            GenerationRequest::default(),
            GenerationRequest {
                prompt: "x".into(),
                width: 1000,
                ..Default::default()
            },
            GenerationRequest {
                prompt: "x".into(),
                steps: Some(0),
                ..Default::default()
            },
        ] {
            assert!(g.validate(&bad).is_err(), "should reject: {bad:?}");
        }

        // sc-12612: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties every advertised Qwen-Image
        // bucket to. Pin the value and mutation-check that a size which is a multiple of 8 (a lower
        // divisor) but not SIZE_MULTIPLE (16) is still rejected with the stride error, and an
        // on-stride in-range size passes.
        assert_eq!(SIZE_MULTIPLE, 16);
        let off_stride = g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1000, // 125×8 — a multiple of 8 but not SIZE_MULTIPLE
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        assert!(
            off_stride.contains("multiples of 16"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1024, // 64×16 — on-stride
                ..Default::default()
            })
            .is_ok());
    }

    /// sc-9046 (F-076): the base txt2img path is a non-distilled 20B model, so an omitted `steps`
    /// must resolve to the production [`DEFAULT_STEPS`] (not the old 4-step distilled count), while an
    /// explicit caller-supplied count is always honored verbatim.
    #[test]
    fn resolve_steps_defaults_to_production_and_honors_explicit() {
        // Omitted → production default (currently 30), never the few-step distilled count.
        assert_eq!(resolve_steps(None), DEFAULT_STEPS as usize);
        assert!(
            resolve_steps(None) >= 20,
            "base default must be a production step count, not a distilled few-step count"
        );
        // Explicit values pass through untouched — including a legitimate low count if a caller
        // deliberately asks for it (e.g. a merged Lightning adapter, wired elsewhere).
        assert_eq!(resolve_steps(Some(4)), 4);
        assert_eq!(resolve_steps(Some(50)), 50);
        assert_eq!(resolve_steps(Some(1)), 1);
    }

    #[test]
    fn load_accepts_adapters_and_rejects_unwired_quant() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        // Adapters are a wired surface, so this spec must reach a generator; the load path now
        // admits the selected text encoder against `ENCODER_CONTRACT` first, so the accepted case
        // needs a real fixture root. The rejected case below still fails on the unwired quant
        // before any snapshot read, which is what that half of the test is for.
        let fixture = tempfile::tempdir().unwrap();
        let lora = valid_directory_spec(fixture.path()).with_adapters(vec![AdapterSpec::new(
            "/lora.safetensors".into(),
            1.0,
            AdapterKind::Lora,
        )]);
        assert!(load(&lora).is_ok());
        let quant = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_quant(Quant::Q8);
        assert!(matches!(
            load(&quant).err().expect("err"),
            gen_core::Error::Unsupported(_)
        ));
    }

    #[test]
    fn single_file_source_requires_the_base_snapshot_component() {
        use candle_gen::candle_core::safetensors;
        use std::collections::HashMap;

        let spec = LoadSpec::new(WeightsSource::File("/tmp/q.safetensors".into()));
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(err.contains(BASE_SNAPSHOT_COMPONENT), "got: {err}");

        let dir = tempfile::tempdir().expect("temp dir");
        let snapshot = dir.path().join("snapshot");
        write_valid_text_encoder(&snapshot);
        std::fs::create_dir_all(snapshot.join("vae")).unwrap();
        // The memory contract prices the VAE over the `decoder.` namespace `QwenVae::new` reads
        // and refuses a file with none, exactly as the constructor would.
        safetensors::save(
            &HashMap::from([(
                "decoder.fixture.weight".to_string(),
                Tensor::zeros((2,), DType::F32, &Device::Cpu).unwrap(),
            )]),
            snapshot.join("vae").join("model.safetensors"),
        )
        .unwrap();
        let dit = dir.path().join("qwen.safetensors");
        safetensors::save(
            &HashMap::from([(
                "model.diffusion_model.img_in.weight".to_string(),
                Tensor::zeros((2, 2), DType::F32, &Device::Cpu).unwrap(),
            )]),
            &dit,
        )
        .unwrap();
        let complete = LoadSpec::new(WeightsSource::File(dit))
            .with_component(BASE_SNAPSHOT_COMPONENT, WeightsSource::Dir(snapshot));
        assert!(
            load(&complete).is_ok(),
            "complete File spec reads headers but keeps tensor payloads lazy"
        );
    }

    /// sc-8647: a `Qwen/Qwen-Image-2512` snapshot is a structural drop-in for the original
    /// `Qwen/Qwen-Image` — same diffusers layout (`text_encoder/ transformer/ vae/ tokenizer/`),
    /// same 60-layer MMDiT, same Qwen2.5-VL text encoder, same Qwen2 BPE tokenizer (the worker's
    /// `DERIVED_TOKENIZER_OVERLAYS` materializes `tokenizer/tokenizer.json` for 2512 too). The
    /// candle loader keys nothing on the repo string — it loads the dir structurally — so a
    /// 2512-shaped snapshot is accepted exactly like the base. Pin that: a synthetic 2512 snapshot
    /// dir loads, and the per-release config used is byte-identical to the base config.
    #[test]
    fn loads_qwen_image_2512_shaped_snapshot() {
        // The 2512 base reuses the base config verbatim (sc-8271 parity); the candle loader uses
        // these for the DiT + text encoder regardless of which snapshot dir is supplied.
        assert_eq!(
            TransformerConfig::qwen_image_2512(),
            TransformerConfig::qwen_image(),
            "2512 MMDiT config must be a verbatim drop-in (same 60-layer dual-stream MMDiT)"
        );
        assert_eq!(
            TextEncoderConfig::qwen_image_2512(),
            TextEncoderConfig::qwen_image(),
            "2512 text-encoder config must be a verbatim drop-in (same Qwen2.5-VL + BPE tokenizer)"
        );

        // A 2512 snapshot ships the identical diffusers directory layout; the worker overlays a
        // built `tokenizer/tokenizer.json`. Build that shape and confirm the loader accepts it (no
        // repo-string gate rejects 2512) and that `Pipeline::load` resolves the tokenizer path that
        // `encode` reads.
        let tmp_guard = tempfile::tempdir().unwrap();
        let tmp = tmp_guard.path().to_path_buf();
        for sub in ["text_encoder", "transformer", "vae", "tokenizer"] {
            std::fs::create_dir_all(tmp.join(sub)).unwrap();
        }
        write_valid_text_encoder(&tmp);
        gen_core_testkit::write_encoder_contract_tokenizer_fixture(&tmp, ENCODER_CONTRACT).unwrap();

        let spec = LoadSpec::new(WeightsSource::Dir(tmp.clone()));
        let g = load(&spec).expect("a 2512-shaped snapshot dir must load like the base");
        assert_eq!(g.descriptor().id, MODEL_ID);

        let pipe = Pipeline::load(
            &tmp,
            WeightsSource::Dir(tmp.join("text_encoder")),
            &Device::Cpu,
            None,
            Vec::new(),
        );
        assert!(
            pipe.root.join("tokenizer/tokenizer.json").is_file(),
            "loader must resolve the overlaid tokenizer.json under tokenizer/"
        );
    }
}

#[cfg(test)]
mod execution_policy_tests {
    use super::*;

    #[test]
    fn consumed_component_precision_changes_completed_identity() {
        let report = |dit_dtype| {
            candle_gen::execution::capture_direct(
                &descriptor(),
                &gen_core::CancelFlag::default(),
                || {
                    candle_gen::execution::rng_scheme("precision-fixture");
                    candle_gen::execution::draw("initial_noise", 7, 0);
                    candle_gen::execution::without_schedule("fixture", "single-step", "flow");
                    candle_gen::execution::policy("decoder", serde_json::json!("fixture"));
                    observe_component_precision("text_encoder", &Device::Cpu, DType::F32);
                    observe_component_precision("dit", &Device::Cpu, dit_dtype);
                    observe_component_precision("vae", &Device::Cpu, DType::F32);
                    Ok(GenerationOutput::Images(vec![Image {
                        width: 1,
                        height: 1,
                        pixels: vec![0; 3],
                    }]))
                },
            )
            .unwrap()
            .execution
            .resolved()
            .unwrap()
            .quality_policy
            .clone()
        };
        let bf16 = report(DType::BF16);
        let f32 = report(DType::F32);
        assert_ne!(bf16, f32);
        let gen_core::generator::ExecutionFact::Resolved { value } = bf16 else {
            panic!("completed precision policy must resolve")
        };
        assert_eq!(
            value["operations"]["qwen_image/component_precision"][1]["value"]["component"],
            "dit"
        );
        assert_eq!(
            value["operations"]["qwen_image/component_precision"][1]["value"]["compute_dtype"],
            "BF16"
        );
        assert_eq!(
            value["operations"]["qwen_image/component_precision"][1]["value"]["device"],
            "Cpu"
        );
        assert_eq!(
            value["operations"]["qwen_image/component_precision"][0]["value"]["component"],
            "text_encoder"
        );
        assert_eq!(
            value["operations"]["qwen_image/component_precision"][2]["value"]["component"],
            "vae"
        );
    }

    #[test]
    fn execution_guidance_distinguishes_default_off_and_override() {
        let report = |requested| {
            candle_gen::testkit::execution_policy(|| {
                resolved_guidance(requested);
            })
        };
        assert_eq!(report(None), report(Some(DEFAULT_GUIDANCE)));
        assert_ne!(report(None), report(Some(1.0)));
        assert_ne!(report(None), report(Some(DEFAULT_GUIDANCE + 1.0)));
    }

    #[test]
    fn descriptor_advertises_60_block_pag_and_validates_bounds() {
        let desc = descriptor();
        let pag = desc
            .capabilities
            .pag
            .as_ref()
            .expect("Candle Qwen-Image descriptor must advertise PagCapability");
        assert_eq!(pag.num_blocks, 60);
        assert_eq!(pag.block_domain, "blocks");
        assert_eq!(pag.default_layers, vec![30]);
        assert_eq!(pag.default_start, 0.0);
        assert_eq!(pag.default_stop, 1.0);
        assert_eq!(pag.recommended_scale, 1.5);
        assert_eq!(pag.max_scale, 15.0);
        pag.validate_definition().unwrap();

        let zero_req = GenerationRequest {
            prompt: "a fox".into(),
            features: candle_gen::gen_core::FeatureParams {
                pag: Some(candle_gen::gen_core::PagConfig {
                    scale: 0.0,
                    layers: Some(vec![30]),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(desc
            .capabilities
            .validate_request(MODEL_ID, &zero_req)
            .is_ok());
        assert!(candle_gen::gen_core::resolve_pag(
            Some(pag),
            MODEL_ID,
            zero_req.effective_pag().unwrap()
        )
        .unwrap()
        .is_none());

        let oob_req = GenerationRequest {
            prompt: "a fox".into(),
            features: candle_gen::gen_core::FeatureParams {
                pag: Some(candle_gen::gen_core::PagConfig {
                    scale: 0.0,
                    layers: Some(vec![60]),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(desc
            .capabilities
            .validate_request(MODEL_ID, &oob_req)
            .is_err());

        let resolved = candle_gen::gen_core::resolve_pag(
            Some(pag),
            MODEL_ID,
            Some(&candle_gen::gen_core::PagConfig {
                scale: 1.5,
                ..Default::default()
            }),
        )
        .unwrap()
        .unwrap();
        resolved
            .execution_report(20)
            .validate_with_capability(pag)
            .unwrap();
    }

    #[test]
    fn execution_pag_policy_captures_full_resolved_config() {
        let cap = descriptor().capabilities.pag.unwrap();
        let resolve = |cfg| {
            candle_gen::gen_core::resolve_pag(Some(&cap), MODEL_ID, Some(&cfg))
                .unwrap()
                .unwrap()
        };
        let a = resolve(candle_gen::gen_core::PagConfig {
            scale: 1.5,
            layers: Some(vec![30]),
            start: Some(0.1),
            stop: Some(0.8),
            adaptive_scale: Some(0.2),
        });
        let b = resolve(candle_gen::gen_core::PagConfig {
            scale: 1.5,
            layers: Some(vec![31]),
            start: Some(0.2),
            stop: Some(0.9),
            adaptive_scale: Some(0.4),
        });
        let record = |p: Option<&candle_gen::gen_core::PagResolved>| {
            candle_gen::testkit::execution_policy(|| {
                crate::record_pag_policy("qwen_image/pag", p);
            })
        };
        let policy_a = record(Some(&a));
        let policy_b = record(Some(&b));
        assert_ne!(policy_a, policy_b);
        assert_ne!(policy_a, record(None));
        let gen_core::generator::ExecutionFact::Resolved { value } =
            &policy_a.resolved().unwrap().quality_policy
        else {
            panic!("resolved PAG policy fact expected");
        };
        let recorded = &value["operations"]["qwen_image/pag"][0]["value"];
        assert_eq!(recorded, &serde_json::to_value(&a).unwrap());
    }

    #[test]
    fn tier0_render_plan_and_low_res_start_conformance() {
        use candle_gen::gen_core::{FeatureInapplicabilityCode, LowResStartSpec};

        let registry = crate::provider_registry().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));

        let t2i_req = GenerationRequest {
            prompt: "a fox in the forest".into(),
            width: 1024,
            height: 1024,
            steps: Some(20),
            seed: Some(42),
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(LowResStartSpec::new(7, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan = registry
            .compile_render_plan(MODEL_ID, &spec, &t2i_req)
            .unwrap()
            .expect("qwen_image T2I low_res_start plan must compile");
        assert_eq!(plan.phase_output_size(0), (512, 512));
        assert_eq!(plan.phase_output_size(1), (1024, 1024));
        assert_eq!(plan.denoise_spans(), vec![0..7, 7..20]);

        let base_app = registry
            .route_feature_applicability(MODEL_ID)
            .expect("qwen_image applicability");
        assert!(base_app["low_res_start"].applicable);

        for edit_id in [
            "qwen_image_edit",
            "qwen_image_edit_2509",
            "qwen_image_edit_2511",
            "qwen_image_edit_2511_lightning",
        ] {
            let edit_app = registry
                .route_feature_applicability(edit_id)
                .expect("qwen_image_edit applicability");
            assert!(
                !edit_app["low_res_start"].applicable,
                "candle {edit_id} must fail closed until runtime low_res_start is proven"
            );
            assert!(
                edit_app["low_res_start"].reasons.iter().any(|r| {
                    r.code == FeatureInapplicabilityCode::ConditioningBoundaryProofMissing
                }),
                "candle {edit_id} must report ConditioningBoundaryProofMissing: {:?}",
                edit_app["low_res_start"].reasons
            );
        }

        let control_app = registry
            .route_feature_applicability("qwen_image_control")
            .expect("qwen_image_control applicability");
        assert!(
            !control_app["low_res_start"].applicable,
            "candle qwen_image_control must fail closed until runtime low_res_start is proven"
        );
        assert!(
            control_app["low_res_start"].reasons.iter().any(|r| {
                r.code == FeatureInapplicabilityCode::ConditioningBoundaryProofMissing
            }),
            "candle qwen_image_control must report ConditioningBoundaryProofMissing: {:?}",
            control_app["low_res_start"].reasons
        );
    }
}
