//! # candle-gen-flux2
//!
//! The **FLUX.2** provider crate for [`candle-gen`](candle_gen) — the candle (Windows/CUDA) sibling of
//! `mlx-gen-flux2`. Unlike FLUX.1 (sc-3694), FLUX.2 has **no** `candle-transformers` reference: the
//! MMDiT transformer ([`transformer`]), the 32-channel 2×2-patchify VAE ([`vae`]), the decoder-LM
//! prompt-embeds text path ([`text_encoder`]), the 4-axis RoPE ([`pos_embed`]) and the flow-match
//! geometry ([`pipeline`]) are all ported here from the macOS provider.
//!
//! **Two txt2img variants** are registered, selected by [`config::Flux2Variant`]:
//! - **`flux2_klein_9b`** (sc-3695): Qwen3 TE (hidden states 9/18/27 → 12288-wide `prompt_embeds`) →
//!   the MMDiT (8 joint + 24 fused-single blocks) → the AutoencoderKL-Flux2 decoder. Distilled
//!   **4-step** flow-match Euler, CFG-free at guidance 1.0 (>1 runs a classifier-free negative pass).
//! - **`flux2_dev`** (epic 6564 sc-7457): the 32B flagship. **Mistral** TE (layers 10/20/30 →
//!   15360-wide `prompt_embeds`) → a wider/deeper MMDiT (8 joint + **48** single blocks, **48** heads,
//!   joint 15360). Guidance-**distilled** (embedded scalar, the FLUX.1-dev pattern): ~28 steps at
//!   guidance ~4 via a single forward feeding the DiT's guidance embedder — **not** true CFG.
//!
//! Same deterministic CPU-seeded-noise contract (sc-3673). Tokenization reuses gen-core's
//! [`TextTokenizer`]: klein with [`ChatTemplate::QwenInstructNoThink`], dev with
//! [`ChatTemplate::Flux2DevMistral`].
//!
//! **Sampling (epic 7114 P4, sc-7123):** both denoise loops (txt2img `Pipeline::render` and the edit
//! path [`Flux2Edit`]) route through the unified curated sampler/scheduler driver
//! (`candle_gen::run_flow_sampler` / `resolve_flow_schedule`). FLUX.2 is a rectified-flow engine using
//! the `Sigma` convention but embeds σ×1000, so the predict closure feeds `sigma * 1000.0` to the
//! transformer; the klein guidance>1 CFG blend / the dev embedded-guidance scalar (and, on the edit
//! path, the joint `[target, refs]` concat) live inside that closure. The descriptor advertises the
//! curated sampler/scheduler menus; the default (unset sampler/scheduler) path is the N1 no-op — euler
//! over the native empirical-mu flow-match schedule.
//!
//! **Surface:** txt2img for both variants (gen-core-registered). Conditioned dev surfaces are bespoke,
//! worker-invoked-by-name providers (the candle pattern, NOT registry entries): klein reference edit
//! [`Flux2Edit`] (sc-5487) — extended to **dev** multi-reference edit (sc-7460) via the DiT token
//! concat with the embedded-guidance forward — and dev strict-pose ControlNet [`Flux2Control`]
//! (sc-7460), the `FLUX.2-dev-Fun-Controlnet-Union` VACE branch. The dev conditioned paths run the
//! CPU-stage → quantize-onto-GPU loader ([`quant`]) so the 32B fits the memory ceiling. Still not
//! wired: the klein weight-variant edits (`flux2_klein_9b_kv_edit`) and LoRA/LoKr. `backend =
//! "candle"`, `mac_only = false`.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod caption_upsample;
pub mod config;
pub mod control_provider;
pub mod convert;
pub mod edit_provider;
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub mod memory_strategy;
pub mod nvfp4_roles;
pub mod pipeline;
pub mod pos_embed;
pub mod preview;
pub mod quant;
pub mod weight_plan;
// SC-20686 campaign observer (sc-27288): the real recorder only under the `campaign-observer`
// feature (and in this crate's unit tests); production builds get the inert hook stub.
#[cfg(any(test, feature = "campaign-observer"))]
pub mod sc20686_observer;
#[cfg(not(any(test, feature = "campaign-observer")))]
#[path = "sc20686_observer_off.rs"]
pub mod sc20686_observer;
pub mod single_file;
pub mod text_encoder;
pub mod transformer;
pub mod vae;
pub mod vision;

/// Re-export the pinned width/height stride at the crate root so SceneWorks can tie each advertised
/// FLUX.2 image bucket to `candle_gen_flux2::SIZE_MULTIPLE` (sc-12612) instead of a hand-copied literal.
pub use config::SIZE_MULTIPLE;
pub use control_provider::{Flux2Control, Flux2ControlPaths, Flux2ControlRequest};
pub use convert::convert_and_assemble;
pub use edit_provider::{Flux2Edit, Flux2EditPaths, Flux2EditRequest};
pub use single_file::Flux2BflToDiffusersMapping;
pub use transformer::{
    Flux2ControlBranch, Flux2ControlTransformer, Flux2Nag, Flux2Transformer, CONTROL_IN_DIM,
};

/// Content identity for the CUDA resident/staged real-weight calibration harness.
pub const RESIDENCY_CALIBRATION_FINGERPRINT: &str = "flux2-cuda-residency-caption-upsample-v2";

use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_gen::candle_core::{DType, Device, IndexOp, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::attention_budget::{AttentionBudget, AttentionPlan};
use candle_gen::gen_core::sampling::TimestepConvention;
use candle_gen::gen_core::{
    self, GenerationOutput, GenerationRequest, Generator, Image, LoadSpec, Modality,
    ModelDescriptor, PidWeights, PinnedWeightsFile, Progress, Quant, WeightsSource,
    BASE_SNAPSHOT_COMPONENT,
};
use candle_gen::{CandleError, Result as CResult};
use candle_gen_pid::{PidDecoder, PidEngine};
use gen_core_tokenizer::{ChatTemplate, TextTokenizer, TokenizerConfig};

use caption_upsample::CaptionUpsampler;
use config::{Flux2Config, Flux2Variant};
use text_encoder::Flux2PromptEncoder;
use vae::Flux2Vae;

/// The PiD backbone (latent-space) tag for FLUX.2 (epic 7840 / sc-7853): the `flux2` student consumes
/// the packed 128-channel BN-normalized latent at H/16 directly (the same tensor `decode_packed`
/// BN-de-normalizes). Lens reuses this same latent space (it shares the FLUX.2 VAE).
const PID_BACKBONE: &str = "flux2";

/// Qwen3 `<|endoftext|>` pad token id (klein FLUX.2 text encoder).
const QWEN_PAD_TOKEN_ID: i32 = 151643;
/// Mistral `<pad>` pad token id (dev FLUX.2 text encoder).
const MISTRAL_PAD_TOKEN_ID: i32 = 11;

/// The loaded FLUX.2 components, `Arc`-shared so the generator caches them across `generate` calls.
#[derive(Clone)]
struct Components {
    te: Arc<Flux2PromptEncoder>,
    transformer: Arc<Flux2Transformer>,
    vae: Arc<Flux2Vae>,
    /// Tokenizer (variant-specific pad token + chat template), loaded+parsed **once** at component load
    /// and reused across every prompt/branch encode (sc-8991 / F-011) instead of re-parsing
    /// `tokenizer.json` per request.
    tokenizer: Arc<TextTokenizer>,
    upsampler: Option<Arc<CaptionUpsampler>>,
    /// Optional NVIDIA PiD super-resolving decoder (epic 7840 / sc-7853), loaded once when the model
    /// was loaded with `LoadSpec::pid`. `None` ⇒ the native `Flux2Vae::decode_packed` (the default path).
    pid: Option<Arc<PidEngine>>,
}

struct SeqText {
    te: Flux2PromptEncoder,
    tokenizer: TextTokenizer,
    upsampler: Option<CaptionUpsampler>,
}

/// The just-loaded heavy phase owned by the sequential path — the DiT + VAE + the optional PiD engine,
/// loaded together AFTER the text encoder was dropped so they reuse that freed pool. Bundled into one
/// value because it is the `Heavy` of [`candle_gen::run_sequential`] (sc-12089), which loads the phase
/// through a single closure. Not `Arc`-shared: the sequential path deliberately drops each component
/// after its phase rather than keeping the cross-request cache.
struct SeqHeavy {
    transformer: Flux2Transformer,
    vae: Flux2Vae,
    /// The optional PiD engine — `None` both when the caller never opted in via `LoadSpec::pid` and when
    /// THIS request will not decode through it (F-177, [`Pipeline::pid_to_load`]).
    pid: Option<Arc<PidEngine>>,
}

enum TextPhase {
    Resident(Components),
    Sequential(Box<SeqText>),
}

enum HeavyPhase {
    Resident(Components),
    Sequential(Box<SeqHeavy>),
}

type Flux2Residency = candle_gen::Residency<TextPhase, HeavyPhase>;

#[derive(Clone)]
enum TextEncoderSource {
    Trusted(WeightsSource),
    Validated(Box<gen_core::ValidatedEncoderSource>),
}

impl TextEncoderSource {
    fn load_vb(&self, dtype: DType, device: &Device) -> CResult<VarBuilder<'static>> {
        match self {
            Self::Trusted(source) => load_text_encoder_source(source, dtype, device),
            Self::Validated(source) => {
                source.read_unchanged(|weights| load_text_encoder_source(weights, dtype, device))
            }
        }
    }

    fn read_config_unchanged(&self) -> CResult<(PathBuf, Option<String>)> {
        let read = |source: &WeightsSource| {
            let path = match source {
                WeightsSource::Dir(path) => path.join("config.json"),
                WeightsSource::File(path) => path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("config.json"),
            };
            let text = match std::fs::read_to_string(&path) {
                Ok(text) => Some(text),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                Err(error) => {
                    return Err(CandleError::Msg(format!(
                        "flux2: read {}: {error}",
                        path.display()
                    )));
                }
            };
            Ok((path, text))
        };
        match self {
            Self::Trusted(source) => read(source),
            Self::Validated(source) => source.read_unchanged(read),
        }
    }
}

fn load_text_encoder_source(
    source: &WeightsSource,
    dtype: DType,
    device: &Device,
) -> CResult<VarBuilder<'static>> {
    let path = match source {
        WeightsSource::Dir(path) | WeightsSource::File(path) => path,
    };
    candle_gen::load_path_mmap(path, dtype, device, "flux2 text encoder")
}

#[cfg(test)]
type ComfyuiDitLoadTestHook =
    Box<dyn FnMut(&candle_gen::candle_core::safetensors::MmapedSafetensors) -> CResult<()>>;

#[cfg(test)]
thread_local! {
    /// Deterministic barrier inside the real FLUX.2 ComfyUI loader after one mmap-backed provider
    /// tensor is consumed and before conversion/model assembly returns to the pin post-check.
    static COMFYUI_DIT_LOAD_TEST_HOOK: std::cell::RefCell<Option<ComfyuiDitLoadTestHook>> =
        std::cell::RefCell::new(None);
}

#[cfg(test)]
fn run_comfyui_dit_load_test_hook(
    source: &candle_gen::candle_core::safetensors::MmapedSafetensors,
) -> CResult<()> {
    COMFYUI_DIT_LOAD_TEST_HOOK.with(|slot| match slot.borrow_mut().as_mut() {
        Some(hook) => hook(source),
        None => Ok(()),
    })
}

fn sanitize_log_text(value: &str) -> String {
    value
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect()
}

/// A txt2img pipeline handle: snapshot root + device + the f32 compute dtype. `pub(crate)` so the
/// edit provider ([`edit_provider`]) reuses the snapshot mmap + prompt-encode scaffolding.
#[derive(Clone)]
pub(crate) struct Pipeline {
    pub(crate) variant: Flux2Variant,
    pub(crate) cfg: Flux2Config,
    pub(crate) root: PathBuf,
    text_encoder_source: TextEncoderSource,
    pub(crate) device: Device,
    pub(crate) dtype: DType,
    /// When `Some`, the DiT (and, for dev, the TE) is staged dense in CPU RAM and quantized onto
    /// `device`. dev folds both TE + DiT; klein folds ONLY the DiT and keeps its Qwen3 TE dense
    /// (`te_quant`). `None` ⇒ everything dense (bf16 tier / fixtures).
    pub(crate) quant: Option<Quant>,
    /// The `LoadSpec::pid` component captured at load (epic 7840 / sc-7853), threaded into the lazy
    /// component build so the PiD engine loads once alongside the base model. `None` when not opted in.
    pub(crate) pid_spec: Option<PidWeights>,
    /// An in-place ComfyUI FLUX.2-dev fp8-mixed DiT single-file (epic 10451 Phase 2e, sc-10680). When
    /// `Some`, the transformer is built from this file (inline-scale fp8 dequant + BFL→diffusers remap,
    /// see [`convert::build_comfyui_dit_map`]) instead of the snapshot's `transformer/` dir; the text
    /// encoder / VAE / tokenizer still come from the resident snapshot `root`. `None` on every other
    /// path (registry txt2img, edit, control).
    pub(crate) comfyui_dit: Option<PinnedWeightsFile>,
    /// A klein universal **single-file** DiT (epic 11037, sc-21485): a transformer-only BFL-keyed
    /// `.safetensors` (dense bf16 or `.comfy_quant`-described NVFP4-mixed) consumed through the
    /// shared logical-weight plan + declarative transforms instead of a provider-local converter.
    /// The text encoder / VAE / tokenizer still come from the resident klein snapshot `root`.
    /// `None` on every other path.
    pub(crate) klein_dit: Option<PinnedWeightsFile>,
    /// The klein single-file import's three correlated checkpoint facts (sc-21484 / epic E8),
    /// bound to the verified source pin and published by [`Self::load_klein_planned_dit`] through
    /// the shared provider-neutral [`gen_core::CheckpointFactsSink`] (sc-11045 fix round — one
    /// pattern across providers, replacing a bespoke `Arc<OnceLock>`). The sink clones share one
    /// cell, and it stays empty on every non-klein-file route — a directory load has no single
    /// source to bind facts to. Read through the
    /// [`gen_core::Generator::checkpoint_weight_facts`] trait surface on [`Flux2Generator`].
    pub(crate) klein_facts: gen_core::CheckpointFactsSink,
    pub(crate) adapters: Vec<gen_core::AdapterSpec>,
}

impl Pipeline {
    #[cfg(test)]
    pub(crate) fn load(
        variant: Flux2Variant,
        quant: Option<Quant>,
        root: &Path,
        device: &Device,
        pid_spec: Option<PidWeights>,
        adapters: Vec<gen_core::AdapterSpec>,
    ) -> Self {
        Self {
            variant,
            cfg: variant.config(),
            root: root.to_path_buf(),
            text_encoder_source: TextEncoderSource::Trusted(WeightsSource::Dir(
                root.join("text_encoder"),
            )),
            device: device.clone(),
            // FLUX.2 runs the reference math in f32 (the TE + the MMDiT). The weights are large but
            // the math is parity-sensitive; a bf16 pass is a follow-up optimization.
            dtype: DType::F32,
            quant,
            pid_spec,
            comfyui_dit: None,
            klein_dit: None,
            klein_facts: gen_core::CheckpointFactsSink::new(),
            adapters,
        }
    }

    pub(crate) fn load_with_text_encoder(
        variant: Flux2Variant,
        quant: Option<Quant>,
        root: &Path,
        text_encoder_source: gen_core::ValidatedEncoderSource,
        device: &Device,
        pid_spec: Option<PidWeights>,
        adapters: Vec<gen_core::AdapterSpec>,
    ) -> Self {
        Self {
            variant,
            cfg: variant.config(),
            root: root.to_path_buf(),
            text_encoder_source: TextEncoderSource::Validated(Box::new(text_encoder_source)),
            device: device.clone(),
            dtype: DType::F32,
            quant,
            pid_spec,
            comfyui_dit: None,
            klein_dit: None,
            klein_facts: gen_core::CheckpointFactsSink::new(),
            adapters,
        }
    }

    /// Same as [`load`](Self::load) but sourcing the DiT from an in-place ComfyUI FLUX.2-dev fp8-mixed
    /// single-file (sc-10680). `root` is the resident FLUX.2-dev diffusers snapshot supplying the Mistral
    /// text encoder / VAE / tokenizer (the single DiT file carries none of those). `quant` (Q4/Q8) is
    /// honored for the DiT the same way the resident dev path is — the 32B does not fit the GPU dense
    /// after the fp8→f32 dequant, so each projection is folded onto the GPU. PiD is not wired here.
    pub(crate) fn load_comfyui(
        quant: Option<Quant>,
        root: &Path,
        device: &Device,
        comfyui_dit: PinnedWeightsFile,
        pid_spec: Option<PidWeights>,
        adapters: Vec<gen_core::AdapterSpec>,
    ) -> CResult<Self> {
        comfyui_dit.ensure_unchanged().map_err(|error| {
            CandleError::Msg(format!(
                "flux2 comfyui: validate transformer source: {error}"
            ))
        })?;
        Ok(Self {
            variant: Flux2Variant::Dev,
            cfg: Flux2Variant::Dev.config(),
            root: root.to_path_buf(),
            text_encoder_source: TextEncoderSource::Trusted(WeightsSource::Dir(
                root.join("text_encoder"),
            )),
            device: device.clone(),
            dtype: DType::F32,
            quant,
            pid_spec,
            comfyui_dit: Some(comfyui_dit),
            klein_dit: None,
            klein_facts: gen_core::CheckpointFactsSink::new(),
            adapters,
        })
    }

    /// Same as [`load_with_text_encoder`](Self::load_with_text_encoder) but sourcing the klein DiT
    /// from a universal BFL-keyed single file (sc-21485). `root` is the resident FLUX.2-klein-9B
    /// diffusers snapshot supplying the Qwen3 text encoder / VAE / tokenizer (the single DiT file
    /// carries none of those). Load-time Q4/Q8 folding is rejected upstream
    /// ([`validate_load_spec`]) — the NVFP4 rows are already quantized and refuse a re-fold by
    /// contract.
    pub(crate) fn load_klein_single_file_with_text_encoder(
        root: &Path,
        text_encoder_source: gen_core::ValidatedEncoderSource,
        device: &Device,
        klein_dit: PinnedWeightsFile,
        pid_spec: Option<PidWeights>,
        adapters: Vec<gen_core::AdapterSpec>,
    ) -> CResult<Self> {
        klein_dit.ensure_unchanged().map_err(|error| {
            CandleError::Msg(format!(
                "flux2 klein single-file: validate transformer source: {error}"
            ))
        })?;
        Ok(Self {
            variant: Flux2Variant::Klein9b,
            cfg: Flux2Variant::Klein9b.config(),
            root: root.to_path_buf(),
            text_encoder_source: TextEncoderSource::Validated(Box::new(text_encoder_source)),
            device: device.clone(),
            dtype: DType::F32,
            quant: None,
            pid_spec,
            comfyui_dit: None,
            klein_dit: Some(klein_dit),
            klein_facts: gen_core::CheckpointFactsSink::new(),
            adapters,
        })
    }

    pub(crate) fn load_comfyui_with_text_encoder(
        quant: Option<Quant>,
        root: &Path,
        text_encoder_source: gen_core::ValidatedEncoderSource,
        device: &Device,
        comfyui_dit: PinnedWeightsFile,
        pid_spec: Option<PidWeights>,
        adapters: Vec<gen_core::AdapterSpec>,
    ) -> CResult<Self> {
        let mut pipeline =
            Self::load_comfyui(quant, root, device, comfyui_dit, pid_spec, adapters)?;
        pipeline.text_encoder_source = TextEncoderSource::Validated(Box::new(text_encoder_source));
        Ok(pipeline)
    }

    /// mmap a VarBuilder over every `.safetensors` in the snapshot subdir `sub`, on `self.device`.
    pub(crate) fn component_vb(&self, sub: &str) -> CResult<VarBuilder<'static>> {
        self.component_vb_on(sub, &self.device)
    }

    /// [`Self::component_vb`] but on an explicit `device` — the quant path stages the TE + DiT on the
    /// CPU (system RAM) before quantizing onto the GPU, so the dense 32B never lands on the GPU.
    pub(crate) fn component_vb_on(
        &self,
        sub: &str,
        device: &Device,
    ) -> CResult<VarBuilder<'static>> {
        if sub == "text_encoder" {
            return self.text_encoder_source.load_vb(self.dtype, device);
        }
        let dir = self.root.join(sub);
        if !dir.is_dir() {
            return candle_gen::component_vb(&self.root, sub, self.dtype, device, "flux2");
        }
        let plan = crate::weight_plan::component_load_plan(self.variant, sub);
        let source = WeightsSource::Dir(dir);
        let cancel = gen_core::CancelFlag::default();
        let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
        let (vb, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &plan,
            sub,
            &source,
            None,
            None,
            &cancel,
            &mut hooks,
            |_compiled| candle_gen::component_vb(&self.root, sub, self.dtype, device, "flux2"),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |vb, receipt| Ok((vb, receipt)),
        )?;
        Ok(vb)
    }

    /// Whether the snapshot component `sub/` is a **pre-quantized MLX-packed tier** — its `config.json`
    /// carries a `quantization` block (`candle_gen::quant::PackedConfig`), which an install-time convert
    /// job writes for a packed component. On a packed tier the loader builds each Linear/embedding
    /// **directly from the packed parts** on the GPU (sc-9087, no dense CPU staging); on a dense tier it
    /// falls back to the CPU-stage → quantize-onto-GPU path.
    ///
    /// A **genuinely-absent** `config.json` (file NotFound) is a legitimate dense/fixture snapshot shape
    /// → `Ok(false)` (dense path), so a single-file fixture with no `config.json` still loads. A config
    /// that **is present but corrupt** (I/O error, malformed JSON) is a damaged/partial download and
    /// errors loudly naming the file, rather than silently downgrading a packed component to the dense
    /// path (wrong tier / missing weights, no diagnostic). A well-formed config with no `quantization`
    /// block is simply a dense tier → `Ok(false)`. Mirrors the F-073 fix (sc-9010) in qwen-edit / krea.
    pub(crate) fn component_is_packed(&self, sub: &str) -> CResult<bool> {
        let (path, text) = if sub == "text_encoder" {
            self.text_encoder_source.read_config_unchanged()?
        } else {
            let path = self.root.join(sub).join("config.json");
            let text = match std::fs::read_to_string(&path) {
                Ok(text) => Some(text),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                Err(error) => {
                    return Err(CandleError::Msg(format!(
                        "flux2: read {}: {error}",
                        path.display()
                    )));
                }
            };
            (path, text)
        };
        let Some(text) = text else { return Ok(false) };
        // Present but malformed JSON → corrupt snapshot, error rather than fall to dense.
        let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
            CandleError::Msg(format!(
                "flux2: parse {} (corrupt snapshot?): {e}",
                path.display()
            ))
        })?;
        Ok(candle_gen::quant::PackedConfig::from_config(&v).is_some())
    }

    /// The quant applied to the **text encoder** (the DiT always uses `self.quant`). dev folds its ~24B
    /// Mistral TE onto the GPU alongside the 32B DiT — the pair doesn't fit dense — so the TE quantizes
    /// with the DiT. klein keeps its 8B Qwen3 TE DENSE bf16 in EVERY tier (epic 8506 DENSE_TE: only the
    /// 9B DiT quantizes, for fidelity), so the TE is never quantized even at q4/q8 (sc-11031). Returns
    /// `None` for klein regardless of `self.quant`; `self.quant` for dev.
    fn te_quant(&self) -> Option<Quant> {
        if self.variant.is_dev() {
            self.quant
        } else {
            None
        }
    }

    /// Load the base **Mistral/Qwen3 TE + `Flux2Transformer` DiT** pair — the exact quantizable stack
    /// shared by every entry point (txt2img [`Self::load_components`], `Flux2Edit::load_variant`,
    /// `Flux2Control::load`). This is the single home for the "which builders + which tier/staging
    /// strategy" decision (F-024, sc-9004): it fixes the default builders (`Flux2PromptEncoder::new` /
    /// `Flux2Transformer::new`) and delegates the packed-vs-dense-vs-quant routing to
    /// [`Self::load_quantizable`]. Callers layer their extra components on top (the edit/control VAE
    /// *with encoder*, the control-branch overlay) — those are the genuine per-site differences and stay
    /// at the call site; only the copy-pasted TE+DiT loader moves here.
    ///
    /// A staging-strategy change (e.g. pre-quantized snapshot consumption) now lives in one place. Use
    /// [`Self::load_quantizable`] directly only if a future caller needs non-default module builders.
    pub(crate) fn load_te_and_dit(&self) -> CResult<(Flux2PromptEncoder, Flux2Transformer)> {
        let (te, mut dit) = self.load_quantizable(
            |cfg, vb| Ok(Flux2PromptEncoder::new(cfg, vb)?),
            |cfg, vb| Ok(Flux2Transformer::new(cfg, vb)?),
        )?;
        let surface = route_base(self.variant).structure.adapters;
        let (_plan, _report) = candle_gen::quant::install_dotted_adapters_with_policy(
            &surface,
            self.variant.id(),
            "flux2",
            &self.adapters,
            false,
            &self.device,
            |visitor| dit.visit_adaptable_mut(visitor),
        )?;
        Ok((te, dit))
    }

    /// Load ONLY the text encoder for the sequential-residency path (epic 10765 Phase 1c, sc-10868) —
    /// dropped right after the prompt encode so the decoder-LM TE (Mistral 24B on dev, Qwen3 on klein)
    /// frees before the DiT loads. Same per-tier routing (packed / dense+quant / dense) as the paired
    /// [`load_te_and_dit`](Self::load_te_and_dit) TE half; the DiT half is loaded separately (and later)
    /// via [`load_dit_seq`](Self::load_dit_seq).
    pub(crate) fn load_te_seq(&self) -> CResult<Flux2PromptEncoder> {
        self.load_one_quantizable(
            "text_encoder",
            self.te_quant(),
            |vb| Ok(Flux2PromptEncoder::new(&self.cfg, vb)?),
            |m, q, d| Ok(m.quantize(q, d)?),
        )
    }

    fn load_caption_upsampler(&self, include_vision: bool) -> CResult<Option<CaptionUpsampler>> {
        if !self.variant.is_dev() {
            return Ok(None);
        }
        Ok(Some(CaptionUpsampler::new(
            self.component_vb_on("text_encoder", &self.device)?,
            include_vision,
        )?))
    }

    /// Load ONLY the DiT for the sequential path (sc-10868) — loaded after the text encoder was dropped,
    /// so it reuses the TE's freed allocator pool (capping peak at DiT+VAE, not TE+DiT+VAE). Same per-tier
    /// routing as the paired [`load_te_and_dit`](Self::load_te_and_dit) DiT half.
    pub(crate) fn load_dit_seq(&self) -> CResult<Flux2Transformer> {
        let mut dit = match (&self.comfyui_dit, &self.klein_dit) {
            (Some(dit_file), _) | (None, Some(dit_file)) => self.load_planned_dit(dit_file),
            (None, None) => self.load_one_quantizable(
                "transformer",
                self.quant,
                |vb| Ok(Flux2Transformer::new(&self.cfg, vb)?),
                |m, q, d| Ok(m.quantize(q, d)?),
            ),
        }?;
        let surface = route_base(self.variant).structure.adapters;
        let (_plan, _report) = candle_gen::quant::install_dotted_adapters_with_policy(
            &surface,
            self.variant.id(),
            "flux2",
            &self.adapters,
            false,
            &self.device,
            |visitor| dit.visit_adaptable_mut(visitor),
        )?;
        Ok(dit)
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
    /// `LoadSpec::pid` AND this load will actually use it ([`pid_to_load`](Self::pid_to_load)); FLUX.2's
    /// `flux2` latent-space student. `None` ⇒ the native [`Flux2Vae`] decode.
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
    fn load_heavy_seq(&self, use_pid: bool) -> CResult<SeqHeavy> {
        Ok(SeqHeavy {
            transformer: self.load_dit_seq()?,
            vae: Flux2Vae::new(self.component_vb("vae")?)?,
            pid: self.load_pid(use_pid)?,
        })
    }

    pub(crate) fn load_dit_seq_with_memory(
        &self,
        stream_transformer_blocks: bool,
    ) -> CResult<Flux2Transformer> {
        if !stream_transformer_blocks {
            return self.load_dit_seq();
        }
        if !self.adapters.is_empty() {
            return Err(CandleError::Msg(
                "FLUX.2 adapters require resident transformer blocks; disable block streaming"
                    .into(),
            ));
        }
        if self.comfyui_dit.is_some() || self.klein_dit.is_some() {
            return Err(CandleError::Msg(format!(
                "{}: streamed blocks require a directory-backed transformer tier",
                self.variant.id()
            )));
        }
        let packed = self.component_is_packed("transformer")?;
        let source_device = if self.quant.is_some() && !packed {
            Device::Cpu
        } else {
            self.device.clone()
        };
        Ok(Flux2Transformer::new_block_streamed(
            &self.cfg,
            self.component_vb_on("transformer", &source_device)?,
            self.quant,
            self.device.clone(),
        )?)
    }

    fn load_heavy_seq_with_memory(
        &self,
        use_pid: bool,
        stream_transformer_blocks: bool,
        bounded_host_decode: bool,
        cancel: &gen_core::CancelFlag,
    ) -> CResult<SeqHeavy> {
        if !stream_transformer_blocks && !bounded_host_decode {
            return self.load_heavy_seq(use_pid);
        }
        candle_gen::check_cancel(cancel)?;
        let transformer = self.load_dit_seq_with_memory(stream_transformer_blocks)?;
        candle_gen::check_cancel(cancel)?;
        let vae_device = if bounded_host_decode {
            Device::Cpu
        } else {
            self.device.clone()
        };
        let vae = Flux2Vae::new(self.component_vb_on("vae", &vae_device)?)?;
        candle_gen::check_cancel(cancel)?;
        Ok(SeqHeavy {
            transformer,
            vae,
            pid: self.load_pid(use_pid)?,
        })
    }

    /// Load the TE + DiT, routing each through the **packed** path (build straight from an MLX-packed
    /// tier on the GPU — sc-9087, no ~105 GB dense CPU staging) or the legacy **dense** path (stage
    /// dense in system RAM, then quantize each projection onto the GPU) per [`Self::component_is_packed`]
    /// and `self.quant`. Shared by txt2img, `Flux2Edit::load_dev`, and `Flux2Control` (they load the same
    /// quantizable pair; the callers add the VAE / control overlay) via [`Self::load_te_and_dit`], which
    /// fixes the default builders. `mk_te` / `mk_dit` build the module from a component VarBuilder
    /// (`Flux2PromptEncoder::new` / `Flux2Transformer::new`).
    pub(crate) fn load_quantizable(
        &self,
        mk_te: impl Fn(&Flux2Config, VarBuilder<'static>) -> CResult<Flux2PromptEncoder>,
        mk_dit: impl Fn(&Flux2Config, VarBuilder<'static>) -> CResult<Flux2Transformer>,
    ) -> CResult<(Flux2PromptEncoder, Flux2Transformer)> {
        let te = self.load_one_quantizable(
            "text_encoder",
            self.te_quant(),
            |vb| mk_te(&self.cfg, vb),
            |m, q, d| Ok(m.quantize(q, d)?),
        )?;
        let dit = self.load_one_quantizable(
            "transformer",
            self.quant,
            |vb| mk_dit(&self.cfg, vb),
            |m, q, d| Ok(m.quantize(q, d)?),
        )?;
        Ok((te, dit))
    }

    /// Load one quantizable component (`sub`) with its OWN `quant` (per-component: `self.quant` for the
    /// DiT, `self.te_quant()` for the TE — klein passes `None` there to keep the Qwen3 TE dense while its
    /// DiT quantizes). Three regimes:
    /// - **packed tier + quant**: build directly on the GPU from the packed parts (`.scales` detected
    ///   inside each `linear_detect`); no dense weight is ever materialized (sc-9087). The post-load
    ///   `quantize` pass is still called — it is a no-op on the already-packed projections and only
    ///   carries the dense leaves (RMSNorms, a dense token embedding) to the GPU.
    /// - **dense tier + quant**: stage dense in CPU RAM, then `quantize` folds each projection onto the
    ///   GPU (the legacy ~105 GB path, retained for dense tiers / large fixtures — and klein's on-the-fly
    ///   DiT quant off a dense BFL snapshot, sc-11031).
    /// - **no quant**: load dense on-device (klein's Qwen3 TE, small dev fixtures).
    fn load_one_quantizable<M>(
        &self,
        sub: &str,
        quant: Option<Quant>,
        build: impl FnOnce(VarBuilder<'static>) -> CResult<M>,
        quantize: impl FnOnce(&mut M, Quant, &Device) -> CResult<()>,
    ) -> CResult<M> {
        match quant {
            Some(q) if self.component_is_packed(sub)? => {
                // Build straight on the GPU from the packed tier — the packed footprint (≈ Q4: ¼ bf16)
                // lands directly; no dense staging.
                let mut m = build(self.component_vb_on(sub, &self.device)?)?;
                // No-op on the packed projections; moves the dense leaves to the GPU.
                quantize(&mut m, q, &self.device)?;
                Ok(m)
            }
            Some(q) => {
                // Dense tier: stage dense in CPU RAM, then quantize each projection onto the GPU.
                let mut m = build(
                    self.component_vb_on(sub, &self.device)?
                        .stage_dense_on(Device::Cpu),
                )?;
                quantize(&mut m, q, &self.device)?;
                Ok(m)
            }
            None => build(self.component_vb(sub)?),
        }
    }

    /// Both BFL dialects use the same plan, device policy, projection constructors and receipt.
    fn load_planned_dit(&self, dit_file: &PinnedWeightsFile) -> CResult<Flux2Transformer> {
        let (dit, facts) = dit_file.read_unchanged(|path| -> CResult<_> {
            let wp = crate::weight_plan::single_file_dit_load_plan(self.variant);
            let source = WeightsSource::File(path.to_path_buf());
            let cancel = gen_core::CancelFlag::default();
            let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
            let (out, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
                &wp,
                "transformer",
                &source,
                None,
                None,
                &cancel,
                &mut hooks,
                |_compiled| {
                    let mapping = if self.variant.is_dev() {
                        #[cfg(test)]
                        run_comfyui_dit_load_test_hook(&candle_gen::mmap_safetensors(path)?)?;
                        single_file::Flux2BflToDiffusersMapping::for_dev(&self.cfg)
                    } else {
                        single_file::Flux2BflToDiffusersMapping::new(&self.cfg)
                    };
                    let residency = single_file::klein_import_residency(&self.device);
                    let plan = candle_gen::logical_weights::plan_logical_weights(
                        path, &mapping, &residency,
                    )?;
                    let fold = self.quant.filter(|_| !plan.has_encoded_weights());
                    let device = if fold.is_some() {
                        Device::Cpu
                    } else {
                        self.device.clone()
                    };
                    let ctx = if plan.tensors.iter().any(|row| {
                        row.codec_id == gen_core::checkpoint_codec::NVFP4_CODEC.codec_id
                            && row.residency.mode
                                == gen_core::checkpoint_codec::ResidencyMode::Packed
                    }) {
                        candle_gen::quant::Nvfp4Context::new(&device)?
                    } else {
                        candle_gen::quant::Nvfp4Context::none()
                    };
                    let reader =
                        candle_gen::logical_weights::LogicalWeightReader::open_with_capability(
                            path,
                            plan,
                            &device,
                            residency.native_execution_capability(),
                        )?;
                    let src = single_file::PlannedDitWeights::new(
                        reader,
                        device,
                        self.dtype,
                        ctx,
                        crate::nvfp4_roles::KleinRoleTable::new(&self.cfg),
                    );
                    Ok((src, fold))
                },
                |_compiled, state| Ok(state),
                |_compiled, (src, fold)| {
                    let mut dit = Flux2Transformer::new_planned(&self.cfg, &src)?;
                    if let Some(quant) = fold {
                        dit.quantize(quant, &self.device)?;
                    }
                    Ok((dit, src))
                },
                |_compiled, (dit, src)| {
                    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                        &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                    )?;
                    let facts = src
                        .checkpoint_weight_facts()?
                        .with_verified_source(dit_file)?;
                    Ok((dit, facts))
                },
                |_compiled, out| Ok(out),
                |_compiled, out| Ok(out),
                |out, receipt| Ok((out, receipt)),
            )?;
            Ok(out)
        })?;
        #[cfg(feature = "model-inference-proof")]
        gen_core::model_input_proof::record_inputs(
            "candle-gen-flux2::Pipeline::load_klein_planned_dit/verified-weights",
            gen_core::model_input_proof::InputRole::ModelWeights,
            &[match dit_file.content_sha256() {
                Some(digest) => gen_core::model_input_proof::InputIdentity::validated(
                    dit_file.loader_path(),
                    *digest,
                    "gen-core::ArtifactSeal",
                    "pinned before and after native DiT construction",
                ),
                // Sealed by producer identity: the bytes were never hashed.
                None => {
                    gen_core::model_input_proof::InputIdentity::reader_path(dit_file.loader_path())
                }
            }],
        );
        self.klein_facts.publish(facts);
        Ok(dit)
    }

    fn load_components(&self) -> CResult<Components> {
        let (te, transformer) = if self.comfyui_dit.is_some() || self.klein_dit.is_some() {
            // Single-file DiT (dev ComfyUI sc-10680, klein universal sc-21485): the TE is NOT in
            // the single DiT file, so it comes from the snapshot through the same per-tier quant
            // path (`load_te_seq` is the TE-only quantizable loader); the DiT comes from the file.
            (self.load_te_seq()?, self.load_dit_seq()?)
        } else {
            self.load_te_and_dit()?
        };
        let vae = Flux2Vae::new(self.component_vb("vae")?)?;
        let tokenizer = self.build_tokenizer()?;
        let upsampler = self.load_caption_upsampler(false)?.map(Arc::new);
        // Load the optional PiD super-resolving decoder once (epic 7840 / sc-7853) when the caller
        // opted in via `LoadSpec::pid`; otherwise `None` and the render path uses the native Flux2Vae.
        // Resident: this set is cached across requests, so the overlay must be loaded for whichever later
        // request asks for it (F-177 — only the `Sequential` path gates this on `req.use_pid`).
        let pid = self.load_pid(true)?;
        Ok(Components {
            te: Arc::new(te),
            transformer: Arc::new(transformer),
            vae: Arc::new(vae),
            tokenizer: Arc::new(tokenizer),
            upsampler,
            pid,
        })
    }

    /// Build the prompt tokenizer **once** (sc-8991 / F-011). The config (pad token + chat template) is
    /// variant-specific: klein uses the Qwen2 `<|endoftext|>` pad + the Qwen no-think chat template; dev
    /// uses the Mistral `<pad>` + the `[INST]…[/INST]` template. Callers cache the result on their
    /// `Components` / provider struct and reuse it across encodes rather than re-parsing per prompt.
    pub(crate) fn build_tokenizer(&self) -> CResult<TextTokenizer> {
        let (pad_token_id, chat_template) = if self.variant.is_dev() {
            (MISTRAL_PAD_TOKEN_ID, ChatTemplate::Flux2DevMistral)
        } else {
            (QWEN_PAD_TOKEN_ID, ChatTemplate::QwenInstructNoThink)
        };
        let config = TokenizerConfig {
            max_length: self.cfg.max_sequence_length,
            pad_token_id,
            chat_template,
            pad_to_max_length: true,
        };
        let parse = |path: &Path| {
            TextTokenizer::from_file(path, config)
                .map_err(|e| CandleError::Msg(format!("flux2: load tokenizer: {e}")))
        };
        match &self.text_encoder_source {
            TextEncoderSource::Validated(source) => source.read_tokenizer_unchanged(parse),
            TextEncoderSource::Trusted(_) => self
                .variant
                .encoder_contract()
                .tokenizer_for_base(&self.root)
                .map_err(CandleError::from)?
                .read_unchanged(parse),
        }
    }

    /// Tokenize + encode the prompt to `prompt_embeds` `[1, 512, 3·hidden]` (f32). `tok` is the cached
    /// tokenizer ([`Self::build_tokenizer`]) — parsed once, reused across encodes (sc-8991 / F-011).
    pub(crate) fn encode(
        &self,
        te: &Flux2PromptEncoder,
        tok: &TextTokenizer,
        prompt: &str,
    ) -> CResult<Tensor> {
        let out = tok
            .tokenize(prompt)
            .map_err(|e| CandleError::Msg(format!("flux2: tokenize: {e}")))?;
        let len = out.ids.len();
        let ids: Vec<u32> = out.ids.iter().map(|&i| i as u32).collect();
        let mask: Vec<i64> = out.mask.iter().map(|&m| m as i64).collect();
        let input_ids = Tensor::from_vec(ids, (1, len), &self.device)?;
        let attn_mask = Tensor::from_vec(mask, (1, len), &self.device)?;
        Ok(te.prompt_embeds(&input_ids, &attn_mask)?)
    }

    /// Encode the optional **negative** caption: the one of active NAG (which runs with CFG off), or
    /// the classifier-free negative of the klein CFG blend — `Some` only on a non-embedded-guidance
    /// variant with `guidance > 1` (klein runs CFG-free at 1.0; dev is embedded-guidance,
    /// single-forward). Takes the TE + tokenizer directly so both the resident and sequential
    /// residency phases share the exact CFG condition.
    fn encode_negative(
        &self,
        te: &Flux2PromptEncoder,
        tok: &TextTokenizer,
        req: &GenerationRequest,
        guidance: f32,
    ) -> CResult<Option<Tensor>> {
        if let Some(nag) = req.active_nag() {
            Ok(Some(self.encode(te, tok, &nag.negative_prompt)?))
        } else if !self.variant.uses_embedded_guidance() && guidance > 1.0 {
            let neg = req.negative_prompt.as_deref().unwrap_or(" ");
            Ok(Some(self.encode(te, tok, neg)?))
        } else {
            Ok(None)
        }
    }

    fn encode_phase(
        &self,
        phase: &TextPhase,
        req: &GenerationRequest,
        guidance: f32,
    ) -> CResult<(Tensor, Option<Tensor>, f32)> {
        let encode = |te: &Flux2PromptEncoder,
                      tok: &TextTokenizer,
                      upsampler: Option<&CaptionUpsampler>|
         -> CResult<_> {
            let prompt = self.effective_prompt(te, tok, upsampler, req, &[])?;
            candle_gen::check_cancel(&req.cancel)?;
            Ok((
                self.encode(te, tok, &prompt)?,
                self.encode_negative(te, tok, req, guidance)?,
                guidance,
            ))
        };
        let encoded = match phase {
            TextPhase::Resident(comps) => {
                encode(&comps.te, &comps.tokenizer, comps.upsampler.as_deref())
            }
            TextPhase::Sequential(text) => {
                let text = text.as_ref();
                encode(&text.te, &text.tokenizer, text.upsampler.as_ref())
            }
        }?;
        // The sc-12195 post-encode boundary sync used to live here as a local `device.synchronize()`:
        // the sequential seam drops `TextPhase` as soon as this closure returns while candle's
        // Mistral/Qwen encode kernels are still in flight, and the heavy loader reuses the freed CUDA
        // allocations (deterministically corrupting FLUX.2-dev Q4 pixels). The sync now lives in the
        // shared seam — `candle_gen::run_sequential` synchronizes the device after the encode returns
        // and before the text phase drops, so every sequential consumer inherits it (sc-12453). Do
        // not re-add a local sync here; the seam is the single point of enforcement.
        Ok(encoded)
    }

    fn effective_prompt(
        &self,
        te: &Flux2PromptEncoder,
        tokenizer: &TextTokenizer,
        upsampler: Option<&CaptionUpsampler>,
        req: &GenerationRequest,
        references: &[Image],
    ) -> CResult<String> {
        if !req.enhance_prompt {
            candle_gen::execution::emit_prompt_enhancement(
                &req.prompt_enhancement,
                gen_core::PromptEnhancementReport::absent(&req.prompt),
            );
            return Ok(req.prompt.clone());
        }
        let Some(upsampler) = upsampler else {
            candle_gen::execution::emit_prompt_enhancement(
                &req.prompt_enhancement,
                gen_core::PromptEnhancementReport::fallback(&req.prompt, "component_unavailable"),
            );
            return Ok(req.prompt.clone());
        };
        let result = upsampler.upsample_prompt(
            tokenizer,
            te,
            &req.prompt,
            references,
            req.enhance_temperature
                .unwrap_or(caption_upsample::DEFAULT_TEMPERATURE),
            req.enhance_max_tokens
                .map(|value| value as usize)
                .unwrap_or(caption_upsample::DEFAULT_MAX_NEW_TOKENS),
            req.seed
                .expect("caption enhancement request seed must be resolved"),
            &req.cancel,
        );
        match result {
            Ok(prompt) if !prompt.trim().is_empty() && prompt != req.prompt => {
                eprintln!("ENHANCED_PROMPT:{}", sanitize_log_text(&prompt));
                candle_gen::execution::emit_prompt_enhancement(
                    &req.prompt_enhancement,
                    gen_core::PromptEnhancementReport::enhanced(&req.prompt, &prompt),
                );
                Ok(prompt)
            }
            Ok(prompt) => {
                let reason = if prompt.trim().is_empty() {
                    "empty_output"
                } else {
                    "unchanged_output"
                };
                eprintln!("ENHANCER_FALLBACK:{reason}");
                candle_gen::execution::emit_prompt_enhancement(
                    &req.prompt_enhancement,
                    gen_core::PromptEnhancementReport::fallback(&req.prompt, reason),
                );
                Ok(req.prompt.clone())
            }
            Err(CandleError::Canceled) => Err(CandleError::Canceled),
            Err(error) => {
                // A backend error can race with a cancel check. Cancellation wins over the safe
                // original-prompt fallback so diffusion never begins after the caller cancelled.
                candle_gen::check_cancel(&req.cancel)?;
                eprintln!(
                    "ENHANCER_FALLBACK:{}",
                    sanitize_log_text(&error.to_string())
                );
                candle_gen::execution::emit_prompt_enhancement(
                    &req.prompt_enhancement,
                    gen_core::PromptEnhancementReport::fallback(&req.prompt, "enhancer_error"),
                );
                Ok(req.prompt.clone())
            }
        }
    }

    fn render_phase(
        &self,
        phase: &HeavyPhase,
        req: &GenerationRequest,
        run: &gen_core::RenderRun<'_, '_>,
        encoded: (Tensor, Option<Tensor>, f32),
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<Vec<Image>> {
        let base_seed = run.plan().base_seed();
        let (prompt_embeds, negative, guidance) = encoded;
        let (transformer, vae, pid) = match phase {
            HeavyPhase::Resident(comps) => (
                comps.transformer.as_ref(),
                comps.vae.as_ref(),
                comps.pid.as_deref(),
            ),
            HeavyPhase::Sequential(heavy) => (&heavy.transformer, &heavy.vae, heavy.pid.as_deref()),
        };
        let pid_decoder =
            candle_gen_pid::resolve_pid_decoder(pid, req, base_seed, self.variant.id())?;
        let (phase0_w, phase0_h) = run.plan().phase_output_size(0);
        let clean_init = match &req.source_image {
            Some(source_image) => {
                let nchw = edit_provider::preprocess_ref(
                    source_image,
                    phase0_w,
                    phase0_h,
                    &self.device,
                    self.dtype,
                )?;
                let enc_vae = Flux2Vae::new_with_encoder(self.component_vb("vae")?)?;
                let packed = enc_vae.encode_packed(&nchw)?;
                Some(pipeline::pack_nchw(&packed)?)
            }
            None => None,
        };
        if req.use_pid() || clean_init.is_some() {
            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            )?;
            run.end_conditioning().map_err(CandleError::from)?;
        }
        self.sample(
            req,
            run,
            transformer,
            vae,
            &prompt_embeds,
            negative.as_ref(),
            pid_decoder.as_ref(),
            clean_init.as_ref(),
            guidance,
            on_progress,
        )
    }

    /// The per-image denoise + decode loop shared by both residency modes. Given `prompt_embeds`
    /// (+ optional klein CFG `negative`), a borrowed DiT + VAE, and the resolved PiD seam, the sampled
    /// output is **byte-identical** across both residency modes — only the load/free schedule of the
    /// components handed in differs.
    #[allow(clippy::too_many_arguments)]
    fn sample(
        &self,
        req: &GenerationRequest,
        run: &gen_core::RenderRun<'_, '_>,
        transformer: &Flux2Transformer,
        vae: &Flux2Vae,
        prompt_embeds: &Tensor,
        negative: Option<&Tensor>,
        pid_decoder: Option<&PidDecoder>,
        clean_init: Option<&Tensor>,
        guidance: f32,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<Vec<Image>> {
        let embedded_guidance = self.variant.uses_embedded_guidance();
        let (lat_h, lat_w) = pipeline::latent_dims(req.width, req.height);
        let (phase0_w, phase0_h) = run.plan().phase_output_size(0);
        let (phase0_lat_h, phase0_lat_w) = pipeline::latent_dims(phase0_w, phase0_h);
        let phase0_tokens = run.plan().phase_packed_tokens(0);
        let img_ids = pipeline::prepare_grid_ids(lat_h, lat_w);
        let phase0_img_ids = if (phase0_w, phase0_h) != (req.width, req.height) {
            Some(pipeline::prepare_grid_ids(phase0_lat_h, phase0_lat_w))
        } else {
            None
        };
        let txt_ids = pipeline::prepare_text_ids(self.cfg.max_sequence_length);
        let chunk_attention = req.memory.is_some_and(|memory| memory.chunk_attention);
        let attention_budget = if chunk_attention {
            req.memory
                .and_then(|memory| memory.attention_chunk_size)
                .unwrap_or(memory_strategy::ATTENTION_CHUNK_SIZE) as u64
        } else {
            candle_gen::ATTN_SCORES_BUDGET as u64
        };
        let attention_plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(
            attention_budget,
            false,
        ));
        let attention_plan = if chunk_attention {
            attention_plan.with_cancel(&req.cancel)
        } else {
            attention_plan
        };
        let transformer_window = req
            .memory
            .and_then(|memory| memory.transformer_window_size)
            .map(|window| window as usize)
            .unwrap_or(memory_strategy::DEFAULT_TRANSFORMER_WINDOW);

        let sigmas = run.plan().denoise_sigmas();
        let spans = run.plan().denoise_spans();
        let sigma_0 = sigmas[0] as f64;
        let pag = descriptor(self.variant)
            .capabilities
            .resolve_pag(self.variant.id(), req)?;
        candle_gen::execution::policy(
            "flux2.pag",
            serde_json::to_value(&pag).unwrap_or(serde_json::Value::Null),
        );
        // Active NAG reads the encoded negative caption inside the positive forward; CFG is off.
        let nag = descriptor(self.variant).capabilities.resolve_nag(req)?;
        let (negative, nag_negative) = match (nag, negative) {
            (Some(config), Some(negative)) => (None, Some((negative, config))),
            // Never run an advertised NAG request unguided.
            (Some(_), None) => {
                return Err(CandleError::Msg(
                    "flux2: active NAG requires the encoded negative caption".into(),
                ))
            }
            (None, negative) => (negative, None),
        };
        let nag_negative_ids = nag_negative
            .map(|(negative, _)| negative.dim(1).map(pipeline::prepare_text_ids))
            .transpose()?;
        if let Some(low_res_report) = run
            .plan()
            .low_res_start_execution_report("f32", 4, "base_dit")
            .map_err(CandleError::from)?
        {
            candle_gen::execution::policy(
                "flux2.low_res_start",
                serde_json::to_value(&low_res_report).unwrap_or(serde_json::Value::Null),
            );
        }
        let canonical_solver =
            candle_gen::gen_core::sampling::canonical_solver_or_euler(Some(run.plan().sampler()));
        let total_steps = sigmas.len().saturating_sub(1);
        let low_res_plan = run.plan().low_res_start().copied();

        run.images_with_denoise_phases(
            on_progress,
            |seed| {
                let noise =
                    pipeline::create_noise(&self.cfg, seed, phase0_w, phase0_h, &self.device)?;
                match clean_init {
                    Some(clean) => Ok(((clean * (1.0 - sigma_0))? + (&noise * sigma_0)?)?),
                    None => Ok(noise),
                }
            },
            |seed, latents, on_progress| {
                let mut eval_idx = 0usize;
                let preview = preview::hook_for_plan(&req.preview, vae, run.plan());
                candle_gen::run_flow_sampler_spans(
                    Some(run.plan().sampler()),
                    TimestepConvention::Sigma,
                    sigmas,
                    &spans,
                    Some(run),
                    false,
                    latents,
                    seed,
                    &req.cancel,
                    on_progress,
                    Some(&preview),
                    |latents, sigma| -> CResult<Tensor> {
                        let ts = sigma * 1000.0;
                        let latent_tokens = latents.dim(1)?;
                        let step_idx = flux2_pag_step_index_for_eval(
                            canonical_solver,
                            &mut eval_idx,
                            total_steps,
                            low_res_plan,
                            phase0_tokens,
                            latent_tokens,
                        );
                        let step_pag = pag
                            .as_ref()
                            .map_or(0.0, |p| p.step_scale(step_idx, total_steps));
                        let pag_layers = pag
                            .as_ref()
                            .map_or(&[][..], |p| p.step_layers(step_idx, total_steps));
                        let step_img_ids = match &phase0_img_ids {
                            Some(ids) if latent_tokens == phase0_tokens => ids.as_slice(),
                            _ => img_ids.as_slice(),
                        };
                        let step_target_seq = step_img_ids.len();
                        let step_nag = nag_negative.zip(nag_negative_ids.as_deref()).map(
                            |((negative, config), negative_ids)| transformer::Flux2Nag {
                                negative,
                                negative_ids,
                                target_rows: step_target_seq,
                                config,
                            },
                        );
                        let out = if embedded_guidance {
                            let pos = transformer.forward_with_memory_pag(
                                latents,
                                prompt_embeds,
                                step_img_ids,
                                &txt_ids,
                                ts,
                                Some(guidance),
                                attention_plan,
                                transformer_window,
                                &req.cancel,
                                None,
                                step_nag,
                            )?;
                            if step_pag > 0.0 {
                                let pert = transformer.forward_with_memory_pag(
                                    latents,
                                    prompt_embeds,
                                    step_img_ids,
                                    &txt_ids,
                                    ts,
                                    Some(guidance),
                                    attention_plan,
                                    transformer_window,
                                    &req.cancel,
                                    Some((pag_layers, step_target_seq)),
                                    None,
                                )?;
                                (&pos + ((&pos - &pert)? * step_pag as f64)?)?
                            } else {
                                pos
                            }
                        } else {
                            let v = transformer.forward_with_memory_pag(
                                latents,
                                prompt_embeds,
                                step_img_ids,
                                &txt_ids,
                                ts,
                                None,
                                attention_plan,
                                transformer_window,
                                &req.cancel,
                                None,
                                step_nag,
                            )?;
                            let base = match negative {
                                Some(neg) => {
                                    let vn = transformer.forward_with_memory_pag(
                                        latents,
                                        neg,
                                        step_img_ids,
                                        &txt_ids,
                                        ts,
                                        None,
                                        attention_plan,
                                        transformer_window,
                                        &req.cancel,
                                        None,
                                        None,
                                    )?;
                                    (&vn + ((&v - &vn)? * guidance as f64)?)?
                                }
                                None => v.clone(),
                            };
                            if step_pag > 0.0 {
                                let v_pert = transformer.forward_with_memory_pag(
                                    latents,
                                    prompt_embeds,
                                    step_img_ids,
                                    &txt_ids,
                                    ts,
                                    None,
                                    attention_plan,
                                    transformer_window,
                                    &req.cancel,
                                    Some((pag_layers, step_target_seq)),
                                    None,
                                )?;
                                (&base + ((&v - &v_pert)? * step_pag as f64)?)?
                            } else {
                                base
                            }
                        };
                        observe_consumed_guidance(guidance, embedded_guidance, negative.is_some());
                        Ok(out)
                    },
                )
            },
            |_seed, latents, on_progress| {
                on_progress(Progress::Decoding);
                let packed = pipeline::unpack_latents(&latents, req.width, req.height)?;
                let decoded = match pid_decoder {
                    Some(pid) => {
                        candle_gen::ensure_decoder_layout(
                            Some(&candle_gen::gen_core::FLUX2_PACKED_LATENT_SPACE),
                            pid,
                        )?;
                        pid.decode(&packed)?
                    }
                    None if req.memory.is_some_and(|memory| memory.tile_vae_decode) => {
                        let memory = req.memory.expect("guarded above");
                        <Flux2Vae as candle_gen::codecs::LatentCodec>::decode_tiled(
                            vae,
                            &packed,
                            &candle_gen::gen_core::tiling::TilingConfig::spatial_only(
                                memory
                                    .decode_tile_edge
                                    .unwrap_or(memory_strategy::DECODE_TILE_EDGE)
                                    as i32,
                                memory
                                    .decode_overlap
                                    .unwrap_or(memory_strategy::DECODE_OVERLAP)
                                    as i32,
                            ),
                            Some(&req.cancel),
                        )?
                    }
                    None => vae.decode_packed(&packed)?,
                };
                to_image(&decoded)
            },
        )
    }
}

pub(crate) fn flux2_pag_step_index_for_eval(
    canonical_solver: candle_gen::gen_core::sampling::Solver,
    eval_idx: &mut usize,
    total_steps: usize,
    low_res_plan: Option<candle_gen::gen_core::ResolvedLowResStartPlan>,
    phase0_tokens: usize,
    latent_tokens: usize,
) -> usize {
    let candidate_step = candle_gen::gen_core::sampling::step_index_for_eval(
        canonical_solver,
        *eval_idx,
        total_steps,
    );
    let is_boundary_endpoint_eval =
        low_res_plan.is_some_and(|lr| latent_tokens == phase0_tokens && candidate_step >= lr.k);
    if is_boundary_endpoint_eval {
        low_res_plan.map_or(candidate_step, |lr| lr.k)
    } else {
        *eval_idx += 1;
        candidate_step
    }
}

/// Map a decoded `[1, 3, H, W]` tensor in `[-1, 1]` to an RGB8 [`Image`].
pub(crate) fn to_image(decoded: &Tensor) -> CResult<Image> {
    let scaled = ((decoded.clamp(-1f32, 1f32)? + 1.0)? * 127.5)?;
    let img = candle_gen::round_rgb8(&scaled)?;
    let img = img.i(0)?.to_device(&Device::Cpu)?;
    let (c, h, w) = img.dims3()?;
    if c != 3 {
        return Err(CandleError::Msg(format!("expected 3 channels, got {c}")));
    }
    let pixels = img.permute((1, 2, 0))?.flatten_all()?.to_vec1::<u8>()?;
    Ok(Image {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

/// Serialize one bespoke-provider request and always synchronize its device before releasing the
/// lifecycle lock. The request error wins when both execution and synchronization fail: callers
/// must see cancellation/model failures, while a successful request still fails closed when its
/// final device fence does not complete.
pub(crate) fn sync_device(device: &Device) -> candle_gen::candle_core::Result<()> {
    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
        &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
    )
    .map_err(|err| match err {
        CandleError::Candle(ce) => ce,
        other => candle_gen::candle_core::Error::Msg(other.to_string()),
    })
}

pub(crate) fn run_bespoke_request<T>(
    lifecycle: &std::sync::Mutex<()>,
    run: impl FnOnce() -> CResult<T>,
    synchronize: impl FnOnce() -> candle_gen::candle_core::Result<()>,
) -> CResult<T> {
    let _lifecycle = candle_gen::lock_recover(lifecycle);
    let result = run();
    let synchronized = synchronize().map_err(CandleError::Candle);
    match (result, synchronized) {
        (Err(error), _) => Err(error),
        (Ok(_), Err(error)) => Err(error),
        (Ok(value), Ok(())) => Ok(value),
    }
}

/// Record the scalar and branch that a successful denoiser evaluation actually consumed.
fn observe_consumed_guidance(guidance: f32, embedded: bool, negative: bool) {
    let mode = if embedded {
        "embedded"
    } else if negative {
        "classifier_free"
    } else {
        "classifier_free_off"
    };
    candle_gen::execution::policy("flux2.guidance_mode", mode.into());
    candle_gen::execution::f32_policy("flux2.guidance", guidance);
}

/// Complete a direct FLUX.2 image only after its legacy execution and device fence succeed.
/// `missing_fact` names a route-local observation gap rather than filling it from submitted knobs.
#[cfg(test)]
pub(crate) fn complete_bespoke_image(
    descriptor: &ModelDescriptor,
    cancel: &gen_core::CancelFlag,
    route: &'static str,
    missing_fact: &'static str,
    run: impl FnOnce() -> CResult<gen_core::Image>,
) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
    complete_bespoke_image_with_pag(descriptor, cancel, route, missing_fact, || {
        Ok((run()?, None))
    })
}

#[cfg(test)]
pub(crate) fn complete_bespoke_image_with_pag(
    descriptor: &ModelDescriptor,
    cancel: &gen_core::CancelFlag,
    route: &'static str,
    missing_fact: &'static str,
    run: impl FnOnce() -> CResult<(gen_core::Image, Option<gen_core::PagExecutionReport>)>,
) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
    complete_bespoke_image_with_guidance(descriptor, cancel, route, missing_fact, || {
        let (image, pag) = run()?;
        Ok((image, pag, None))
    })
}

/// The PAG and NAG execution reports of one bespoke render.
pub(crate) type GuidanceReports = (
    Option<gen_core::PagExecutionReport>,
    Option<gen_core::NagExecutionReport>,
);

/// [`complete_bespoke_image_with_pag`] that also reports the render's NAG execution.
pub(crate) fn complete_bespoke_image_with_guidance(
    descriptor: &ModelDescriptor,
    cancel: &gen_core::CancelFlag,
    route: &'static str,
    missing_fact: &'static str,
    run: impl FnOnce() -> CResult<(
        gen_core::Image,
        Option<gen_core::PagExecutionReport>,
        Option<gen_core::NagExecutionReport>,
    )>,
) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
    let attempt = candle_gen::execution::Attempt::begin();
    candle_gen::execution::policy("direct_route", route.into());
    candle_gen::execution::unavailable(missing_fact);
    let (image, pag, nag) = run().map_err(gen_core::Error::from)?;
    if cancel.is_cancelled() {
        return Err(gen_core::Error::Canceled);
    }
    let output = gen_core::GenerationOutput::Images(vec![image]);
    let execution = attempt.finish_image(descriptor, &output);
    let mut report = gen_core::GenerationReport::from_output(output);
    report.pag = pag;
    report.nag = nag;
    gen_core::generator::CompletedGeneration::new(report, execution, descriptor)
}

#[cfg(test)]
mod direct_completion_tests {
    use super::*;
    use gen_core::generator::{ExecutionFact, ExecutionIdentity};

    fn image(width: u32) -> Image {
        Image {
            width,
            height: 1,
            pixels: vec![0; width as usize * 3],
        }
    }

    fn guidance_policy(variant: Flux2Variant, guidance: f32, negative: bool) -> serde_json::Value {
        let descriptor = descriptor(variant);
        let completed = candle_gen::execution::capture_direct(
            &descriptor,
            &gen_core::CancelFlag::default(),
            || {
                candle_gen::execution::runtime(&Device::Cpu, DType::F32);
                candle_gen::execution::schedule("euler", &[1.0, 0.0], "flow");
                candle_gen::execution::rng_scheme("test");
                candle_gen::execution::draw("noise", 7, 0);
                observe_consumed_guidance(guidance, variant.uses_embedded_guidance(), negative);
                Ok(GenerationOutput::Images(vec![image(1)]))
            },
        )
        .unwrap();
        let ExecutionFact::Resolved { value } =
            &completed.execution.resolved().unwrap().quality_policy
        else {
            panic!("expected a resolved quality policy")
        };
        value.clone()
    }

    #[test]
    fn consumed_guidance_scalar_and_branch_distinguish_execution_identities() {
        let dev_three = guidance_policy(Flux2Variant::Dev, 3.0, false);
        let dev_four = guidance_policy(Flux2Variant::Dev, 4.0, false);
        assert_ne!(dev_three, dev_four);
        assert_eq!(
            dev_three["operations"]["flux2.guidance"][0]["value"],
            "f32:40400000"
        );
        assert_eq!(
            dev_three["operations"]["flux2.guidance_mode"][0]["value"],
            "embedded"
        );

        let klein_off = guidance_policy(Flux2Variant::Klein9b, 1.0, false);
        let klein_cfg = guidance_policy(Flux2Variant::Klein9b, 3.0, true);
        assert_ne!(klein_off, klein_cfg);
        assert_eq!(
            klein_off["operations"]["flux2.guidance_mode"][0]["value"],
            "classifier_free_off"
        );
        assert_eq!(
            klein_cfg["operations"]["flux2.guidance_mode"][0]["value"],
            "classifier_free"
        );
    }

    #[test]
    fn direct_completion_binds_success_and_drops_error_retry_and_cancellation_state() {
        let descriptor = descriptor_dev();
        let cancel = gen_core::CancelFlag::default();
        let missing = "candle-gen-flux2/src/edit_provider.rs: no complete decoder receipt";
        let first = complete_bespoke_image(
            &descriptor,
            &cancel,
            "flux2/edit_provider/generate",
            missing,
            || Ok(image(2)),
        )
        .unwrap();
        assert!(
            matches!(first.execution, ExecutionIdentity::Unavailable { reason } if reason.missing_facts.iter().any(|fact| fact.contains(missing)))
        );
        assert!(
            matches!(first.generation.output, Some(GenerationOutput::Images(images)) if images[0].width == 2)
        );

        assert!(complete_bespoke_image(
            &descriptor,
            &cancel,
            "flux2/edit_provider/generate",
            missing,
            || { Err(CandleError::Msg("test failure".into())) }
        )
        .is_err());
        let retry = complete_bespoke_image(
            &descriptor,
            &cancel,
            "flux2/edit_provider/generate",
            missing,
            || Ok(image(4)),
        )
        .unwrap();
        assert!(
            matches!(retry.generation.output, Some(GenerationOutput::Images(images)) if images[0].width == 4)
        );

        let canceled = gen_core::CancelFlag::default();
        let signal = canceled.clone();
        let result = complete_bespoke_image(
            &descriptor,
            &canceled,
            "flux2/control_provider/generate",
            missing,
            || {
                signal.cancel();
                Ok(image(8))
            },
        );
        assert!(matches!(result, Err(gen_core::Error::Canceled)));
    }
}

/// A loaded candle FLUX.2 generator. The shared residency owner holds either the warm phase pair or
/// the deferred per-request loaders.
pub struct Flux2Generator {
    descriptor: ModelDescriptor,
    pipe: Pipeline,
    residency: Flux2Residency,
    lifecycle: std::sync::Mutex<()>,
    stream_cancel: Arc<std::sync::Mutex<gen_core::CancelFlag>>,
    bounded_host_decode: Arc<std::sync::Mutex<bool>>,
    loaded_quant: Option<Quant>,
    memory_strategy: Option<gen_core::MemoryProviderContract>,
    memory_admission: memory_strategy::Flux2AdmissionRegistry,
    load_binding: Option<gen_core::RenderLoadBinding>,
}

impl Flux2Generator {
    fn observe_loaded(&self) {
        candle_gen::execution::unobserved_adapters(
            self.pipe.adapters.len(),
            "candle-gen-flux2/src/lib.rs",
        );
        candle_gen::execution::policy(
            "loaded/loaded_quant",
            format!("{:?}", self.loaded_quant).into(),
        );
        if self.pipe.comfyui_dit.is_some() {
            candle_gen::execution::unavailable(
                "candle-gen-flux2/src/lib.rs: imported ComfyUI DiT remapping and in-memory dequantization have no complete execution receipt",
            );
        }
    }
}

pub(crate) fn base_schedule_for_request(
    variant: Flux2Variant,
    req: &GenerationRequest,
) -> gen_core::Result<Vec<f32>> {
    let steps = req
        .steps
        .map(|s| s as usize)
        .unwrap_or(variant.default_steps() as usize);
    let mu = pipeline::compute_mu(pipeline::image_seq_len(req.width, req.height), steps);
    let native = pipeline::schedule(steps, req.width, req.height);
    let mut sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        mu,
        steps,
        &native,
    )
    .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
    if req.source_image.is_some() {
        let (_, truncated) = gen_core::resolve_img2img_truncated_schedule(&sigmas, req.strength)?;
        sigmas = truncated;
    }
    Ok(sigmas)
}

pub(crate) fn validate_base_request(
    variant: Flux2Variant,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    let id = variant.id();
    let desc = descriptor(variant);
    desc.capabilities.validate_request(id, req)?;
    if req.prompt.is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{id}: prompt must not be empty"
        )));
    }
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg(format!(
            "{id}: steps must be >= 1 (an explicit 0 renders undenoised noise)"
        )));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "{id}: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    if req.features.low_res_start.is_some() || req.source_image.is_some() {
        let sigmas = base_schedule_for_request(variant, req)?;
        let executed_steps = sigmas.len().saturating_sub(1);
        if let Some(spec) = &req.features.low_res_start {
            spec.resolve_for_descriptor(&desc, req, executed_steps, SIZE_MULTIPLE)?;
        }
    }
    Ok(())
}

pub(crate) fn compile_base_plan(
    variant: Flux2Variant,
    req: &GenerationRequest,
) -> gen_core::Result<gen_core::RenderPlan> {
    validate_base_request(variant, req)?;
    let sigmas = base_schedule_for_request(variant, req)?;
    let executed_steps = sigmas.len().saturating_sub(1);
    let guidance = req.guidance.unwrap_or(variant.default_guidance());
    gen_core::RenderPlan::base_image(
        &descriptor(variant),
        req,
        gen_core::render::PackedImagePass {
            pixel_stride: SIZE_MULTIPLE,
            token_width: 128,
            sampler: req.sampler.as_deref().unwrap_or("euler"),
            guidance,
            sigmas,
            executed_steps,
            capture_sigma: 0.0,
        },
    )
}

pub fn compile_conditioned_plan(
    variant: Flux2Variant,
    descriptor: &ModelDescriptor,
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<gen_core::RenderPlan> {
    descriptor
        .capabilities
        .validate_request(descriptor.id, req)?;
    if req.prompt.trim().is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{}: prompt must not be empty",
            descriptor.id
        )));
    }
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg(format!(
            "{}: steps must be >= 1",
            descriptor.id
        )));
    }
    let sigmas = base_schedule_for_request(variant, req)?;
    let executed_steps = sigmas.len().saturating_sub(1);
    if let Some(low_res) = &req.features.low_res_start {
        low_res.resolve_for_descriptor(descriptor, req, executed_steps, SIZE_MULTIPLE)?;
    }
    let guidance = req.guidance.unwrap_or(variant.default_guidance());
    gen_core::RenderPlan::packed_image_trajectory(
        descriptor,
        req,
        gen_core::render::PackedImagePass {
            pixel_stride: SIZE_MULTIPLE,
            token_width: 128,
            sampler: req.sampler.as_deref().unwrap_or("euler"),
            guidance,
            sigmas,
            executed_steps,
            capture_sigma: 0.0,
        },
    )
    .map(|plan| plan.bind_load(spec))
}

fn validate_preload_pid(
    spec: &LoadSpec,
    req: &GenerationRequest,
    variant: Flux2Variant,
) -> gen_core::Result<()> {
    if !req.use_pid() {
        return Ok(());
    }
    if spec.pid.is_none() {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: use_pid was requested but no PiD decoder is loaded (load with LoadSpec::pid)",
            variant.id()
        )));
    }
    if req.pid_capture_sigma().is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: pid_capture_sigma (from_ldm early-stop) is not wired for this latent space yet",
            variant.id()
        )));
    }
    Ok(())
}

fn compile_klein_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    validate_load_spec(Flux2Variant::Klein9b, spec)?;
    validate_preload_pid(spec, req, Flux2Variant::Klein9b)?;
    compile_base_plan(Flux2Variant::Klein9b, req).map(|plan| Some(plan.bind_load(spec)))
}

fn compile_dev_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    validate_load_spec(Flux2Variant::Dev, spec)?;
    validate_preload_pid(spec, req, Flux2Variant::Dev)?;
    compile_base_plan(Flux2Variant::Dev, req).map(|plan| Some(plan.bind_load(spec)))
}

impl Generator for Flux2Generator {
    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_with(self, req, on_progress, || {
            self.observe_loaded();
        })
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    /// The **three correlated facts** about a klein universal single-file import (sc-21484, epic
    /// E8), tied to the verified source binding: what the source stores (per-codec tensor counts
    /// and source bytes), what this host can execute natively, and what actually materialized —
    /// split per execution representation and measured off the shared reader, never copied from the
    /// plan.
    ///
    /// **This is the trait surface a worker holds** (sc-11045 fix round, BLOCKER 1): the previous
    /// revision defined an *inherent* method of the same name and never overrode the trait, so a
    /// `Box<dyn Generator>` got the default `None` while the inherent method shadowed the trait
    /// for concrete-type calls — hiding the gap from naive tests. The inherent method is gone;
    /// there is exactly one accessor, and the UFCS-pinned test calls it through the trait.
    ///
    /// `None` on every route with no single planned source file: the resident-directory load, the
    /// dev ComfyUI single file (a provider-local converter, not the plan seam), and a klein
    /// pipeline whose DiT has not been materialized yet.
    fn checkpoint_weight_facts(&self) -> Option<gen_core::CheckpointWeightFacts> {
        self.pipe.klein_facts.facts()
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
        if let Err(error) = memory_strategy::validate_registered_generator_context(context) {
            self.memory_admission.clear_approval();
            return gen_core::MemorySafetyDecision::rejected(error);
        }
        match memory_strategy::admission_safety_check(contract, context, self.loaded_quant) {
            gen_core::MemorySafetyDecision::Accept => {
                gen_core::MemorySafetyDecision::from_validation(
                    self.memory_admission.approve(context),
                )
            }
            rejected @ gen_core::MemorySafetyDecision::Reject { .. } => {
                self.memory_admission.clear_approval();
                rejected
            }
        }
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
        memory_strategy::validate_context(contract, context, self.loaded_quant)?;
        memory_strategy::validate_registered_generator_context(context)?;
        memory_strategy::prepare_execution_with_lifetimes(
            self.descriptor.id,
            self.pipe.device.clone(),
            contract,
            context,
            memory_strategy::flux2_component_lifetimes(self.pipe.variant),
            Some(self.memory_admission.clone()),
        )
        .map(Some)
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_base_request(self.pipe.variant, req)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_report(req, on_progress)?
            .output
            .ok_or_else(|| gen_core::Error::Msg("FLUX.2 base render produced no images".into()))
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let plan = compile_base_plan(self.pipe.variant, req)?;
        self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)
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
        let (report_res, step_cache) =
            candle_gen::step_cache::with_step_cache(req.step_cache, || {
                self.generate_planned_inner(req, plan, execution, observer, on_progress)
            });
        let mut report = report_res?;
        report.step_cache = step_cache;
        Ok(report)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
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
}

impl Flux2Generator {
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
        if let Some(loaded) = &self.load_binding {
            plan.check_load(loaded)?;
        }
        // Admission binds the caller's request, including its address. Consume it before
        // resolving defaults into an internal clone; that clone is not a second request.
        let _lifecycle = candle_gen::lock_recover(&self.lifecycle);
        self.memory_admission.consume_for_generate(req)?;
        let effective_memory = execution
            .and_then(|exec| exec.effective_memory_for(req))
            .or(req.memory);
        // Resolve an omitted seed once for the whole request. The same value must drive both the
        // autoregressive caption sampler and diffusion so the persisted recipe is reproducible.
        let mut resolved_req = req.clone();
        resolved_req.seed = Some(plan.base_seed());
        resolved_req.memory = effective_memory;
        let req = &resolved_req;
        let stage_residency = effective_memory.is_some_and(|memory| memory.stage_residency);
        let stream_transformer_blocks =
            effective_memory.is_some_and(|memory| memory.stream_transformer_blocks);
        if effective_memory.is_some_and(|memory| {
            memory.tile_vae_decode || memory.chunk_attention || memory.stream_transformer_blocks
        }) && !stage_residency
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: constrained strategies require request-scoped staged residency",
                self.descriptor.id
            )));
        }
        if req.use_pid()
            && effective_memory.is_some_and(|memory| {
                memory.tile_vae_decode || memory.chunk_attention || memory.stream_transformer_blocks
            })
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: optimized native-VAE strategies do not support PiD decode",
                self.descriptor.id
            )));
        }
        if stream_transformer_blocks && self.memory_strategy.is_none() {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: streamed blocks require the CUDA memory contract",
                self.descriptor.id
            )));
        }
        *candle_gen::lock_recover(&self.stream_cancel) = req.cancel.clone();
        *candle_gen::lock_recover(&self.bounded_host_decode) =
            effective_memory.is_some_and(|memory| memory.tile_vae_decode);
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(exec.observer().with_decode_validator(
                memory_strategy::decode_validator_for_provider(self.descriptor.id)?,
            )),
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
            memory_strategy::flux2_component_lifetimes(self.pipe.variant),
            stage_residency,
            stream_transformer_blocks,
        )?;
        let images = driver.run_two_phase(
            &req.cancel,
            req.use_pid(),
            on_progress,
            |text| {
                if req.use_pid() || req.source_image.is_some() {
                    run.begin_conditioning()?;
                    self.pipe.encode_phase(text, req, plan.guidance())
                } else {
                    run.encode(|| {
                        let encoded = self.pipe.encode_phase(text, req, plan.guidance())?;
                        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                            &candle_gen::exec_policy::CandleExecPolicy::new(
                                self.pipe.device.clone(),
                            ),
                        )?;
                        Ok::<_, candle_gen::CandleError>(encoded)
                    })
                }
            },
            |_| {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.pipe.device.clone()),
                )
            },
            |heavy, encoded, on_progress| {
                let result = self
                    .pipe
                    .render_phase(heavy, req, &run, encoded, on_progress);
                candle_gen::synchronize_result(&self.pipe.device, result)
            },
        );
        *candle_gen::lock_recover(&self.bounded_host_decode) = false;
        *candle_gen::lock_recover(&self.stream_cancel) = gen_core::CancelFlag::default();
        let images = images?;
        let steps = plan.denoise_sigmas().len().saturating_sub(1) as u32;
        let mut report = gen_core::GenerationReport::from_output(GenerationOutput::Images(images));
        report.pag = self
            .descriptor
            .capabilities
            .resolve_pag(self.descriptor.id, req)?
            .map(|p| p.execution_report(steps));
        report.nag = self
            .descriptor
            .capabilities
            .resolve_nag(req)?
            .map(|nag| nag.execution_report(steps));
        report.low_res_start = plan.low_res_start_execution_report("f32", 4, "base_dit")?;
        Ok(report)
    }
}

/// Primary typed route declaration for a Candle FLUX.2 base variant (`SW-6979`, `REG-1`).
pub(crate) fn route_base(variant: Flux2Variant) -> gen_core::RouteRecord {
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings = match variant {
        Flux2Variant::Klein9b => gen_core::RouteBindings::generator(descriptor_klein, load_klein)
            .with_render_plan(compile_klein_plan),
        Flux2Variant::Dev => gen_core::RouteBindings::generator(descriptor_dev, load_dev)
            .with_render_plan(compile_dev_plan),
    }
    .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
    .with_memory_runtime_facts(memory_strategy::runtime_facts)
    .with_memory_load_validation(memory_strategy::validate_load);
    #[cfg(feature = "cuda")]
    {
        bindings = match variant {
            Flux2Variant::Klein9b => bindings
                .with_memory_registration(KLEIN_MEMORY_REGISTRATION)
                .with_memory_execution_registration(KLEIN_MEMORY_EXECUTION),
            Flux2Variant::Dev => bindings
                .with_memory_registration(DEV_MEMORY_REGISTRATION)
                .with_memory_execution_registration(DEV_MEMORY_EXECUTION),
        };
    }

    let text_encoder_name = match variant {
        Flux2Variant::Klein9b => "qwen3_8b",
        Flux2Variant::Dev => "mistral3_24b",
    };

    gen_core::RouteRecord {
        route_id: variant.id(),
        family: "flux2",
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new(
                    text_encoder_name,
                    Some(512),
                )],
                encoder_contract: Some(variant.encoder_contract()),
                max_prompt_tokens: None,
                supports_caption_overflow_policy: false,
                // FLUX.2-dev owns the native Mistral3/Pixtral caption-upsample path. Klein and
                // strict control descriptors remain false and fail closed before loading weights.
                supports_prompt_enhancement: variant.is_dev(),
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                // dev is guidance-distilled (embedded scalar, no negative pass); klein runs a
                // classifier-free negative pass when guidance > 1.
                supports_negative_prompt: !variant.uses_embedded_guidance(),
                modules: vec![],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                // Curated sampler/scheduler menu (epic 7114 P4, sc-7123). The legacy
                // `flow_match_euler` scheduler alias is retained and falls back to the native
                // schedule via the N3 path.
                samplers: candle_gen::curated_sampler_names(),
                schedulers: candle_gen::menu_with_aliases(
                    candle_gen::curated_scheduler_names(),
                    &["flow_match_euler"],
                ),
                guidance_methods: vec![],
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                // FLUX.2 uses the empirical-mu shifted flow-match schedule.
                requires_sigma_shift: true,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("flux2_mmdit")
                    .with_low_res_start()
                    .with_pag(variant.pag_capability())
                    .with_nag(variant.nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("flux2_ae"),
                output_latent_space: Some(&candle_gen::gen_core::FLUX2_PACKED_LATENT_SPACE),
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: Some(128),
                tiling_law: Some(&candle_gen::gen_core::KL2D_FLUX2_TILING_LAW),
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
                "flux2-candle",
                "transformer",
                gen_core::adapter_routing::families::flux2_canonical_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        [text_encoder_name],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["flux2_mmdit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["flux2_ae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::flux2_weight_plan(variant)),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            memory_contract: Some(memory_strategy::memory_contract_spec(variant)),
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
            steps: Some(variant.default_steps()),
            guidance: Some(variant.default_guidance()),
            sampler: Some("euler"),
            schedule: None,
            shift: None,
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings,
    }
}

pub(crate) fn route_for_id(provider_id: &str) -> gen_core::Result<gen_core::RouteRecord> {
    match provider_id {
        config::FLUX2_DEV_ID => Ok(route_base(Flux2Variant::Dev)),
        config::FLUX2_KLEIN_9B_ID => Ok(route_base(Flux2Variant::Klein9b)),
        _ => Err(gen_core::Error::Unsupported(format!(
            "unknown FLUX.2 memory provider {provider_id}"
        ))),
    }
}

/// The txt2img descriptor for `variant`, computed from `route_base`.
fn descriptor(variant: Flux2Variant) -> ModelDescriptor {
    route_base(variant).compute_descriptor()
}

/// FLUX.2-klein-9b txt2img descriptor (the surface sc-3695 wired).
pub fn descriptor_klein() -> ModelDescriptor {
    descriptor(Flux2Variant::Klein9b)
}

/// FLUX.2-dev txt2img descriptor (epic 6564 story 1): the guidance-distilled 32B flagship.
pub fn descriptor_dev() -> ModelDescriptor {
    descriptor(Flux2Variant::Dev)
}

fn generator_from_pipeline(
    pipe: Pipeline,
    memory_spec: Option<&LoadSpec>,
) -> gen_core::Result<Flux2Generator> {
    let variant = pipe.variant;
    let resident_pipe = pipe.clone();
    let resident_file_spec = memory_spec.cloned();
    let text_pipe = pipe.clone();
    let text_file_spec = memory_spec.cloned();
    let heavy_pipe = pipe.clone();
    let heavy_file_spec = memory_spec.cloned();
    let stream_cancel = Arc::new(std::sync::Mutex::new(gen_core::CancelFlag::default()));
    let heavy_cancel = stream_cancel.clone();
    let bounded_host_decode = Arc::new(std::sync::Mutex::new(false));
    let heavy_bounded_host_decode = bounded_host_decode.clone();
    let residency = Flux2Residency::request_scoped_with_resident(
        move |_| {
            let comps = match &resident_file_spec {
                Some(spec) => spec.read_files_unchanged(spec.file_source_paths(), || {
                    resident_pipe.load_components()
                })?,
                None => resident_pipe.load_components()?,
            };
            Ok((
                TextPhase::Resident(comps.clone()),
                HeavyPhase::Resident(comps),
            ))
        },
        move |_| {
            let build = || {
                Ok::<_, CandleError>(SeqText {
                    te: text_pipe.load_te_seq()?,
                    tokenizer: text_pipe.build_tokenizer()?,
                    upsampler: text_pipe.load_caption_upsampler(false)?,
                })
            };
            let text = match &text_file_spec {
                Some(spec) => spec.read_files_unchanged(spec.file_source_paths(), build)?,
                None => build()?,
            };
            Ok(TextPhase::Sequential(Box::new(text)))
        },
        move |use_pid, stream_transformer_blocks| {
            let heavy = match &heavy_file_spec {
                Some(spec) => spec.read_files_unchanged(spec.file_source_paths(), || {
                    heavy_pipe.load_heavy_seq_with_memory(
                        use_pid,
                        stream_transformer_blocks,
                        *candle_gen::lock_recover(&heavy_bounded_host_decode),
                        &candle_gen::lock_recover(&heavy_cancel),
                    )
                })?,
                None => heavy_pipe.load_heavy_seq_with_memory(
                    use_pid,
                    stream_transformer_blocks,
                    *candle_gen::lock_recover(&heavy_bounded_host_decode),
                    &candle_gen::lock_recover(&heavy_cancel),
                )?,
            };
            Ok(HeavyPhase::Sequential(Box::new(heavy)))
        },
    );
    let loaded_quant = match memory_spec {
        Some(spec) => memory_strategy::resolved_quant(spec)?,
        None => pipe.quant,
    };
    #[cfg(any(feature = "cuda", test))]
    let memory_strategy = memory_spec
        .map(|spec| memory_strategy::contract_for_variant(variant, spec))
        .transpose()?;
    #[cfg(not(any(feature = "cuda", test)))]
    let memory_strategy = None;
    Ok(Flux2Generator {
        descriptor: descriptor(variant),
        pipe,
        residency,
        lifecycle: std::sync::Mutex::new(()),
        stream_cancel,
        bounded_host_decode,
        loaded_quant,
        memory_strategy,
        memory_admission: memory_strategy::Flux2AdmissionRegistry::new(variant.id()),
        load_binding: memory_spec.map(gen_core::RenderLoadBinding::from_spec),
    })
}

/// Construct a lazy candle FLUX.2 generator for `variant`. A [`WeightsSource::Dir`] points at the
/// complete diffusers snapshot (`text_encoder/`, `transformer/`, `vae/`, `tokenizer/`). `flux2_dev`
/// additionally accepts an imported ComfyUI DiT as [`WeightsSource::File`] when the companion snapshot
/// is supplied under [`BASE_SNAPSHOT_COMPONENT`]. The same registry provider, cache identity, fit gate,
/// PiD plumbing, and memory contract are used for both sources. `flux2_klein_9b` accepts a universal
/// BFL-keyed transformer single file as [`WeightsSource::File`] (sc-21485), consumed through the shared
/// logical-weight plan (dense bf16 or NVFP4-mixed; no load-time quant fold).
/// `spec.quantize` (Q4/Q8) is honored by BOTH variants — each component staged dense in CPU RAM
/// then folded onto the GPU: **dev** quantizes the 32B DiT + the ~24B Mistral TE (neither fits dense);
/// **klein** (sc-11031) quantizes ONLY the 9B DiT and keeps its 8B Qwen3 TE dense bf16 (epic 8506
/// DENSE_TE, `Pipeline::te_quant`). Without quant both load fully dense (klein's bf16 tier; dev is
/// fixture-only there — the full 32B needs the quant).
fn load_variant(variant: Flux2Variant, spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    // sc-11045 fix round (MAJOR 7, the krea `build()` precedent): refuse an adapter-bearing load
    // against a descriptor that does not advertise adapter support — the shape an imported-model
    // route takes when its binding declares `inherit_adapters = false` and the registry withdraws
    // `supports_lora`/`supports_lokr`. A typed refusal here is the difference between a capability
    // error and a silently un-adapted render, and it runs before the weights are touched because
    // the answer does not depend on them.
    let route_descriptor = descriptor(variant);
    gen_core::reject_unsupported_adapters(
        route_descriptor.id,
        &route_descriptor.capabilities,
        spec.adapters.len(),
    )?;
    Ok(Box::new(load_variant_concrete(variant, spec)?))
}

pub(crate) fn validate_load_spec(
    variant: Flux2Variant,
    spec: &LoadSpec,
) -> gen_core::Result<Option<Quant>> {
    spec.validate_prepared_file_pins()?;
    let id = variant.id();
    let _ = gen_core::require_base_snapshot(spec, id)?;
    match &spec.weights {
        WeightsSource::Dir(_) => {
            gen_core::reject_unknown_components(spec, &[], id)?;
        }
        WeightsSource::File(_) => {
            gen_core::reject_unknown_components(spec, &[BASE_SNAPSHOT_COMPONENT], id)?;
        }
    }
    // NOTE: `spec.adapters` is deliberately NOT rejected here — sc-18477 wired candle LoRA/LoKr on
    // this provider, and the specs are threaded through `Pipeline::{load,load_comfyui}` below.
    // `spec.text_encoder` is likewise supported: it resolves through the variant's encoder contract.
    if spec.identity.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {id} does not support identity weights"
        )));
    }
    // Both variants honor Q4/Q8 on-the-fly (CPU-stage dense → quantize-onto-GPU): dev folds the 32B DiT
    // + the ~24B Mistral TE (neither fits the GPU dense), klein (sc-11031) folds ONLY the 9B DiT and
    // keeps the 8B Qwen3 TE DENSE bf16 in every tier (epic 8506 DENSE_TE — see `Pipeline::te_quant`).
    let quant = memory_strategy::resolved_quant(spec)?;
    if quant == Some(Quant::Nvfp4) {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {id} does not support NVFP4 load-time folding"
        )));
    }
    // The klein universal single-file source (sc-21485) carries its own quantization: its NVFP4
    // rows are already packed and refuse a Q4/Q8 re-fold by contract (`AdaptLinear::quantize` on an
    // NVFP4 base is a typed refusal), so a load-time fold request is rejected here by name rather
    // than failing 100+ projections into the load.
    if matches!(spec.weights, WeightsSource::File(_)) && !variant.is_dev() && quant.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id} single-file import is pre-quantized at the source (dense bf16 / NVFP4-mixed); \
             load-time Q4/Q8 folding is not supported for this source"
        )));
    }
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {id} does not support control / IP-adapter / edit yet (txt2img only)"
        )));
    }
    Ok(quant)
}

fn load_variant_concrete(
    variant: Flux2Variant,
    spec: &LoadSpec,
) -> gen_core::Result<Flux2Generator> {
    let id = variant.id();
    let quant = validate_load_spec(variant, spec)?;
    let root = gen_core::require_base_snapshot(spec, id)?.to_path_buf();
    let text_encoder_source = variant.encoder_contract().source_for_load(spec, &root)?;
    let expected_text_encoder_bits = variant.is_dev().then_some(quant).flatten().map(Quant::bits);
    text_encoder_source.load_time_quant_bits(expected_text_encoder_bits, id)?;
    let device = candle_gen::default_device()?;
    let pipe = match &spec.weights {
        WeightsSource::Dir(_) => Pipeline::load_with_text_encoder(
            variant,
            quant,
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
            if variant.is_dev() {
                Pipeline::load_comfyui_with_text_encoder(
                    quant,
                    &root,
                    text_encoder_source,
                    &device,
                    dit,
                    spec.pid.clone(),
                    spec.adapters.clone(),
                )?
            } else {
                Pipeline::load_klein_single_file_with_text_encoder(
                    &root,
                    text_encoder_source,
                    &device,
                    dit,
                    spec.pid.clone(),
                    spec.adapters.clone(),
                )?
            }
        }
    };
    generator_from_pipeline(pipe, Some(spec))
}

/// Construct a lazy candle FLUX.2-**dev** generator that reads its **DiT** in place from an existing
/// ComfyUI fp8-mixed single-file (epic 10451 Phase 2e, sc-10680) — no copy, no re-download.
/// `transformer_file` is the user's `diffusion_models/flux2_dev_fp8mixed.safetensors` (BFL-native keys,
/// inline-scale fp8 MLPs); its keys are remapped + its fp8 weights dequanted (`w = w_fp8·weight_scale`)
/// in memory at component build (`convert::build_comfyui_dit_map`). `snapshot_dir` is a resident
/// FLUX.2-dev diffusers snapshot supplying the Mistral text encoder, VAE, and tokenizer (none of which
/// are in the single DiT file). `quant` (Q4/Q8) folds the dequanted DiT + the Mistral TE onto the GPU —
/// the 32B dev does not fit dense — matching the resident dev path; `None` is fixture-only. txt2img
/// only; user LoRA/LoKr applies to the remapped DiT, while control / edit use their dedicated
/// providers rather than this source-specific entry point. PiD, when requested in the registry
/// `LoadSpec`, follows the same provider lifecycle as the directory-backed path.
pub fn load_from_comfyui_dit(
    transformer_file: impl Into<PathBuf>,
    snapshot_dir: impl Into<PathBuf>,
    quant: Option<Quant>,
    adapters: Vec<gen_core::AdapterSpec>,
) -> gen_core::Result<Box<dyn Generator>> {
    let mut spec = LoadSpec::new(WeightsSource::File(transformer_file.into()))
        .with_component(
            BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(snapshot_dir.into()),
        )
        .with_adapters(adapters);
    if let Some(quant) = quant {
        spec = spec.with_quant(quant);
    }
    spec.prepare_file_sources()?;
    load_dev(&spec)
}

/// Registry load hook for `flux2_klein_9b`.
pub fn load_klein(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_variant(Flux2Variant::Klein9b, spec)
}

/// Registry load hook for `flux2_dev`.
pub fn load_dev(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_variant(Flux2Variant::Dev, spec)
}

// Link-time self-registration into gen-core's model registry — one per txt2img variant.
/// Add all Candle FLUX.2 providers to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(route_base(Flux2Variant::Klein9b))
        .register_route(route_base(Flux2Variant::Dev))
        .register_route(edit_provider::route_edit(Flux2Variant::Klein9b))
        .register_route(edit_provider::route_edit(Flux2Variant::Dev))
        .register_route(control_provider::route_control())
        .register_checkpoint_adapter(gen_core::CheckpointAdapterRegistration {
            backend_bindings: &[
                gen_core::CheckpointBackendBindingRegistration {
                    backend: gen_core::CheckpointBackend::Candle,
                    source: gen_core::ImportedModelSource::ComfyUiTree,
                    operation: gen_core::ImportedModelOperation::Generate,
                    provider_id: config::FLUX2_DEV_ID,
                    required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
                    inherit_adapters: true,
                },
                // The klein universal single file (sc-21485): a standalone transformer-only
                // BFL-keyed `.safetensors` (the `bfl` dialect) binds to `flux2_klein_9b`, NOT to
                // the dev Comfy-tree route above — the two artifact shapes keep separate provider
                // identities.
                gen_core::CheckpointBackendBindingRegistration {
                    backend: gen_core::CheckpointBackend::Candle,
                    source: gen_core::ImportedModelSource::TransformerFile,
                    operation: gen_core::ImportedModelOperation::Generate,
                    provider_id: config::FLUX2_KLEIN_9B_ID,
                    required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
                    inherit_adapters: true,
                },
            ],
            ..gen_core::FLUX2_CHECKPOINT_ADAPTER
        })
}

/// Register memory-strategy and lifecycle-behavior callbacks on non-CUDA builds.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(KLEIN_MEMORY_REGISTRATION)
        .register_memory_execution(KLEIN_MEMORY_EXECUTION)
        .register_memory_strategy(DEV_MEMORY_REGISTRATION)
        .register_memory_execution(DEV_MEMORY_EXECUTION)
}

const DEV_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: config::FLUX2_DEV_ID,
    contract: memory_strategy::provider_contract,
    safety_check: memory_strategy::registered_safety_check,
};

const KLEIN_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: config::FLUX2_KLEIN_9B_ID,
    contract: memory_strategy::klein_provider_contract,
    safety_check: memory_strategy::registered_safety_check,
};

const DEV_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: config::FLUX2_DEV_ID,
        valid_fixtures: memory_strategy::registered_valid_fixture,
        prepare_execution: memory_strategy::registered_prepare_execution,
    };

const KLEIN_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: config::FLUX2_KLEIN_9B_ID,
        valid_fixtures: memory_strategy::registered_valid_fixture,
        prepare_execution: memory_strategy::registered_prepare_execution,
    };

/// Build the complete explicit Candle FLUX.2 provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod sw6979_route_conformance_tests {
    #[test]
    fn sw6979_route_records_pass_tier0_conformance() {
        let registry = super::provider_registry().unwrap();
        assert_eq!(registry.route_records().len(), 5);
        assert!(
            registry.route_conformance_errors().is_empty(),
            "route conformance errors: {:?}",
            registry.route_conformance_errors()
        );
        assert!(
            registry.descriptor_conformance_errors().is_empty(),
            "descriptor conformance errors: {:?}",
            registry.descriptor_conformance_errors()
        );
    }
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
                "flux2_klein_9b",
                "flux2_dev",
                "flux2_klein_9b_edit",
                "flux2_dev_edit",
                "flux2_dev_control",
            ]
        );
        assert_eq!(
            registry.provider_encoder_contract(super::config::FLUX2_DEV_ID),
            Some(super::config::DEV_ENCODER_CONTRACT)
        );
        assert_eq!(
            registry.provider_encoder_contract(super::config::FLUX2_DEV_CONTROL_ID),
            Some(super::config::DEV_ENCODER_CONTRACT)
        );
        assert_eq!(
            registry.provider_encoder_contract("flux2_dev_control_typo"),
            None
        );
    }

    #[test]
    fn sw6945_candle_flux2_render_plan_and_low_res_start_conformance() {
        use candle_gen::gen_core::{
            Conditioning, ControlKind, FeatureInapplicabilityCode, GenerationRequest, Image,
            LoadSpec, LowResStartSpec, WeightsSource,
        };

        let registry = super::provider_registry().unwrap();
        let all_features = registry.all_route_feature_applicability();
        for t2i_id in [
            super::config::FLUX2_KLEIN_9B_ID,
            super::config::FLUX2_DEV_ID,
        ] {
            let app = &all_features[t2i_id]["low_res_start"];
            assert!(app.applicable, "candle {t2i_id} must support low_res_start");
        }
        for edit_id in [
            super::sc20686_observer::PRODUCT_ROUTE_ID,
            super::config::FLUX2_DEV_EDIT_ID,
        ] {
            let app = &all_features[edit_id]["low_res_start"];
            assert!(
                !app.applicable,
                "candle {edit_id} must fail closed until runtime low_res_start is proven"
            );
            assert!(
                app.reasons.iter().any(|r| {
                    r.code == FeatureInapplicabilityCode::ConditioningBoundaryProofMissing
                }),
                "candle {edit_id} must report ConditioningBoundaryProofMissing: {:?}",
                app.reasons
            );
        }
        let ctrl_app = &all_features[super::config::FLUX2_DEV_CONTROL_ID]["low_res_start"];
        assert!(
            !ctrl_app.applicable,
            "candle flux2_dev_control must fail closed until runtime low_res_start is proven"
        );
        assert!(
            ctrl_app.reasons.iter().any(|r| {
                r.code == FeatureInapplicabilityCode::ConditioningBoundaryProofMissing
            }),
            "candle flux2_dev_control must report ConditioningBoundaryProofMissing: {:?}",
            ctrl_app.reasons
        );

        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let req = GenerationRequest {
            prompt: "a lighthouse".into(),
            width: 512,
            height: 512,
            steps: Some(4),
            seed: Some(42),
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(LowResStartSpec::new(2, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan = registry
            .compile_render_plan(super::config::FLUX2_KLEIN_9B_ID, &spec, &req)
            .unwrap()
            .expect("flux2_klein_9b render plan");
        assert_eq!(plan.denoise_spans(), vec![0..2, 2..4]);
        assert_eq!(plan.phase_output_size(0), (256, 256));
        assert_eq!(plan.phase_output_size(1), (512, 512));

        let src_img = Image {
            width: 64,
            height: 64,
            pixels: vec![128; 64 * 64 * 3],
        };
        let edit_req = GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: src_img.clone(),
                strength: None,
            }],
            ..req.clone()
        };
        assert!(super::edit_provider::compile_edit_feature_route(
            super::Flux2Variant::Klein9b,
            &spec,
            &edit_req,
        )
        .is_err());

        let ctrl_spec = spec
            .clone()
            .with_control(WeightsSource::File("/nonexistent/ctrl.safetensors".into()));
        let ctrl_req = GenerationRequest {
            conditioning: vec![Conditioning::Control {
                image: src_img,
                kind: ControlKind::Pose,
                scale: Some(0.75),
            }],
            ..req
        };
        assert!(
            super::control_provider::compile_control_feature_route(&ctrl_spec, &ctrl_req).is_err()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{FLUX2_DEV_ID, FLUX2_KLEIN_9B_ID};
    use candle_gen::gen_core::ConditioningKind;

    fn write_valid_text_encoder(root: &Path, variant: Flux2Variant, quant: Option<Quant>) {
        let quant_bits = if variant.is_dev() {
            quant.map(|quant| quant.bits())
        } else {
            None
        };
        gen_core_testkit::write_encoder_contract_fixture_with_quant(
            &root.join("text_encoder"),
            variant.encoder_contract(),
            quant_bits,
        )
        .unwrap();
    }

    fn valid_directory_spec(root: &Path, variant: Flux2Variant, quant: Option<Quant>) -> LoadSpec {
        write_valid_text_encoder(root, variant, quant);
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.to_path_buf()));
        spec.quantize = quant;
        spec
    }

    /// **sc-11045 fix round, BLOCKER 1: the klein facts cross the worker boundary.**
    ///
    /// The pre-fix code defined an *inherent* `Flux2Generator::checkpoint_weight_facts` and never
    /// overrode the trait method, so a `Box<dyn Generator>` — the only handle a worker holds —
    /// got the default `None` while the inherent method shadowed the trait for concrete-type
    /// calls, hiding the gap from naive tests. This test therefore calls **through the trait,
    /// UFCS** (the krea pattern): re-introducing the shadowing inherent method cannot satisfy it.
    ///
    /// # Mutation
    ///
    /// Make the trait impl return `None`, or re-add the inherent method and delete the trait
    /// override: the `expect` below goes red.
    #[test]
    fn a_loaded_generator_exposes_the_klein_facts_through_the_trait_surface() {
        use std::collections::HashMap;

        let tmp = tempfile::tempdir().unwrap();
        let cfg = Flux2Variant::Klein9b.config();
        // The smallest planned klein source: the dense image-ingest embedder alone.
        let path = tmp.path().join("klein-facts-fixture.safetensors");
        candle_gen::candle_core::safetensors::save(
            &HashMap::from([(
                "img_in.weight".to_owned(),
                Tensor::zeros(
                    (cfg.inner_dim(), cfg.in_channels),
                    candle_gen::candle_core::DType::BF16,
                    &Device::Cpu,
                )
                .unwrap(),
            )]),
            &path,
        )
        .unwrap();
        let mapping = single_file::Flux2BflToDiffusersMapping::new(&cfg);
        let plan = candle_gen::logical_weights::plan_logical_weights(
            &path,
            &mapping,
            &candle_gen::logical_weights::CandleCodecResidency::DENSE,
        )
        .expect("plan");
        let reader =
            candle_gen::logical_weights::LogicalWeightReader::open(&path, plan, &Device::Cpu)
                .expect("open");
        reader.read("x_embedder.weight").expect("materialize");
        let facts = reader.checkpoint_weight_facts().expect("facts");

        let pipe = Pipeline::load(
            Flux2Variant::Klein9b,
            None,
            tmp.path(),
            &Device::Cpu,
            None,
            Vec::new(),
        );
        let generator = generator_from_pipeline(pipe, None).expect("generator");
        assert!(
            Generator::checkpoint_weight_facts(&generator).is_none(),
            "before anything publishes there is no measured receipt to report"
        );
        generator.pipe.klein_facts.publish(facts);
        let seen = Generator::checkpoint_weight_facts(&generator)
            .expect("the trait surface exposes what the klein load published");
        assert!(seen
            .source()
            .declares(candle_gen::gen_core::checkpoint_codec::DENSE_BF16_CODEC.codec_id));
        assert!(seen.is_complete());
    }

    #[test]
    fn comfyui_dit_entrypoint_postchecks_after_provider_payload_consumption() {
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};

        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("flux2-comfyui.safetensors");
        let replacement = tmp.path().join("flux2-comfyui.replacement.safetensors");
        for (path, value) in [(&source, 0.25_f32), (&replacement, -0.25_f32)] {
            candle_gen::candle_core::safetensors::save(
                &HashMap::from([(
                    "fixture.weight".to_owned(),
                    Tensor::from_vec(vec![value; 64], (8, 8), &Device::Cpu).unwrap(),
                )]),
                path,
            )
            .unwrap();
        }
        let source_pin = PinnedWeightsFile::pin(&source).unwrap();
        let pipeline =
            Pipeline::load_comfyui(None, tmp.path(), &Device::Cpu, source_pin, None, Vec::new())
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
            *slot.borrow_mut() = Some(Box::new(move |source| {
                let first = source
                    .load("fixture.weight", &Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert!(first.iter().all(|value| *value == 0.25));
                hook_consumed.store(true, Ordering::SeqCst);
                hook_first.wait();
                hook_done.wait();
                Ok(())
            }));
        });

        let result = pipeline.load_dit_seq();
        COMFYUI_DIT_LOAD_TEST_HOOK.with(|slot| *slot.borrow_mut() = None);
        writer
            .join()
            .unwrap()
            .expect("replace the pinned source mid-load");

        assert!(payload_consumed.load(Ordering::SeqCst));
        let error = result
            .err()
            .expect("mid-load replacement must invalidate the production FLUX.2 File entrypoint");
        assert!(
            matches!(
                error,
                // The seal mismatch is a typed `gen_core::Error::Unsupported`; the bridge keeps
                // the class (sc-24114) instead of stringifying it into a `Msg`.
                CandleError::Unsupported(ref reason)
                    if reason.starts_with("artifact seal mismatch after load: ")
            ),
            "unexpected: {error:?}"
        );
    }

    #[test]
    fn bespoke_request_finalizes_success_cancellation_and_error() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let lifecycle = std::sync::Mutex::new(());
        let syncs = AtomicUsize::new(0);
        let success = run_bespoke_request(
            &lifecycle,
            || Ok(7),
            || {
                syncs.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(success, 7);

        let canceled: CResult<()> = run_bespoke_request(
            &lifecycle,
            || Err(CandleError::Canceled),
            || {
                syncs.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        );
        assert!(matches!(canceled, Err(CandleError::Canceled)));

        let failed: CResult<()> = run_bespoke_request(
            &lifecycle,
            || Err(CandleError::Msg("fixture failure".to_owned())),
            || {
                syncs.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        );
        assert!(matches!(failed, Err(CandleError::Msg(_))));
        assert_eq!(syncs.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn bespoke_request_lifecycle_serializes_concurrent_generate() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let lifecycle = Arc::new(std::sync::Mutex::new(()));
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let mut threads = Vec::new();
        for _ in 0..2 {
            let lifecycle = lifecycle.clone();
            let active = active.clone();
            let max_active = max_active.clone();
            threads.push(std::thread::spawn(move || {
                run_bespoke_request(
                    &lifecycle,
                    || {
                        let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                        max_active.fetch_max(now, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        active.fetch_sub(1, Ordering::SeqCst);
                        Ok(())
                    },
                    || Ok(()),
                )
                .unwrap();
            }));
        }
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(max_active.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn auto_detected_packed_tier_is_the_generators_loaded_tier() {
        for (bits, expected) in [(4, Quant::Q4), (8, Quant::Q8)] {
            for (label, variant) in [("dev", Flux2Variant::Dev), ("klein", Flux2Variant::Klein9b)] {
                let root_tmp = tempfile::tempdir().unwrap();
                let root = root_tmp.path().to_path_buf();
                write_valid_text_encoder(&root, variant, Some(expected));
                let transformer = root.join("transformer");
                std::fs::create_dir_all(&transformer).unwrap();
                std::fs::write(
                    transformer.join("config.json"),
                    format!(r#"{{"quantization":{{"bits":{bits},"group_size":64}}}}"#),
                )
                .unwrap();
                let mut spec = LoadSpec::new(WeightsSource::Dir(root));
                spec.load_shape = gen_core::LoadShape::DeferredMaterialization;
                assert_eq!(
                    memory_strategy::resolved_quant(&spec).unwrap(),
                    Some(expected)
                );
                let generator =
                    load_variant_concrete(variant, &spec).expect("lazy FLUX.2 generator");
                assert_eq!(
                    generator.pipe.quant,
                    Some(expected),
                    "{label} execution pipeline must carry the auto-detected tier"
                );
                assert_eq!(
                    generator.loaded_quant,
                    Some(expected),
                    "{label} admission identity must match execution"
                );
                let contract = generator.memory_strategy_contract().unwrap();
                let context = gen_core::standard_memory_behavior_context(
                    contract,
                    gen_core::MemoryStrategy::Resident,
                    memory_strategy::resolved_numeric_tier(&spec).unwrap(),
                    gen_core::MemoryBehaviorRoute {
                        mode: gen_core::MemoryMode::TextToImage,
                        reference_count: 0,
                        use_pid: false,
                        has_phases: false,
                        overlay: None,
                    },
                )
                .unwrap();
                assert!(
                    matches!(
                        generator.memory_strategy_safety_check(&context),
                        gen_core::MemorySafetyDecision::Accept
                    ),
                    "{label} must admit the auto-detected packed tier"
                );
            }
        }
    }

    #[test]
    fn registered_generator_requires_exact_safety_begin_configure_handshake() {
        let fixture = tempfile::tempdir().unwrap();
        let mut spec = valid_directory_spec(fixture.path(), Flux2Variant::Dev, Some(Quant::Q4));
        spec.load_shape = gen_core::LoadShape::DeferredMaterialization;
        let generator = load_dev(&spec).expect("lazy dev generator");
        let contract = generator.memory_strategy_contract().unwrap().clone();
        let route = gen_core::MemoryBehaviorRoute {
            mode: gen_core::MemoryMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: None,
        };
        let context = gen_core::standard_memory_behavior_context(
            &contract,
            gen_core::MemoryStrategy::BoundedDecode,
            memory_strategy::resolved_numeric_tier(&spec).unwrap(),
            route,
        )
        .unwrap();
        let manual = GenerationRequest {
            prompt: "manual".to_owned(),
            memory: contract.generation_memory(&context.selection),
            ..Default::default()
        };
        assert!(generator.generate(&manual, &mut |_| {}).is_err());

        // A caller holding a render plan prepares without a separate safety check, so preparing
        // runs the same validation itself.
        let mut unconfigured = generator
            .prepare_memory_execution(&manual, &context, None)
            .unwrap()
            .unwrap();
        assert!(generator
            .generate(
                &GenerationRequest {
                    prompt: "unconfigured".to_owned(),
                    ..Default::default()
                },
                &mut |_| {},
            )
            .is_err());
        unconfigured
            .finish(gen_core::MemoryRunOutcome::Canceled)
            .unwrap();

        let mut mutations = Vec::new();
        let mut abi = context.clone();
        abi.calibration_abi += 1;
        mutations.push(abi);
        let mut fingerprint = context.clone();
        fingerprint.calibration_fingerprint.push_str("-stale");
        mutations.push(fingerprint);
        let mut phases = context.clone();
        phases.has_phases = true;
        mutations.push(phases);
        let mut mode = context.clone();
        mode.mode = gen_core::MemoryMode::Edit;
        mode.geometry.reference_count = 1;
        mode.has_reference = true;
        mutations.push(mode);
        let mut overlay = context.clone();
        overlay.overlay = Some(memory_strategy::CONTROL_OVERLAY.to_owned());
        mutations.push(overlay);
        for mutated in mutations {
            // A rejecting check leaves no approval on file, so this prepare stands on its own.
            assert!(matches!(
                generator.memory_strategy_safety_check(&mutated),
                gen_core::MemorySafetyDecision::Reject { .. }
            ));
            assert!(generator
                .prepare_memory_execution(&manual, &mutated, None)
                .is_err());
            assert!(matches!(
                generator.memory_strategy_safety_check(&context),
                gen_core::MemorySafetyDecision::Accept
            ));
            assert!(generator
                .prepare_memory_execution(&manual, &mutated, None)
                .is_err());
        }

        let alternate = gen_core::standard_memory_behavior_context(
            &contract,
            gen_core::MemoryStrategy::BoundedAttention,
            memory_strategy::resolved_numeric_tier(&spec).unwrap(),
            gen_core::MemoryBehaviorRoute {
                mode: gen_core::MemoryMode::TextToImage,
                reference_count: 0,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .unwrap();
        assert!(matches!(
            generator.memory_strategy_safety_check(&context),
            gen_core::MemorySafetyDecision::Accept
        ));
        assert!(generator
            .prepare_memory_execution(&manual, &alternate, None)
            .is_err());

        assert!(matches!(
            generator.memory_strategy_safety_check(&context),
            gen_core::MemorySafetyDecision::Accept
        ));
        let mut configured = GenerationRequest {
            prompt: "configured".to_owned(),
            ..Default::default()
        };
        let mut handle = generator
            .prepare_memory_execution(&configured, &context, None)
            .unwrap()
            .unwrap();
        handle.apply_to_request(&mut configured).unwrap();
        let copied = configured.clone();
        assert!(generator.generate(&copied, &mut |_| {}).is_err());
        configured.width /= 2;
        assert!(generator.generate(&configured, &mut |_| {}).is_err());
        configured.width *= 2;
        // The admitted original must get past admission and reach cancellation,
        // without materializing the full-size metadata fixture's weights.
        configured.cancel.cancel();
        let error = generator
            .generate(&configured, &mut |_| {})
            .unwrap_err()
            .to_string();
        assert!(error.to_lowercase().contains("cancel"), "{error}");
        let replay = generator
            .generate(&configured, &mut |_| {})
            .unwrap_err()
            .to_string();
        assert!(replay.contains("already consumed"), "{replay}");
        handle
            .finish(gen_core::MemoryRunOutcome::Error {
                message: "adversarial rejection".to_owned(),
            })
            .unwrap();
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
            Flux2Variant::Klein9b,
            None,
            root,
            &Device::Cpu,
            Some(spec),
            Vec::new(),
        );
        let without = Pipeline::load(
            Flux2Variant::Klein9b,
            None,
            root,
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

    #[test]
    fn registers_and_resolves_as_candle() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path(), Flux2Variant::Klein9b, None);
        let g = crate::provider_registry()
            .unwrap()
            .load(FLUX2_KLEIN_9B_ID, &spec)
            .expect("flux2 is registered");
        assert_eq!(g.descriptor().id, FLUX2_KLEIN_9B_ID);
        assert_eq!(g.descriptor().family, "flux2");
        assert_eq!(g.descriptor().backend, "candle");
        assert_eq!(g.descriptor().modality, Modality::Image);
    }

    #[test]
    fn klein_descriptor_advertises_only_wired_txt2img_surface() {
        let d = descriptor_klein();
        assert_eq!(d.id, FLUX2_KLEIN_9B_ID);
        assert!(d.capabilities.supports_guidance);
        // klein runs a classifier-free negative pass when guidance > 1.
        assert!(d.capabilities.supports_negative_prompt);
        assert!(d.capabilities.requires_sigma_shift);
        assert!(!d.capabilities.mac_only);
        assert!(d.capabilities.conditioning.is_empty());
        assert!(d.capabilities.supports_lora);
        assert!(!d.capabilities.supports_kv_cache);
        assert!(!d.capabilities.supports_prompt_enhancement);
        // klein now quantizes its DiT on-the-fly (sc-11031); the Qwen3 TE stays dense (`te_quant`).
        assert_eq!(d.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
        assert!(!d.capabilities.accepts(ConditioningKind::Reference));
    }

    #[test]
    fn dev_registers_and_advertises_embedded_guidance_surface() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path(), Flux2Variant::Dev, None);
        let g = crate::provider_registry()
            .unwrap()
            .load(FLUX2_DEV_ID, &spec)
            .expect("flux2_dev is registered");
        assert_eq!(g.descriptor().id, FLUX2_DEV_ID);
        assert_eq!(g.descriptor().family, "flux2");
        assert_eq!(g.descriptor().backend, "candle");
        assert_eq!(g.descriptor().modality, Modality::Image);
        let d = descriptor_dev();
        assert!(d.capabilities.supports_guidance);
        // dev is guidance-distilled (embedded scalar) — no negative pass, no true-CFG, not mac-only.
        assert!(!d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.supports_true_cfg);
        assert!(!d.capabilities.mac_only);
        assert!(d.capabilities.conditioning.is_empty());
        assert!(d.capabilities.requires_sigma_shift);
        assert!(d.capabilities.supports_prompt_enhancement);
        // dev and klein both advertise Q4/Q8 now (CPU-stage → quantize-onto-GPU); klein keeps its Qwen3
        // TE dense (`te_quant`), dev folds the Mistral TE with the DiT (sc-11031).
        assert_eq!(d.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
        assert_eq!(
            descriptor_klein().capabilities.supported_quants,
            &[Quant::Q4, Quant::Q8]
        );
    }

    #[test]
    fn validate_accepts_txt2img_and_rejects_unsupported() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path(), Flux2Variant::Klein9b, None);
        let g = crate::provider_registry()
            .unwrap()
            .load(FLUX2_KLEIN_9B_ID, &spec)
            .unwrap();
        let ok = GenerationRequest {
            prompt: "a rusty robot holding a lit candle".into(),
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

        // sc-12612: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties every advertised FLUX.2 bucket
        // to. Pin the value and mutation-check that a size which is a multiple of 8 (the VAE scale) but
        // not SIZE_MULTIPLE (16) is still rejected with the stride error, and an on-stride size passes.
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

    #[test]
    fn prompt_enhancement_is_dev_only_and_validates_before_weights() {
        // "Before weights" now means before the DiT/VAE are read, not before the filesystem is
        // touched at all: the load path resolves the substitutable text encoder through the
        // provider's `EncoderContract` first, so each variant needs its own contract fixture root.
        // The bare nonexistent path this used to pass no longer reaches a generator.
        let dev_fixture = tempfile::tempdir().unwrap();
        let klein_fixture = tempfile::tempdir().unwrap();
        let dev_spec = valid_directory_spec(dev_fixture.path(), Flux2Variant::Dev, None);
        let klein_spec = valid_directory_spec(klein_fixture.path(), Flux2Variant::Klein9b, None);
        let registry = crate::provider_registry().unwrap();
        let dev = registry.load(FLUX2_DEV_ID, &dev_spec).unwrap();
        let klein = registry.load(FLUX2_KLEIN_9B_ID, &klein_spec).unwrap();
        let enhanced = GenerationRequest {
            prompt: "a portrait".into(),
            enhance_prompt: true,
            enhance_max_tokens: Some(512),
            enhance_temperature: Some(0.15),
            ..Default::default()
        };
        assert!(dev.validate(&enhanced).is_ok());
        let error = klein.validate(&enhanced).unwrap_err().to_string();
        assert!(
            error.contains("prompt enhancement is not supported"),
            "{error}"
        );

        for request in [
            GenerationRequest {
                prompt: "a portrait".into(),
                enhance_max_tokens: Some(512),
                ..Default::default()
            },
            GenerationRequest {
                prompt: "a portrait".into(),
                enhance_prompt: true,
                enhance_max_tokens: Some(0),
                ..Default::default()
            },
            GenerationRequest {
                prompt: "a portrait".into(),
                enhance_prompt: true,
                enhance_temperature: Some(f32::NAN),
                ..Default::default()
            },
        ] {
            assert!(dev.validate(&request).is_err(), "should reject {request:?}");
        }
    }

    #[test]
    fn load_rejects_unwired_surfaces() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec, IdentityWeights};
        // Adapters are a wired surface, so this spec must reach a generator — and reaching one now
        // means clearing the eager encoder-contract admission, hence a real fixture root rather
        // than a bare path. The rejecting specs below still fail on the unwired field first, so
        // they keep proving rejection precedes any snapshot read.
        let lora_fixture = tempfile::tempdir().unwrap();
        let lora = valid_directory_spec(lora_fixture.path(), Flux2Variant::Klein9b, None)
            .with_adapters(vec![AdapterSpec::new(
                "/lora.safetensors".into(),
                1.0,
                AdapterKind::Lora,
            )]);
        assert!(load_klein(&lora).is_ok());
        let mut identity = LoadSpec::new(WeightsSource::Dir("/snap".into()));
        identity.identity = Some(IdentityWeights::default());
        let named_component = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_component(
            "unwired_component",
            WeightsSource::File("/component.bin".into()),
        );
        for spec in [&identity, &named_component] {
            assert!(matches!(
                load_klein(spec).err().expect("unwired field must reject"),
                gen_core::Error::Unsupported(_)
            ));
        }
        // klein (sc-11031) AND dev now accept Q4/Q8 on-the-fly (CPU-stage → quantize-onto-GPU): klein
        // folds only the 9B DiT (Qwen3 TE stays dense bf16, `te_quant`), dev folds the DiT + Mistral TE.
        // The generator remains payload-lazy, but its selected encoder is admitted eagerly.
        let klein_fixture = tempfile::tempdir().unwrap();
        let klein_q4 =
            valid_directory_spec(klein_fixture.path(), Flux2Variant::Klein9b, Some(Quant::Q4));
        assert!(load_klein(&klein_q4).is_ok());
        let klein_q8 =
            valid_directory_spec(klein_fixture.path(), Flux2Variant::Klein9b, Some(Quant::Q8));
        assert!(load_klein(&klein_q8).is_ok());
        let dev_fixture = tempfile::tempdir().unwrap();
        let dev_quant =
            valid_directory_spec(dev_fixture.path(), Flux2Variant::Dev, Some(Quant::Q4));
        assert!(load_dev(&dev_quant).is_ok());

        let selected_fixture = tempfile::tempdir().unwrap();
        let selected = selected_fixture.path().join("selected");
        gen_core_testkit::write_encoder_contract_fixture(
            &selected,
            Flux2Variant::Klein9b.encoder_contract(),
        )
        .unwrap();
        let mut external =
            valid_directory_spec(selected_fixture.path(), Flux2Variant::Klein9b, None);
        external.text_encoder = Some(WeightsSource::Dir(selected));
        assert!(load_klein(&external).is_ok());
    }

    /// The loader's packed/dense routing decision (sc-9087): a component whose `config.json` carries a
    /// `quantization` block is a packed MLX tier (build directly on the GPU, no dense CPU staging); a
    /// component with a plain config, or none, is dense (the CPU-stage → quantize-onto path). Drives
    /// `Pipeline::load_one_quantizable`'s device choice.
    #[test]
    fn component_is_packed_reads_quantization_block() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        let pipe = Pipeline::load(
            Flux2Variant::Dev,
            Some(Quant::Q4),
            &dir,
            &Device::Cpu,
            None,
            Vec::new(),
        );

        let packed = dir.join("transformer");
        std::fs::create_dir_all(&packed).unwrap();
        std::fs::write(
            packed.join("config.json"),
            r#"{"quantization": {"bits": 4, "group_size": 64}}"#,
        )
        .unwrap();
        assert!(
            pipe.component_is_packed("transformer").unwrap(),
            "a `quantization` block ⇒ packed tier"
        );

        let dense = dir.join("text_encoder");
        std::fs::create_dir_all(&dense).unwrap();
        std::fs::write(dense.join("config.json"), r#"{"hidden_size": 5120}"#).unwrap();
        assert!(
            !pipe.component_is_packed("text_encoder").unwrap(),
            "no `quantization` block ⇒ dense tier"
        );
        // A component with no config.json at all → dense (fixtures still load).
        assert!(!pipe.component_is_packed("vae").unwrap());

        // A config.json that is *present but corrupt* (malformed JSON, e.g. a partial download) must
        // error loudly naming the file — NOT silently fall to the dense path (sc-9426 / F-073 sibling).
        let corrupt = dir.join("vae_bad");
        std::fs::create_dir_all(&corrupt).unwrap();
        std::fs::write(corrupt.join("config.json"), b"{ not json").unwrap();
        let err = pipe
            .component_is_packed("vae_bad")
            .expect_err("corrupt config.json must error, not fall to dense");
        assert!(
            format!("{err}").contains("config.json"),
            "the error should name the offending file, got: {err}"
        );
    }

    #[test]
    fn selected_text_encoder_config_read_retains_validation_receipt() {
        let fixture = tempfile::tempdir().unwrap();
        let selected_root = fixture.path().join("selected");
        gen_core_testkit::write_encoder_contract_fixture(
            &selected_root,
            Flux2Variant::Klein9b.encoder_contract(),
        )
        .unwrap();
        let selected = Flux2Variant::Klein9b
            .encoder_contract()
            .validate_source(&WeightsSource::Dir(selected_root.clone()))
            .unwrap();
        let pipe = Pipeline::load_with_text_encoder(
            Flux2Variant::Klein9b,
            None,
            fixture.path(),
            selected,
            &Device::Cpu,
            None,
            Vec::new(),
        );

        std::fs::write(selected_root.join("config.json"), b"{}\n").unwrap();
        let error = pipe
            .component_is_packed("text_encoder")
            .expect_err("the packed/dense decision must not reopen a changed selected config")
            .to_string();
        assert!(error.contains("changed after load"), "{error}");
    }

    /// The shared quantizable-loader's three device/dtype-selection regimes (the F-024 de-dup home,
    /// sc-9004). `load_one_quantizable` is the single body behind `load_te_and_dit` (and thus behind
    /// txt2img, edit, and control): the same routing decision every entry point makes. Exercised on CPU
    /// with a stub module that records the device its VarBuilder was built on:
    /// - **no quant** → build on the configured device (`self.device`), no staging.
    /// - **dense tier + quant** → stage dense on the CPU, then quantize onto `self.device`.
    /// - **packed tier + quant** → build directly on `self.device` (no dense CPU staging, sc-9087).
    ///
    /// The dtype passed to the builder is always `self.dtype` (f32) regardless of regime — the loaded
    /// weights + dtype/device stay byte-identical per site (the invariant the de-dup must preserve).
    #[test]
    fn load_one_quantizable_selects_device_per_tier() {
        use candle_gen::candle_core::safetensors;
        use std::collections::HashMap;

        /// Records the device + dtype its VarBuilder was constructed on, and whether the post-build
        /// `quantize` hook ran (the CPU-stage → quantize-onto-GPU / packed handoff).
        struct Probe {
            device: Device,
            dtype: DType,
            quantized: std::cell::Cell<bool>,
        }

        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        // A one-tensor safetensors shard so `component_vb_on` mmaps successfully for either component.
        let write_shard = |sub: &str, packed: bool| {
            let comp = dir.join(sub);
            std::fs::create_dir_all(&comp).unwrap();
            let mut map = HashMap::new();
            map.insert(
                "w".to_string(),
                Tensor::zeros((2, 2), DType::F32, &Device::Cpu).unwrap(),
            );
            safetensors::save(&map, comp.join("model.safetensors")).unwrap();
            if packed {
                std::fs::write(
                    comp.join("config.json"),
                    r#"{"quantization": {"bits": 4, "group_size": 64}}"#,
                )
                .unwrap();
            }
        };

        // The build closure just records what the loader handed it; the quantize closure records that it
        // ran and on which device (the CPU-stage → quantize-onto-GPU handoff).
        let build = |vb: VarBuilder| -> CResult<Probe> {
            Ok(Probe {
                device: vb.device().clone(),
                dtype: vb.dtype(),
                quantized: std::cell::Cell::new(false),
            })
        };
        let quantize = |m: &mut Probe, _q: Quant, _d: &Device| -> CResult<()> {
            m.quantized.set(true);
            Ok(())
        };

        // no quant → configured device, no staging call.
        write_shard("text_encoder", false);
        let pipe = Pipeline::load(
            Flux2Variant::Klein9b,
            None,
            &dir,
            &Device::Cpu,
            None,
            Vec::new(),
        );
        let p = pipe
            .load_one_quantizable("text_encoder", None, build, quantize)
            .unwrap();
        assert!(matches!(p.device, Device::Cpu));
        assert_eq!(p.dtype, DType::F32);
        assert!(!p.quantized.get(), "no-quant path must not quantize");

        // dense tier + quant → the builder sees the CPU (staging), then quantize runs onto the device.
        let dense = Pipeline::load(
            Flux2Variant::Dev,
            Some(Quant::Q4),
            &dir,
            &Device::Cpu,
            None,
            Vec::new(),
        );
        let p = dense
            .load_one_quantizable("text_encoder", Some(Quant::Q4), build, quantize)
            .unwrap();
        assert!(
            matches!(p.device, Device::Cpu),
            "dense-tier build stages on CPU"
        );
        assert!(
            p.quantized.get(),
            "dense-tier + quant must quantize onto the device"
        );

        // packed tier + quant → the builder sees the configured device directly (no dense staging).
        write_shard("transformer", true);
        let packed = Pipeline::load(
            Flux2Variant::Dev,
            Some(Quant::Q4),
            &dir,
            &Device::Cpu,
            None,
            Vec::new(),
        );
        let p = packed
            .load_one_quantizable("transformer", Some(Quant::Q4), build, quantize)
            .unwrap();
        assert!(
            matches!(p.device, Device::Cpu),
            "packed-tier build lands on the configured device (no CPU staging step)"
        );
        assert!(
            p.quantized.get(),
            "packed-tier still runs the (no-op on projections) quantize to carry dense leaves"
        );
    }

    /// DENSE_TE invariant (epic 8506, sc-11031): klein quantizes ONLY its DiT and keeps the 8B Qwen3 TE
    /// dense bf16 in every tier, so `te_quant` is `None` for klein at ANY DiT quant; dev folds its Mistral
    /// TE with the DiT, so `te_quant` tracks `self.quant`.
    #[test]
    fn te_quant_keeps_klein_text_encoder_dense() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        for q in [None, Some(Quant::Q4), Some(Quant::Q8)] {
            let klein = Pipeline::load(
                Flux2Variant::Klein9b,
                q,
                &dir,
                &Device::Cpu,
                None,
                Vec::new(),
            );
            assert_eq!(klein.te_quant(), None, "klein TE stays dense at {q:?}");
            let dev = Pipeline::load(Flux2Variant::Dev, q, &dir, &Device::Cpu, None, Vec::new());
            assert_eq!(dev.te_quant(), q, "dev folds its TE with the DiT at {q:?}");
        }
    }

    /// `load_te_and_dit` is a thin delegation to `load_quantizable` with the default TE+DiT builders —
    /// the single home the three entry points (txt2img/edit/control) now share (F-024, sc-9004). It
    /// surfaces the underlying loader error (here: a snapshot missing the `text_encoder/` component)
    /// unchanged, confirming the delegation is wired without needing real 32B weights.
    #[test]
    fn load_te_and_dit_surfaces_missing_component() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        // No component dirs written → the shared loader must error on the missing text_encoder/.
        let pipe = Pipeline::load(
            Flux2Variant::Klein9b,
            None,
            &dir,
            &Device::Cpu,
            None,
            Vec::new(),
        );
        let err = pipe
            .load_te_and_dit()
            .err()
            .expect("missing components")
            .to_string();
        assert!(
            err.contains("text_encoder"),
            "delegation surfaces the loader's missing-component error, got: {err}"
        );
    }

    /// The in-place ComfyUI DiT entry point (epic 10451 Phase 2e, sc-10680) builds a lazy dev generator
    /// without materializing weights: it stamps the dev descriptor + carries the DiT file, and the
    /// resident snapshot dir is the root supplying the TE/VAE/tokenizer. Construction reads the small
    /// safetensors headers for exact memory facts, but tensor payloads remain lazy (the render itself is
    /// GPU-validated separately).
    #[test]
    fn load_from_comfyui_dit_builds_lazy_dev_generator() {
        use candle_gen::candle_core::safetensors;
        use std::collections::HashMap;

        let dir = tempfile::tempdir().expect("temp dir");
        let snapshot = dir.path().join("snapshot");
        write_valid_text_encoder(&snapshot, Flux2Variant::Dev, Some(Quant::Q8));
        std::fs::create_dir_all(snapshot.join("vae")).unwrap();
        safetensors::save(
            &HashMap::from([(
                "fixture.weight".to_string(),
                Tensor::zeros((2, 32), DType::F32, &Device::Cpu).unwrap(),
            )]),
            snapshot.join("vae").join("model.safetensors"),
        )
        .unwrap();
        let dit = dir.path().join("flux2_dev_fp8mixed.safetensors");
        safetensors::save(
            &HashMap::from([(
                "double_blocks.0.img_mlp.0.weight".to_string(),
                Tensor::zeros((2, 32), DType::F32, &Device::Cpu).unwrap(),
            )]),
            &dit,
        )
        .unwrap();
        let g = load_from_comfyui_dit(&dit, &snapshot, Some(Quant::Q8), Vec::new())
            .expect("comfyui dev generator builds lazily");
        assert_eq!(g.descriptor().id, FLUX2_DEV_ID);
        assert_eq!(g.descriptor().family, "flux2");
        assert_eq!(g.descriptor().backend, "candle");
        assert_eq!(g.descriptor().modality, Modality::Image);
    }

    #[test]
    fn staged_comfyui_dit_loader_preserves_the_selected_single_file() {
        let dir = tempfile::tempdir().expect("temp dir");
        let selected = dir.path().join("flux2-comfyui.safetensors");
        std::fs::write(&selected, b"not safetensors").expect("write pinned fixture");
        let pipe = Pipeline::load_comfyui(
            None,
            Path::new("/missing-snapshot"),
            &Device::Cpu,
            PinnedWeightsFile::pin(&selected).unwrap(),
            None,
            Vec::new(),
        )
        .expect("pin selected file");
        let error = pipe
            .load_dit_seq()
            .err()
            .expect("the selected fixture path is deliberately absent")
            .to_string();
        assert!(
            error.contains(&selected.display().to_string()),
            "request staging must read the selected ComfyUI DiT, got: {error}"
        );
    }

    #[test]
    fn prepared_comfyui_dit_replacement_fails_before_provider_load() {
        let dir = tempfile::tempdir().expect("temp dir");
        let dit = dir.path().join("flux2-dit.safetensors");
        std::fs::write(&dit, b"prepared dit").unwrap();
        let mut spec = LoadSpec::new(WeightsSource::File(dit.clone())).with_component(
            BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(dir.path().join("snapshot")),
        );
        spec.prepare_file_sources().unwrap();

        std::fs::write(&dit, b"replacement dit bytes").unwrap();
        let error = validate_load_spec(Flux2Variant::Dev, &spec)
            .expect_err("provider must reject a changed prepared DiT");
        assert!(
            matches!(
                error,
                gen_core::Error::Unsupported(ref reason)
                    if reason.starts_with("artifact seal mismatch after load: ")
            ),
            "got: {error:?}"
        );
    }

    /// A klein single file still requires the companion base snapshot (the file has no TE / VAE /
    /// tokenizer) — the generic base-snapshot gate, not a variant rejection (sc-21485: klein now
    /// accepts single-file sources).
    #[test]
    fn klein_single_file_requires_base_snapshot() {
        let spec = LoadSpec::new(WeightsSource::File("/tmp/flux2.safetensors".into()));
        let err = load_klein(&spec)
            .err()
            .expect("expected an error")
            .to_string();
        assert!(err.contains(BASE_SNAPSHOT_COMPONENT), "got: {err}");
    }

    /// The klein universal single file is pre-quantized at the source (dense bf16 / NVFP4-mixed):
    /// a load-time Q4/Q8 fold request is a typed refusal at validation, by name, rather than a
    /// per-projection failure deep in the load (sc-21485).
    #[test]
    fn klein_single_file_rejects_load_time_quant_fold() {
        let dir = tempfile::tempdir().expect("temp dir");
        let dit = dir.path().join("flux2-klein.safetensors");
        std::fs::write(&dit, b"klein single file").unwrap();
        let mut spec = LoadSpec::new(WeightsSource::File(dit))
            .with_component(
                BASE_SNAPSHOT_COMPONENT,
                WeightsSource::Dir(dir.path().join("snapshot")),
            )
            .with_quant(Quant::Q8);
        spec.prepare_file_sources().unwrap();
        let err = validate_load_spec(Flux2Variant::Klein9b, &spec)
            .expect_err("Q8 fold over a pre-quantized single file must refuse")
            .to_string();
        assert!(
            err.contains("pre-quantized") && err.contains("flux2_klein_9b"),
            "got: {err}"
        );
        // Without the fold request the same spec passes validation (quant resolves to None).
        let mut plain = LoadSpec::new(WeightsSource::File(
            dir.path().join("flux2-klein.safetensors"),
        ))
        .with_component(
            BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(dir.path().join("snapshot")),
        );
        plain.prepare_file_sources().unwrap();
        assert_eq!(
            validate_load_spec(Flux2Variant::Klein9b, &plain).expect("plain spec validates"),
            None
        );
    }

    /// Klein-versus-dev registry binding (sc-21485): the standalone transformer single file
    /// (`TransformerFile`, the `bfl` dialect) routes to `flux2_klein_9b`, while the dev ComfyUI
    /// tree import keeps `flux2_dev` — separate artifact shapes, separate provider identities,
    /// both inheriting adapters and requiring the base snapshot.
    #[test]
    fn klein_single_file_and_dev_comfy_bind_to_their_own_providers() {
        let registry = super::provider_registry().unwrap();
        let klein = registry
            .imported_model_descriptor(
                "flux2",
                gen_core::ImportedModelSource::TransformerFile,
                gen_core::ImportedModelOperation::Generate,
            )
            .expect("the klein single-file route is registered");
        assert_eq!(klein.id, config::FLUX2_KLEIN_9B_ID);
        assert!(klein.capabilities.supports_lora && klein.capabilities.supports_lokr);
        assert_eq!(klein.required_components, &[BASE_SNAPSHOT_COMPONENT]);
        let dev = registry
            .imported_model_descriptor(
                "flux2",
                gen_core::ImportedModelSource::ComfyUiTree,
                gen_core::ImportedModelOperation::Generate,
            )
            .expect("the dev ComfyUI route is registered");
        assert_eq!(dev.id, config::FLUX2_DEV_ID);
        // And the adapter's portable metadata declares the `bfl` dialect with the plan-driven
        // Candle mapping this crate ships.
        let adapter = registry
            .checkpoint_adapters()
            .find(|adapter| adapter.adapter_id == "flux2-comfyui-v1")
            .expect("the flux2 checkpoint adapter is registered");
        let bfl = adapter
            .canonical_mappings
            .iter()
            .find(|mapping| mapping.dialect == "bfl")
            .expect("the bfl dialect has a canonical mapping");
        assert_eq!(
            bfl.mapping_id,
            single_file::Flux2BflToDiffusersMapping::MAPPING_ID
        );
        assert_eq!(
            bfl.plan_driven_backends,
            &[gen_core::CheckpointBackend::Candle]
        );
    }

    /// Image construction is lazy and the legacy load policy no longer selects lifecycle behavior.
    #[test]
    fn load_policy_is_not_a_residency_authority() {
        for variant in [Flux2Variant::Dev, Flux2Variant::Klein9b] {
            let fixture = tempfile::tempdir().unwrap();
            let resident = valid_directory_spec(fixture.path(), variant, None);
            let legacy_staged = resident
                .clone()
                .with_offload_policy(gen_core::OffloadPolicy::Sequential);
            for spec in [&resident, &legacy_staged] {
                assert!(load_variant_concrete(variant, spec).is_ok());
            }
        }
    }

    #[test]
    fn low_res_start_boundary_evaluation_does_not_shift_pag_step_counter() {
        let desc = descriptor(Flux2Variant::Klein9b);
        let req = GenerationRequest {
            prompt: "a lighthouse".into(),
            width: 1024,
            height: 1024,
            steps: Some(8),
            sampler: Some("euler".into()),
            features: candle_gen::gen_core::FeatureParams {
                pag: Some(gen_core::PagConfig {
                    scale: 1.5,
                    start: Some(0.0),
                    stop: Some(0.625),
                    ..Default::default()
                }),
                low_res_start: Some(gen_core::LowResStartSpec::new(4, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan = compile_base_plan(Flux2Variant::Klein9b, &req).unwrap();
        let low_res_plan = plan.low_res_start().copied();
        assert_eq!(
            low_res_plan.map(|lr| lr.estimate_source),
            Some(gen_core::EstimateSource::EndpointEvaluation)
        );
        let pag = desc
            .capabilities
            .resolve_pag(Flux2Variant::Klein9b.id(), &req)
            .unwrap()
            .expect("pag resolved");
        let total_steps = plan.executed_steps();
        assert_eq!(total_steps, 8);
        let phase0_tokens = plan.phase_packed_tokens(0);
        let phase1_tokens = plan.phase_packed_tokens(1);
        assert_ne!(phase0_tokens, phase1_tokens);

        for sampler_name in ["euler", "euler_ancestral"] {
            let solver = gen_core::sampling::canonical_solver_or_euler(Some(sampler_name));
            let mut eval_idx = 0usize;
            let phase0_steps: Vec<usize> = (0..4)
                .map(|_| {
                    flux2_pag_step_index_for_eval(
                        solver,
                        &mut eval_idx,
                        total_steps,
                        low_res_plan,
                        phase0_tokens,
                        phase0_tokens,
                    )
                })
                .collect();
            assert_eq!(phase0_steps, vec![0, 1, 2, 3]);
            let boundary_step = flux2_pag_step_index_for_eval(
                solver,
                &mut eval_idx,
                total_steps,
                low_res_plan,
                phase0_tokens,
                phase0_tokens,
            );
            assert_eq!(boundary_step, 4);
            assert_eq!(eval_idx, 4);
            let phase1_steps: Vec<(usize, bool)> = (4..8)
                .map(|_| {
                    let step_idx = flux2_pag_step_index_for_eval(
                        solver,
                        &mut eval_idx,
                        total_steps,
                        low_res_plan,
                        phase0_tokens,
                        phase1_tokens,
                    );
                    (step_idx, pag.step_scale(step_idx, total_steps) > 0.0)
                })
                .collect();
            assert_eq!(
                phase1_steps,
                vec![(4, true), (5, false), (6, false), (7, false)]
            );
        }
    }

    const BOUNDED_DECODE_MAX_ABS_ERROR: f64 = 2.0;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct RgbParityMetrics {
        changed_fraction: f64,
        maximum_error: u8,
        mean_error: f64,
        root_mean_square_error: f64,
        psnr_db: f64,
    }

    fn rgb_parity_metrics(reference: &[u8], candidate: &[u8]) -> Result<RgbParityMetrics, String> {
        if reference.len() != candidate.len() {
            return Err(format!(
                "RGB length mismatch: resident={} candidate={}",
                reference.len(),
                candidate.len()
            ));
        }
        if reference.is_empty() {
            return Err("RGB parity requires a non-empty output".to_owned());
        }
        let mut changed = 0u64;
        let mut maximum = 0u8;
        let mut absolute_sum = 0u64;
        let mut square_sum = 0u64;
        for (&resident, &bounded) in reference.iter().zip(candidate) {
            let error = resident.abs_diff(bounded);
            changed += u64::from(error != 0);
            maximum = maximum.max(error);
            absolute_sum += u64::from(error);
            square_sum += u64::from(error) * u64::from(error);
        }
        let count = reference.len() as f64;
        let mean_error = absolute_sum as f64 / count;
        let root_mean_square_error = (square_sum as f64 / count).sqrt();
        let psnr_db = if root_mean_square_error == 0.0 {
            f64::INFINITY
        } else {
            20.0 * (255.0 / root_mean_square_error).log10()
        };
        Ok(RgbParityMetrics {
            changed_fraction: changed as f64 / count,
            maximum_error: maximum,
            mean_error,
            root_mean_square_error,
            psnr_db,
        })
    }

    fn output_parity_contract(
        strategy: gen_core::MemoryStrategy,
    ) -> gen_core::MemoryParityContract {
        if strategy >= gen_core::MemoryStrategy::BoundedDecode {
            gen_core::MemoryParityContract::Tolerance {
                metric: "rgb8_max_abs_error".to_owned(),
                maximum_error: BOUNDED_DECODE_MAX_ABS_ERROR,
            }
        } else {
            gen_core::MemoryParityContract::Exact
        }
    }

    fn assess_output_parity(
        strategy: gen_core::MemoryStrategy,
        reference: &[u8],
        output: &[u8],
    ) -> (
        gen_core::MemoryParityContract,
        gen_core::MemoryParityResult,
        Option<RgbParityMetrics>,
    ) {
        let bounded = strategy >= gen_core::MemoryStrategy::BoundedDecode;
        let contract = output_parity_contract(strategy);
        let metrics = match rgb_parity_metrics(reference, output) {
            Ok(metrics) => metrics,
            Err(reason) => {
                return (
                    contract,
                    gen_core::MemoryParityResult::Failed { reason },
                    None,
                );
            }
        };
        let passed = if bounded {
            f64::from(metrics.maximum_error) <= BOUNDED_DECODE_MAX_ABS_ERROR
        } else {
            metrics.maximum_error == 0
        };
        let result = if passed {
            gen_core::MemoryParityResult::Passed
        } else {
            gen_core::MemoryParityResult::Failed {
                reason: format!(
                    "{} parity failed: max_abs={} mean_abs={:.12} rmse={:.12}",
                    if bounded { "bounded decode" } else { "exact" },
                    metrics.maximum_error,
                    metrics.mean_error,
                    metrics.root_mean_square_error,
                ),
            }
        };
        (contract, result, Some(metrics))
    }

    #[cfg(feature = "cuda")]
    fn measured_output_parity(
        strategy: gen_core::MemoryStrategy,
        output: &[u8],
    ) -> (gen_core::MemoryParityContract, gen_core::MemoryParityResult) {
        let contract = output_parity_contract(strategy);
        let Ok(reference_path) = std::env::var("FLUX2_PARITY_REFERENCE") else {
            return (contract, gen_core::MemoryParityResult::NotRun);
        };
        let reference = candle_gen::gen_core::__model_input_reader!(
std::fs::read(&reference_path),
"crates/media/candle-gen/candle-gen-flux2/src/lib.rs::measured_output_parity::std::fs::read@142120",
TensorInput,
&reference_path,
|__model_input_path| std::fs::read(__model_input_path)
,
origin = candle_gen::gen_core::model_input_proof::SourceOrigin::ExternalSelected
)
        .unwrap_or_else(|error| panic!("read FLUX2_PARITY_REFERENCE={reference_path}: {error}"));
        let (contract, result, metrics) = assess_output_parity(strategy, &reference, output);
        if let Some(metrics) = metrics {
            eprintln!(
                "MEMORY_PARITY_DIAGNOSTIC strategy={strategy:?} reference={} changed_fraction={:.12} max_abs={} mean_abs={:.12} rmse={:.12} psnr_db={:.12}",
                reference_path,
                metrics.changed_fraction,
                metrics.maximum_error,
                metrics.mean_error,
                metrics.root_mean_square_error,
                metrics.psnr_db,
            );
        }
        (contract, result)
    }

    #[test]
    fn rgb_parity_metrics_cover_exact_bounded_and_shape_failure() {
        let exact = rgb_parity_metrics(&[0, 1, 255], &[0, 1, 255]).unwrap();
        assert_eq!(exact.maximum_error, 0);
        assert_eq!(exact.changed_fraction, 0.0);
        assert!(exact.psnr_db.is_infinite());

        let bounded = rgb_parity_metrics(&[0, 10, 255, 100], &[2, 9, 254, 100]).unwrap();
        assert_eq!(bounded.maximum_error, 2);
        assert_eq!(bounded.changed_fraction, 0.75);
        assert_eq!(bounded.mean_error, 1.0);
        assert!((bounded.root_mean_square_error - (1.5f64).sqrt()).abs() < 1e-12);
        assert!(rgb_parity_metrics(&[0], &[0, 1]).is_err());

        for strategy in [
            gen_core::MemoryStrategy::Resident,
            gen_core::MemoryStrategy::StagedResidency,
        ] {
            let (contract, result, _) = assess_output_parity(strategy, &[1, 2], &[1, 2]);
            assert_eq!(contract, gen_core::MemoryParityContract::Exact);
            assert_eq!(result, gen_core::MemoryParityResult::Passed);
        }
        let (contract, result, _) =
            assess_output_parity(gen_core::MemoryStrategy::BoundedDecode, &[0, 10], &[2, 9]);
        assert_eq!(
            contract,
            gen_core::MemoryParityContract::Tolerance {
                metric: "rgb8_max_abs_error".to_owned(),
                maximum_error: 2.0,
            }
        );
        assert_eq!(result, gen_core::MemoryParityResult::Passed);
        let (_, result, _) = assess_output_parity(
            gen_core::MemoryStrategy::BoundedTransformerResidency,
            &[0],
            &[3],
        );
        assert!(matches!(
            result,
            gen_core::MemoryParityResult::Failed { .. }
        ));
        let (_, result, metrics) =
            assess_output_parity(gen_core::MemoryStrategy::Resident, &[0], &[0, 1]);
        assert!(matches!(
            result,
            gen_core::MemoryParityResult::Failed { .. }
        ));
        assert!(metrics.is_none());
    }

    /// Shared body for the FLUX.2 offload A/B harnesses (epic 10765 Phase 1c, sc-10868 dev / sc-11008
    /// klein). Loads `label`'s snapshot from the `dir_env` env var and runs ONE probed 1024²
    /// generation whose residency mode is carried by `GenerationMemory::stage_residency`, calibrated
    /// with `FLUX2_OFFLOAD_MODE=request-staged`; it prints one strict `MEMORY_EVIDENCE_V1` record and
    /// writes the raw RGB pixels to `FLUX2_OUT`. Run each rung in a SEPARATE process, setting
    /// `FLUX2_PARITY_REFERENCE` to the resident raw RGB after that first run. Staged residency must be
    /// byte-exact; decode-composed rungs use the provider-owned `rgb8_max_abs_error <= 2` contract and
    /// also print changed fraction, mean absolute error, RMSE, and PSNR. The staged peak must be
    /// materially lower because the dense text encoder is dropped before the DiT loads. Separate
    /// processes are REQUIRED — candle's cudarc caching
    /// allocator never returns pages to the driver, so a second in-process run reuses the first run's
    /// pool and reads the same peak. `honor_quant` reads `FLUX2_QUANT` (q4/q8) — set for both dev (folds
    /// the 32B DiT + Mistral TE) and klein (sc-11031: folds only the 9B DiT, Qwen3 TE stays dense);
    /// unset `FLUX2_QUANT` loads the dense tier. Needs a real-file (hardlink-staged, not raw-HF-symlink)
    /// snapshot in `dir_env` and a CUDA device.
    #[cfg(feature = "cuda")]
    fn run_probed_offload_ab(
        label: &str,
        dir_env: &str,
        load: fn(&LoadSpec) -> gen_core::Result<Box<dyn Generator>>,
        honor_quant: bool,
        steps: u32,
    ) {
        let dir = std::env::var(dir_env).unwrap_or_else(|_| {
            panic!("set {dir_env} to a real-file (hardlink-staged) {label} snapshot")
        });
        let out = std::env::var("FLUX2_OUT").expect("set FLUX2_OUT to the pixel-dump path");
        let mut spec = LoadSpec::new(WeightsSource::Dir(dir.into()));
        // honor FLUX2_QUANT (q4/q8) when set, else load dense. dev fits only quantized (bf16 is a
        // fixture); klein (sc-11031) quantizes its DiT and keeps the Qwen3 TE dense, or loads bf16 dense.
        if honor_quant {
            spec = match std::env::var("FLUX2_QUANT")
                .unwrap_or_default()
                .to_lowercase()
                .as_str()
            {
                "q4" => spec.with_quant(Quant::Q4),
                "q8" => spec.with_quant(Quant::Q8),
                _ => spec,
            };
        }
        spec.load_shape = gen_core::LoadShape::DeferredMaterialization;
        let rung = std::env::var("FLUX2_MEMORY_RUNG").unwrap_or_else(|_| {
            if std::env::var("FLUX2_OFFLOAD_MODE").is_ok_and(|mode| mode == "request-staged") {
                "staged".to_owned()
            } else {
                "resident".to_owned()
            }
        });
        let strategy = match rung.as_str() {
            "resident" => gen_core::MemoryStrategy::Resident,
            "staged" => gen_core::MemoryStrategy::StagedResidency,
            "decode" => gen_core::MemoryStrategy::BoundedDecode,
            "attention" => gen_core::MemoryStrategy::BoundedAttention,
            "blocks" => gen_core::MemoryStrategy::BoundedTransformerResidency,
            value => panic!("unsupported FLUX2_MEMORY_RUNG={value}"),
        };
        let mut req = GenerationRequest {
            prompt: "a rusty robot holding a lit candle, studio lighting".into(),
            width: 1024,
            height: 1024,
            steps: Some(steps),
            seed: Some(42),
            count: 1,
            ..Default::default()
        };
        assert!(
            candle_gen::testkit::reset_cuda_mempool_high_water(0),
            "reset CUDA live-allocation high-water"
        );
        let mut probe = candle_gen::testkit::VramProbe::start_rendered();
        let load_phase = probe.phase();
        let g = load(&spec).unwrap_or_else(|e| panic!("load {label}: {e}"));
        probe.end_load(load_phase);
        let contract = g
            .memory_strategy_contract()
            .expect("FLUX.2-dev memory contract");
        let tier = memory_strategy::resolved_numeric_tier(&spec).expect("numeric tier");
        let context = gen_core::standard_memory_behavior_context(
            contract,
            strategy,
            tier,
            gen_core::MemoryBehaviorRoute {
                mode: gen_core::MemoryMode::TextToImage,
                reference_count: 0,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .expect("memory context");
        assert!(matches!(
            g.memory_strategy_safety_check(&context),
            gen_core::MemorySafetyDecision::Accept
        ));
        let mut handle = g
            .prepare_memory_execution(&req, &context, None)
            .expect("prepare memory execution")
            .expect("memory execution handle");
        handle
            .apply_to_request(&mut req)
            .expect("apply memory execution");
        let generate_phase = probe.phase();
        let output = g.generate(&req, &mut |_| {}).expect("generate");
        probe.end_gen(generate_phase);
        handle
            .finish(gen_core::MemoryRunOutcome::Complete)
            .expect("finish memory execution");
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
        let (parity, parity_result) = measured_output_parity(strategy, &img.pixels);
        let parity_failure = match &parity_result {
            gen_core::MemoryParityResult::Failed { reason } => Some(reason.clone()),
            _ => None,
        };
        eprintln!(
            "{}",
            candle_gen::testkit::memory_evidence_v1_line_with_parity(
                candle_gen::testkit::MemoryEvidenceProbe {
                    resolved_route: label,
                    declared_calibration: candle_gen::testkit::expected_memory_calibration(
                        spec.load_shape,
                    ),
                    observed_calibration: contract.calibration.clone().expect("calibration"),
                    tier: memory_strategy::resolved_numeric_tier(&spec)
                        .expect("resolved numeric tier"),
                    load_shape: spec.load_shape,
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
                    engaged_composition: contract.engaged_composition(strategy),
                    parameters: context.selection.parameters,
                    observed_peak_bytes: live_peak_bytes,
                    harness_version: "candle-flux2-memory-ladder-v1",
                    output_bytes: &img.pixels,
                },
                parity,
                parity_result,
            )
        );
        eprintln!(
            "MEMORY_EVIDENCE_DIAGNOSTIC gpu={} {report} bytes={} {}x{} out={out}",
            candle_gen::testkit::probe_gpu(),
            img.pixels.len(),
            img.width,
            img.height
        );
        if let Some(reason) = parity_failure {
            panic!("FLUX.2 memory-ladder output parity failed: {reason}");
        }
    }

    /// Sequential-residency GPU validation (epic 10765 Phase 1c, sc-10868) for FLUX.2-**dev** (Mistral
    /// TE, guidance-distilled 32B). See [`run_probed_offload_ab`] for the A/B protocol. Ignored by
    /// default; needs a hardlink-staged FLUX.2-dev snapshot in `FLUX2_DEV_DIR`, a `FLUX2_QUANT` of
    /// `q4`/`q8` (the 32B needs it — omit only for a dense fixture), and a CUDA device.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn flux2_dev_probed_generate_for_offload_ab() {
        run_probed_offload_ab("flux2_dev", "FLUX2_DEV_DIR", load_dev, true, 8);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED tests::flux2_dev_probed_generate_for_offload_ab"
        );
    }

    /// klein sibling of [`flux2_dev_probed_generate_for_offload_ab`] (epic 10765 Phase 1c follow-up,
    /// sc-11008 bf16 / sc-11031 q4/q8). Same A/B protocol, but loads FLUX.2-**klein**-9B (Qwen3 TE + 9B
    /// DiT) from `FLUX2_KLEIN_DIR` at 4 steps CFG-free. `honor_quant = true` reads `FLUX2_QUANT` (q4/q8)
    /// now that klein quantizes its DiT on-the-fly off the dense BFL snapshot (sc-11031) — the Qwen3 TE
    /// stays dense bf16 in every tier; omit `FLUX2_QUANT` for the bf16-dense tier. Directly captures the
    /// klein resident-vs-sequential peak per tier that sc-10920 could only arch-scale, validating that
    /// dropping the DENSE ~16 GB Qwen3 TE before the 9B DiT loads is the sequential floor. Ignored by
    /// default; needs a hardlink-staged klein diffusers snapshot (`text_encoder/` = Qwen3,
    /// `transformer/`, `vae/`, `tokenizer/`) in `FLUX2_KLEIN_DIR` and a CUDA device.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn flux2_klein_probed_generate_for_offload_ab() {
        run_probed_offload_ab("flux2_klein_9b", "FLUX2_KLEIN_DIR", load_klein, true, 4);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED tests::flux2_klein_probed_generate_for_offload_ab"
        );
    }

    /// Reference-bearing companion to [`flux2_klein_probed_generate_for_offload_ab`]. One process
    /// exercises one exact route/rung coordinate through the bespoke context-bearing loader. Set
    /// `FLUX2_KLEIN_ROUTE` to `edit`, `reference`, `character`, or `style`; set
    /// `FLUX2_MEMORY_RUNG` to `resident`, `staged`, `decode`, `attention`, or `blocks`. The reference
    /// is any image format accepted by the `image` crate at `FLUX2_KLEIN_REF`; output/parity use the same `FLUX2_OUT` and
    /// `FLUX2_PARITY_REFERENCE` protocol as the registered text route. Invoke the coordinates in
    /// separate serial GPU0 processes because the CUDA allocator retains its pool.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs FLUX2_KLEIN_DIR + FLUX2_KLEIN_REF + FLUX2_OUT and a CUDA GPU"]
    fn flux2_klein_reference_routes_probed_memory_ladder() {
        use candle_gen::testkit::env_path;

        let root = env_path("FLUX2_KLEIN_DIR");
        let reference_path = env_path("FLUX2_KLEIN_REF");
        let reference_rgb = candle_gen::gen_core::__model_input_reader!(
image::open(&reference_path),
"crates/media/candle-gen/candle-gen-flux2/src/lib.rs::flux2_klein_reference_routes_probed_memory_ladder::image::open@156009",
Reference,
&reference_path,
|__model_input_path| image::open(__model_input_path)
,
origin = candle_gen::gen_core::model_input_proof::SourceOrigin::ExternalSelected
)
            .unwrap_or_else(|error| panic!("decode {}: {error}", reference_path.display()))
            .to_rgb8();
        let reference = Image {
            width: reference_rgb.width(),
            height: reference_rgb.height(),
            pixels: reference_rgb.into_raw(),
        };
        let out = std::env::var("FLUX2_OUT").expect("set FLUX2_OUT to the pixel-dump path");
        let route = std::env::var("FLUX2_KLEIN_ROUTE").unwrap_or_else(|_| "edit".to_owned());
        let (mode, route_label) = match route.as_str() {
            "edit" => (gen_core::MemoryMode::Edit, "flux2_klein_9b_edit"),
            "reference" => (gen_core::MemoryMode::Edit, "flux2_klein_9b_reference"),
            "character" => (
                gen_core::MemoryMode::Other("character_image".to_owned()),
                "flux2_klein_9b_character",
            ),
            "style" => (
                gen_core::MemoryMode::Other("style_variations".to_owned()),
                "flux2_klein_9b_style",
            ),
            value => panic!("unsupported FLUX2_KLEIN_ROUTE={value}"),
        };
        let rung = std::env::var("FLUX2_MEMORY_RUNG").unwrap_or_else(|_| "resident".to_owned());
        let strategy = match rung.as_str() {
            "resident" => gen_core::MemoryStrategy::Resident,
            "staged" => gen_core::MemoryStrategy::StagedResidency,
            "decode" => gen_core::MemoryStrategy::BoundedDecode,
            "attention" => gen_core::MemoryStrategy::BoundedAttention,
            "blocks" => gen_core::MemoryStrategy::BoundedTransformerResidency,
            value => panic!("unsupported FLUX2_MEMORY_RUNG={value}"),
        };
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        spec = match std::env::var("FLUX2_QUANT")
            .unwrap_or_default()
            .to_lowercase()
            .as_str()
        {
            "q4" => spec.with_quant(Quant::Q4),
            "q8" => spec.with_quant(Quant::Q8),
            _ => spec,
        };
        spec.load_shape = gen_core::LoadShape::DeferredMaterialization;
        let contract = memory_strategy::klein_provider_contract(&spec).expect("Klein contract");
        let tier = memory_strategy::resolved_numeric_tier(&spec).expect("numeric tier");
        let context = gen_core::standard_memory_behavior_context(
            &contract,
            strategy,
            tier,
            gen_core::MemoryBehaviorRoute {
                mode: mode.clone(),
                reference_count: 1,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .expect("reference-route memory context");
        memory_strategy::validate_context(&contract, &context, tier.quant)
            .expect("reference-route admission");
        let req = Flux2EditRequest {
            prompt: "turn the reference into a cinematic portrait with warm studio lighting".into(),
            width: 1024,
            height: 1024,
            steps: 4,
            guidance: 1.0,
            seed: 42,
            ..Default::default()
        };

        assert!(
            candle_gen::testkit::reset_cuda_mempool_high_water(0),
            "reset CUDA live-allocation high-water"
        );
        let mut probe = candle_gen::testkit::VramProbe::start_rendered();
        let load_phase = probe.phase();
        let model = Flux2Edit::load_klein_with_memory_context(
            &Flux2EditPaths {
                root,
                adapters: Vec::new(),
            },
            &spec,
            &context,
        )
        .expect("load context-bound Klein edit");
        probe.end_load(load_phase);

        let mut stale = context.clone();
        stale.calibration_fingerprint.push_str("-stale");
        assert!(
            model
                .generate_with_memory_context(
                    &stale,
                    &req,
                    std::slice::from_ref(&reference),
                    &mut |_| {}
                )
                .is_err(),
            "fingerprint/context mutation must fail before generation"
        );

        let generate_phase = probe.phase();
        let img = model
            .generate_with_memory_context(
                &context,
                &req,
                std::slice::from_ref(&reference),
                &mut |_| {},
            )
            .expect("generate context-bound Klein reference route");
        probe.end_gen(generate_phase);
        let report = probe.report().assert_trustworthy(1.0);
        let live_peak_bytes = candle_gen::testkit::cuda_mempool_used_high_bytes(0)
            .expect("read CUDA live-allocation high-water");
        assert!(
            live_peak_bytes > 0,
            "CUDA live-allocation peak must be positive"
        );
        std::fs::write(&out, &img.pixels).expect("write pixels");
        let (parity, parity_result) = measured_output_parity(strategy, &img.pixels);
        let parity_failure = match &parity_result {
            gen_core::MemoryParityResult::Failed { reason } => Some(reason.clone()),
            _ => None,
        };
        eprintln!(
            "{}",
            candle_gen::testkit::memory_evidence_v1_line_with_parity(
                candle_gen::testkit::MemoryEvidenceProbe {
                    resolved_route: "flux2_klein_9b",
                    declared_calibration: candle_gen::testkit::expected_memory_calibration(
                        spec.load_shape,
                    ),
                    observed_calibration: contract.calibration.clone().expect("calibration"),
                    tier,
                    load_shape: spec.load_shape,
                    mode,
                    overlay: None,
                    geometry: context.geometry,
                    strategy,
                    engaged_composition: contract.engaged_composition(strategy),
                    parameters: context.selection.parameters,
                    observed_peak_bytes: live_peak_bytes,
                    harness_version: "candle-flux2-klein-reference-memory-ladder-v1",
                    output_bytes: &img.pixels,
                },
                parity,
                parity_result,
            )
        );
        eprintln!(
            "MEMORY_EVIDENCE_DIAGNOSTIC route={route_label} gpu={} {report} bytes={} {}x{} out={out}",
            candle_gen::testkit::probe_gpu(),
            img.pixels.len(),
            img.width,
            img.height,
        );
        if let Some(reason) = parity_failure {
            panic!("FLUX.2 reference memory-ladder output parity failed: {reason}");
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED tests::flux2_klein_reference_routes_probed_memory_ladder"
        );
    }
}
