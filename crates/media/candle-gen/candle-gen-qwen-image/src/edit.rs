//! The Qwen-Image-**Edit** provider (sc-5487, epic 5480) — the candle (Windows/CUDA) sibling of
//! `mlx-gen-qwen-image`'s `QwenImageEdit`. Reference-conditioned image editing on `qwen_image_edit`:
//!
//! 1. **VL conditioning** — the reference + edit prompt go through the [`QwenVisionLanguageEncoder`]
//!    (vision tower + LM splice, Slice A) to `[1, S−64, 3584]` prompt embeds (the vision tower runs
//!    once, reused across the positive/negative prompts).
//! 2. **Dual-latent** — each reference is VAE-encoded + packed and concatenated **after** the noise
//!    over the sequence axis; the transformer's 3-axis RoPE spans `[noise] + references`
//!    ([`QwenTransformer::forward_edit`]). `zero_cond_t` (Edit-2511) modulates the conditioning
//!    tokens as clean; the original Edit / 2509 runs a single timestep (auto-detected from the
//!    transformer config).
//! 3. flow-match Euler denoise (true CFG with norm-rescale) → slice the noise prefix → VAE decode.
//!
//! A bespoke provider driven **directly** by the worker (like [`crate::control_fun::QwenFunControl`]
//! and `candle_gen_sdxl::SdxlEdit`) — the registered `qwen_image` descriptor stays txt2img-only.
//!
//! NB: candle's CUDA attention indexes scores with i32, so a joint sequence whose scores tensor
//! exceeds `i32::MAX` elements (~2.1B) would silently corrupt — the shared `JointAttention` guards
//! this by chunking over query rows once the scores exceed `ATTN_SCORES_BUDGET` (sc-6217), and the
//! `edit_validate` high-res run confirms a coherent 1536² edit through that chunked path.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::snapshot_source::{SceneWorksSnapshot, TierSources};
use candle_gen::gen_core::{
    AdapterSpec, GenerationMemory, Image, MemoryProviderContract, MemoryRunContext, OffloadPolicy,
    PreviewSink, Progress, WeightsSource,
};
use candle_gen::{CandleError, Result};
use gen_core_tokenizer::TextTokenizer;

use crate::config::{TextEncoderConfig, TransformerConfig, NEGATIVE_FALLBACK};
use crate::image_processor::{ImageInput, QwenImageProcessor};
use crate::pipeline;
use crate::transformer::QwenTransformer;
use crate::vae::{QwenVae, QwenVaeEncoder};
use crate::vision_language::{
    load_vision_language_encoder_with_text_encoder, validate_builtin_vision_encoder_source,
    QwenVisionLanguageEncoder,
};
use crate::vl_tokenizer::{
    condition_resize_dims, encode_reference_latents, preprocess_edit_image, tokenize_edit_text,
};

/// The transformer runs bf16 (native dtype); the VL encoder + VAE run f32.
pub(crate) const DIT_DTYPE: DType = DType::BF16;
const ENC_DTYPE: DType = DType::F32;

pub(crate) const EDIT_2511_BASE_ROUTE: &str = "qwen_image_edit_2511";
pub(crate) const EDIT_2511_LIGHTNING_ROUTE: &str = "qwen_image_edit_2511_lightning";
pub(crate) const EDIT_2511_REPO_DIR: &str = "models--SceneWorks--qwen-image-edit-2511-mlx";
pub(crate) const EDIT_2511_REVISION: &str = "0dfbf3a018bcee42d77de14494c35f97a7531def";
/// Every exact identity the Edit-2511 base may be bound to: the MLX tier tree at any tier, and its
/// published Candle-native GGML twin at q4/q8 (SW-7285), which SceneWorks resolves on
/// Windows/Linux. Exact repository + revision; nothing else is admitted.
const EDIT_2511_SOURCES: TierSources = TierSources::with_candle_twin(
    SceneWorksSnapshot::new("qwen-image-edit-2511-mlx", EDIT_2511_REVISION),
    SceneWorksSnapshot::new(
        "qwen-image-edit-2511-candle",
        "c8cb2566415852b1f3c9929b3462b3e828e49b5f",
    ),
);
const EDIT_2511_LIGHTNING_REPO_DIR: &str = "models--lightx2v--Qwen-Image-Edit-2511-Lightning";
const EDIT_2511_LIGHTNING_REVISION: &str = "d74eba145674fd7e31b949324e148e21e7118abd";
const EDIT_2511_LIGHTNING_FILE: &str =
    "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors";

/// Exact artifact recipe admitted to the Edit-2511 memory ladder. The recipe stays distinct from
/// the generic `overlay=lora` axis: the built-in Lightning distill must never be mistaken for an
/// arbitrary user adapter, and a user adapter must never borrow the distilled route's evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QwenEditArtifactRecipe {
    Plain,
    UserAdapters,
    Lightning,
    LightningWithUserAdapters,
}

/// The built-in Lightning distill has optimized evidence only as a singleton adapter recipe.
/// A user adapter changes the executable composition, so it remains a valid resident/direct load
/// but must never consume the singleton's staged/decode/attention evidence.
pub(crate) fn validate_memory_recipe_context(
    recipe: QwenEditArtifactRecipe,
    context: &MemoryRunContext,
) -> Result<()> {
    if recipe == QwenEditArtifactRecipe::LightningWithUserAdapters
        && context.selection.strategy != candle_gen::gen_core::MemoryStrategy::Resident
    {
        return Err(CandleError::Msg(
            "qwen edit: Lightning plus user adapters is resident-only; optimized memory evidence belongs to the singleton built-in distill"
                .to_owned(),
        ));
    }
    Ok(())
}

impl QwenEditArtifactRecipe {
    fn is_lightning(self) -> bool {
        matches!(self, Self::Lightning | Self::LightningWithUserAdapters)
    }
}

/// The conditioning produced by [`QwenEdit::encode_conditioning`] and consumed by
/// [`QwenEdit::denoise_and_decode`]: `(pos_embeds, neg_embeds, static_reference_latents, cond_grids)`.
/// The pieces that must survive the VL-encoder drop in the sequential path (all small — no model weights).
type EditConditioning = (Tensor, Option<Tensor>, Tensor, Vec<(usize, usize)>);

/// Paths to the Qwen-Image-Edit checkpoint.
pub struct QwenEditPaths {
    /// The `Qwen/Qwen-Image-Edit` diffusers snapshot dir (`text_encoder/` [LM + vision], `transformer/`,
    /// `vae/`, `tokenizer/`). The validated reference is `-2511`.
    pub root: PathBuf,
    /// Optional decoder-LM substitution. The provider validates the complete Qwen2.5-VL text
    /// contract at construction; the image-conditioning `visual.*` tower remains sourced from
    /// `root/text_encoder` because it is outside the decoder contract.
    pub text_encoder: Option<WeightsSource>,
    /// LoRA/LoKr adapters folded into the MMDiT at load (sc-6220) — e.g. the Qwen-Image-Edit-2511
    /// Lightning distill, stacked ahead of any user adapters. **Empty** = the production (non-distilled)
    /// edit path: the transformer loads via the mmap fast path, byte-identical to before.
    pub adapters: Vec<AdapterSpec>,
    /// Legacy load-time policy retained for source compatibility. Image residency is request-scoped;
    /// [`QwenEditRequest::stage_residency`] is the sole lifecycle authority.
    pub offload_policy: OffloadPolicy,
}

/// One Qwen-Image-Edit generation request.
#[derive(Clone)]
pub struct QwenEditRequest {
    pub prompt: String,
    pub negative: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    pub scheduler_shift: Option<f32>,
    /// True-CFG guidance scale; 1.0 keeps the recommended single-forward Lightning path.
    pub guidance: f32,
    pub seed: u64,
    /// The Qwen-Image-Edit-2511-Lightning few-step distill path (sc-6220): use the static-shift
    /// [`pipeline::lightning_sigmas`] schedule, with CFG-off recommended (guidance 1.0). Explicit
    /// guidance enables the negative branch. The matching distill LoRA must be supplied
    /// via [`QwenEditPaths::adapters`]. `false` = the production multi-step true-CFG path.
    pub lightning: bool,
    /// Release the text/VAE-encode phase before loading the DiT/VAE-decode phase for this request.
    pub stage_residency: bool,
    /// Shared memory-ladder selection configured by the worker's request scope.
    pub memory: Option<GenerationMemory>,
    pub cancel: CancelFlag,
    /// Per-step latent-preview sink (epic 16948, sc-16952) — the bespoke-request twin of
    /// [`gen_core::GenerationRequest::preview`](candle_gen::gen_core::GenerationRequest::preview),
    /// carried as a field because the edit lane is a bespoke provider the worker drives by name
    /// rather than through the registry. The [`Default`] is inert, and an inert sink is
    /// seeded-byte-identical to a render with no preview at all.
    ///
    /// The frames are of the **target** image only. The reference latents are concatenated onto the
    /// DiT sequence inside the predict closure and narrowed straight back off, so the sampler's
    /// running latent — the only thing the hook is ever handed — never carries a reference token.
    pub preview: PreviewSink,
    /// Optional Perturbed-Attention Guidance (PAG) configuration (SW-7179).
    pub pag: Option<candle_gen::gen_core::PagConfig>,
    /// Optional Normalized Attention Guidance (NAG). Active NAG needs CFG off (`guidance` 1.0) and
    /// PAG off; its negative prompt replaces [`Self::negative`].
    pub nag: Option<candle_gen::gen_core::NagConfig>,
}

impl Default for QwenEditRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative: String::new(),
            width: 1024,
            height: 1024,
            steps: 30,
            sampler: None,
            scheduler: None,
            scheduler_shift: None,
            guidance: 4.0,
            seed: 0,
            lightning: false,
            stage_residency: false,
            memory: None,
            cancel: CancelFlag::default(),
            preview: PreviewSink::default(),
            pag: None,
            nag: None,
        }
    }
}

/// Shared PAG capability for Qwen-Image-Edit 2511 / Lightning (60 blocks, default `[30]`).
pub fn pag_capability() -> candle_gen::gen_core::PagCapability {
    crate::pag_capability()
}

/// Validate and resolve an optional [`PagConfig`](candle_gen::gen_core::PagConfig) for
/// `QwenEdit`.
pub fn resolve_edit_pag(
    pag: Option<&candle_gen::gen_core::PagConfig>,
) -> Result<Option<candle_gen::gen_core::PagResolved>> {
    candle_gen::gen_core::resolve_pag(Some(&pag_capability()), "qwen_image_edit", pag).map_err(
        |err| match err.kind() {
            candle_gen::gen_core::PagPolicyErrorKind::Unsupported => {
                CandleError::Unsupported(err.to_string())
            }
            candle_gen::gen_core::PagPolicyErrorKind::Invalid => {
                CandleError::Msg(format!("qwen_image_edit: {err}"))
            }
        },
    )
}

/// Validate and resolve the request's NAG against the edit capability: `None` when absent or
/// inactive, a typed refusal while CFG or PAG is on.
pub fn resolve_edit_nag(req: &QwenEditRequest) -> Result<Option<&candle_gen::gen_core::NagConfig>> {
    let default_guidance = if req.lightning {
        1.0
    } else {
        crate::config::DEFAULT_GUIDANCE
    };
    let pag_active = req.pag.as_ref().is_some_and(|pag| pag.scale > 0.0);
    candle_gen::gen_core::resolve_nag_guided(
        Some(&crate::nag_capability(default_guidance)),
        req.nag.as_ref(),
        Some(req.guidance),
        None,
        &[],
        pag_active,
    )
    .map_err(|err| match err {
        candle_gen::gen_core::NagPolicyError::Unsupported => {
            CandleError::Unsupported(format!("qwen_image_edit: {err}"))
        }
        candle_gen::gen_core::NagPolicyError::Invalid(_) => {
            CandleError::Msg(format!("qwen_image_edit: {err}"))
        }
    })
}

/// Guidance receipts of one edit.
#[derive(Default)]
struct EditGuidanceReports {
    pag: Option<candle_gen::gen_core::PagExecutionReport>,
    nag: Option<candle_gen::gen_core::NagExecutionReport>,
}

/// mmap a [`VarBuilder`] over every `.safetensors` in `root/sub` at `dtype`.
fn component_vb(
    root: &Path,
    sub: &str,
    dtype: DType,
    device: &Device,
) -> Result<VarBuilder<'static>> {
    candle_gen::component_vb(root, sub, dtype, device, "qwen edit")
}

/// Load every `.safetensors` in `root/transformer` into one CPU tensor map (native dtype). The eager
/// load (vs the mmap [`component_vb`] fast path) is what lets the adapter deltas fold into the dense
/// Build the MMDiT, applying LoRA/LoKr `adapters` by the route the base tier + adapter type allow
/// (sc-6220, sc-11091, sc-11684):
///
/// * **No adapters** — the mmap fast path (byte-identical to before), serving a dense *or* packed base.
/// * **Additive residual** ([`crate::adapters::install_additive`]) — the DEFAULT whenever the adapters
///   have a deferred form (plain LoRA / structured LoKr), on a **packed q4/q8 OR dense bf16** base. Build
///   the DiT via the mmap fast path (base kept as-is — q4/q8 codes or dense weights, never
///   dequantized/folded) then push each adapter as `y = base(x) + Σ scale·((x·A)·B)`. So the
///   Qwen-Image-Edit-2511-Lightning distill (all 720 attn+MLP Linears) applies at the base's footprint and
///   the adapted DiT stays streamable under sequential residency ([`QwenEdit::load_transformer_seq`]) —
///   instead of the eager fold's whole-DiT CPU load. Costs ~1 ULP vs the fold (`W·x + δ·x ≠ (W+δ)·x`),
///   accepted uniformly across tiers (sc-11684).
/// * **Dense fold fallback** ([`crate::adapters::merge_adapters`], `W += δ` in f32) — ONLY for adapter
///   types with no deferred form (**LoHa**'s Hadamard, **untagged third-party LyCORIS LoKr**) on a dense
///   base. Bit-exact but not streamable; these types are rare and dense-only (on a packed base
///   `install_additive` errors — there is no dense `W` to fold into).
///
/// A non-empty `adapters` slice that matches no MMDiT module errors on either route (it never renders an
/// unadapted image silently).
pub(crate) fn load_transformer(
    root: &Path,
    adapters: &[AdapterSpec],
    dtype: DType,
    device: &Device,
    stream_transformer_blocks: bool,
    cancel: &CancelFlag,
) -> Result<QwenTransformer> {
    let cfg = TransformerConfig::qwen_image();

    let dit_dir = root.join("transformer");
    // The DiT packed-detects each `Linear`: an MLX-packed edit tier (`SceneWorks/qwen-image-edit-2511
    // -mlx` q4/q8) loads straight from the packed parts at the `group_size` read from
    // `transformer/config.json` (64); a dense Edit snapshot loads unchanged (the group size is inert on
    // the dense path). See `crate::transformer_group_size`.
    let gs = crate::transformer_group_size(&dit_dir);
    let build_base = |stream: bool| -> Result<QwenTransformer> {
        if stream {
            let files = candle_gen::sorted_safetensors(&dit_dir, "qwen edit")?;
            if let Some(packed) = crate::transformer_packed_config(&dit_dir) {
                use candle_gen::quant::PackedWeightSidecars;

                let prepared = PackedWeightSidecars::open_and_prepare_prefix_cancelable(
                    &files,
                    &dit_dir,
                    packed,
                    device,
                    cancel,
                    "transformer_blocks.",
                );
                if cancel.is_cancelled() {
                    return Err(CandleError::Canceled);
                }
                let (source, sidecars) = prepared?;
                let sidecars = Arc::new(sidecars);
                let vb = VarBuilder::from_backend(Box::new(source), dtype, device.clone());
                return Ok(QwenTransformer::new_block_streamed_with_sidecars_gs(
                    &cfg, vb, gs, sidecars,
                )?);
            }
            return Ok(QwenTransformer::new_block_streamed_gs(
                &cfg,
                component_vb(root, "transformer", dtype, device)?,
                gs,
            )?);
        }
        Ok(QwenTransformer::new_gs(
            &cfg,
            component_vb(root, "transformer", dtype, device)?,
            gs,
        )?)
    };
    if adapters.is_empty() {
        return build_base(stream_transformer_blocks);
    }
    // Additive residual for anything with a deferred form — REQUIRED on a packed base (no dense `W` to
    // fold), and now the default on a DENSE base too (sc-11684) so the adapted DiT loads at the base's
    // footprint and streams under sequential residency instead of the eager whole-DiT fold. LoHa /
    // untagged-LyCORIS-LoKr on a dense base have no deferred form → fall through to the fold below.
    if crate::transformer_is_packed(&dit_dir)
        || crate::adapters::adapters_additive_capable(adapters)?
    {
        // Base kept as-is (packed q4/q8 codes or dense weights) via the mmap fast path, then push the
        // LoRA/LoKr as forward-time residuals — never folding a delta into the base. When
        // `stream_transformer_blocks` is active, block residuals attach per-window in `run_blocks`
        // (`SW-7439` / OPT-12, unlocking `qwen_image_edit_2511_lightning` R4 parity).
        let mut dit = build_base(stream_transformer_blocks)?;
        // Discard the report — like the fold path below, library code stays quiet on stderr; a
        // non-matching adapter surface already errors inside `install_additive` (sc-9035 / F-051).
        let _ = crate::adapters::install_additive(&mut dit, adapters)?;
        return Ok(dit);
    }
    // LoHa and untagged LyCORIS LoKr reconstruct full module deltas. Dense targets fold in
    // source order into a lazy `CheckpointDeltas` VarBuilder, which supports both resident and
    // per-window streamed block materialization.
    let vb = crate::adapters::fold_checkpoint(
        component_vb(root, "transformer", dtype, device)?,
        adapters,
    )?;
    if stream_transformer_blocks {
        return Ok(QwenTransformer::new_block_streamed_gs(&cfg, vb, gs)?);
    }
    Ok(QwenTransformer::new_gs(&cfg, vb, gs)?)
}

/// `transformer/config.json` `zero_cond_t` (Edit-2511 = true; the original Edit / 2509 omit it).
///
/// A genuinely-absent `transformer/config.json` (the original Edit / 2509 snapshots don't gate on it)
/// or an absent `zero_cond_t` key defaults to `false`. But a *present-but-corrupt* config — I/O error,
/// malformed JSON, or a `zero_cond_t` of the wrong type — errors loudly rather than silently switching
/// an Edit-2511 render to the 2509 single-timestep modulation on a damaged snapshot (sc-9010 / F-073).
fn read_zero_cond_t(root: &Path) -> Result<bool> {
    let path = root.join("transformer/config.json");
    let text = match candle_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(&path),
"crates/media/candle-gen/candle-gen-qwen-image/src/edit.rs::read_zero_cond_t::std::fs::read_to_string@16169",
ArtifactInput,
&path,
|__model_input_path| std::fs::read_to_string(__model_input_path)
) {
        Ok(t) => t,
        // Absent config ⇒ documented default (2509 / original Edit).
        Err(ref e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => {
            return Err(CandleError::Msg(format!(
                "qwen edit: read {}: {e}",
                path.display()
            )))
        }
    };
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        CandleError::Msg(format!(
            "qwen edit: parse {} (corrupt snapshot?): {e}",
            path.display()
        ))
    })?;
    match v.get("zero_cond_t") {
        // Key absent ⇒ documented default.
        None | Some(serde_json::Value::Null) => Ok(false),
        Some(b) => b.as_bool().ok_or_else(|| {
            CandleError::Msg(format!(
                "qwen edit: `zero_cond_t` in {} must be a bool, got {b}",
                path.display()
            ))
        }),
    }
}

/// Locate the assembled HF `tokenizer.json` (sc-6294). The original `Qwen-Image-Edit` ships it under
/// `tokenizer/`, but `Qwen-Image-Edit-2511` ships the assembled file only inside the Qwen2.5-VL
/// processor bundle (`processor/tokenizer.json`) — the `tokenizer/` dir there carries just the BPE
/// source (`merges.txt`/`vocab.json`). The two locations are byte-identical (same SHA256), so prefer
/// `tokenizer/`, then fall back to `processor/`, so a whole-repo -2511 download loads without a
/// hand-staged tokenizer.json.
#[cfg(test)]
fn tokenizer_json_path(root: &Path) -> Result<PathBuf> {
    for rel in ["tokenizer/tokenizer.json", "processor/tokenizer.json"] {
        let p = root.join(rel);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err(CandleError::Msg(format!(
        "qwen edit: no tokenizer.json under tokenizer/ or processor/ (at {})",
        root.display()
    )))
}

/// The loaded Qwen-Image-Edit model. [`candle_gen::Residency`] exclusively owns either the warm
/// component pair or the two deferred phase loaders. The image processor, tokenizer, and
/// `zero_cond_t` flag are cheap and always resident.
pub struct QwenEdit {
    unobserved_adapter_count: usize,
    device: Device,
    residency: candle_gen::Residency<EditText, EditHeavy>,
    lifecycle: Mutex<()>,
    stream_cancel: Arc<Mutex<CancelFlag>>,
    processor: QwenImageProcessor,
    tokenizer: TextTokenizer,
    zero_cond_t: bool,
    /// Complete caller-prepared identity retained across request-scoped deferred loads.
    prepared_spec: Option<candle_gen::gen_core::LoadSpec>,
    /// Executable provider contract and exact context retained by the context-bearing constructor.
    /// `None` preserves the historical resident-only compatibility path.
    memory_contract: Option<MemoryProviderContract>,
    admitted_context: Option<MemoryRunContext>,
    loaded_quant: Option<candle_gen::gen_core::Quant>,
}

struct EditText {
    vl_encoder: QwenVisionLanguageEncoder,
    vae_encoder: QwenVaeEncoder,
}

struct EditHeavy {
    transformer: QwenTransformer,
    vae: QwenVae,
}

fn resolve_edit_text_encoder_source(
    root: &Path,
    selected: Option<&WeightsSource>,
) -> Result<candle_gen::gen_core::ValidatedEncoderSource> {
    let selected = selected
        .cloned()
        .unwrap_or_else(|| WeightsSource::Dir(root.join("text_encoder")));
    let selected = crate::ENCODER_CONTRACT.validate_source_against_base(&selected, root)?;
    selected.load_time_quant_bits(None, "qwen_image_edit")?;
    Ok(selected)
}

impl QwenEdit {
    /// Load the cheap tokenizer / processor / `zero_cond_t` and retain request-scoped component
    /// loaders. The first warm request caches all four components; a staged request loads the
    /// vision/VAE encoders and render bundle in separate phases.
    pub fn load(paths: &QwenEditPaths) -> Result<Self> {
        let root = paths.root.clone();
        let te_cfg = TextEncoderConfig::qwen_image();
        let text_encoder_source =
            resolve_edit_text_encoder_source(&root, paths.text_encoder.as_ref())?;
        // Qwen Edit always consumes the built-in visual tower, including when request residency is
        // staged. Admit its exact config + header surface before device creation, tokenizer parsing,
        // or retention of any deferred payload loader, then carry this pin into both load closures.
        let vision_encoder_source = validate_builtin_vision_encoder_source(&root)?;
        let device = candle_gen::default_device()?;

        // Shared tokenizer policy (F-134 / sc-11190) with the edit lane's own `-2511` processor-bundle
        // path resolution — one `tokenizer_config()` home keeps edit's caption tokenization identical to
        // the txt2img lane's.
        let tokenizer = text_encoder_source.read_tokenizer_unchanged(|path| {
            TextTokenizer::from_file(path, crate::control_common::tokenizer_config(&te_cfg))
                .map_err(|e| CandleError::Msg(format!("qwen edit: load tokenizer: {e}")))
        })?;

        let resident_root = root.clone();
        let resident_device = device.clone();
        let resident_adapters = paths.adapters.clone();
        let resident_text_encoder = text_encoder_source.clone();
        let resident_vision_encoder = vision_encoder_source.clone();
        let text_root = root.clone();
        let text_device = device.clone();
        let request_text_encoder = text_encoder_source;
        let request_vision_encoder = vision_encoder_source;
        let heavy_root = root.clone();
        let heavy_device = device.clone();
        let heavy_adapters = paths.adapters.clone();
        let stream_cancel = Arc::new(Mutex::new(CancelFlag::default()));
        let heavy_cancel = stream_cancel.clone();
        let residency = candle_gen::Residency::request_scoped_with_resident(
            move |_| {
                Ok((
                    EditText {
                        vl_encoder: load_vision_language_encoder_with_text_encoder(
                            &resident_text_encoder,
                            &resident_vision_encoder,
                            &resident_device,
                        )?,
                        vae_encoder: QwenVaeEncoder::new(component_vb(
                            &resident_root,
                            "vae",
                            ENC_DTYPE,
                            &resident_device,
                        )?)?,
                    },
                    EditHeavy {
                        transformer: load_transformer(
                            &resident_root,
                            &resident_adapters,
                            DIT_DTYPE,
                            &resident_device,
                            false,
                            &CancelFlag::default(),
                        )?,
                        vae: QwenVae::new(component_vb(
                            &resident_root,
                            "vae",
                            ENC_DTYPE,
                            &resident_device,
                        )?)?,
                    },
                ))
            },
            move |_| {
                Ok(EditText {
                    vl_encoder: load_vision_language_encoder_with_text_encoder(
                        &request_text_encoder,
                        &request_vision_encoder,
                        &text_device,
                    )?,
                    vae_encoder: QwenVaeEncoder::new(component_vb(
                        &text_root,
                        "vae",
                        ENC_DTYPE,
                        &text_device,
                    )?)?,
                })
            },
            move |_, stream_transformer_blocks| {
                Ok(EditHeavy {
                    transformer: load_transformer(
                        &heavy_root,
                        &heavy_adapters,
                        DIT_DTYPE,
                        &heavy_device,
                        stream_transformer_blocks,
                        &candle_gen::lock_recover(&heavy_cancel),
                    )?,
                    vae: QwenVae::new(component_vb(&heavy_root, "vae", ENC_DTYPE, &heavy_device)?)?,
                })
            },
        );

        Ok(Self {
            unobserved_adapter_count: paths.adapters.len(),
            zero_cond_t: read_zero_cond_t(&root)?,
            device,
            residency,
            lifecycle: Mutex::new(()),
            stream_cancel,
            processor: QwenImageProcessor::default(),
            tokenizer,
            prepared_spec: None,
            memory_contract: None,
            admitted_context: None,
            loaded_quant: None,
        })
    }

    /// Load through the exact prepared decoder-LM receipt retained by the caller.
    pub fn load_with_spec(
        paths: &QwenEditPaths,
        spec: &candle_gen::gen_core::LoadSpec,
    ) -> Result<Self> {
        match &spec.weights {
            WeightsSource::Dir(admitted_root) if admitted_root == &paths.root => {}
            WeightsSource::Dir(admitted_root) => {
                return Err(CandleError::Msg(format!(
                    "qwen edit: runtime base {} differs from admitted base {}",
                    paths.root.display(),
                    admitted_root.display()
                )));
            }
            WeightsSource::File(_) => {
                return Err(CandleError::Msg(
                    "qwen edit: admitted base must be the runtime snapshot directory".to_owned(),
                ));
            }
        }
        let mut model = spec.read_prepared_files_unchanged(|| {
            Self::load(&QwenEditPaths {
                root: paths.root.clone(),
                text_encoder: spec.text_encoder.clone(),
                adapters: spec.adapters.clone(),
                offload_policy: paths.offload_policy,
            })
        })?;
        model.prepared_spec = Some(spec.clone());
        Ok(model)
    }

    /// Load the exact Qwen-Image-Edit artifact and request-scoped realization admitted by the shared
    /// memory ladder. The complete context remains provider-owned until generation, where every axis
    /// is revalidated immediately before tensor work.
    pub fn load_with_memory_context(
        paths: &QwenEditPaths,
        spec: &candle_gen::gen_core::LoadSpec,
        context: &MemoryRunContext,
    ) -> Result<Self> {
        validate_base_binding(paths, spec)?;
        validate_memory_load_spec(spec)?;
        let artifact_recipe = validate_memory_artifact_recipe(spec)?;
        let loaded_quant = crate::memory_strategy::snapshot_quant_tier(spec, "qwen_image_edit")
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        if spec.quantize.is_some() && spec.quantize != loaded_quant {
            return Err(CandleError::Msg(format!(
                "qwen edit: requested {:?} but the admitted snapshot resolves to {loaded_quant:?}",
                spec.quantize
            )));
        }
        let contract = crate::memory_strategy::provider_contract("qwen_image_edit", spec)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        crate::memory_strategy::validate_edit_context(
            &contract,
            context,
            loaded_quant,
            !spec.adapters.is_empty(),
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?;
        validate_memory_recipe_context(artifact_recipe, context)?;

        let mut model = spec.read_prepared_files_unchanged(|| {
            Self::load(&QwenEditPaths {
                root: paths.root.clone(),
                text_encoder: spec.text_encoder.clone(),
                adapters: spec.adapters.clone(),
                offload_policy: paths.offload_policy,
            })
        })?;
        model.prepared_spec = Some(spec.clone());
        model.memory_contract = Some(contract);
        model.admitted_context = Some(context.clone());
        model.loaded_quant = loaded_quant;
        debug_assert_eq!(
            artifact_recipe.is_lightning(),
            spec.resolved_route.as_deref() == Some(EDIT_2511_LIGHTNING_ROUTE)
        );
        Ok(model)
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// The image processor [`Self::encode_conditioning`] expands the first reference with.
    pub(crate) fn processor(&self) -> &QwenImageProcessor {
        &self.processor
    }

    /// VL-encode one prompt against the precomputed `vision` embeds → `[1, S−64, 3584]` at the DiT
    /// dtype. `n_image_tokens` is the shared `<|image_pad|>` run length (from the image preprocess).
    /// Takes `vl_encoder` by ref so the resident and sequential paths encode identically.
    fn encode_prompt(
        &self,
        vl_encoder: &QwenVisionLanguageEncoder,
        prompt: &str,
        n_image_tokens: usize,
        vision: &Tensor,
    ) -> Result<Tensor> {
        let ids = tokenize_edit_text(&self.tokenizer, prompt, n_image_tokens)?;
        let len = ids.len();
        let input_ids = Tensor::from_vec(ids, (1, len), &self.device)?;
        let embeds = vl_encoder.encode_with_vision(&input_ids, vision)?;
        Ok(embeds.to_dtype(DIT_DTYPE)?)
    }

    /// The shared conditioning head (sc-10968): VL-encode the vision tower + prompt(s) and VAE-encode the
    /// reference dual-latent, borrowing the VL + VAE encoders so the resident and sequential paths produce
    /// byte-identical `(pos, neg, static_latents, cond_grids)`. The **first** reference drives the VL
    /// prompt embeds, **all** are VAE-encoded into the dual-latent sequence, and the **last** sets the
    /// condition resolution — the exact semantics of the pre-sc-10968 monolithic `generate`.
    fn encode_conditioning(
        &self,
        vl_encoder: &QwenVisionLanguageEncoder,
        vae_encoder: &QwenVaeEncoder,
        req: &QwenEditRequest,
        references: &[Image],
    ) -> Result<EditConditioning> {
        let first = references.first().ok_or_else(|| {
            CandleError::Msg("qwen edit: at least one reference image is required".into())
        })?;
        let last = references.last().expect("non-empty checked");

        // VL conditioning: preprocess the first reference once (image-only), run the vision tower once,
        // then encode the positive (+ negative for CFG) prompts reusing the vision embeds.
        let edit_img = preprocess_edit_image(&self.processor, image_input(first), &self.device)?;
        let vision = vl_encoder.encode_vision(&edit_img.pixel_values, &[edit_img.grid])?;
        let pos = self.encode_prompt(vl_encoder, &req.prompt, edit_img.n_image_tokens, &vision)?;
        // CFG-off on the lightning path: the distill LoRA is CFG-distilled, so a single forward per
        // step (no negative branch) — matching the MLX lightning recipe (sc-6220).
        let guidance = candle_gen::execution::f32_policy("qwen/direct_guidance", req.guidance);
        // Active NAG (CFG off) encodes its own negative against the same vision embeds.
        let negative = match resolve_edit_nag(req)? {
            Some(nag) => Some(nag.negative_prompt.as_str()),
            None => (guidance != 1.0).then_some(req.negative.as_str()),
        };
        let neg = match negative {
            Some(n) => {
                let n = if n.trim().is_empty() {
                    NEGATIVE_FALLBACK
                } else {
                    n
                };
                Some(self.encode_prompt(vl_encoder, n, edit_img.n_image_tokens, &vision)?)
            }
            None => None,
        };

        // Dual-latent references (static across steps): VAE-encode each reference at the VL condition
        // resolution (from the last reference's aspect), pack, and concatenate over the sequence axis.
        let (vl_w, vl_h) = condition_resize_dims(last.width as usize, last.height as usize);
        let mut packed = Vec::with_capacity(references.len());
        let mut cond_grids = Vec::with_capacity(references.len());
        for im in references {
            let (latents, grid) = encode_reference_latents(
                vae_encoder,
                image_input(im),
                vl_w as u32,
                vl_h as u32,
                &self.device,
            )?;
            packed.push(latents.to_dtype(DIT_DTYPE)?);
            cond_grids.push(grid);
        }
        let static_latents = if packed.len() == 1 {
            packed.pop().expect("len checked")
        } else {
            Tensor::cat(&packed.iter().collect::<Vec<_>>(), 1)?
        };
        Ok((pos, neg, static_latents, cond_grids))
    }

    /// The shared denoise + decode tail (sc-10968): given already-encoded `(pos, neg, static_latents,
    /// cond_grids)` and the just-resident DiT + VAE decoder, run the flow sampler (dual-latent concat +
    /// true-CFG blend inside the `predict` closure) and decode. Borrows the DiT / VAE so BOTH the resident
    /// and sequential paths run this identical loop — only the load/free schedule differs, not this code.
    ///
    /// Lightning uses the static-shift schedule (resolution-independent); production uses the dynamic-μ
    /// schedule (sc-6220). Routed through the unified curated sampler/scheduler framework (epic 7114 P4,
    /// sc-7123): absent sampling overrides retain `euler` over the native schedule. The model is fed the raw sigma (`Sigma`
    /// convention); Qwen-Image-Edit is **true CFG**, and the dual-latent concat/slice (concatenate the
    /// updating noise with the static reference latents over the sequence axis, then slice the noise
    /// prefix post-forward) lives — with the pos/neg/blend — inside the `predict` closure.
    #[allow(clippy::too_many_arguments)]
    fn denoise_and_decode(
        &self,
        transformer: &QwenTransformer,
        vae: &QwenVae,
        req: &QwenEditRequest,
        pos: &Tensor,
        neg: Option<&Tensor>,
        static_latents: &Tensor,
        cond_grids: &[(usize, usize)],
        resolved_pag: Option<&candle_gen::gen_core::PagResolved>,
        nag: Option<&candle_gen::gen_core::NagConfig>,
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Image, u32)> {
        let (lat_h, lat_w) = pipeline::latent_dims(req.width, req.height);
        let noise_seq = lat_h * lat_w;
        let num_blocks = transformer.block_count();

        let (native, mu) = if req.lightning {
            (
                pipeline::lightning_sigmas(req.steps),
                pipeline::lightning_mu(),
            )
        } else {
            (
                pipeline::qwen_sigmas(req.steps, req.width, req.height),
                pipeline::qwen_mu(req.width, req.height),
            )
        };
        let sigmas = candle_gen::resolve_flow_schedule_with_shift(
            req.scheduler.as_deref(),
            req.scheduler_shift,
            mu,
            req.steps,
            &native,
        )?;
        let total_steps = sigmas.len().saturating_sub(1);
        let canonical_solver =
            candle_gen::gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
        let mut eval_idx = 0usize;
        let latents = pipeline::create_noise(req.seed, req.width, req.height, &self.device)?
            .to_dtype(DIT_DTYPE)?;
        let memory = req.memory.unwrap_or_default();
        let attention_budget = if memory.chunk_attention {
            candle_gen::gen_core::attention_budget::AttentionBudget::CONSTRAINED
        } else {
            candle_gen::gen_core::attention_budget::AttentionBudget::from_score_elements(
                candle_gen::ATTN_SCORES_BUDGET as u64,
                false,
            )
        };
        let attention_plan =
            candle_gen::gen_core::attention_budget::AttentionPlan::budgeted(attention_budget)
                .with_cancel(&req.cancel);
        let transformer_window = memory
            .transformer_window_size
            .map(|value| value as usize)
            .unwrap_or(crate::memory_strategy::TRANSFORMER_BLOCKS as usize);

        // Per-step latent preview (epic 16948, sc-16952). The sampler's running latent is the packed
        // NOISE prefix `[1, (H/16)·(W/16), 64]` alone — the reference concatenation and the true-CFG
        // pos/neg blend both happen inside the predict closure below, and the closure narrows its
        // result back to `noise_seq` — so the projector is handed target tokens only and unpacks them
        // to `[1, 16, H/8, W/8]` before applying the QwenVae fit.
        let preview = crate::preview::hook(&req.preview, req.width, req.height);
        let spans = run.map_or_else(
            || std::iter::once(0..total_steps).collect(),
            |run| run.plan().denoise_spans(),
        );

        let latents = candle_gen::run_flow_sampler_spans(
            req.sampler.as_deref(),
            candle_gen::gen_core::sampling::TimestepConvention::Sigma,
            &sigmas,
            &spans,
            run,
            false,
            latents,
            req.seed,
            &req.cancel,
            on_progress,
            Some(&preview),
            |latents, sigma| -> Result<Tensor> {
                // Concatenate the (updating) noise with the (static) reference latents over the sequence.
                let joint = Tensor::cat(&[latents, static_latents], 1)?;
                if let Some(config) = nag {
                    let negative = neg.ok_or_else(|| {
                        CandleError::Msg("qwen edit: NAG negative conditioning is missing".into())
                    })?;
                    return Ok(transformer
                        .forward_edit_with_memory_nag(
                            &joint,
                            pos,
                            crate::transformer::NagText { negative, config },
                            sigma,
                            lat_h,
                            lat_w,
                            cond_grids,
                            self.zero_cond_t,
                            attention_plan,
                            transformer_window,
                            &req.cancel,
                        )?
                        .narrow(1, 0, noise_seq)?);
                }
                let pos_v = transformer
                    .forward_edit_with_memory(
                        &joint,
                        pos,
                        sigma,
                        lat_h,
                        lat_w,
                        cond_grids,
                        self.zero_cond_t,
                        attention_plan,
                        transformer_window,
                        &req.cancel,
                    )?
                    .narrow(1, 0, noise_seq)?;
                let guided = match neg {
                    Some(neg) => {
                        let neg_v = transformer
                            .forward_edit_with_memory(
                                &joint,
                                neg,
                                sigma,
                                lat_h,
                                lat_w,
                                cond_grids,
                                self.zero_cond_t,
                                attention_plan,
                                transformer_window,
                                &req.cancel,
                            )?
                            .narrow(1, 0, noise_seq)?;
                        pipeline::compute_guided_noise(&pos_v, &neg_v, req.guidance)?
                    }
                    None => pos_v.clone(),
                };
                let current_eval = eval_idx;
                eval_idx += 1;
                let step_idx = candle_gen::gen_core::sampling::step_index_for_eval(
                    canonical_solver,
                    current_eval,
                    total_steps,
                );
                let pag_scale = resolved_pag.map_or(0.0, |p| p.step_scale(step_idx, total_steps));
                if pag_scale > 0.0 {
                    if let Some(perturb_mask) = pipeline::pag_perturb_block_flags(
                        resolved_pag,
                        num_blocks,
                        step_idx,
                        total_steps,
                    ) {
                        let perturbed_v = transformer
                            .forward_edit_with_memory_pag(
                                &joint,
                                pos,
                                sigma,
                                lat_h,
                                lat_w,
                                cond_grids,
                                self.zero_cond_t,
                                attention_plan,
                                transformer_window,
                                &req.cancel,
                                Some(&perturb_mask),
                            )?
                            .narrow(1, 0, noise_seq)?;
                        return Ok(pipeline::combine_pag_guidance(
                            &guided,
                            &pos_v,
                            &perturbed_v,
                            pag_scale,
                        )?);
                    }
                }
                Ok(guided)
            },
        )?;

        on_progress(Progress::Decoding);
        let lat = pipeline::unpack_latents(&latents, req.width, req.height)?;
        let decoded = vae.decode_with_tile(
            &lat,
            memory.tile_vae_decode.then(|| {
                (
                    memory
                        .decode_tile_edge
                        .unwrap_or(crate::memory_strategy::DECODE_TILE_EDGE),
                    memory
                        .decode_overlap
                        .unwrap_or(crate::memory_strategy::DECODE_OVERLAP),
                )
            }),
        )?;
        Ok((
            crate::control_common::to_image(&decoded)?,
            total_steps as u32,
        ))
    }

    /// Reference-conditioned edit. `references` is the (validated non-empty) reference image set: the
    /// **first** drives the VL prompt embeds, **all** are VAE-encoded into the dual-latent sequence,
    /// and the **last** sets the condition resolution (the fork's `_compute_dimensions`). The residency
    /// owner supplies either warm components or phased loads to these same encode/render bodies.
    ///
    /// Complete this standalone route with observations from this same attempt.
    pub fn generate_with_execution_report(
        &self,
        req: &QwenEditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        candle_gen::execution::capture_direct_report(&crate::descriptor(), &req.cancel, || {
            candle_gen::execution::unobserved_adapters(self.unobserved_adapter_count, "QwenEdit");
            candle_gen::execution::policy("direct_route", "qwen-image/edit/generate".into());
            self.generate_with_report(req, references, &mut report_progress)
        })
    }

    /// Reference-conditioned edit returning [`GenerationReport`](candle_gen::gen_core::GenerationReport)
    /// (carrying [`PagExecutionReport`](candle_gen::gen_core::PagExecutionReport) when PAG is active).
    pub fn generate_with_report(
        &self,
        req: &QwenEditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        self.generate_with_report_and_run(req, references, None, on_progress)
    }

    pub(crate) fn generate_with_report_and_run(
        &self,
        req: &QwenEditRequest,
        references: &[Image],
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        let (image, reports) = run_edit_request(
            &self.lifecycle,
            || {
                read_with_prepared_spec(self.prepared_spec.as_ref(), || {
                    ensure_ordinary_generate_allowed(self.admitted_context.as_ref())?;
                    validate_memory_authority(req, self.admitted_context.as_ref())?;
                    self.generate_inner_with_execution(req, references, None, run, on_progress)
                })
            },
            || sync_device(&self.device),
        )
        .map_err(candle_gen::gen_core::Error::from)?;
        Ok(candle_gen::gen_core::GenerationReport {
            pag: reports.pag,
            nag: reports.nag,
            ..candle_gen::gen_core::GenerationReport::from_output(
                candle_gen::gen_core::GenerationOutput::Images(vec![image]),
            )
        })
    }

    pub fn generate(
        &self,
        req: &QwenEditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        run_edit_request(
            &self.lifecycle,
            || {
                read_with_prepared_spec(self.prepared_spec.as_ref(), || {
                    ensure_ordinary_generate_allowed(self.admitted_context.as_ref())?;
                    validate_memory_authority(req, self.admitted_context.as_ref())?;
                    self.generate_inner(req, references, on_progress)
                        .map(|(image, _)| image)
                })
            },
            || sync_device(&self.device),
        )
    }

    /// Execute the exact request admitted at load. The retained context, load-time adapter profile,
    /// request geometry, reference count, recipe, and translated execution controls are rechecked
    /// while the lifecycle lock is held. A final device fence runs on success, cancellation, or error.
    ///
    /// Complete this standalone route with observations from this same attempt.
    pub fn generate_with_memory_context_with_execution_report(
        &self,
        context: &MemoryRunContext,
        req: &QwenEditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        candle_gen::execution::capture_direct_report(&crate::descriptor(), &req.cancel, || {
            candle_gen::execution::unobserved_adapters(self.unobserved_adapter_count, "QwenEdit");
            candle_gen::execution::policy(
                "direct_route",
                "qwen-image/edit/generate_with_memory_context".into(),
            );
            self.generate_with_memory_context_with_report(
                context,
                req,
                references,
                &mut report_progress,
            )
        })
    }

    /// Memory-context edit returning [`GenerationReport`](candle_gen::gen_core::GenerationReport)
    /// (carrying [`PagExecutionReport`](candle_gen::gen_core::PagExecutionReport) when PAG is active).
    pub fn generate_with_memory_context_with_report(
        &self,
        context: &MemoryRunContext,
        req: &QwenEditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        self.generate_with_memory_context_with_execution(
            context,
            None,
            None,
            req,
            references,
            on_progress,
        )
    }

    pub(crate) fn generate_with_memory_context_with_execution(
        &self,
        context: &MemoryRunContext,
        execution: Option<&candle_gen::gen_core::PreparedMemoryExecution>,
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        req: &QwenEditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        let (image, reports) = run_edit_request(
            &self.lifecycle,
            || {
                read_with_prepared_spec(self.prepared_spec.as_ref(), || {
                    let admitted = self.admitted_context.as_ref().ok_or_else(|| {
                        CandleError::Msg(
                            "qwen edit: model was not loaded with a memory context".to_owned(),
                        )
                    })?;
                    let contract = self.memory_contract.as_ref().ok_or_else(|| {
                        CandleError::Msg(
                            "qwen edit: admitted model lost its memory contract".to_owned(),
                        )
                    })?;
                    let spec = self.prepared_spec.as_ref().ok_or_else(|| {
                        CandleError::Msg("qwen edit: admitted model lost its load spec".to_owned())
                    })?;
                    validate_admitted_context(admitted, context)?;
                    crate::memory_strategy::validate_edit_context(
                        contract,
                        context,
                        self.loaded_quant,
                        !spec.adapters.is_empty(),
                    )
                    .map_err(|error| CandleError::Msg(error.to_string()))?;
                    validate_memory_request(context, contract, spec, req, references.len())?;
                    self.generate_inner_with_execution(req, references, execution, run, on_progress)
                })
            },
            || sync_device(&self.device),
        )
        .map_err(candle_gen::gen_core::Error::from)?;
        Ok(candle_gen::gen_core::GenerationReport {
            pag: reports.pag,
            nag: reports.nag,
            ..candle_gen::gen_core::GenerationReport::from_output(
                candle_gen::gen_core::GenerationOutput::Images(vec![image]),
            )
        })
    }

    pub fn generate_with_memory_context(
        &self,
        context: &MemoryRunContext,
        req: &QwenEditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        run_edit_request(
            &self.lifecycle,
            || {
                read_with_prepared_spec(self.prepared_spec.as_ref(), || {
                    let admitted = self.admitted_context.as_ref().ok_or_else(|| {
                        CandleError::Msg(
                            "qwen edit: model was not loaded with a memory context".to_owned(),
                        )
                    })?;
                    let contract = self.memory_contract.as_ref().ok_or_else(|| {
                        CandleError::Msg(
                            "qwen edit: admitted model lost its memory contract".to_owned(),
                        )
                    })?;
                    let spec = self.prepared_spec.as_ref().ok_or_else(|| {
                        CandleError::Msg("qwen edit: admitted model lost its load spec".to_owned())
                    })?;
                    validate_admitted_context(admitted, context)?;
                    crate::memory_strategy::validate_edit_context(
                        contract,
                        context,
                        self.loaded_quant,
                        !spec.adapters.is_empty(),
                    )
                    .map_err(|error| CandleError::Msg(error.to_string()))?;
                    validate_memory_request(context, contract, spec, req, references.len())?;
                    self.generate_inner(req, references, on_progress)
                        .map(|(image, _)| image)
                })
            },
            || sync_device(&self.device),
        )
    }

    fn generate_inner(
        &self,
        req: &QwenEditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Image, EditGuidanceReports)> {
        self.generate_inner_with_execution(req, references, None, None, on_progress)
    }

    fn generate_inner_with_execution(
        &self,
        req: &QwenEditRequest,
        references: &[Image],
        execution: Option<&candle_gen::gen_core::PreparedMemoryExecution>,
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Image, EditGuidanceReports)> {
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let resolved_pag = resolve_edit_pag(req.pag.as_ref())?;
        crate::record_pag_policy("qwen_image_edit/pag", resolved_pag.as_ref());
        let resolved_nag = resolve_edit_nag(req)?;
        if references.is_empty() {
            return Err(CandleError::Msg(
                "qwen edit: at least one reference image is required".to_owned(),
            ));
        }
        *candle_gen::lock_recover(&self.stream_cancel) = req.cancel.clone();
        let memory = req.memory.unwrap_or_default();
        let stage_residency = req.stage_residency || memory.stage_residency;
        if (memory.tile_vae_decode || memory.chunk_attention || memory.stream_transformer_blocks)
            && !stage_residency
        {
            return Err(CandleError::Msg(
                "qwen edit: bounded decode, attention, and transformer residency require request-scoped staged residency"
                    .into(),
            ));
        }
        let driver = self.residency.stage_driver(
            execution,
            crate::memory_strategy::qwen_component_lifetimes(),
            stage_residency,
            memory.stream_transformer_blocks,
        )?;
        let (image, actual_steps) = driver.run_two_phase(
            &req.cancel,
            false,
            on_progress,
            |text| self.encode_conditioning(&text.vl_encoder, &text.vae_encoder, req, references),
            |_| {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
            },
            |heavy, (pos, neg, static_latents, cond_grids), on_progress| {
                let result = self.denoise_and_decode(
                    &heavy.transformer,
                    &heavy.vae,
                    req,
                    &pos,
                    neg.as_ref(),
                    &static_latents,
                    &cond_grids,
                    resolved_pag.as_ref(),
                    resolved_nag,
                    run,
                    on_progress,
                );
                candle_gen::synchronize_result(&self.device, result)
            },
        )?;
        Ok((
            image,
            EditGuidanceReports {
                pag: resolved_pag
                    .as_ref()
                    .map(|p| p.execution_report(actual_steps)),
                nag: resolved_nag.map(|n| n.execution_report(actual_steps)),
            },
        ))
    }
}

fn validate_base_binding(
    paths: &QwenEditPaths,
    spec: &candle_gen::gen_core::LoadSpec,
) -> Result<()> {
    match &spec.weights {
        WeightsSource::Dir(admitted_root) if admitted_root == &paths.root => Ok(()),
        WeightsSource::Dir(admitted_root) => Err(CandleError::Msg(format!(
            "qwen edit: runtime base {} differs from admitted base {}",
            paths.root.display(),
            admitted_root.display()
        ))),
        WeightsSource::File(_) => Err(CandleError::Msg(
            "qwen edit: admitted base must be the runtime snapshot directory".to_owned(),
        )),
    }
}

fn path_has_suffix(path: &Path, suffix: &[&str]) -> bool {
    let mut components = Vec::new();
    for component in path.components() {
        match component {
            std::path::Component::Normal(component) => {
                let Some(component) = component.to_str() else {
                    return false;
                };
                components.push(component);
            }
            std::path::Component::Prefix(_) | std::path::Component::RootDir => {}
            std::path::Component::CurDir | std::path::Component::ParentDir => return false,
        }
    }
    components.len() >= suffix.len()
        && components[components.len() - suffix.len()..]
            .iter()
            .copied()
            .eq(suffix.iter().copied())
}

fn exact_base_tier(spec: &candle_gen::gen_core::LoadSpec) -> Result<&'static str> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return Err(CandleError::Msg(
            "qwen edit: memory evidence requires the canonical Edit-2511 snapshot directory"
                .to_owned(),
        ));
    };
    let resolved = std::fs::canonicalize(root).unwrap_or_else(|_| root.clone());
    for (tier, quant) in [
        ("bf16", None),
        ("q4", Some(candle_gen::gen_core::Quant::Q4)),
        ("q8", Some(candle_gen::gen_core::Quant::Q8)),
    ] {
        if EDIT_2511_SOURCES.admitted(tier).any(|source| {
            path_has_suffix(
                &resolved,
                &[
                    source.hf_cache_dir().as_str(),
                    "snapshots",
                    source.revision,
                    tier,
                ],
            )
        }) {
            if spec.quantize != quant {
                return Err(CandleError::Msg(format!(
                    "qwen edit: canonical {tier} artifact requires quantize={quant:?}, got {:?}",
                    spec.quantize
                )));
            }
            return Ok(tier);
        }
    }
    Err(CandleError::Msg(format!(
        "qwen edit: optimized memory requires {EDIT_2511_REPO_DIR}/snapshots/{EDIT_2511_REVISION}/<bf16|q4|q8> or, at q4/q8, its Candle twin {}, got {}",
        EDIT_2511_SOURCES
            .candle_twin
            .map(|twin| twin.to_string())
            .unwrap_or_default(),
        root.display()
    )))
}

fn adapter_has_exact_receipt(
    spec: &candle_gen::gen_core::LoadSpec,
    adapter: &AdapterSpec,
) -> Result<()> {
    let pin = spec
        .prepared_file_pin_for(&adapter.path)
        .map_err(|error| CandleError::Msg(error.to_string()))?;
    if pin.is_none() {
        return Err(CandleError::Msg(format!(
            "qwen edit: optimized memory requires a finalized file receipt for adapter {}",
            adapter.path.display()
        )));
    }
    if !adapter.scale.is_finite() || adapter.pass_scales.is_some() || adapter.moe_expert.is_some() {
        return Err(CandleError::Msg(format!(
            "qwen edit: adapter {} has an unsupported scale/pass/expert recipe",
            adapter.path.display()
        )));
    }
    Ok(())
}

fn validate_unique_adapter_paths(spec: &candle_gen::gen_core::LoadSpec) -> Result<()> {
    let mut canonical_paths = BTreeSet::new();
    for adapter in &spec.adapters {
        let canonical =
            std::fs::canonicalize(&adapter.path).unwrap_or_else(|_| adapter.path.clone());
        if !canonical_paths.insert(canonical.clone()) {
            return Err(CandleError::Msg(format!(
                "qwen edit: adapter path appears more than once in the ordered stack: {}",
                canonical.display()
            )));
        }
    }
    Ok(())
}

fn is_exact_lightning_path(path: &Path) -> bool {
    // HF snapshot files are symlinks into `blobs/`. Preserve the snapshot filename
    // while resolving its parent, or a legitimate pinned distill loses its recipe
    // identity. The prepared file receipt independently pins the resolved bytes.
    let path = match (path.parent(), path.file_name()) {
        (Some(parent), Some(name)) => std::fs::canonicalize(parent)
            .unwrap_or_else(|_| parent.to_owned())
            .join(name),
        _ => return false,
    };
    path_has_suffix(
        &path,
        &[
            EDIT_2511_LIGHTNING_REPO_DIR,
            "snapshots",
            EDIT_2511_LIGHTNING_REVISION,
            EDIT_2511_LIGHTNING_FILE,
        ],
    )
}

/// Bind optimized admission to the exact shipped base, tier, route, and adapter recipe.
pub(crate) fn validate_memory_artifact_recipe(
    spec: &candle_gen::gen_core::LoadSpec,
) -> Result<QwenEditArtifactRecipe> {
    spec.validate_prepared_file_pins()
        .map_err(|error| CandleError::Msg(error.to_string()))?;
    let _tier = exact_base_tier(spec)?;
    validate_unique_adapter_paths(spec)?;
    for adapter in &spec.adapters {
        adapter_has_exact_receipt(spec, adapter)?;
    }

    match spec.resolved_route.as_deref() {
        Some(EDIT_2511_BASE_ROUTE) if spec.adapters.is_empty() => {
            Ok(QwenEditArtifactRecipe::Plain)
        }
        Some(EDIT_2511_BASE_ROUTE) => {
            if spec
                .adapters
                .iter()
                .any(|adapter| is_exact_lightning_path(&adapter.path))
            {
                return Err(CandleError::Msg(
                    "qwen edit: the built-in Lightning distill cannot run under the plain Edit-2511 route"
                        .to_owned(),
                ));
            }
            Ok(QwenEditArtifactRecipe::UserAdapters)
        }
        Some(EDIT_2511_LIGHTNING_ROUTE) => {
            let Some((built_in, user)) = spec.adapters.split_first() else {
                return Err(CandleError::Msg(
                    "qwen edit: Lightning requires its built-in distillation adapter first"
                        .to_owned(),
                ));
            };
            if !is_exact_lightning_path(&built_in.path)
                || built_in.scale.to_bits() != 1.0_f32.to_bits()
                || built_in.kind != candle_gen::gen_core::AdapterKind::Lora
                || built_in.pass_scales.is_some()
                || built_in.moe_expert.is_some()
                || user.iter().any(|adapter| is_exact_lightning_path(&adapter.path))
            {
                return Err(CandleError::Msg(format!(
                    "qwen edit: Lightning requires {EDIT_2511_LIGHTNING_REPO_DIR}/snapshots/{EDIT_2511_LIGHTNING_REVISION}/{EDIT_2511_LIGHTNING_FILE} first as one LoRA at scale 1.0, followed only by user adapters"
                )));
            }
            Ok(if user.is_empty() {
                QwenEditArtifactRecipe::Lightning
            } else {
                QwenEditArtifactRecipe::LightningWithUserAdapters
            })
        }
        route => Err(CandleError::Msg(format!(
            "qwen edit: optimized memory does not authorize route {route:?}; expected {EDIT_2511_BASE_ROUTE} or {EDIT_2511_LIGHTNING_ROUTE}"
        ))),
    }
}

pub(crate) fn validate_memory_load_spec(spec: &candle_gen::gen_core::LoadSpec) -> Result<()> {
    spec.validate_prepared_file_pins()
        .map_err(|error| CandleError::Msg(error.to_string()))?;
    if spec.precision != candle_gen::gen_core::Precision::Bf16 {
        return Err(CandleError::Msg(
            "qwen edit: the memory route supports only the native bf16 compute tier".to_owned(),
        ));
    }
    let mut unsupported = Vec::new();
    if spec.control.is_some() {
        unsupported.push("control");
    }
    if !spec.extra_controls.is_empty() {
        unsupported.push("extra_controls");
    }
    if spec.ip_adapter.is_some() {
        unsupported.push("ip_adapter");
    }
    if spec.pid.is_some() {
        unsupported.push("pid");
    }
    if spec.identity.is_some() {
        unsupported.push("identity");
    }
    if !spec.components.is_empty() {
        unsupported.push("components");
    }
    if unsupported.is_empty() {
        Ok(())
    } else {
        Err(CandleError::Msg(format!(
            "qwen edit memory route does not realize LoadSpec fields: {}",
            unsupported.join(", ")
        )))
    }
}

fn ensure_ordinary_generate_allowed(admitted_context: Option<&MemoryRunContext>) -> Result<()> {
    if admitted_context.is_some() {
        Err(CandleError::Msg(
            "qwen edit: admitted model requires generate_with_memory_context".to_owned(),
        ))
    } else {
        Ok(())
    }
}

fn validate_memory_authority(
    req: &QwenEditRequest,
    admitted_context: Option<&MemoryRunContext>,
) -> Result<()> {
    if admitted_context.is_none()
        && (req.stage_residency || req.memory.unwrap_or_default() != GenerationMemory::default())
    {
        Err(CandleError::Msg(
            "qwen edit: constrained memory requires an exact admitted context".to_owned(),
        ))
    } else {
        Ok(())
    }
}

fn validate_admitted_context(
    admitted: &MemoryRunContext,
    runtime: &MemoryRunContext,
) -> Result<()> {
    if admitted != runtime {
        Err(CandleError::Msg(
            "qwen edit: request memory context changed after provider load".to_owned(),
        ))
    } else {
        Ok(())
    }
}

fn validate_memory_request(
    context: &MemoryRunContext,
    contract: &MemoryProviderContract,
    spec: &candle_gen::gen_core::LoadSpec,
    req: &QwenEditRequest,
    reference_count: usize,
) -> Result<()> {
    let expected_references = u32::try_from(reference_count).map_err(|_| {
        CandleError::Msg("qwen edit: reference count exceeds the admitted domain".to_owned())
    })?;
    if context.geometry.width != req.width
        || context.geometry.height != req.height
        || context.geometry.batch != 1
        || context.geometry.frames != 1
        || context.geometry.reference_count != expected_references
        || !context.has_reference
    {
        return Err(CandleError::Msg(format!(
            "qwen edit: request changed after admission (admitted={}x{} batch={} frames={} references={} has_reference={}; runtime={}x{} batch=1 frames=1 references={} has_reference=true)",
            context.geometry.width,
            context.geometry.height,
            context.geometry.batch,
            context.geometry.frames,
            context.geometry.reference_count,
            context.has_reference,
            req.width,
            req.height,
            expected_references,
        )));
    }

    let expected_memory = contract.generation_memory(&context.selection);
    let expected_stage = expected_memory.unwrap_or_default().stage_residency;
    if req.memory != expected_memory || req.stage_residency != expected_stage {
        return Err(CandleError::Msg(format!(
            "qwen edit: request memory controls changed after admission (expected {expected_memory:?} and stage_residency={expected_stage}, got {:?} and stage_residency={})",
            req.memory, req.stage_residency
        )));
    }

    let artifact_recipe = validate_memory_artifact_recipe(spec)?;
    validate_memory_recipe_context(artifact_recipe, context)?;
    let lightning_route = artifact_recipe.is_lightning();
    if req.lightning != lightning_route {
        return Err(CandleError::Msg(format!(
            "qwen edit: runtime lightning={} does not match admitted route {:?}",
            req.lightning, spec.resolved_route
        )));
    }
    if lightning_route {
        if spec.adapters.is_empty() {
            return Err(CandleError::Msg(
                "qwen edit: Lightning route requires its admitted distillation adapter".to_owned(),
            ));
        }
        if req.steps != 4 {
            return Err(CandleError::Msg(format!(
                "qwen edit: Lightning route requires steps=4 (got steps={} guidance={})",
                req.steps, req.guidance
            )));
        }
    }
    Ok(())
}

/// Serialize one Qwen edit request and always fence its device before releasing the lifecycle lock.
/// The request error wins when execution and synchronization both fail.
fn sync_device(device: &Device) -> candle_gen::candle_core::Result<()> {
    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
        &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
    )
    .map_err(|err| match err {
        CandleError::Candle(ce) => ce,
        other => candle_gen::candle_core::Error::Msg(other.to_string()),
    })
}

fn run_edit_request<T>(
    lifecycle: &Mutex<()>,
    run: impl FnOnce() -> Result<T>,
    synchronize: impl FnOnce() -> candle_gen::candle_core::Result<()>,
) -> Result<T> {
    let _lifecycle = candle_gen::lock_recover(lifecycle);
    let result = run();
    let synchronized = synchronize().map_err(CandleError::Candle);
    match (result, synchronized) {
        (Err(error), _) => Err(error),
        (Ok(_), Err(error)) => Err(error),
        (Ok(value), Ok(())) => Ok(value),
    }
}

fn read_with_prepared_spec<T>(
    spec: Option<&candle_gen::gen_core::LoadSpec>,
    read: impl FnOnce() -> Result<T>,
) -> Result<T> {
    match spec {
        Some(spec) => spec.read_prepared_files_unchanged(read),
        None => read(),
    }
}

/// Borrow an [`Image`] as an [`ImageInput`] (RGB uint8 HWC).
fn image_input(im: &Image) -> ImageInput<'_> {
    ImageInput {
        data: &im.pixels,
        height: im.height as usize,
        width: im.width as usize,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn admitted_edit_context(
        tmp: &tempfile::TempDir,
        reference_count: u32,
        lightning: bool,
    ) -> (
        candle_gen::gen_core::LoadSpec,
        MemoryProviderContract,
        MemoryRunContext,
    ) {
        let base = tmp
            .path()
            .join(EDIT_2511_REPO_DIR)
            .join("snapshots")
            .join(EDIT_2511_REVISION)
            .join("bf16");
        std::fs::create_dir_all(&base).unwrap();
        let mut spec = candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir(base))
            .with_load_shape(candle_gen::gen_core::LoadShape::DeferredMaterialization)
            .with_resolved_route(if lightning {
                EDIT_2511_LIGHTNING_ROUTE
            } else {
                EDIT_2511_BASE_ROUTE
            });
        if lightning {
            let adapter = tmp
                .path()
                .join(EDIT_2511_LIGHTNING_REPO_DIR)
                .join("snapshots")
                .join(EDIT_2511_LIGHTNING_REVISION)
                .join(EDIT_2511_LIGHTNING_FILE);
            std::fs::create_dir_all(adapter.parent().unwrap()).unwrap();
            std::fs::write(&adapter, b"lightning-receipt").unwrap();
            spec.adapters.push(AdapterSpec::new(
                adapter,
                1.0,
                candle_gen::gen_core::AdapterKind::Lora,
            ));
            spec.prepare_file_sources().unwrap();
        }
        let contract = crate::route_edit()
            .weights_free_memory_contract(&spec)
            .unwrap();
        let context = candle_gen::gen_core::standard_memory_behavior_context(
            &contract,
            candle_gen::gen_core::MemoryStrategy::BoundedAttention,
            candle_gen::gen_core::MemoryNumericTier {
                precision: candle_gen::gen_core::Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
            candle_gen::gen_core::MemoryBehaviorRoute {
                mode: candle_gen::gen_core::MemoryMode::Edit,
                reference_count,
                use_pid: false,
                has_phases: false,
                overlay: lightning.then(|| "lora".to_owned()),
            },
        )
        .unwrap();
        (spec, contract, context)
    }

    fn edit_paths(root: &Path, offload_policy: OffloadPolicy) -> QwenEditPaths {
        QwenEditPaths {
            root: root.to_path_buf(),
            text_encoder: None,
            adapters: Vec::new(),
            offload_policy,
        }
    }

    fn edit_load_error(root: &Path, offload_policy: OffloadPolicy) -> String {
        match QwenEdit::load(&edit_paths(root, offload_policy)) {
            Ok(_) => panic!("invalid built-in vision source reached deferred residency"),
            Err(error) => error.to_string(),
        }
    }

    fn rename_safetensors_header_key(path: &Path, from: &str, to: &str) {
        use std::io::{Read, Seek, SeekFrom, Write};

        assert_eq!(from.len(), to.len());
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        let mut encoded_len = [0_u8; 8];
        file.read_exact(&mut encoded_len).unwrap();
        let mut header = vec![0_u8; u64::from_le_bytes(encoded_len) as usize];
        file.read_exact(&mut header).unwrap();
        let matches = header
            .windows(from.len())
            .enumerate()
            .filter_map(|(offset, bytes)| (bytes == from.as_bytes()).then_some(offset))
            .collect::<Vec<_>>();
        assert_eq!(matches.len(), 1, "fixture must contain one {from} header");
        let start = matches[0];
        header[start..start + to.len()].copy_from_slice(to.as_bytes());
        file.seek(SeekFrom::Start(8)).unwrap();
        file.write_all(&header).unwrap();
    }

    #[test]
    fn request_defaults() {
        let r = QwenEditRequest::default();
        assert_eq!((r.width, r.height), (1024, 1024));
        assert_eq!(r.steps, 30);
        assert!(!r.cancel.is_cancelled());
    }

    #[test]
    fn admitted_edit_rejects_ordinary_generation_and_context_mutation() {
        let tmp = tempfile::tempdir().unwrap();
        let (_, _, admitted) = admitted_edit_context(&tmp, 2, false);
        assert!(ensure_ordinary_generate_allowed(Some(&admitted)).is_err());
        assert!(ensure_ordinary_generate_allowed(None).is_ok());

        let constrained = QwenEditRequest {
            stage_residency: true,
            ..Default::default()
        };
        assert!(validate_memory_authority(&constrained, None).is_err());
        assert!(validate_memory_authority(&constrained, Some(&admitted)).is_ok());
        assert!(validate_memory_authority(&QwenEditRequest::default(), None).is_ok());

        let mut mutated = admitted.clone();
        mutated.mode = candle_gen::gen_core::MemoryMode::Other("character_image".to_owned());
        assert!(validate_admitted_context(&admitted, &mutated).is_err());
        assert!(validate_admitted_context(&admitted, &admitted).is_ok());
    }

    #[test]
    fn admitted_edit_binds_geometry_references_memory_and_lightning_recipe() {
        let plain_tmp = tempfile::tempdir().unwrap();
        let (spec, contract, context) = admitted_edit_context(&plain_tmp, 2, false);
        let memory = contract.generation_memory(&context.selection);
        let mut request = QwenEditRequest {
            prompt: "edit".to_owned(),
            stage_residency: memory.unwrap_or_default().stage_residency,
            memory,
            ..Default::default()
        };
        assert!(validate_memory_request(&context, &contract, &spec, &request, 2).is_ok());
        request.width = 512;
        assert!(validate_memory_request(&context, &contract, &spec, &request, 2).is_err());
        request.width = 1024;
        assert!(validate_memory_request(&context, &contract, &spec, &request, 1).is_err());
        request.memory = None;
        assert!(validate_memory_request(&context, &contract, &spec, &request, 2).is_err());
        request.memory = memory;
        request.lightning = true;
        request.steps = 4;
        request.guidance = 1.0;
        assert!(validate_memory_request(&context, &contract, &spec, &request, 2).is_err());

        let lightning_tmp = tempfile::tempdir().unwrap();
        let (lightning_spec, lightning_contract, lightning_context) =
            admitted_edit_context(&lightning_tmp, 1, true);
        let lightning_memory = lightning_contract.generation_memory(&lightning_context.selection);
        let mut lightning_request = QwenEditRequest {
            prompt: "edit".to_owned(),
            steps: 4,
            guidance: 1.0,
            lightning: true,
            stage_residency: lightning_memory.unwrap_or_default().stage_residency,
            memory: lightning_memory,
            ..Default::default()
        };
        assert!(validate_memory_request(
            &lightning_context,
            &lightning_contract,
            &lightning_spec,
            &lightning_request,
            1
        )
        .is_ok());
        lightning_request.guidance = 1.5;
        lightning_request.scheduler_shift = Some(18.375);
        assert!(validate_memory_request(
            &lightning_context,
            &lightning_contract,
            &lightning_spec,
            &lightning_request,
            1
        )
        .is_ok());
        lightning_request.steps = 5;
        assert!(validate_memory_request(
            &lightning_context,
            &lightning_contract,
            &lightning_spec,
            &lightning_request,
            1
        )
        .is_err());
        lightning_request.steps = 4;
        lightning_request.lightning = false;
        assert!(validate_memory_request(
            &lightning_context,
            &lightning_contract,
            &lightning_spec,
            &lightning_request,
            1
        )
        .is_err());
    }

    #[test]
    fn admitted_edit_binds_runtime_base_and_rejects_unrealized_load_fields() {
        let paths = QwenEditPaths {
            root: PathBuf::from("/runtime"),
            text_encoder: None,
            adapters: Vec::new(),
            offload_policy: OffloadPolicy::Resident,
        };
        let matching = candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir(paths.root.clone()));
        assert!(validate_base_binding(&paths, &matching).is_ok());
        let mismatched =
            candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir(PathBuf::from("/admitted")));
        assert!(validate_base_binding(&paths, &mismatched).is_err());

        let mut unsupported = matching;
        unsupported.identity = Some(candle_gen::gen_core::IdentityWeights::default());
        let error = validate_memory_load_spec(&unsupported)
            .unwrap_err()
            .to_string();
        assert!(error.contains("identity"), "{error}");
        unsupported.identity = None;
        unsupported.precision = candle_gen::gen_core::Precision::Fp32;
        assert!(validate_memory_load_spec(&unsupported).is_err());
    }

    #[test]
    fn memory_artifact_recipe_binds_routes_revisions_tiers_and_adapter_receipts() {
        let plain_tmp = tempfile::tempdir().unwrap();
        let (plain, _, _) = admitted_edit_context(&plain_tmp, 1, false);
        assert_eq!(
            validate_memory_artifact_recipe(&plain).unwrap(),
            QwenEditArtifactRecipe::Plain
        );
        for (tier, quant) in [
            ("q4", candle_gen::gen_core::Quant::Q4),
            ("q8", candle_gen::gen_core::Quant::Q8),
        ] {
            let root = plain_tmp
                .path()
                .join(EDIT_2511_REPO_DIR)
                .join("snapshots")
                .join(EDIT_2511_REVISION)
                .join(tier);
            std::fs::create_dir_all(&root).unwrap();
            let tier_spec = candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir(root))
                .with_quant(quant)
                .with_resolved_route(EDIT_2511_BASE_ROUTE);
            assert_eq!(
                validate_memory_artifact_recipe(&tier_spec).unwrap(),
                QwenEditArtifactRecipe::Plain
            );
        }

        // SW-7285: the exact published Candle twin binds at q4/q8; never at bf16, never under a
        // crossed repository/revision pair, and never at any other revision or repository.
        let twin = EDIT_2511_SOURCES.candle_twin.expect("published twin");
        let tier_spec = |repository_dir: &str, revision: &str, tier: &str| {
            let root = plain_tmp
                .path()
                .join(repository_dir)
                .join("snapshots")
                .join(revision)
                .join(tier);
            std::fs::create_dir_all(&root).unwrap();
            let spec = candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir(root))
                .with_resolved_route(EDIT_2511_BASE_ROUTE);
            match tier {
                "q4" => spec.with_quant(candle_gen::gen_core::Quant::Q4),
                "q8" => spec.with_quant(candle_gen::gen_core::Quant::Q8),
                _ => spec,
            }
        };
        for tier in ["q4", "q8"] {
            assert_eq!(
                validate_memory_artifact_recipe(&tier_spec(
                    &twin.hf_cache_dir(),
                    twin.revision,
                    tier
                ))
                .unwrap(),
                QwenEditArtifactRecipe::Plain
            );
        }
        for (repository_dir, revision, tier) in [
            (twin.hf_cache_dir(), twin.revision, "bf16"),
            (twin.hf_cache_dir(), EDIT_2511_REVISION, "q4"),
            (EDIT_2511_REPO_DIR.to_owned(), twin.revision, "q4"),
            (
                twin.hf_cache_dir(),
                "0000000000000000000000000000000000000000",
                "q4",
            ),
            (
                "models--SceneWorks--qwen-image-candle".to_owned(),
                "148b1894cb9c5c7881baa532f5765e263b219c26",
                "q4",
            ),
        ] {
            assert!(
                validate_memory_artifact_recipe(&tier_spec(&repository_dir, revision, tier))
                    .is_err(),
                "{repository_dir}@{revision}/{tier}"
            );
        }

        let mut alias = plain.clone();
        alias.resolved_route = Some("qwen_image_edit".to_owned());
        assert!(validate_memory_artifact_recipe(&alias).is_err());

        let foreign_tmp = tempfile::tempdir().unwrap();
        let foreign = foreign_tmp
            .path()
            .join(EDIT_2511_REPO_DIR)
            .join("snapshots")
            .join("foreign-revision")
            .join("bf16");
        std::fs::create_dir_all(&foreign).unwrap();
        let foreign = candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir(foreign))
            .with_resolved_route(EDIT_2511_BASE_ROUTE);
        assert!(validate_memory_artifact_recipe(&foreign).is_err());

        let mut wrong_tier = plain.clone();
        let root = match &plain.weights {
            WeightsSource::Dir(root) => root,
            WeightsSource::File(_) => unreachable!(),
        };
        wrong_tier.weights = WeightsSource::Dir(root.parent().unwrap().join("fp16"));
        assert!(validate_memory_artifact_recipe(&wrong_tier).is_err());

        let mut crossed_quant = plain.clone();
        crossed_quant.quantize = Some(candle_gen::gen_core::Quant::Q4);
        assert!(validate_memory_artifact_recipe(&crossed_quant).is_err());

        let user_path = plain_tmp.path().join("user.safetensors");
        std::fs::write(&user_path, b"user-adapter").unwrap();
        let mut unprepared_user = plain.clone();
        unprepared_user.adapters.push(AdapterSpec::new(
            user_path.clone(),
            0.75,
            candle_gen::gen_core::AdapterKind::Lora,
        ));
        assert!(validate_memory_artifact_recipe(&unprepared_user).is_err());
        unprepared_user.prepare_file_sources().unwrap();
        assert_eq!(
            validate_memory_artifact_recipe(&unprepared_user).unwrap(),
            QwenEditArtifactRecipe::UserAdapters
        );
        let mut duplicate_users = plain.clone();
        duplicate_users.adapters.push(AdapterSpec::new(
            user_path.clone(),
            0.75,
            candle_gen::gen_core::AdapterKind::Lora,
        ));
        duplicate_users.adapters.push(AdapterSpec::new(
            user_path,
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        ));
        duplicate_users.prepare_file_sources().unwrap();
        assert!(validate_memory_artifact_recipe(&duplicate_users).is_err());
    }

    #[test]
    fn lightning_snapshot_symlink_preserves_recipe_and_prepared_receipt() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut spec, _, _) = admitted_edit_context(&tmp, 1, false);
        spec.resolved_route = Some(EDIT_2511_LIGHTNING_ROUTE.to_owned());
        let snapshot = tmp
            .path()
            .join(EDIT_2511_LIGHTNING_REPO_DIR)
            .join("snapshots")
            .join(EDIT_2511_LIGHTNING_REVISION)
            .join(EDIT_2511_LIGHTNING_FILE);
        std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        let blob = tmp
            .path()
            .join(EDIT_2511_LIGHTNING_REPO_DIR)
            .join("blobs")
            .join("fixture-blob");
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, b"lightning-receipt").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&blob, &snapshot).unwrap();
        #[cfg(windows)]
        std::os::windows::fs::symlink_file(&blob, &snapshot).unwrap();
        spec.adapters.push(AdapterSpec::new(
            snapshot,
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        ));
        spec.prepare_file_sources().unwrap();
        assert_eq!(
            validate_memory_artifact_recipe(&spec).unwrap(),
            QwenEditArtifactRecipe::Lightning
        );

        let mut crossed = spec.clone();
        crossed.resolved_route = Some(EDIT_2511_BASE_ROUTE.to_owned());
        assert!(validate_memory_artifact_recipe(&crossed).is_err());
        let mut raw_blob = candle_gen::gen_core::LoadSpec::new(spec.weights.clone())
            .with_load_shape(spec.load_shape)
            .with_resolved_route(EDIT_2511_LIGHTNING_ROUTE)
            .with_adapters(vec![AdapterSpec::new(
                blob.clone(),
                1.0,
                candle_gen::gen_core::AdapterKind::Lora,
            )]);
        raw_blob.prepare_file_sources().unwrap();
        assert!(validate_memory_artifact_recipe(&raw_blob).is_err());
        let mut wrong_scale = spec.clone();
        wrong_scale.adapters[0].scale = 0.5;
        assert!(validate_memory_artifact_recipe(&wrong_scale).is_err());
        std::fs::write(&blob, b"changed-distill-receipt").unwrap();
        assert!(validate_memory_artifact_recipe(&spec).is_err());
    }

    #[test]
    fn lightning_recipe_preserves_ordered_user_stack_but_rejects_crossings() {
        let lightning_tmp = tempfile::tempdir().unwrap();
        let (lightning, _, _) = admitted_edit_context(&lightning_tmp, 1, true);
        assert_eq!(
            validate_memory_artifact_recipe(&lightning).unwrap(),
            QwenEditArtifactRecipe::Lightning
        );

        let mut lightning_on_plain = lightning.clone();
        lightning_on_plain.resolved_route = Some(EDIT_2511_BASE_ROUTE.to_owned());
        assert!(validate_memory_artifact_recipe(&lightning_on_plain).is_err());

        let user_tmp = tempfile::tempdir().unwrap();
        let (mut user_on_lightning, _, _) = admitted_edit_context(&user_tmp, 1, false);
        let built_in = user_tmp
            .path()
            .join(EDIT_2511_LIGHTNING_REPO_DIR)
            .join("snapshots")
            .join(EDIT_2511_LIGHTNING_REVISION)
            .join(EDIT_2511_LIGHTNING_FILE);
        std::fs::create_dir_all(built_in.parent().unwrap()).unwrap();
        std::fs::write(&built_in, b"lightning-receipt").unwrap();
        user_on_lightning.adapters.push(AdapterSpec::new(
            built_in,
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        ));
        let user_path = user_tmp.path().join("user.safetensors");
        std::fs::write(&user_path, b"user-adapter").unwrap();
        user_on_lightning.adapters.push(AdapterSpec::new(
            user_path.clone(),
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        ));
        user_on_lightning.resolved_route = Some(EDIT_2511_LIGHTNING_ROUTE.to_owned());
        user_on_lightning.prepare_file_sources().unwrap();
        assert_eq!(
            validate_memory_artifact_recipe(&user_on_lightning).unwrap(),
            QwenEditArtifactRecipe::LightningWithUserAdapters
        );
        let composite_contract = crate::route_edit()
            .weights_free_memory_contract(&user_on_lightning)
            .unwrap();
        for strategy in [
            candle_gen::gen_core::MemoryStrategy::Resident,
            candle_gen::gen_core::MemoryStrategy::StagedResidency,
            candle_gen::gen_core::MemoryStrategy::BoundedDecode,
            candle_gen::gen_core::MemoryStrategy::BoundedAttention,
            candle_gen::gen_core::MemoryStrategy::BoundedTransformerResidency,
        ] {
            let mut composite_context = candle_gen::gen_core::standard_memory_behavior_context(
                &composite_contract,
                candle_gen::gen_core::MemoryStrategy::Resident,
                candle_gen::gen_core::MemoryNumericTier {
                    precision: candle_gen::gen_core::Precision::Bf16,
                    quant: None,
                    component_precision_floors: &[],
                },
                candle_gen::gen_core::MemoryBehaviorRoute {
                    mode: candle_gen::gen_core::MemoryMode::Edit,
                    reference_count: 1,
                    use_pid: false,
                    has_phases: false,
                    overlay: Some("lora".to_owned()),
                },
            )
            .unwrap();
            composite_context.selection.strategy = strategy;
            let memory = composite_contract.generation_memory(&composite_context.selection);
            let request = QwenEditRequest {
                steps: 4,
                guidance: 1.0,
                lightning: true,
                stage_residency: memory.unwrap_or_default().stage_residency,
                memory,
                ..Default::default()
            };
            let safety = crate::memory_strategy::registered_safety_check(
                &user_on_lightning,
                &composite_contract,
                &composite_context,
            );
            let begin = crate::memory_strategy::registered_prepare_execution(
                "qwen_image_edit",
                &user_on_lightning,
                &composite_contract,
                &composite_context,
            );
            let request_result = validate_memory_request(
                &composite_context,
                &composite_contract,
                &user_on_lightning,
                &request,
                1,
            );
            if strategy == candle_gen::gen_core::MemoryStrategy::Resident {
                assert_eq!(safety, candle_gen::gen_core::MemorySafetyDecision::Accept);
                assert!(begin.is_ok());
                assert!(request_result.is_ok());
            } else {
                assert!(matches!(
                    safety,
                    candle_gen::gen_core::MemorySafetyDecision::Reject { .. }
                ));
                assert!(begin.is_err());
                assert!(request_result.is_err());
            }
        }
        let changed_bytes = user_on_lightning.clone();
        std::fs::write(&user_path, b"changed-user-adapter").unwrap();
        assert!(validate_memory_artifact_recipe(&changed_bytes).is_err());

        let mut wrong_kind = lightning.clone();
        wrong_kind.adapters[0].kind = candle_gen::gen_core::AdapterKind::Lokr;
        assert!(validate_memory_artifact_recipe(&wrong_kind).is_err());
        let mut wrong_scale = lightning.clone();
        wrong_scale.adapters[0].scale = 0.5;
        assert!(validate_memory_artifact_recipe(&wrong_scale).is_err());
        let mut wrong_recipe = lightning.clone();
        wrong_recipe.adapters[0].pass_scales = Some(vec![1.0]);
        assert!(validate_memory_artifact_recipe(&wrong_recipe).is_err());
        let mut wrong_revision = lightning.clone();
        wrong_revision.adapters[0].path = lightning_tmp
            .path()
            .join(EDIT_2511_LIGHTNING_REPO_DIR)
            .join("snapshots")
            .join("foreign-revision")
            .join(EDIT_2511_LIGHTNING_FILE);
        assert!(validate_memory_artifact_recipe(&wrong_revision).is_err());
        let mut multiple = lightning.clone();
        let duplicate = multiple.adapters[0].path.clone();
        multiple.adapters.push(AdapterSpec::new(
            duplicate,
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        ));
        multiple.prepare_file_sources().unwrap();
        assert!(validate_memory_artifact_recipe(&multiple).is_err());

        let original = lightning_tmp
            .path()
            .join(EDIT_2511_LIGHTNING_REPO_DIR)
            .join("snapshots")
            .join(EDIT_2511_LIGHTNING_REVISION)
            .join(EDIT_2511_LIGHTNING_FILE);
        let lexical_alias = original
            .parent()
            .unwrap()
            .join("..")
            .join(EDIT_2511_LIGHTNING_REVISION)
            .join(EDIT_2511_LIGHTNING_FILE);
        let mut alias = candle_gen::gen_core::LoadSpec::new(lightning.weights.clone())
            .with_load_shape(candle_gen::gen_core::LoadShape::DeferredMaterialization)
            .with_resolved_route(EDIT_2511_LIGHTNING_ROUTE);
        alias.adapters.push(AdapterSpec::new(
            original,
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        ));
        alias.adapters.push(AdapterSpec::new(
            lexical_alias,
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        ));
        alias.prepare_file_sources().unwrap();
        assert!(validate_memory_artifact_recipe(&alias).is_err());
    }

    #[test]
    fn request_lifecycle_always_runs_terminal_fence() {
        use std::cell::Cell;

        let lifecycle = Mutex::new(());
        let fenced = Cell::new(0_u32);
        let result: Result<()> = run_edit_request(
            &lifecycle,
            || Err(CandleError::Msg("request failed".to_owned())),
            || {
                fenced.set(fenced.get() + 1);
                Ok(())
            },
        );
        assert_eq!(result.unwrap_err().to_string(), "request failed");
        assert_eq!(fenced.get(), 1);
    }

    #[test]
    fn selected_decoder_contract_is_validated_separately_from_the_builtin_vision_tower() {
        let fixture = tempfile::tempdir().unwrap();
        gen_core_testkit::write_encoder_contract_tokenizer_fixture(
            fixture.path(),
            crate::ENCODER_CONTRACT,
        )
        .unwrap();
        let selected = fixture.path().join("selected-decoder");
        gen_core_testkit::write_encoder_contract_fixture(&selected, crate::ENCODER_CONTRACT)
            .unwrap();
        resolve_edit_text_encoder_source(fixture.path(), Some(&WeightsSource::Dir(selected)))
            .expect("exact selected decoder contract");

        let wrong = fixture.path().join("wrong-kv-heads");
        gen_core_testkit::write_encoder_contract_fixture(&wrong, crate::ENCODER_CONTRACT).unwrap();
        let config_path = wrong.join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        config["num_key_value_heads"] =
            serde_json::json!(crate::ENCODER_CONTRACT.num_key_value_heads + 1);
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let error =
            resolve_edit_text_encoder_source(fixture.path(), Some(&WeightsSource::Dir(wrong)))
                .expect_err("wrong GQA shape must reject")
                .to_string();
        assert!(error.contains("num_key_value_heads"), "unexpected: {error}");
    }

    #[test]
    fn public_load_admits_builtin_vision_before_retaining_deferred_loaders() {
        let valid = tempfile::tempdir().unwrap();
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &valid.path().join("text_encoder"),
            crate::ENCODER_CONTRACT,
            crate::VISION_ENCODER_CONTRACT,
        )
        .unwrap();
        QwenEdit::load(&edit_paths(valid.path(), OffloadPolicy::Sequential))
            .expect("validation-complete sparse metadata must reach deferred residency");

        let missing = tempfile::tempdir().unwrap();
        gen_core_testkit::write_encoder_contract_fixture(
            &missing.path().join("text_encoder"),
            crate::ENCODER_CONTRACT,
        )
        .unwrap();

        let wrong_config = tempfile::tempdir().unwrap();
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &wrong_config.path().join("text_encoder"),
            crate::ENCODER_CONTRACT,
            crate::VISION_ENCODER_CONTRACT,
        )
        .unwrap();
        let config_path = wrong_config.path().join("text_encoder/config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        config["vision_config"]["depth"] =
            serde_json::json!(crate::VISION_ENCODER_CONTRACT.num_hidden_layers + 1);
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();

        let wrong_header = tempfile::tempdir().unwrap();
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &wrong_header.path().join("text_encoder"),
            crate::ENCODER_CONTRACT,
            crate::VISION_ENCODER_CONTRACT,
        )
        .unwrap();
        rename_safetensors_header_key(
            &wrong_header.path().join("text_encoder/model.safetensors"),
            "visual.patch_embed.proj.weight",
            "visual.patch_embed.proj.weighx",
        );

        for policy in [OffloadPolicy::Resident, OffloadPolicy::Sequential] {
            let error = edit_load_error(missing.path(), policy);
            assert!(error.contains("vision_config"), "unexpected: {error}");

            let error = edit_load_error(wrong_config.path(), policy);
            assert!(error.contains("depth"), "unexpected: {error}");

            let error = edit_load_error(wrong_header.path(), policy);
            assert!(
                error.contains("visual.patch_embed.proj.weight") && error.contains("missing"),
                "unexpected: {error}"
            );
        }
    }

    fn zero_cond_t_tmp(tmp: &tempfile::TempDir, name: &str) -> PathBuf {
        let tmp = tmp.path().join(format!(
            "qwen_edit_zct_{name}_{:?}",
            std::thread::current().id()
        ));
        std::fs::create_dir_all(tmp.join("transformer")).unwrap();
        tmp
    }

    #[test]
    fn zero_cond_t_defaults_false_when_config_absent() {
        // A nonexistent config (dir/file) → false, the original Qwen-Image-Edit / 2509 path.
        assert!(!read_zero_cond_t(Path::new("/nonexistent")).unwrap());
    }

    #[test]
    fn zero_cond_t_defaults_false_when_key_absent() {
        let tmp = tempfile::tempdir().unwrap();
        // Config present but the key genuinely absent (a valid 2509 config.json) → documented default.
        let tmp = zero_cond_t_tmp(&tmp, "keyabsent");
        std::fs::write(
            tmp.join("transformer/config.json"),
            br#"{"num_layers": 60}"#,
        )
        .unwrap();
        assert!(!read_zero_cond_t(&tmp).unwrap());
    }

    #[test]
    fn zero_cond_t_reads_present_value() {
        let tmp = tempfile::tempdir().unwrap();
        // Edit-2511 config with the key set true → true.
        let tmp = zero_cond_t_tmp(&tmp, "present");
        std::fs::write(
            tmp.join("transformer/config.json"),
            br#"{"zero_cond_t": true}"#,
        )
        .unwrap();
        assert!(read_zero_cond_t(&tmp).unwrap());
    }

    #[test]
    fn zero_cond_t_errors_on_corrupt_json() {
        let tmp = tempfile::tempdir().unwrap();
        // A present-but-malformed config (partial download) must error, NOT silently downgrade to 2509.
        let tmp = zero_cond_t_tmp(&tmp, "corrupt");
        std::fs::write(tmp.join("transformer/config.json"), b"{ this is not json").unwrap();
        assert!(read_zero_cond_t(&tmp).is_err());
    }

    #[test]
    fn zero_cond_t_errors_on_wrong_type() {
        let tmp = tempfile::tempdir().unwrap();
        // `zero_cond_t` present but the wrong type → error naming the field, not a silent false.
        let tmp = zero_cond_t_tmp(&tmp, "wrongtype");
        std::fs::write(
            tmp.join("transformer/config.json"),
            br#"{"zero_cond_t": "yes"}"#,
        )
        .unwrap();
        let err = read_zero_cond_t(&tmp).unwrap_err().to_string();
        assert!(
            err.contains("zero_cond_t"),
            "error should name the field: {err}"
        );
    }

    #[test]
    fn tokenizer_json_path_prefers_tokenizer_then_processor() {
        // -2511 ships the assembled tokenizer.json only under processor/ (sc-6294).
        let tmp_guard = tempfile::tempdir().unwrap();
        let tmp = tmp_guard.path().to_path_buf();
        std::fs::create_dir_all(tmp.join("processor")).unwrap();
        std::fs::write(tmp.join("processor/tokenizer.json"), b"{}").unwrap();
        assert!(tokenizer_json_path(&tmp)
            .unwrap()
            .ends_with("processor/tokenizer.json"));

        // When tokenizer/ also has it (the original Edit), that location wins.
        std::fs::create_dir_all(tmp.join("tokenizer")).unwrap();
        std::fs::write(tmp.join("tokenizer/tokenizer.json"), b"{}").unwrap();
        assert!(tokenizer_json_path(&tmp)
            .unwrap()
            .ends_with("tokenizer/tokenizer.json"));

        // Neither present → a descriptive error rather than a silent panic. Emptying the
        // guarded root is the point of this leg, not cleanup.
        std::fs::remove_dir_all(tmp.join("processor")).unwrap();
        std::fs::remove_dir_all(tmp.join("tokenizer")).unwrap();
        assert!(tokenizer_json_path(&tmp).is_err());
    }

    #[test]
    fn edit_nag_resolves_only_with_cfg_and_pag_off() {
        let nag = |phi: f32, alpha: f32| {
            Some(candle_gen::gen_core::NagConfig {
                negative_prompt: "blurry".into(),
                phi,
                tau: 2.5,
                alpha,
            })
        };
        let req = |guidance: f32, nag| QwenEditRequest {
            guidance,
            nag,
            ..QwenEditRequest::default()
        };
        assert!(resolve_edit_nag(&req(1.0, None)).unwrap().is_none());
        assert!(resolve_edit_nag(&req(4.0, nag(0.0, 0.25)))
            .unwrap()
            .is_none());
        assert!(resolve_edit_nag(&req(4.0, nag(4.0, 0.0)))
            .unwrap()
            .is_none());
        let active = req(1.0, nag(4.0, 0.25));
        assert_eq!(resolve_edit_nag(&active).unwrap(), active.nag.as_ref());
        assert!(matches!(
            resolve_edit_nag(&req(4.0, nag(4.0, 0.25))),
            Err(CandleError::Msg(_))
        ));
        let with_pag = QwenEditRequest {
            pag: Some(candle_gen::gen_core::PagConfig {
                scale: 1.5,
                ..Default::default()
            }),
            ..active.clone()
        };
        assert!(resolve_edit_nag(&with_pag).is_err());
        let invalid = req(1.0, nag(f32::NAN, 0.25));
        assert!(resolve_edit_nag(&invalid).is_err());
    }

    #[test]
    fn edit_request_resolves_pag_capability_and_zero_scale_noop() {
        let req = QwenEditRequest::default();
        assert!(req.pag.is_none());
        let cap = pag_capability();
        assert_eq!(cap, crate::pag_capability());
        assert!(resolve_edit_pag(None).unwrap().is_none());
        assert!(resolve_edit_pag(Some(&candle_gen::gen_core::PagConfig {
            scale: 0.0,
            layers: Some(vec![30]),
            ..Default::default()
        }))
        .unwrap()
        .is_none());
        assert!(resolve_edit_pag(Some(&candle_gen::gen_core::PagConfig {
            scale: 0.0,
            layers: Some(vec![60]),
            ..Default::default()
        }))
        .is_err());
        let active = resolve_edit_pag(Some(&candle_gen::gen_core::PagConfig {
            scale: 1.2,
            ..Default::default()
        }))
        .unwrap()
        .unwrap();
        assert_eq!(active.layers, vec![30]);
        active
            .execution_report(4)
            .validate_with_capability(&cap)
            .unwrap();
    }

    /// Sequential-residency GPU validation (epic 10765 Phase 1c follow-up, sc-10968) — the edit sibling of
    /// `qwen_image_probed_generate_for_offload_ab`. ONE probed reference edit whose residency is carried
    /// by the retained provider-owned [`MemoryRunContext`]; prints the device peak VRAM and writes
    /// the raw RGB pixels to `QWEN_OUT`. Run it TWICE in SEPARATE processes (resident vs sequential) and
    /// compare: the pixel files must be byte-identical (parity) and the sequential peak materially lower
    /// (the Qwen2.5-VL encoder + VAE encoder dropped before the DiT loads). Two processes are REQUIRED —
    /// cudarc's caching allocator never returns pages, so a second in-process run reads the first's peak.
    /// Ignored by default; needs a real-file (hardlink-staged) Qwen-Image-Edit snapshot in
    /// `QWEN_EDIT_SNAPSHOT`, a reference PPM in `QWEN_EDIT_REF`, and a CUDA device.
    ///
    /// Setting `QWEN_EDIT_LIGHTNING=1` re-points the same probe at the **Qwen-Image-Edit-2511-Lightning**
    /// few-step distill (sc-11066): the lightx2v 4-step LoRA at `QWEN_EDIT_LIGHTNING_LORA` folds into the
    /// MMDiT at load ([`QwenEditPaths::adapters`]) and the request runs 4-step **CFG-OFF** (`lightning:true`,
    /// `guidance:1.0` → a single MMDiT forward per step, no cond/uncond doubling). Same device-level peak
    /// protocol, so the resident/sequential peaks the runner prints are the true Lightning CFG-off numbers
    /// that replace the conservative base-CFG estimate carried in the manifest.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs QWEN_EDIT_SNAPSHOT + QWEN_EDIT_REF (a reference PPM) + a CUDA GPU"]
    fn qwen_edit_probed_generate_for_offload_ab() {
        use candle_gen::gen_core::{AdapterKind, LoadSpec, WeightsSource};
        use candle_gen::testkit::{env_path, probe_gpu, read_ppm, VramProbe};

        let root = env_path("QWEN_EDIT_SNAPSHOT");
        let out = std::env::var("QWEN_OUT").expect("set QWEN_OUT to the pixel-dump path");
        let reference = read_ppm(&env_path("QWEN_EDIT_REF"));

        let stage_residency =
            std::env::var("QWEN_OFFLOAD_MODE").is_ok_and(|mode| mode == "request-staged");

        // `QWEN_EDIT_LIGHTNING=1` → the CFG-off 4-step distill path (sc-11066): fold the lightx2v LoRA and
        // run `lightning:true` at guidance 1.0. Otherwise the base true-CFG 8-step path (the sc-11019
        // conservative upper bound). The base runs guidance 4.0 (a cond+uncond MMDiT batch); Lightning is a
        // single forward, which is exactly the peak delta this measure captures.
        let lightning = std::env::var("QWEN_EDIT_LIGHTNING")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let adapters = if lightning {
            vec![AdapterSpec::new(
                env_path("QWEN_EDIT_LIGHTNING_LORA"),
                1.0,
                AdapterKind::Lora,
            )]
        } else {
            vec![]
        };
        let mut memory_spec =
            LoadSpec::new(WeightsSource::Dir(root.clone())).with_resolved_route(if lightning {
                "qwen_image_edit_2511_lightning"
            } else {
                "qwen_image_edit_2511"
            });
        memory_spec.adapters = adapters.clone();
        let (observed_calibration, tier) =
            crate::memory_strategy::evidence_identity_and_tier("qwen_image_edit", &memory_spec)
                .expect("resolve qwen_image_edit executable evidence identity and tier");
        let evidence_load_shape = observed_calibration.load_shape;
        let contract = crate::memory_strategy::provider_contract("qwen_image_edit", &memory_spec)
            .expect("resolve qwen_image_edit provider contract");
        let strategy = if stage_residency {
            candle_gen::gen_core::MemoryStrategy::StagedResidency
        } else {
            candle_gen::gen_core::MemoryStrategy::Resident
        };
        let context = candle_gen::gen_core::standard_memory_behavior_context(
            &contract,
            strategy,
            tier,
            candle_gen::gen_core::MemoryBehaviorRoute {
                mode: candle_gen::gen_core::MemoryMode::Edit,
                reference_count: 1,
                use_pid: false,
                has_phases: false,
                overlay: lightning.then(|| "lora".to_owned()),
            },
        )
        .expect("build exact qwen edit memory context");
        let memory = contract.generation_memory(&context.selection);
        let req = QwenEditRequest {
            prompt: "make the background a snowy mountain at sunset".into(),
            width: 1024,
            height: 1024,
            steps: if lightning { 4 } else { 8 },
            guidance: if lightning { 1.0 } else { 4.0 },
            seed: 42,
            lightning,
            stage_residency: memory.unwrap_or_default().stage_residency,
            memory,
            ..Default::default()
        };

        assert!(
            candle_gen::testkit::reset_cuda_mempool_high_water(0),
            "reset CUDA live-allocation high-water"
        );
        let mut probe = VramProbe::start_rendered();
        let load_phase = probe.phase();
        let model = QwenEdit::load_with_memory_context(
            &QwenEditPaths {
                root,
                text_encoder: None,
                adapters,
                offload_policy: OffloadPolicy::Resident,
            },
            &memory_spec,
            &context,
        )
        .expect("load admitted QwenEdit");
        probe.end_load(load_phase);
        let generate_phase = probe.phase();
        let img = model
            .generate_with_memory_context(&context, &req, &[reference], &mut |_| {})
            .expect("generate");
        probe.end_gen(generate_phase);
        let report = probe.report().assert_trustworthy(1.0);
        let live_peak_bytes = candle_gen::testkit::cuda_mempool_used_high_bytes(0)
            .expect("read CUDA live-allocation high-water");
        assert!(
            live_peak_bytes > 0,
            "CUDA live-allocation peak must be positive"
        );
        std::fs::write(&out, &img.pixels).expect("write pixels");

        let path = if lightning { "lightning" } else { "base" };
        eprintln!(
            "{}",
            candle_gen::testkit::memory_evidence_v1_line(
                candle_gen::testkit::MemoryEvidenceProbe {
                    resolved_route: if lightning {
                        "qwen_image_edit_lightning"
                    } else {
                        "qwen_image_edit"
                    },
                    declared_calibration: candle_gen::testkit::expected_memory_calibration(
                        evidence_load_shape,
                    ),
                    load_shape: evidence_load_shape,
                    observed_calibration,
                    tier,
                    mode: candle_gen::gen_core::MemoryMode::Edit,
                    overlay: lightning.then(|| "lora".to_owned()),
                    geometry: candle_gen::gen_core::MemoryGeometry {
                        width: req.width,
                        height: req.height,
                        batch: 1,
                        frames: 1,
                        reference_count: 1,
                    },
                    strategy,
                    engaged_composition: if stage_residency {
                        vec![
                            candle_gen::gen_core::MemoryStrategy::Resident,
                            candle_gen::gen_core::MemoryStrategy::StagedResidency,
                        ]
                    } else {
                        vec![candle_gen::gen_core::MemoryStrategy::Resident]
                    },
                    parameters: candle_gen::gen_core::MemoryStrategyParameters::default(),
                    observed_peak_bytes: live_peak_bytes,
                    harness_version: "candle-qwen-image-edit-residency-v2",
                    output_bytes: &img.pixels,
                }
            )
        );
        eprintln!(
            "MEMORY_EVIDENCE_DIAGNOSTIC path={path} gpu={} {report} bytes={} {}x{} out={out}",
            probe_gpu(),
            img.pixels.len(),
            img.width,
            img.height
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED edit::tests::qwen_edit_probed_generate_for_offload_ab");
    }
}
