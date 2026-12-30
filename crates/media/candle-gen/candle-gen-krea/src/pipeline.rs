//! Krea 2 text-to-image pipeline (sc-7580/sc-7582) — tokenize → Qwen3-VL-4B condition-encode (the
//! 12-layer select stack) → DiT (text_fusion aggregator + single-stream denoise) → Qwen-Image VAE
//! decode. Port of `mlx-gen-krea`'s `pipeline.rs` (the reference `sampling.py::sample`). Two render
//! surfaces share this one pipeline:
//! - **Turbo** ([`render`]) — the distilled few-step **CFG-free** path (one DiT forward/step).
//! - **Raw** ([`render_base`], sc-9994 / epic 9992) — the undistilled 12B DiT with **true
//!   classifier-free guidance** (two DiT forwards/step: cond vs uncond) + optional user negative
//!   prompt at 52 steps, resolution-dynamic mu ([`base_schedule`]). The Boogu base/turbo precedent.
//!
//! **CFG-free (Turbo).** The TDM distillation baked the guided velocity into the weights, so there is
//! no unconditional branch (`guidance == 0` in the reference) — one DiT forward per step. Per-sample
//! `B = 1`: one prompt → no padding → the DiT runs the full valid context.
//!
//! **Rectified-flow v-param Euler.** The DiT consumes the raw sigma as its timestep
//! ([`TimestepConvention::Sigma`]; it scales ×1000 internally) and predicts the flow velocity
//! directly, so the core [`candle_gen::run_flow_sampler`] Euler step `x + v·(σ_{i+1} − σ_i)` is exactly
//! the reference `img += (tprev − tcurr)·v`. The native exponential-mu schedule
//! ([`crate::schedule::turbo_sigmas`]) is the byte-exact default; a per-generation curated
//! sampler/scheduler (epic 7114) reshapes over the same mu.

use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device, IndexOp, Tensor};
use candle_gen::gen_core::imageops::{resize_bicubic_u8, resize_lanczos_u8};
use candle_gen::gen_core::sampling::TimestepConvention;
use candle_gen::gen_core::{self, AdapterSpec, GenerationRequest, Image, PidWeights, Progress};
use candle_gen::quant::Int8Context;
use candle_gen::{CandleError, LatentDecoder, Result};
use candle_gen_pid::PidEngine;
use candle_gen_qwen_image::vae::QwenVae;
use rand::{rngs::StdRng, SeedableRng};

/// The PiD backbone (latent-space) tag for Krea (epic 7840 / sc-7853). Krea reuses the Qwen-Image VAE,
/// so its latent space is `qwenimage` — the same `2kto4k` 4× student Qwen-Image resolves.
const PID_BACKBONE: &str = "qwenimage";

use crate::config::Krea2Config;
use crate::edit_region::{render_region, splittable, RegionModel, RegionRender};
use crate::loader::Weights;
use crate::schedule::{dynamic_mu, krea_sigmas, turbo_sigmas, TURBO_MU, TURBO_STEPS};
use crate::text_encoder::{KreaTeConfig, KreaTextEncoder};
use crate::transformer::{Krea2Transformer, PreparedConditioning};
use crate::vae::{load_vae, load_vae_encoder, QwenVaeEncoder};

/// Component dtypes. The Qwen3-VL TE **computes in f32** (parity-grade for this encoder, shared with
/// the ideogram/boogu ports — the select-layer taps feeding the DiT's `TextFusionTransformer` are
/// accumulation-sensitive) but its weights are **stored bf16** ([`TE_STORE_DTYPE`], sc-12828): the
/// hosted TE ships bf16 on disk, so an f32 *store* only widens those exact bf16 values — it carries
/// no extra precision, yet holds ~15.6 GB resident (the single biggest non-DiT resident item, paid on
/// every Krea tier). Storing bf16 and upcasting each projection to f32 per matmul
/// ([`candle_gen::QLinear::forward_upcast`], with the RMSNorm weights loaded f32) is **bit-identical**
/// to the f32-store forward (bf16→f32 widening is exact and every matmul still runs f32) at half the
/// footprint (~8 GB). The 12B DiT runs **bf16** (native on candle's CUDA backend); the Qwen-Image VAE
/// runs **f32** (decode-precision-sensitive).
const DIT_DTYPE: DType = DType::BF16;

#[cfg(test)]
type NativeDitLoadTestHook = Box<dyn FnMut(&Weights, &Device) -> Result<()>>;

#[cfg(test)]
thread_local! {
    /// Deterministic barrier injected into the real native-file entrypoint after one provider tensor
    /// has been consumed. Tests replace the selected path here; production builds contain no hook.
    static NATIVE_DIT_LOAD_TEST_HOOK: std::cell::RefCell<Option<NativeDitLoadTestHook>> =
        std::cell::RefCell::new(None);
}

#[cfg(test)]
fn run_native_dit_load_test_hook(weights: &Weights, device: &Device) -> Result<()> {
    NATIVE_DIT_LOAD_TEST_HOOK.with(|slot| match slot.borrow_mut().as_mut() {
        Some(hook) => hook(weights, device),
        None => Ok(()),
    })
}

/// Query-score budget used by the constrained-card rung. This matches the already GPU-validated Krea
/// ControlNet chunk size: 128 Mi score elements (~512 MiB at f32) instead of the shared multi-GiB
/// default. Chunking is only over independent query rows, so it does not alter the key/value domain.
pub(crate) const CONSTRAINED_ATTN_SCORES_BUDGET: usize = 128 * 1024 * 1024;

/// The TE weight **storage** dtype (sc-12828). Distinct from the encoder's **compute** dtype (f32,
/// enforced inside [`KreaTextEncoder`] by upcasting the embedding to f32 and each projection via
/// `forward_upcast`): the encoder holds bf16 weights and upcasts to f32 at each op, byte-identical to
/// an f32 store but at half the resident footprint. Applied by [`load_te_weights`] **only when the
/// snapshot's TE actually ships bf16 on disk** — the premise the bit-identity rests on — else that
/// loader keeps an f32 store (no silent truncation). The training / ControlNet paths deliberately keep
/// their own f32 TE load (they are not the resident-during-render path this halves).
const TE_STORE_DTYPE: DType = DType::BF16;

/// VAE spatial downscale (the latent is image/8 per side) and latent channel count.
const SPATIAL_SCALE: u32 = 8;
const LATENT_CHANNELS: usize = 16;

/// Raw (undistilled, full-CFG) generation defaults — the reference `sampling.py` Raw preset (sc-7566
/// spike), mirroring mlx-gen-krea `DEFAULT_RAW_STEPS` / `DEFAULT_RAW_GUIDANCE` (sc-9994). 52 steps,
/// guidance 3.5, resolution-dynamic mu ([`base_schedule`]); the SceneWorks manifest `default_steps` /
/// `defaults.guidanceScale` mirror these.
pub const RAW_STEPS: usize = 52;
pub const RAW_GUIDANCE: f32 = 3.5;

/// The image-edit reference cap (epic 10871 / sc-10878). The edit LoRA was trained on **one or two**
/// references in a **fixed order** — image 1 (required) + image 2 (optional), either can be a person —
/// and the authors note swapping
/// the order degrades results. The engine's `forward_edit` is generic over N references (each at its own
/// RoPE frame), but the trained contract is 1..=2, so the pipeline caps here.
pub const MAX_EDIT_REFERENCES: usize = 2;

/// Max prompt tokens the Qwen3-VL RoPE table is sized for (generous; Krea prompts + the 34-token
/// template prefix are short). Enforced up front by [`crate::tokenizer::KreaTokenizer::encode_prompt`]
/// so an over-length prompt returns a clear length error instead of an opaque tensor-shape error deep
/// in the condition encoder (sc-9047).
///
/// The **single** canonical cap for the whole crate (sc-11205 / F-120): the inference pipeline, the LoRA
/// trainer (`crate::training`), the ControlNet provider/trainer, and the `krea-control-*` example
/// binaries all import THIS constant. Keeping one definition means raising the cap can never leave the
/// inference and training/control lanes sized differently — a mismatch that surfaced only as the opaque
/// `narrow` error sc-9047 eliminated. `pub` (not `pub(crate)`) so the example crates — compiled as
/// separate crates against this library — can import it too.
pub const MAX_TEXT_TOKENS: usize = 1024;

/// Max tokens for the **image-grounded edit** conditioning (epic 10871 / sc-10880). Far larger than
/// [`MAX_TEXT_TOKENS`] because the edit template embeds one `<|image_pad|>` per merged vision token —
/// a single ~1 MP reference is ~1000 tokens, and two references push past 2000. Unlike the t2i path,
/// this is NOT bounded by the encoder's RoPE-table size: the grounded [`KreaTextEncoder::forward_with_images`]
/// builds a fresh interleaved-MRoPE table sized to the actual sequence, so the only cap is this guard
/// against a pathologically large reference set. (The t2i cap stays 1024 — short prompts only.)
pub(crate) const MAX_EDIT_TOKENS: usize = 8192;

/// The **text-phase** components (epic 10765 Phase 1c, sc-12089): the tokenizer + the Qwen3-VL-4B text
/// encoder — everything [`encode_prompt_context`] reads, and nothing the denoise/decode tail touches.
/// Split out of [`Components`] so the `Sequential` residency path can load→encode→**drop** it before the
/// 12B DiT materializes. The MLX twin is mlx-gen-krea's `KreaText` (sc-11101).
///
/// Krea's TE (Qwen3-VL-4B) is *smaller* than its DiT — the qwen-image pattern (TE < DiT), not the lens
/// pattern — so dropping it is a real but modest weight-side win (~2.9 GB at Q4); the larger effect is
/// that the denoise activations no longer stack on top of a resident encoder.
///
/// `pub(crate)`, not `pub`: every operation on it ([`encode_prompt_context`], [`encode_base_contexts`])
/// is crate-private, so an exported `KreaText` would be an opaque value a caller could obtain and do
/// nothing with — public surface this crate would then owe compatibility on (`CONTRIBUTING.md`) for a
/// seam the module docs call internal. The mlx-gen twin exports its `KreaText` because that one carries
/// public `from_snapshot` / `quantize` methods; this one carries none.
pub(crate) struct KreaText {
    tok: crate::tokenizer::KreaTokenizer,
    te: KreaTextEncoder,
    /// Grounded edit keeps the checkpoint-coupled visual tower on the bundled multimodal source;
    /// a language-only replacement never has to duplicate unrelated `visual.*` tensors.
    vision_encoder_source: gen_core::ValidatedEncoderSource,
    device: Device,
    /// Qwen3-VL vision tower for grounded edit conditioning (sc-12129). Kept lazy so ordinary
    /// txt2img/img2img/control requests neither load nor require the `visual.*` subtree.
    vision: Mutex<Option<Arc<crate::vision::VisionTower>>>,
}

impl KreaText {
    fn vision(&self) -> Result<Arc<crate::vision::VisionTower>> {
        candle_gen::cached(&self.vision, || {
            read_validated_vision_source(&self.vision_encoder_source, |source| {
                Ok(Arc::new(crate::vision::load_vision_tower_from_source(
                    source,
                    &self.device,
                )?))
            })
        })
    }
}

/// The **heavy-phase** components (epic 10765 Phase 1c, sc-12089): the single-stream DiT + the
/// Qwen-Image VAE (+ the optional PiD decoder) — everything downstream of the encoded context. Loaded
/// after [`KreaText`] is dropped on the `Sequential` path, so it reuses the encoder's freed allocator
/// pool. The MLX twin is mlx-gen-krea's `KreaHeavy` (sc-11101).
///
/// The VAE stays co-resident with the DiT through decode (it is small relative to the 12B DiT, so
/// splitting them further buys ~nothing) — the qwen-image `load_vae_seq` precedent (sc-10867).
///
/// `pub(crate)` for the same reason as [`KreaText`]: [`render_turbo_from_context`] and its siblings are all
/// crate-private, so there is nothing an external holder of this type could do with it.
pub(crate) struct KreaHeavy {
    dit: Krea2Transformer,
    vae: Arc<QwenVae>,
    /// Optional NVIDIA PiD super-resolving decoder (epic 7840 / sc-7853). Under `Resident` it is loaded
    /// once with the cached components whenever `LoadSpec::pid` was set. Under `Sequential` it is loaded
    /// per generate, so [`load_heavy_cancelable`] takes `use_pid` and leaves this `None` for a request that never
    /// asked for it (F-177). `None` ⇒ the native `QwenVae` decode (the default path).
    pid: Option<Arc<PidEngine>>,
}

pub(crate) struct TurboContext {
    positive: Tensor,
    negative: Option<Tensor>,
}

fn encode_turbo_context(text: &KreaText, req: &GenerationRequest) -> Result<TurboContext> {
    let (positive, negative) = encode_base_contexts(text, req, req.guidance.unwrap_or(0.0))?;
    Ok(TurboContext { positive, negative })
}

pub(crate) enum ResidencyContext {
    Turbo(TurboContext),
    Raw {
        context: Tensor,
        negative: Option<Tensor>,
        guidance: f32,
    },
}

pub(crate) struct ResidencyHeavy {
    heavy: KreaHeavy,
    vae_encoder: QwenVaeEncoder,
}

/// Native-file quantization choices that must remain paired across the staged renderer.
pub(crate) struct NativeFileQuantization {
    pub(crate) transformer: Option<gen_core::Quant>,
    pub(crate) text_encoder: Option<gen_core::Quant>,
}

/// Request-scoped PiD selection for a sequential heavy-phase load.
pub(crate) struct PidLoad<'a> {
    pub(crate) spec: Option<&'a PidWeights>,
    pub(crate) enabled: bool,
}

/// The normal loader always installs the default stack. The phase-capable Raw route also
/// retains sparse source bindings and exact unscaled LoKr right factors for runtime selection.
#[derive(Clone, Copy)]
pub(crate) struct AdapterLoad<'a> {
    pub(crate) specs: &'a [AdapterSpec],
    pub(crate) phase_source: Option<&'a gen_core::LoadSpec>,
}

impl<'a> AdapterLoad<'a> {
    fn ordinary(specs: &'a [AdapterSpec]) -> Self {
        Self {
            specs,
            phase_source: None,
        }
    }

    fn install(self, dit: &mut Krea2Transformer, diff_applied_by_spec: &[usize]) -> Result<()> {
        if let Some(source) = self.phase_source {
            crate::adapters::install_selected_adapters(
                dit,
                self.specs,
                source,
                diff_applied_by_spec,
            )
        } else {
            crate::adapters::install_additive_with_diff(dit, self.specs, diff_applied_by_spec)?;
            Ok(())
        }
    }
}

impl ResidencyHeavy {
    pub(crate) fn heavy(&self) -> &KreaHeavy {
        &self.heavy
    }
}

pub(crate) fn load_residency_heavy_for_request(
    root: &Path,
    device: &Device,
    adapters: AdapterLoad<'_>,
    pid_spec: Option<&PidWeights>,
    use_pid: bool,
    cancel: &gen_core::CancelFlag,
) -> Result<ResidencyHeavy> {
    load_residency_heavy_cancelable(root, device, adapters, pid_spec, use_pid, Some(cancel))
}

fn load_residency_heavy_cancelable(
    root: &Path,
    device: &Device,
    adapters: AdapterLoad<'_>,
    pid_spec: Option<&PidWeights>,
    use_pid: bool,
    cancel: Option<&gen_core::CancelFlag>,
) -> Result<ResidencyHeavy> {
    Ok(ResidencyHeavy {
        heavy: load_heavy_cancelable(root, device, adapters, pid_spec, use_pid, cancel)?,
        vae_encoder: {
            check_optional_cancel(cancel)?;
            load_vae_encoder(root, device)?
        },
    })
}

fn resolve_vision_encoder_source(
    root: &Path,
) -> gen_core::Result<gen_core::ValidatedEncoderSource> {
    crate::ENCODER_CONTRACT
        .validate_source(&gen_core::WeightsSource::Dir(root.join("text_encoder")))
}

/// Admit the exact edit-only vision surface before the backend opens any payload bytes. Keeping this
/// check beside the lazy read is what lets language-valid T2I/img2img/control snapshots omit
/// `visual.*` while making the first grounded edit fail closed.
fn read_validated_vision_source<T>(
    source: &gen_core::ValidatedEncoderSource,
    read: impl FnOnce(&gen_core::WeightsSource) -> Result<T>,
) -> Result<T> {
    source
        .validate_vision(&crate::VISION_ENCODER_CONTRACT, &crate::ENCODER_CONTRACT)
        .map_err(CandleError::from)?;
    source.read_unchanged(read)
}

pub(crate) fn encode_residency(
    text: &KreaText,
    raw: bool,
    req: &GenerationRequest,
) -> Result<ResidencyContext> {
    if raw {
        let guidance = req.guidance.unwrap_or(RAW_GUIDANCE);
        candle_gen::execution::policy("krea/pipeline/guidance", format!("{guidance:?}").into());
        let (context, negative) = encode_base_contexts(text, req, guidance)?;
        Ok(ResidencyContext::Raw {
            context,
            negative,
            guidance,
        })
    } else {
        Ok(ResidencyContext::Turbo(encode_turbo_context(text, req)?))
    }
}

pub(crate) fn render_residency(
    heavy: &ResidencyHeavy,
    context: ResidencyContext,
    req: &GenerationRequest,
    reference: Option<(&Image, Option<f32>)>,
    device: &Device,
    run: Option<&gen_core::RenderRun<'_, '_>>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    match (context, reference) {
        (ResidencyContext::Turbo(context), reference) => render_turbo_from_context(
            &heavy.heavy,
            &context,
            reference.map(|(image, strength)| TurboReference {
                encoder: &heavy.vae_encoder,
                image,
                strength,
            }),
            req,
            device,
            run,
            on_progress,
        ),
        (
            ResidencyContext::Raw {
                context,
                negative,
                guidance,
            },
            Some((reference, strength)),
        ) => render_base_img2img_from_contexts(
            &heavy.heavy,
            &heavy.vae_encoder,
            req,
            reference,
            strength,
            device,
            &context,
            negative.as_ref(),
            guidance,
            run,
            on_progress,
        ),
        (
            ResidencyContext::Raw {
                context,
                negative,
                guidance,
            },
            None,
        ) => render_base_from_contexts(
            &heavy.heavy,
            req,
            device,
            &context,
            negative.as_ref(),
            guidance,
            run,
            on_progress,
        ),
    }
}

/// The loaded Krea 2 Turbo components, `Arc`-shared so the generator caches them across `generate`.
///
/// The **`Resident`** aggregate of both phases (`KreaText` + `KreaHeavy`), held co-resident for the
/// whole job and across jobs via the generator's cache — exactly as before the sc-12089 phase split. The
/// split is an internal seam: every public `render*` entry point still takes `&Components` and runs the
/// same encode→denoise→decode body, so the resident path is byte-untouched (zero parity risk).
pub struct Components {
    pub(crate) text: KreaText,
    pub(crate) heavy: KreaHeavy,
}

impl Components {
    /// The text phase, for the multi-phase context encode (epic 13879, sc-13887) on the `Resident` path
    /// (the `Sequential` path encodes from its own loaded text phase before the DiT materializes).
    pub(crate) fn text(&self) -> &KreaText {
        &self.text
    }
}

/// Load all Turbo components from a Krea 2 snapshot (`tokenizer/ text_encoder/ transformer/ vae/`).
///
/// `adapters` (when non-empty) are trained `krea_2_raw` LoRA/LoKr `.safetensors` applied as **forward-
/// time additive residuals** on the DiT's projections (sc-11105 / sc-11720, [`crate::adapters::install_
/// additive`]) — the base (dense mmap or packed) is never folded, so it stays evictable and the adapter
/// equals the old fold to f32 tolerance. The surface spans attention + SwiGLU FFN + the front-end leaves.
/// Empty ⇒ the stock unadapted build.
pub fn load_components(
    root: &Path,
    device: &Device,
    adapters: &[AdapterSpec],
    pid_spec: Option<&PidWeights>,
) -> Result<Components> {
    let selected = resolve_components_text_encoder(root, None)?;
    load_components_with_encoder(
        root,
        &selected,
        device,
        AdapterLoad::ordinary(adapters),
        pid_spec,
    )
}

/// Load the resident Krea components while selecting an explicitly authored Qwen3-VL text encoder.
///
/// `None` selects the snapshot's bundled `text_encoder/`, preserving the existing load route.
/// `Some` accepts either the encoder component itself or a complete snapshot containing it. Both
/// routes pass the same exact config-and-header [`crate::ENCODER_CONTRACT`] and numeric-tier policy
/// before any tensor payload is opened; the retained validation receipt is rechecked immediately
/// before and after the backend enumerates the selected shards.
pub fn load_components_with_text_encoder(
    root: &Path,
    text_encoder: Option<&gen_core::WeightsSource>,
    device: &Device,
    adapters: &[AdapterSpec],
    pid_spec: Option<&PidWeights>,
) -> Result<Components> {
    let selected = resolve_components_text_encoder(root, text_encoder)?;
    load_components_with_encoder(
        root,
        &selected,
        device,
        AdapterLoad::ordinary(adapters),
        pid_spec,
    )
}

/// Load the resident Krea components while preserving the caller's complete prepared encoder receipt.
///
/// Unlike a detached `text_encoder` path, the prepared [`gen_core::LoadSpec`] also identifies the
/// selected config, tokenizer, and exact shard inventory. The entire provider load stays inside that
/// receipt bracket so an admitted source cannot be replaced and freshly revalidated here.
pub fn load_components_with_spec(
    root: &Path,
    spec: &gen_core::LoadSpec,
    device: &Device,
) -> Result<Components> {
    match &spec.weights {
        gen_core::WeightsSource::Dir(admitted_root) if admitted_root == root => {}
        gen_core::WeightsSource::Dir(admitted_root) => {
            return Err(CandleError::Msg(format!(
                "krea edit: runtime base {} differs from admitted base {}",
                root.display(),
                admitted_root.display()
            )));
        }
        gen_core::WeightsSource::File(_) => {
            return Err(CandleError::Msg(
                "krea edit: admitted base must be the runtime snapshot directory".to_owned(),
            ));
        }
    }
    spec.read_prepared_files_unchanged(|| {
        load_components_with_text_encoder(
            root,
            spec.text_encoder.as_ref(),
            device,
            &spec.adapters,
            spec.pid.as_ref(),
        )
    })
}

fn resolve_components_text_encoder(
    root: &Path,
    text_encoder: Option<&gen_core::WeightsSource>,
) -> Result<gen_core::ValidatedEncoderSource> {
    let builtin = gen_core::WeightsSource::Dir(root.join("text_encoder"));
    let requested = text_encoder.unwrap_or(&builtin);
    let selected = crate::ENCODER_CONTRACT
        .validate_source_against_base(requested, root)
        .map_err(CandleError::from)?;
    let expected_bits = gen_core::text_encoder_packed_quant_bits(&builtin)?;
    if let Some(bits) = selected.load_time_quant_bits(expected_bits, crate::KREA_2_EDIT_ID)? {
        return Err(CandleError::Msg(format!(
            "candle {} requires a selected text encoder already packed at Q{bits}; this provider does not repack a dense Krea encoder on the fly",
            crate::KREA_2_EDIT_ID
        )));
    }
    Ok(selected)
}

pub(crate) fn load_components_with_encoder(
    root: &Path,
    text_encoder_source: &gen_core::ValidatedEncoderSource,
    device: &Device,
    adapters: AdapterLoad<'_>,
    pid_spec: Option<&PidWeights>,
) -> Result<Components> {
    // Both phases, in the SAME order the pre-split loader used (tokenizer + TE, then DiT + VAE + PiD),
    // so the resident load is byte-identical — the phase fns below are just the two halves named.
    //
    // `use_pid = true`: the resident set is built ONCE and cached across every request, before any
    // `GenerationRequest` exists, so the PiD overlay must be there for whichever later request asks for
    // it. That is the opposite of the `Sequential` path's calculus (see [`load_heavy_cancelable`]), where the load
    // is per-generate and the request IS in hand.
    let text = load_text_with_source(root, text_encoder_source, device)?;
    let heavy = load_heavy_cancelable(root, device, adapters, pid_spec, true, None)?;
    Ok(Components { text, heavy })
}

/// Which PiD spec [`load_heavy_cancelable`] should actually load: the opted-in spec, but only when this load will
/// use it (F-177).
///
/// `resolve_pid_decoder` already gates the *decode* on `req.use_pid`, so a PiD engine loaded for a
/// request that did not ask for it is never read — under `Resident` that is a harmless one-time cost
/// amortized across every later request, but under `Sequential` it is paid on EVERY generate and the
/// student plus its multi-GB gemma-2-2b caption encoder sit resident through the whole denoise, inside
/// the very peak the path exists to bound.
///
/// Pure so the rule is unit-testable without weights or a GPU (the `img2img_reference` idiom).
fn pid_to_load(pid_spec: Option<&PidWeights>, use_pid: bool) -> Option<&PidWeights> {
    pid_spec.filter(|_| use_pid)
}

/// Load ONLY the text phase — the tokenizer + the Qwen3-VL-4B text encoder (epic 10765 Phase 1c,
/// sc-12089). The same two loads [`load_components`] runs first; factored out so the `Sequential` path
/// can scope them to the encode and drop them before the DiT loads. Mirrors qwen-image's `load_te_seq`
/// (sc-10867).
/// Load the Qwen3-VL text-encoder weights at a **bf16 store** (sc-12828), the resident-TE-halving win —
/// but only when the snapshot's TE actually ships **bf16 on disk** (the hosted tiers: probed here from
/// one tiny norm weight). The bit-identity of bf16-store vs f32-store holds *only* because the disk
/// weights are already bf16, so f32 merely widened them; a snapshot whose TE is a wider dtype keeps its
/// **f32** store rather than being silently truncated to bf16 (the compute is f32 either way — the
/// encoder upcasts each projection — so both render correctly; only the resident footprint differs).
#[cfg(test)]
fn load_te_weights(root: &Path, device: &Device) -> Result<Weights> {
    load_te_weights_cancelable(
        &gen_core::WeightsSource::Dir(root.join("text_encoder")),
        device,
        None,
    )
}

fn load_te_weights_cancelable(
    source: &gen_core::WeightsSource,
    device: &Device,
    cancel: Option<&gen_core::CancelFlag>,
) -> Result<Weights> {
    let open = |dtype| match cancel {
        Some(cancel) => match source {
            gen_core::WeightsSource::Dir(path) => {
                Weights::from_dir_cancelable(path, device, dtype, cancel)
            }
            gen_core::WeightsSource::File(path) => {
                candle_gen::check_cancel(cancel)?;
                Weights::from_file(path, device, dtype).map_err(candle_gen::CandleError::from)
            }
        },
        None => match source {
            gen_core::WeightsSource::Dir(path) => {
                Weights::from_dir(path, device, dtype).map_err(candle_gen::CandleError::from)
            }
            gen_core::WeightsSource::File(path) => {
                Weights::from_file(path, device, dtype).map_err(candle_gen::CandleError::from)
            }
        },
    };
    let w = open(TE_STORE_DTYPE)?;
    if w.get_native("language_model.layers.0.input_layernorm.weight")?
        .dtype()
        == TE_STORE_DTYPE
    {
        Ok(w)
    } else {
        Ok(open(DType::F32)?)
    }
}

pub(crate) fn load_text_with_source(
    root: &Path,
    source: &gen_core::ValidatedEncoderSource,
    device: &Device,
) -> Result<KreaText> {
    load_text_cancelable(root, source, device, None)
}

pub(crate) fn load_text_for_request_with_source(
    root: &Path,
    source: &gen_core::ValidatedEncoderSource,
    device: &Device,
    cancel: &gen_core::CancelFlag,
) -> Result<KreaText> {
    load_text_cancelable(root, source, device, Some(cancel))
}

pub(crate) fn load_text_quantized_for_request(
    root: &Path,
    source: &gen_core::ValidatedEncoderSource,
    device: &Device,
    cancel: &gen_core::CancelFlag,
    quant: gen_core::Quant,
) -> Result<KreaText> {
    candle_gen::check_cancel(cancel)?;
    let vision_encoder_source = resolve_vision_encoder_source(root)?;
    let tok = crate::tokenizer::KreaTokenizer::from_validated_source(source, device)?;
    let te_cfg = KreaTeConfig::qwen3_vl_4b();
    let cpu = Device::Cpu;
    let te_w = source
        .read_unchanged(|weights| load_te_weights_cancelable(weights, device, Some(cancel)))?
        .stage_dense_on(&cpu);
    let mut te = KreaTextEncoder::load(&te_w, "language_model", &te_cfg, MAX_TEXT_TOKENS)?;
    te.quantize_onto(quant, device)?;
    candle_gen::check_cancel(cancel)?;
    Ok(KreaText {
        tok,
        te,
        vision_encoder_source,
        device: device.clone(),
        vision: Mutex::new(None),
    })
}

fn check_optional_cancel(cancel: Option<&gen_core::CancelFlag>) -> Result<()> {
    if let Some(cancel) = cancel {
        candle_gen::check_cancel(cancel)?;
    }
    Ok(())
}

fn load_text_cancelable(
    root: &Path,
    source: &gen_core::ValidatedEncoderSource,
    device: &Device,
    cancel: Option<&gen_core::CancelFlag>,
) -> Result<KreaText> {
    if let Some(cancel) = cancel {
        candle_gen::check_cancel(cancel)?;
    }
    let vision_encoder_source = resolve_vision_encoder_source(root)?;
    let tok = crate::tokenizer::KreaTokenizer::from_validated_source(source, device)?;

    let te_cfg = KreaTeConfig::qwen3_vl_4b();
    let te_w =
        source.read_unchanged(|weights| load_te_weights_cancelable(weights, device, cancel))?;
    let te = KreaTextEncoder::load(&te_w, "language_model", &te_cfg, MAX_TEXT_TOKENS)?;
    Ok(KreaText {
        tok,
        te,
        vision_encoder_source,
        device: device.clone(),
        vision: Mutex::new(None),
    })
}

/// Load ONLY the heavy phase — the single-stream DiT (+ additive adapters) + the Qwen-Image VAE + the
/// optional PiD decoder (epic 10765 Phase 1c, sc-12089). The same loads [`load_components`] runs after
/// the text phase, with the identical adapter/PiD handling; factored out so the `Sequential` path can
/// load it AFTER the text phase was dropped, reusing that freed pool. Mirrors qwen-image's
/// `load_transformer_seq` / `load_vae_seq` / `load_pid_seq` (sc-10867).
///
/// **`use_pid` (F-177).** Whether to load the optional PiD student. `load_components` passes `true` (the
/// resident set is cached across requests, so the overlay must be there for whichever request wants it);
/// the `Sequential` paths pass `req.use_pid`, because there the load runs on EVERY generate and the
/// engine stays resident through the whole denoise. Loading it for a request that never asked would add
/// the student **and** its multi-GB gemma-2-2b caption encoder to exactly the peak this path exists to
/// bound — while `resolve_pid_decoder` goes on to return `None` for it, so not a byte of it is read.
/// The mlx-gen twin threads the same flag (`load_krea_heavy(spec, root, id, load_pid)`).
fn load_heavy_cancelable(
    root: &Path,
    device: &Device,
    adapters: AdapterLoad<'_>,
    pid_spec: Option<&PidWeights>,
    use_pid: bool,
    cancel: Option<&gen_core::CancelFlag>,
) -> Result<KreaHeavy> {
    let dit = load_dit_cancelable(root, device, adapters, false, cancel)?;
    check_optional_cancel(cancel)?;
    let vae = load_vae(root, device)?;
    check_optional_cancel(cancel)?;

    // The optional PiD super-resolving decoder (epic 7840 / sc-7853), loaded when the caller opted in via
    // `LoadSpec::pid` AND this load will actually use it (F-177 — see the `use_pid` doc above; under
    // `Sequential` this whole fn runs per generate). Krea shares the Qwen-Image VAE latent space
    // (`qwenimage` student).
    let pid = match pid_to_load(pid_spec, use_pid) {
        Some(spec) => Some(Arc::new(PidEngine::from_spec(spec, PID_BACKBONE, device)?)),
        None => None,
    };
    check_optional_cancel(cancel)?;

    Ok(KreaHeavy {
        dit,
        vae: Arc::new(vae),
        pid,
    })
}

fn load_dit_cancelable(
    root: &Path,
    device: &Device,
    adapters: AdapterLoad<'_>,
    stream_blocks: bool,
    cancel: Option<&gen_core::CancelFlag>,
) -> Result<Krea2Transformer> {
    let cfg = Krea2Config::from_snapshot(root)?;
    let transformer_dir = root.join("transformer");
    let mut dit_w = match cancel {
        Some(cancel) => Weights::from_dir_cancelable(&transformer_dir, device, DIT_DTYPE, cancel)?,
        None => Weights::from_dir(&transformer_dir, device, DIT_DTYPE)?,
    };
    crate::convert::validate_transformer(&dit_w, &cfg)?;
    // ComfyUI/lightx2v **diff-patch** (`.diff`/`.diff_b`) full-weight deltas fold into the dense baseline
    // weights (the 12→1 `text_fusion.projector` filter-bypass, front-end projections) BEFORE the DiT
    // builds — these targets are dense on every tier and sit *outside* the additive residual surface
    // (`install_additive` excludes the projector), so the two passes are disjoint by key suffix.
    let diff = crate::adapters::fold_diff_patch(&mut dit_w, adapters.specs)?;
    // The low-rank keys ride as **forward-time additive residuals** on the DiT's projections — on BOTH the
    // packed and the dense tier (sc-11105, additive-everywhere for epic 10765). The base weight is never
    // mutated: instead of reconstructing each adapted projection's dense weight (packed tier) or folding
    // `W += δ` into the mmap (dense tier) — either of which pins an un-evictable in-memory copy —
    // `install_additive` keeps the base an unmutated mmap/packed base and pushes the LoRA/LoKr delta as an
    // unmerged residual, so the offload/eviction path can drop-and-restore it cheaply. It equals the old
    // fold to f32 tolerance (~1 ULP). A non-empty spec that matches no target (across the diff fold AND
    // the residual install) is a hard error (the worker then falls back rather than silently rendering
    // unadapted).
    if stream_blocks && !adapters.specs.is_empty() {
        return Err(CandleError::Msg(
            "Krea block streaming does not support load-time LoRA/LoKr or diff-patch adapters"
                .into(),
        ));
    }
    if stream_blocks && diff.merged > 0 {
        return Err(CandleError::Msg(
            "Krea block streaming cannot retain a folded diff-patch overlay".into(),
        ));
    }

    let mut dit = if stream_blocks {
        Krea2Transformer::load_block_streamed(Arc::new(dit_w), &cfg)?
    } else {
        Krea2Transformer::load(&dit_w, &cfg)?
    };
    if !adapters.specs.is_empty() {
        adapters.install(&mut dit, &diff.applied_by_spec)?;
    }
    Ok(dit)
}

/// Load Turbo components with the DiT taken from a **single-file INT8-ConvRot checkpoint** (sc-9300)
/// instead of the snapshot's `transformer/` dir. The tokenizer / Qwen3-VL TE / Qwen-Image VAE still come
/// from the canonical `root` snapshot (the ConvRot artifact quantizes only the DiT). `convrot_dit` is
/// the native-mmdit-keyed `.safetensors` file; the DiT's 28 blocks' attn+mlp load as per-output-channel
/// int8 (cuBLASLt IGEMM on CUDA), everything else dense bf16.
///
/// **Coherent as of sc-9601.** The checkpoint's int8 weights are the *rotated* `W·R` (regular-Hadamard,
/// group 256); each ConvRot projection now applies the matching online `RHT(x)` activation rotation
/// ([`candle_gen::quant::convrot`]) before the int8 IGEMM, so `RHT(x)·(W·R)ᵀ = x·Wᵀ` and the render is
/// coherent (the sc-9300 A/B NO-GO was the missing online leg — arXiv 2512.03673 / ComfyUI ConvRot,
/// clean-room from the paper + the checkpoint format). The per-channel dequant fold runs on-device
/// (sc-9601 perf). Worker wiring as a shipping generator variant stays deferred (sc-9092 pattern).
///
/// **sm_89 floor (locked decision 7 / sc-9300).** The int8 IGEMM tier is only offered on compute
/// capability ≥ 8.9 (RTX 40-series and up). On CUDA, this errors up front if the device is below the
/// floor rather than rendering on a card the marketing contract excludes; on non-CUDA it is a no-op
/// (the CPU dequant-dense fallback is for tests, not a shipping path).
pub fn load_components_convrot(
    root: &Path,
    convrot_dit: &Path,
    device: &Device,
    adapters: &[AdapterSpec],
) -> Result<Components> {
    let selected = resolve_components_text_encoder(root, None)?;
    load_components_convrot_with_encoder(
        root,
        &selected,
        convrot_dit,
        device,
        AdapterLoad::ordinary(adapters),
    )
}

pub(crate) fn load_components_convrot_with_encoder(
    root: &Path,
    text_encoder_source: &gen_core::ValidatedEncoderSource,
    convrot_dit: &Path,
    device: &Device,
    adapters: AdapterLoad<'_>,
) -> Result<Components> {
    // The floor probe needs a cuBLASLt handle to read the device's compute capability — so it KEEPS it
    // and hands it to the DiT weight set as the trunk's one shared handle (sc-12301 scope 5), instead of
    // building 32 MiB of workspace, reading two integers off it, and dropping it.
    let text = load_text_with_source(root, text_encoder_source, device)?;
    let heavy = load_heavy_convrot(root, convrot_dit, device, adapters)?;
    Ok(Components { text, heavy })
}

/// The heavy half of an INT8-ConvRot load — the int8 DiT (from `convrot_dit`) + the Qwen-Image VAE (from
/// `root`). Shared by the **resident** path ([`load_components_convrot`], which pairs it with a co-loaded
/// TE) and the **sequential** path ([`load_residency_heavy_convrot`], which loads it only after the TE
/// has been encoded and dropped — sc-12089 / epic 10765). Both must build the DiT identically, so the
/// int8-vs-bf16 choice lives in exactly one place.
///
/// PiD is always `None`: the ConvRot lane does not combine with the super-resolving decoder (sc-9300).
pub(crate) fn load_heavy_convrot(
    root: &Path,
    convrot_dit: &Path,
    device: &Device,
    adapters: AdapterLoad<'_>,
) -> Result<KreaHeavy> {
    // The floor probe needs a cuBLASLt handle to read the device's compute capability — so it KEEPS it
    // and hands it to the DiT weight set as the trunk's one shared handle (sc-12301 scope 5), instead of
    // building 32 MiB of workspace, reading two integers off it, and dropping it.
    let int8 = ensure_int8_floor(device)?;

    let cfg = Krea2Config::from_snapshot(root)?;
    // Seeded with the floor probe's handle: every int8 projection `Krea2Transformer::load` detects below
    // shares this ONE handle rather than building its own (the sc-12301 defect).
    let dit_w = Weights::from_convrot_file(convrot_dit, device, DIT_DTYPE)?.with_int8_context(int8);
    crate::convert::validate_transformer(&dit_w, &cfg)?;
    let mut dit = Krea2Transformer::load(&dit_w, &cfg)?;
    if !adapters.specs.is_empty() {
        adapters.install(&mut dit, &vec![0; adapters.specs.len()])?;
    }

    let vae = load_vae(root, device)?;

    Ok(KreaHeavy {
        dit,
        vae: Arc::new(vae),
        pid: None,
    })
}

/// Load Turbo components with the DiT taken from a **community native single file** (sc-14022/sc-14023,
/// epic 14015) instead of the snapshot's `transformer/` dir — the candle sibling of mlx-gen-krea's
/// `load_from_native_dit_file`. The tokenizer / Qwen3-VL TE / Qwen-Image VAE + the DiT architecture
/// config all come from the resident `root` turnkey snapshot (the community merge ships DiT weights
/// only, under native-mmdit keys); `native_dit` is the ComfyUI-exported `.safetensors` (e.g.
/// `kreamania_variant5.safetensors` for dense bf16 or `kreamania_variant4.safetensors` for plain int8).
///
/// Unlike [`load_components_convrot`], the DiT never uses Hadamard rotation or the sm_89 ConvRot floor.
/// Plain int8 is descriptor-validated and dequantized per row; dense bf16 passes through. Fail-closed
/// coverage/bijection + shape validation ([`crate::convert::validate_native_transformer`]) runs before the
/// transformer assembles. The selected adapter stack then uses the same canonical target surface and
/// per-file apply-or-reject contract as the registered snapshot route.
pub fn load_components_native(
    root: &Path,
    native_dit: &Path,
    device: &Device,
    adapters: &[AdapterSpec],
) -> Result<Components> {
    let pinned = gen_core::PinnedWeightsFile::pin(native_dit)?;
    let selected = resolve_components_text_encoder(root, None)?;
    load_components_native_with_encoder(
        root,
        &selected,
        &pinned,
        device,
        AdapterLoad::ordinary(adapters),
        None,
        None,
        false,
        &gen_core::CheckpointFactsSink::new(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_components_native_with_encoder(
    root: &Path,
    text_encoder_source: &gen_core::ValidatedEncoderSource,
    native_dit: &gen_core::PinnedWeightsFile,
    device: &Device,
    adapters: AdapterLoad<'_>,
    native_quant: Option<gen_core::Quant>,
    text_load_quant: Option<gen_core::Quant>,
    stream_blocks: bool,
    facts: &gen_core::CheckpointFactsSink,
) -> Result<Components> {
    let text = match text_load_quant {
        Some(quant) => {
            let cancel = gen_core::CancelFlag::new();
            load_text_quantized_for_request(root, text_encoder_source, device, &cancel, quant)?
        }
        None => load_text_with_source(root, text_encoder_source, device)?,
    };
    let heavy = load_heavy_native_with(
        root,
        native_dit,
        device,
        adapters,
        native_quant,
        stream_blocks,
        facts,
    )?;
    Ok(Components { text, heavy })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_components_native_registry_with_encoder(
    root: &Path,
    text_encoder_source: &gen_core::ValidatedEncoderSource,
    native_dit: &gen_core::PinnedWeightsFile,
    device: &Device,
    adapters: AdapterLoad<'_>,
    native_quant: Option<gen_core::Quant>,
    text_load_quant: Option<gen_core::Quant>,
    pid_spec: Option<&PidWeights>,
    facts: &gen_core::CheckpointFactsSink,
) -> Result<Components> {
    let mut components = load_components_native_with_encoder(
        root,
        text_encoder_source,
        native_dit,
        device,
        adapters,
        native_quant,
        text_load_quant,
        false,
        facts,
    )?;
    components.heavy.pid = pid_spec
        .map(|spec| PidEngine::from_spec(spec, PID_BACKBONE, device).map(Arc::new))
        .transpose()?;
    Ok(components)
}

/// The heavy half of a native single-file load: the dense or dequantized DiT (from `native_dit`, read
/// through the native→diffusers remap) + the Qwen-Image VAE (from `root`). This out-of-registry native
/// single-file entrypoint accepts job-local LoRA/LoKr/diff-patch adapters through the shared Krea
/// installer ([`load_native_dit`]). PiD remains absent; the registered dense, packed, and ConvRot
/// routes attach it through their dedicated component loaders.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_heavy_native_with(
    root: &Path,
    native_dit: &gen_core::PinnedWeightsFile,
    device: &Device,
    adapters: AdapterLoad<'_>,
    quant: Option<gen_core::Quant>,
    stream_blocks: bool,
    facts: &gen_core::CheckpointFactsSink,
) -> Result<KreaHeavy> {
    let dit = load_native_dit(
        root,
        native_dit,
        device,
        adapters,
        quant,
        stream_blocks,
        facts,
    )?;
    let vae = load_vae(root, device)?;

    Ok(KreaHeavy {
        dit,
        vae: Arc::new(vae),
        pid: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_native_dit(
    root: &Path,
    native_dit: &gen_core::PinnedWeightsFile,
    device: &Device,
    adapters: AdapterLoad<'_>,
    quant: Option<gen_core::Quant>,
    stream_blocks: bool,
    facts: &gen_core::CheckpointFactsSink,
) -> Result<Krea2Transformer> {
    load_native_dit_at_dtype(
        root,
        native_dit,
        device,
        adapters,
        quant,
        stream_blocks,
        DIT_DTYPE,
        facts,
    )
}

/// Adapter admission for a **Kitchen NVFP4** import (sc-21483, epic 11037).
///
/// Low-rank **LoRA/LoKr** adapters are supported: they ride as forward-time additive residuals over
/// the packed base through the shared [`candle_gen::quant::AdaptLinear`], so no NVFP4 row is
/// dequantized, re-packed, or converted to host them. (Before sc-21483 the NVFP4 arm was outside
/// adapter routing entirely and this whole class was refused.)
///
/// A **diff-patch** is refused, and that is not a "not yet": a `.diff`/`.diff_b` delta folds
/// `W += δ` into the DENSE base weight before the trunk is assembled
/// ([`crate::adapters::fold_diff_patch`]), and an NVFP4-planned row has no dense form to fold into —
/// the shared reader deliberately refuses a dense read of a packed-planned row rather than
/// reinterpret the packed nibbles at the component dtype (sc-21482). Folding it would require
/// dequantizing the base, which is exactly the silent regime change E2 forbids.
///
/// Factored as a free fn over `(is_nvfp4, adapters)` so the reject is unit-testable without a
/// loaded model, mirroring `ensure_multiphase_allowed_for`. A no-op on a non-NVFP4 import.
fn ensure_nvfp4_adapters_supported(native_nvfp4: bool, adapters: &[AdapterSpec]) -> Result<()> {
    if native_nvfp4 && crate::adapters::any_diff_patch(adapters) {
        return Err(CandleError::Msg(
            "Krea Kitchen NVFP4 imports cannot apply a diff-patch (.diff/.diff_b) adapter: a \
             diff-patch folds into the dense base weight at load, and an NVFP4-planned row has no \
             dense form to fold into. Low-rank LoRA/LoKr adapters are supported — they ride as \
             additive residuals over the packed base."
                .into(),
        ));
    }
    Ok(())
}

/// Adapter admission for a native **W4A8** tier (SW-6135): low-rank LoRA/LoKr ride as additive
/// residuals over the packed base (the shared `AdaptLinear` W4A8 host, checked admission), exactly
/// as on the NVFP4 and INT8-ConvRot tiers. A diff-patch is refused for the NVFP4 reason: it folds
/// into a dense base weight, and a packed W4A8 projection has none. (A diff-patch that targets only
/// projections the tier keeps dense would fold, but the refusal is upfront and by class, so the
/// answer never depends on which projections a tier happened to pack.)
fn ensure_w4a8_adapters_supported(adapters: &[AdapterSpec]) -> Result<()> {
    if crate::adapters::any_diff_patch(adapters) {
        return Err(CandleError::Unsupported(
            "Krea W4A8 imports cannot apply a diff-patch (.diff/.diff_b) adapter: a diff-patch \
             folds into the dense base weight at load, and a packed W4A8 projection has no dense \
             form to fold into. Low-rank LoRA/LoKr adapters are supported as additive residuals."
                .into(),
        ));
    }
    Ok(())
}

/// The W4A8 tier's upfront device admission (SW-6135, epic E5): CUDA `sm_80+`, else the typed,
/// backend-aware [`crate::w4a8_tier::W4A8TierUnavailable`] refusal as
/// [`CandleError::Unsupported`]. Returns the probe's INT8 context so the trunk shares that one
/// handle.
#[cfg(feature = "cuda")]
pub(crate) fn ensure_w4a8_floor(device: &Device) -> Result<Int8Context> {
    if !device.is_cuda() {
        let refusal =
            crate::w4a8_tier::check_w4a8_tier(None, crate::w4a8_tier::backend_label(device))
                .expect_err("a non-CUDA device never clears the W4A8 floor");
        return Err(CandleError::Unsupported(refusal.to_string()));
    }
    let ctx = Int8Context::new(device)
        .map_err(|e| CandleError::Msg(format!("krea w4a8: cublasLt probe: {e}")))?;
    let cap = ctx
        .handle_for(device)?
        .compute_cap()
        .map_err(|e| CandleError::Msg(format!("krea w4a8: compute-cap probe: {e}")))?;
    crate::w4a8_tier::check_w4a8_tier(Some(cap), "cuda")
        .map_err(|refusal| CandleError::Unsupported(refusal.to_string()))?;
    Ok(ctx)
}

/// Non-CUDA build: W4A8 has no executable backend at all, so the tier is refused by type.
#[cfg(not(feature = "cuda"))]
pub(crate) fn ensure_w4a8_floor(device: &Device) -> Result<Int8Context> {
    let backend = match device {
        Device::Cpu => "cpu",
        Device::Metal(_) => "metal",
        Device::Cuda(_) => "cuda (this build has no CUDA backend)",
    };
    let refusal = crate::w4a8_tier::check_w4a8_tier(None, backend)
        .expect_err("no CUDA capability clears the W4A8 floor");
    Err(CandleError::Unsupported(refusal.to_string()))
}

/// Read the DiT out of a **single-file native import** and, on the way past, publish that read's
/// [`gen_core::CheckpointWeightFacts`] into `facts` (sc-21484 follow-up).
///
/// This is the provider-build seam: it is the one place in the Krea build that holds the
/// [`Weights`] the shared logical-weight reader compiled a plan for, and the generator handle a
/// consumer holds is built long before this runs (Krea residency is lazy). A clone of the sink
/// therefore travels down here while its sibling stays on `KreaGenerator`, which republishes
/// nothing and simply reads it back through
/// [`gen_core::Generator::checkpoint_weight_facts`].
///
/// Publication is deliberately the **last** thing before the DiT is returned, so the receipt
/// measures what actually materialized rather than what was about to. A source with no plan (the
/// directory route never reaches this function at all) publishes nothing and the sink stays empty.
#[allow(clippy::too_many_arguments)]
fn load_native_dit_at_dtype(
    root: &Path,
    native_dit: &gen_core::PinnedWeightsFile,
    device: &Device,
    adapters: AdapterLoad<'_>,
    quant: Option<gen_core::Quant>,
    stream_blocks: bool,
    dit_dtype: DType,
    facts: &gen_core::CheckpointFactsSink,
) -> Result<Krea2Transformer> {
    native_dit.read_unchanged(|_| {
        let cfg = Krea2Config::from_snapshot(root)?;
        let dit_w = Weights::from_pinned_native_file_for(
            native_dit,
            device,
            dit_dtype,
            crate::native_mapping::DeclaredLogicalShapes::FromConfig(&cfg),
            matches!(quant, Some(gen_core::Quant::Q4 | gen_core::Quant::Q8)),
        )?;
        let fixed_source = dit_w
            .logical_plan()
            .is_some_and(|p| p.has_encoded_weights())
            || dit_w.is_native_w4a8();
        let native_nvfp4 = dit_w.is_native_nvfp4();
        ensure_nvfp4_adapters_supported(native_nvfp4, adapters.specs)?;
        // SW-6135: the native W4A8 tier. Admission is upfront and typed (E5): CUDA sm_80+ only,
        // refused before any projection is built. The floor probe's cuBLASLt handle becomes the
        // trunk's one shared INT8 handle (E8), exactly as the INT8-ConvRot lane does.
        let native_w4a8 = dit_w.is_native_w4a8();
        let mut dit_w = if native_w4a8 {
            ensure_w4a8_adapters_supported(adapters.specs)?;
            // Backstop only: the registered build never arms implicit streaming for a W4A8 file
            // (`native_file_streamable` excludes it, so the sequential heavy phase loads it
            // resident), and an explicit `stream_transformer_blocks` request is refused at request
            // admission (`validate_native_file_transformer_request`) before any conditioning.
            if stream_blocks {
                return Err(CandleError::Unsupported(
                    "Krea W4A8 imports require resident transformer loading".into(),
                ));
            }
            if matches!(quant, Some(gen_core::Quant::Q4 | gen_core::Quant::Q8)) {
                return Err(CandleError::Unsupported(
                    "Krea W4A8 weights cannot be requantized as Q4/Q8".into(),
                ));
            }
            let int8 = ensure_w4a8_floor(device)?;
            dit_w.with_int8_context(int8)
        } else {
            dit_w
        };
        // Backstop only, as for W4A8 above: `native_file_streamable` never arms implicit streaming
        // for a Kitchen NVFP4 file, and explicit streaming is refused at request admission.
        if native_nvfp4 && stream_blocks {
            return Err(CandleError::Unsupported(
                "Krea Kitchen NVFP4 imports require resident transformer loading".into(),
            ));
        }
        if native_nvfp4 && matches!(quant, Some(gen_core::Quant::Q4 | gen_core::Quant::Q8)) {
            return Err(CandleError::Msg(
                "Krea Kitchen NVFP4 weights cannot be requantized as Q4/Q8".into(),
            ));
        }
        #[cfg(test)]
        run_native_dit_load_test_hook(&dit_w, device)?;
        crate::convert::validate_native_transformer(&dit_w, &cfg)?;
        let quant = quant.filter(|_| !fixed_source);
        let diff = crate::adapters::fold_diff_patch(&mut dit_w, adapters.specs)?;
        if stream_blocks && (!adapters.specs.is_empty() || quant.is_some()) {
            return Err(CandleError::Msg(
                "Krea native block streaming requires an adapter-free, non-quantizing load".into(),
            ));
        }
        // Shared before the branch only so the facts below can be read off the SAME reader both
        // paths consumed — the streamed form hands its `Arc` to the transformer and would otherwise
        // move it out of reach.
        let dit_w = Arc::new(dit_w);
        let mut dit = if stream_blocks {
            Krea2Transformer::load_block_streamed(Arc::clone(&dit_w), &cfg)?
        } else {
            Krea2Transformer::load(&dit_w, &cfg)?
        };
        if !adapters.specs.is_empty() {
            adapters.install(&mut dit, &diff.applied_by_spec)?;
        }
        if let Some(quant) = quant.filter(|_| !native_nvfp4 && !native_w4a8) {
            dit.quantize_onto(quant, device)?;
        }

        // Both paths materialize mmap-backed payloads here: eager loads the complete DiT, while the
        // streamed form eagerly loads its front/head tensors before deferring only transformer
        // blocks. Finish those host-to-device reads before `read_unchanged` performs its post-check.
        // Individual streamed block windows use the same guarded synchronization when opened.
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
        )?;

        // The handoff (sc-21484): everything this read materialized, measured, and tied to the
        // verified pin — published after the synchronize so the receipt is not a prediction.
        facts.publish_optional(dit_w.checkpoint_weight_facts()?);

        Ok(dit)
    })
}

/// Sequential imported-file heavy phase: native DiT + VAE + img2img/edit encoder, loaded only after
/// the text encoder was released. The transformer stays file-backed and window-materialized when the
/// source is adapter-free.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_residency_heavy_native(
    root: &Path,
    native_dit: &gen_core::PinnedWeightsFile,
    device: &Device,
    adapters: AdapterLoad<'_>,
    quant: Option<gen_core::Quant>,
    stream_blocks: bool,
    facts: &gen_core::CheckpointFactsSink,
) -> Result<ResidencyHeavy> {
    Ok(ResidencyHeavy {
        heavy: load_heavy_native_with(
            root,
            native_dit,
            device,
            adapters,
            quant,
            stream_blocks,
            facts,
        )?,
        vae_encoder: load_vae_encoder(root, device)?,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_residency_heavy_native_registry(
    root: &Path,
    native_dit: &gen_core::PinnedWeightsFile,
    device: &Device,
    adapters: AdapterLoad<'_>,
    quant: Option<gen_core::Quant>,
    pid: PidLoad<'_>,
    stream_blocks: bool,
    facts: &gen_core::CheckpointFactsSink,
) -> Result<ResidencyHeavy> {
    let mut result = load_residency_heavy_native(
        root,
        native_dit,
        device,
        adapters,
        quant,
        stream_blocks,
        facts,
    )?;
    result.heavy.pid = pid_to_load(pid.spec, pid.enabled)
        .map(|spec| PidEngine::from_spec(spec, PID_BACKBONE, device).map(Arc::new))
        .transpose()?;
    Ok(result)
}

/// The **sequential** twin of [`load_heavy_convrot`] (sc-12089 / epic 10765 Phase 1c): the int8 DiT +
/// VAE **plus** the VAE encoder, loaded only after [`KreaText`] has been dropped so it reuses the
/// encoder's freed pool. The int8-ConvRot sibling of [`load_residency_heavy`]; the difference is only
/// which checkpoint the DiT comes from (the int8 single-file vs `root/transformer`).
pub(crate) fn load_residency_heavy_convrot(
    root: &Path,
    convrot_dit: &Path,
    device: &Device,
    adapters: AdapterLoad<'_>,
) -> Result<ResidencyHeavy> {
    Ok(ResidencyHeavy {
        heavy: load_heavy_convrot(root, convrot_dit, device, adapters)?,
        vae_encoder: load_vae_encoder(root, device)?,
    })
}

/// Enforce the INT8-ConvRot sm_89 compute-capability floor (locked decision 7), **returning the handle
/// the probe had to build** as the trunk's shared [`Int8Context`] (sc-12301 scope 5).
///
/// Reuses the sc-9299 cuBLASLt compute-cap probe (`meets_fp8_floor` ⇔ capability ≥ 8.9). A non-CUDA
/// device is allowed and yields an empty context (the CPU dequant path is test-only). On CUDA below the
/// floor this errors with the marketing contract — and the handle is dropped with the context, since no
/// projection will be built.
///
/// The floor stays **sm_89 and stays here**: `Int8Context::new` deliberately does not gate on it, so the
/// context type is reusable by any int8 caller, and reusing NVFP4's sm_120 `Nvfp4Context` would wrongly
/// deny int8 on sm_89..sm_120 cards.
#[cfg(feature = "cuda")]
pub(crate) fn ensure_int8_floor(device: &Device) -> Result<Int8Context> {
    let ctx = Int8Context::new(device)
        .map_err(|e| CandleError::Msg(format!("krea convrot: cublasLt probe: {e}")))?;
    if device.is_cuda() {
        let lt = ctx.handle_for(device)?;
        if !lt
            .meets_fp8_floor()
            .map_err(|e| CandleError::Msg(format!("krea convrot: compute-cap probe: {e}")))?
        {
            let cap = lt.compute_cap().unwrap_or((0, 0));
            return Err(CandleError::Msg(format!(
                "krea INT8-ConvRot requires compute capability >= 8.9 (RTX 40-series+); this device is \
                 sm_{}{} — the ConvRot variant is not offered on older cards",
                cap.0, cap.1
            )));
        }
    }
    Ok(ctx)
}

/// Non-CUDA build: the int8 floor is vacuous (the CPU dequant-dense fallback is test-only), and the
/// shared context is empty — there is no handle to share.
#[cfg(not(feature = "cuda"))]
pub(crate) fn ensure_int8_floor(_device: &Device) -> Result<Int8Context> {
    Ok(Int8Context::none())
}

/// Render the **Turbo** (CFG-free, few-step rectified-flow Euler) text-to-image path for `req`.
pub fn render(
    comps: &Components,
    req: &GenerationRequest,
    device: &Device,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    validate_render_nag(req, crate::descriptor)?;
    render_turbo(comps, None, req, device, None, on_progress)
}

pub(crate) fn render_turbo(
    comps: &Components,
    reference: Option<TurboReference<'_>>,
    req: &GenerationRequest,
    device: &Device,
    run: Option<&gen_core::RenderRun<'_, '_>>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    let context =
        gen_core::with_prompt_encoding(on_progress, || encode_turbo_context(&comps.text, req))?;
    render_turbo_from_context(
        &comps.heavy,
        &context,
        reference,
        req,
        device,
        run,
        on_progress,
    )
}

pub(crate) struct TurboReference<'a> {
    pub encoder: &'a QwenVaeEncoder,
    pub image: &'a Image,
    pub strength: Option<f32>,
}

/// Render ordinary Krea 2 Turbo with three physically disjoint accelerator-residency phases:
/// text encode → DiT denoise → VAE decode. This path is selected only for a sequentially loaded,
/// reference-free Turbo request carrying [`gen_core::GenerationMemory`].
///
/// The context and final latents intentionally survive their producing phase; model weights do not.
/// A device synchronization precedes each model drop so asynchronous CUDA work cannot keep the prior
/// phase alive while the next allocates. The resident/default path never calls this function.
/// Three-stage renderer for snapshot and imported-file sources. All phases remain identical; only the
/// DiT opener is selected from the optional registry primary `WeightsSource::File` instead of
/// `root/transformer`.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn render_three_stage_with_native(
    root: &Path,
    text_encoder_source: &gen_core::ValidatedEncoderSource,
    native_dit: Option<&gen_core::PinnedWeightsFile>,
    device: &Device,
    adapters: &[AdapterSpec],
    quantization: NativeFileQuantization,
    req: &GenerationRequest,
    run: &gen_core::RenderRun<'_, '_>,
    on_progress: &mut dyn FnMut(Progress),
    facts: &gen_core::CheckpointFactsSink,
) -> Result<Vec<Image>> {
    render_three_stage_with_native_route(
        crate::KREA_2_TURBO_ID,
        false,
        root,
        text_encoder_source,
        native_dit,
        device,
        adapters,
        quantization,
        req,
        run,
        on_progress,
        facts,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_three_stage_with_native_route(
    provider_id: &str,
    raw: bool,
    root: &Path,
    text_encoder_source: &gen_core::ValidatedEncoderSource,
    native_dit: Option<&gen_core::PinnedWeightsFile>,
    device: &Device,
    adapters: &[AdapterSpec],
    quantization: NativeFileQuantization,
    req: &GenerationRequest,
    run: &gen_core::RenderRun<'_, '_>,
    on_progress: &mut dyn FnMut(Progress),
    facts: &gen_core::CheckpointFactsSink,
) -> Result<Vec<Image>> {
    let memory = req.memory.unwrap_or_default();
    candle_gen::execution::policy("krea/pipeline/memory", format!("{memory:?}").into());
    candle_gen::check_cancel(&req.cancel)?;
    run.begin_conditioning()?;

    enter_loading_boundary(
        req,
        memory,
        gen_core::LoadPhase::TextEncoder,
        gen_core::MemoryPhase::Conditioning,
        on_progress,
    )?;
    let text = if native_dit.is_some() {
        match quantization.text_encoder {
            Some(quant) => load_text_quantized_for_request(
                root,
                text_encoder_source,
                device,
                &req.cancel,
                quant,
            )?,
            None => load_text_cancelable(root, text_encoder_source, device, Some(&req.cancel))?,
        }
    } else {
        load_text_cancelable(root, text_encoder_source, device, Some(&req.cancel))?
    };
    let context = candle_gen::gen_core::with_prompt_encoding(on_progress, || {
        if raw {
            match encode_residency(&text, true, req)? {
                ResidencyContext::Raw {
                    context, negative, ..
                } => Ok(TurboContext {
                    positive: context,
                    negative,
                }),
                ResidencyContext::Turbo(ctx) => Ok(ctx),
            }
        } else {
            encode_turbo_context(&text, req)
        }
    })?;
    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
        &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
    )?;
    drop(text);
    run.end_conditioning()?;

    candle_gen::check_cancel(&req.cancel)?;
    run.begin_rendering()?;
    run.begin_denoise_phase(0)?;
    enter_loading_boundary(
        req,
        memory,
        gen_core::LoadPhase::Renderer,
        gen_core::MemoryPhase::Denoise,
        on_progress,
    )?;
    let dit = match native_dit {
        Some(native_dit) => {
            candle_gen::check_cancel(&req.cancel)?;
            let dit = load_native_dit(
                root,
                native_dit,
                device,
                AdapterLoad::ordinary(adapters),
                quantization.transformer,
                memory.stream_transformer_blocks,
                facts,
            )?;
            candle_gen::check_cancel(&req.cancel)?;
            dit
        }
        None => load_dit_cancelable(
            root,
            device,
            AdapterLoad::ordinary(adapters),
            memory.stream_transformer_blocks,
            Some(&req.cancel),
        )?,
    };
    let plan = run.plan();
    let sigmas = plan.denoise_sigmas();
    let attention_budget = if memory.chunk_attention {
        memory
            .attention_chunk_size
            .map(|value| value as usize)
            .unwrap_or(CONSTRAINED_ATTN_SCORES_BUDGET)
    } else {
        candle_gen::ATTN_SCORES_BUDGET
    };
    candle_gen::execution::policy(
        "krea/pipeline/attention_budget",
        format!("{attention_budget:?}").into(),
    );
    // SC-15510's rule: `None` means "the provider's own historical constant", so an untouched request
    // is byte-for-byte unaffected. A value only ever arrives here after the request scope re-validated
    // it against the published candidates, which for this realization is `[1]` alone — see
    // `DEFAULT_TRANSFORMER_WINDOW` for the measurement that says a wider window is strictly worse on
    // Candle. Reading it anyway rather than hardcoding 1: the selected value must be the executed one,
    // or the calibration evidence describes a run that never happened.
    let transformer_window = memory
        .transformer_window_size
        .map(|w| w as usize)
        .unwrap_or(crate::transformer::DEFAULT_TRANSFORMER_WINDOW);
    candle_gen::execution::policy(
        "krea/pipeline/transformer_window",
        format!("{transformer_window:?}").into(),
    );
    let pag = resolve_pag_for_id(provider_id, req)?;
    let low_res = LowResPhase::of(Some(plan));
    let prepare_nag = |size| -> Result<Option<PreparedConditioning>> {
        req.active_nag()
            .map(|_| Ok(TurboPhaseConditioning::prepare(&dit, &context, req, size)?.positive))
            .transpose()
    };
    let nag_prepared = prepare_nag((req.width, req.height))?;
    let low_nag_prepared = low_res
        .map(|low_res| prepare_nag(low_res.size))
        .transpose()?
        .flatten();
    let total_steps = plan.executed_steps();
    let sampler = Some(plan.sampler());
    let canonical_solver = gen_core::sampling::canonical_solver_or_euler(sampler);
    let phased = plan.chained_denoise_passes().is_some() || low_res.is_some();
    let spans = plan.denoise_spans();
    let mut image_idx = 0usize;
    let latents = candle_gen::for_each_image_seed(plan.base_seed(), plan.image_count(), |seed| {
        let current_image = image_idx;
        image_idx += 1;
        let first_phase_active = if phased {
            if current_image > 0 {
                run.reset_image_denoise_phases();
                false
            } else {
                true
            }
        } else {
            false
        };
        let (width, height) = low_res.map_or((req.width, req.height), |low_res| low_res.size);
        let noise = init_noise(height, width, seed, device)?;
        let preview = crate::preview::hook(&req.preview);
        let mut eval_idx = 0usize;
        candle_gen::run_flow_sampler_spans(
            sampler,
            TimestepConvention::Sigma,
            sigmas,
            &spans,
            phased.then_some(run),
            first_phase_active,
            noise,
            seed,
            &req.cancel,
            on_progress,
            Some(&preview),
            |x, timestep| -> Result<Tensor> {
                let t = Tensor::from_vec(vec![timestep], (1,), device)?;
                let in_low_phase = low_res.map_or(Ok(false), |low_res| low_res.contains(x))?;
                let pag_step = PagStep::for_phase_eval(
                    pag.as_ref(),
                    &mut eval_idx,
                    canonical_solver,
                    total_steps,
                    low_res.filter(|_| in_low_phase),
                );
                let nag_prepared = if in_low_phase {
                    &low_nag_prepared
                } else {
                    &nag_prepared
                };
                if let Some(prepared) = nag_prepared {
                    let velocity = dit.forward_prepared_with_memory(
                        x,
                        &t,
                        prepared,
                        attention_budget,
                        transformer_window,
                        &req.cancel,
                    )?;
                    return Ok(velocity.to_dtype(DType::F32)?);
                }
                let cond = dit.forward_with_memory(
                    x,
                    &t,
                    &context.positive,
                    attention_budget,
                    transformer_window,
                    &req.cancel,
                )?;
                let v_base = if let Some(negative) = &context.negative {
                    let negative = dit.forward_with_memory(
                        x,
                        &t,
                        negative,
                        attention_budget,
                        transformer_window,
                        &req.cancel,
                    )?;
                    krea_cfg_combine(&cond, &negative, plan.guidance())?
                } else {
                    cond.clone()
                };
                let v = match pag_step {
                    Some(pag_step) => {
                        let perturbed = dit.forward_with_memory_and_pag(
                            x,
                            &t,
                            &context.positive,
                            pag_step.layers,
                            attention_budget,
                            transformer_window,
                            &req.cancel,
                        )?;
                        krea_pag_combine(&v_base, &cond, &perturbed, pag_step.scale)?
                    }
                    None => v_base,
                };
                Ok(v.to_dtype(DType::F32)?)
            },
        )
    })?;
    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
        &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
    )?;
    drop(dit);
    drop(context);
    if !phased {
        run.end_denoise_phase(0)?;
    }
    run.finish_image_denoise_phases()?;

    candle_gen::check_cancel(&req.cancel)?;
    let images = run.decode_phase(|| {
        let vae = open_decode_component(req, memory, on_progress, || load_vae(root, device))?;
        let images = latents
            .iter()
            .enumerate()
            .map(|(output_index, latent)| {
                candle_gen::execution::output_index(output_index);
                candle_gen::check_cancel(&req.cancel)?;
                enter_decode_boundary(req, memory, on_progress)?;
                let tile = memory.tile_vae_decode.then_some((
                    memory.decode_tile_edge.unwrap_or(512),
                    memory.decode_overlap.unwrap_or(128),
                ));
                let decoded = decode_via_seam(&vae, None, latent, tile, Some(&req.cancel))?
                    .to_dtype(DType::F32)?;
                to_image(&decoded)
            })
            .collect::<Result<Vec<_>>>()?;
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
        )?;
        drop(vae);
        Ok::<_, CandleError>(images)
    })?;
    run.finish_rendering();
    Ok(images)
}

fn enter_decode_boundary(
    req: &GenerationRequest,
    memory: gen_core::GenerationMemory,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<()> {
    on_progress(Progress::Decoding);
    // The callback is the public decode boundary used by callers to request cancellation. Observe a
    // flag raised there before starting the expensive, otherwise non-interruptible VAE decode.
    candle_gen::check_cancel(&req.cancel)?;
    maybe_inject_calibration_error(memory, gen_core::MemoryPhase::Decode)
}

fn open_decode_component<T>(
    req: &GenerationRequest,
    memory: gen_core::GenerationMemory,
    on_progress: &mut dyn FnMut(Progress),
    open: impl FnOnce() -> Result<T>,
) -> Result<T> {
    // `Renderer` remains the stable public load-phase name for heavy components. The memory phase is
    // nevertheless Decode: cancellation and calibration faults at this loading callback must fire
    // before the VAE maps or materializes any weights.
    enter_loading_boundary(
        req,
        memory,
        gen_core::LoadPhase::Renderer,
        gen_core::MemoryPhase::Decode,
        on_progress,
    )?;
    open()
}

fn enter_loading_boundary(
    req: &GenerationRequest,
    memory: gen_core::GenerationMemory,
    load_phase: gen_core::LoadPhase,
    memory_phase: gen_core::MemoryPhase,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<()> {
    on_progress(Progress::Loading(load_phase));
    // Loading is a public phase boundary too. A cancellation raised by its callback must stop before
    // opening or materializing the next multi-GB component.
    candle_gen::check_cancel(&req.cancel)?;
    maybe_inject_calibration_error(memory, memory_phase)
}

fn maybe_inject_calibration_error(
    memory: gen_core::GenerationMemory,
    phase: gen_core::MemoryPhase,
) -> Result<()> {
    if memory.calibration_error_phase == Some(phase) {
        Err(CandleError::Msg(format!(
            "krea_2_turbo: injected memory-strategy calibration error at {phase:?}"
        )))
    } else {
        Ok(())
    }
}

/// SPIKE (sc-8596, HELD) — the ComfyUI-Conditioning-Rebalance trick ported to candle: reweight the 12
/// stacked Qwen3-VL select-layer taps by a per-layer scalar **before** the DiT's `TextFusionTransformer`
/// aggregates them (layerwise-attn → `projector` num_layers→1 → refiner). This is an "IP-Adapter-LIKE"
/// steering knob on the *text-only* weights — no new model weights. `weights.len()` must equal the layer
/// axis (`context.dim(2)` = 12); all-ones is a byte-exact no-op. Krea/Qwen-Image-family specific (depends
/// on the multi-tap structure); it does NOT generalize to CLIP/T5 encoders. See [`apply_tap_weights`].
pub fn render_tap_reweight(
    comps: &Components,
    req: &GenerationRequest,
    device: &Device,
    weights: &[f32],
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    validate_render_nag(req, crate::descriptor)?;
    let (_base_context, context) = candle_gen::gen_core::with_prompt_encoding(
        on_progress,
        || -> std::result::Result<_, candle_gen::CandleError> {
            let mut context = encode_turbo_context(&comps.text, req)?;
            let base_context = context.positive.clone();
            context.positive = apply_tap_weights(&base_context, weights)?;
            Ok((base_context, context))
        },
    )?;
    render_turbo_from_context(&comps.heavy, &context, None, req, device, None, on_progress)
}

/// SPIKE (sc-8596) — scale each of the stacked select-layer taps of a Krea text context
/// `[b, n_tok, num_layers, hidden]` by `weights[i]` along the layer axis (axis 2). A `[1,1,num_layers,1]`
/// broadcast multiply; all-ones reproduces the input bit-for-bit. Errors if `weights.len()` ≠ the layer
/// axis so a mis-sized sweep vector fails loudly rather than silently truncating.
pub fn apply_tap_weights(context: &Tensor, weights: &[f32]) -> Result<Tensor> {
    let n = context.dim(2)?;
    if weights.len() != n {
        return Err(CandleError::Msg(format!(
            "krea tap reweight: {} weights but the context has {n} select layers",
            weights.len()
        )));
    }
    let w = Tensor::from_vec(weights.to_vec(), (1, 1, n, 1), context.device())?
        .to_dtype(context.dtype())?;
    Ok(context.broadcast_mul(&w)?)
}

/// The GPU-validated-safe range for [`GenerationRequest::text_style_gain`] — the sc-8596 A/B swept
/// `[0.25, 1.75]` and every point stayed coherent. The engine clamps to this rather than trusting a
/// caller/UI to bound it.
const TEXT_STYLE_GAIN_RANGE: (f32, f32) = (0.25, 1.75);

/// Map the single "text style" gain scalar `g` to the per-layer tap ramp `w[i] = g + (2−2g)·i/(n−1)`
/// (sc-11878, the shipped control over the sc-8596 spike mechanism). `g` is clamped to
/// [`TEXT_STYLE_GAIN_RANGE`]. `g = 1` yields all-ones (a no-op); `g > 1` emphasizes the early
/// (low-level) taps (`w[0] = g`, tapering to `w[n−1] = 2−g`), `g < 1` biases the late (semantic) taps.
/// At `g = 1.75` this reproduces the spike's `early_ramp` (1.75→0.25). `n = 1` degenerates to `[g]`.
fn tap_gain_weights(gain: f32, n: usize) -> Vec<f32> {
    let g = gain.clamp(TEXT_STYLE_GAIN_RANGE.0, TEXT_STYLE_GAIN_RANGE.1);
    if n <= 1 {
        return vec![g; n];
    }
    (0..n)
        .map(|i| g + (2.0 - 2.0 * g) * (i as f32) / ((n - 1) as f32))
        .collect()
}

/// Apply the optional "text style" tap-reweight `gain` to a freshly-encoded positive context
/// (sc-11878; extended to control/edit in sc-12009). `None` — or a gain within 1e-4 of 1.0 — returns
/// the context untouched (the no-op fast path), so plain requests pay nothing. Takes the raw
/// `Option<f32>` (not a `GenerationRequest`) so the bespoke pose-control request can share it. Krea-
/// only: reached only from the candle-gen-krea render paths.
pub(crate) fn effective_style_gain(gain: Option<f32>) -> f32 {
    let effective = gain.filter(|g| (*g - 1.0).abs() > 1e-4).unwrap_or(1.0);
    candle_gen::execution::f32_policy("krea/text_style_gain", effective)
}

pub(crate) fn maybe_apply_style_gain(context: Tensor, gain: Option<f32>) -> Result<Tensor> {
    let gain = effective_style_gain(gain);
    if gain == 1.0 {
        return Ok(context);
    }
    let n = context.dim(2)?;
    apply_tap_weights(&context, &tap_gain_weights(gain, n))
}

/// Encode the positive prompt to the DiT context and apply the optional text-style gain — the single
/// seam every txt2img / img2img entry point shares (sc-11878). The negative (CFG-uncond) context is
/// encoded without the gain, so the knob steers only the conditional prediction (matching the spike).
fn encode_prompt_context(text: &KreaText, req: &GenerationRequest) -> Result<Tensor> {
    let context = text
        .te
        .forward(&text.tok.encode_prompt(&req.prompt, MAX_TEXT_TOKENS)?)?;
    maybe_apply_style_gain(
        context,
        req.extensions
            .krea
            .as_ref()
            .and_then(|ext| ext.text_style_gain),
    )
}

/// Encode the **unconditional** (CFG negative) context for the Raw/Edit full-CFG paths — the plain
/// encode with NO style gain, so the knob steers only the conditional prediction (sc-11878). An absent /
/// empty negative prompt is the reference's `""`. Split out alongside [`encode_prompt_context`] so both
/// the resident and `Sequential` Raw paths encode both branches from the SAME text phase before it is
/// dropped (sc-12089).
fn encode_negative_context(text: &KreaText, negative: &str) -> Result<Tensor> {
    Ok(text
        .te
        .forward(&text.tok.encode_prompt(negative, MAX_TEXT_TOKENS)?)?)
}

/// The text and heavy residency closures open Conditioning before loading/preparing their inputs.
/// This common completion fence makes the prepared tensors usable after the scope closes.
fn complete_turbo_conditioning<T>(
    run: Option<&gen_core::RenderRun<'_, '_>>,
    device: &Device,
    prepare: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let prepared = prepare();
    if let Some(run) = run {
        let prepared = candle_gen::synchronize_result(device, prepared)?;
        run.end_conditioning()?;
        Ok(prepared)
    } else {
        prepared
    }
}

/// Text conditioning bound to one denoise geometry: the positive prep (carrying NAG's negative
/// caption when active) plus the separate CFG negative prep.
struct TurboPhaseConditioning {
    positive: PreparedConditioning,
    negative: Option<PreparedConditioning>,
}

impl TurboPhaseConditioning {
    fn prepare(
        dit: &Krea2Transformer,
        context: &TurboContext,
        req: &GenerationRequest,
        (width, height): (u32, u32),
    ) -> Result<Self> {
        let positive = dit.prepare_conditioning(&context.positive, width, height)?;
        let negative = context
            .negative
            .as_ref()
            .map(|negative| dit.prepare_conditioning(negative, width, height))
            .transpose()?;
        let (positive, negative) = positive.bind_negative(negative, req.active_nag())?;
        Ok(Self { positive, negative })
    }
}

/// The low-resolution phase of an active `low_res_start` plan.
#[derive(Clone, Copy)]
struct LowResPhase {
    size: (u32, u32),
    boundary_step: usize,
}

impl LowResPhase {
    fn of(plan: Option<&gen_core::RenderPlan>) -> Option<Self> {
        plan.and_then(gen_core::RenderPlan::low_res_start)
            .map(|low_res| Self {
                size: (low_res.low_width, low_res.low_height),
                boundary_step: low_res.k,
            })
    }

    /// Whether `latent` (`[B, C, H/8, W/8]`) is still at the low-resolution geometry.
    fn contains(self, latent: &Tensor) -> Result<bool> {
        let (_, _, h, w) = latent.dims4()?;
        Ok((w as u32 * 8, h as u32 * 8) == self.size)
    }
}

/// The shared resident/staged Turbo trajectory. Reference and noise starts use the same
/// conditioning, velocity predictions and decode paths.
fn render_turbo_from_context(
    comps: &KreaHeavy,
    context: &TurboContext,
    reference: Option<TurboReference<'_>>,
    req: &GenerationRequest,
    device: &Device,
    run: Option<&gen_core::RenderRun<'_, '_>>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    candle_gen::check_cancel(&req.cancel)?;
    let plan = run.map(gen_core::RenderRun::plan);
    let base_seed = plan.map_or_else(
        || req.seed.unwrap_or_else(gen_core::default_seed),
        gen_core::RenderPlan::base_seed,
    );
    let unplanned;
    let (sigmas, sampler, guidance) = if let Some(plan) = plan {
        (plan.denoise_sigmas(), Some(plan.sampler()), plan.guidance())
    } else {
        unplanned = turbo_schedule_window(req, reference.as_ref().map(|source| source.strength))?;
        (
            unplanned.as_slice(),
            req.sampler.as_deref(),
            req.guidance.unwrap_or(0.0),
        )
    };
    let low_res = LowResPhase::of(plan);
    let (full, low, clean, pid_decoder) = complete_turbo_conditioning(run, device, || {
        let full =
            TurboPhaseConditioning::prepare(&comps.dit, context, req, (req.width, req.height))?;
        let low = low_res
            .map(|low_res| TurboPhaseConditioning::prepare(&comps.dit, context, req, low_res.size))
            .transpose()?;

        let clean = reference
            .map(|source| {
                let pixels = preprocess_img2img_init(source.image, req.width, req.height, device)?;
                let clean = source.encoder.encode(&pixels)?;
                candle_gen::execution::component_runtime(
                    "krea/vae_encoder",
                    clean.device(),
                    clean.dtype(),
                );
                Ok::<_, CandleError>(clean.to_dtype(DType::F32)?)
            })
            .transpose()?;

        // Resolve the decode seam once for the whole batch (epic 7840 / sc-7853): a per-generation PiD
        // decoder bound to this prompt when `req.use_pid` is set (errors if requested but not loaded), else
        // `None` → the native QwenVae decode. Shared across `count` images (same prompt).
        let pid_decoder = candle_gen_pid::resolve_pid_decoder(
            comps.pid.as_deref(),
            req,
            base_seed,
            crate::KREA_2_TURBO_ID,
        )?;
        Ok((full, low, clean, pid_decoder))
    })?;
    let pag = resolve_pag_for_id(crate::KREA_2_TURBO_ID, req)?;
    let total_steps = sigmas.len().saturating_sub(1);
    let canonical_solver = gen_core::sampling::canonical_solver_or_euler(sampler);

    let chained_active = run.is_some_and(|r| r.plan().chained_denoise_passes().is_some());
    // Both recipes split the trajectory into denoise phases the shared driver has to own.
    let phased = chained_active || low_res.is_some();
    let init = |seed| {
        let (width, height) = low_res.map_or((req.width, req.height), |low_res| low_res.size);
        let noise = init_noise(height, width, seed, device)?;
        if let Some(clean) = &clean {
            let init_sigma = if chained_active {
                let flow_ms = gen_core::sampling::FlowModelSampling::new(TimestepConvention::Sigma);
                run.expect("chained_active implies Some(run)")
                    .effective_chained_start_sigma(&flow_ms, sigmas)
                    .map_err(CandleError::from)?
            } else {
                sigmas[0]
            };
            add_noise_by_interpolation(clean, &noise, init_sigma)
        } else {
            Ok(noise)
        }
    };
    let spans = run.map_or_else(
        || std::iter::once(0..total_steps).collect(),
        |r| r.plan().denoise_spans(),
    );
    let denoise = |seed, initial, progress: &mut dyn FnMut(Progress)| {
        // A single terminal sigma still encodes, blends at zero and decodes the reference.
        if total_steps == 0 {
            return Ok(initial);
        }
        let preview = crate::preview::hook(&req.preview);
        let mut eval_idx = 0usize;
        candle_gen::run_flow_sampler_spans(
            sampler,
            TimestepConvention::Sigma,
            sigmas,
            &spans,
            phased.then_some(run).flatten(),
            false,
            initial,
            seed,
            &req.cancel,
            progress,
            Some(&preview),
            |x, timestep| -> Result<Tensor> {
                let t = Tensor::from_vec(vec![timestep], (1,), device)?;
                let in_low_phase = low_res.map_or(Ok(false), |low_res| low_res.contains(x))?;
                let conditioning = match &low {
                    Some(low) if in_low_phase => low,
                    _ => &full,
                };
                let pag_step = PagStep::for_phase_eval(
                    pag.as_ref(),
                    &mut eval_idx,
                    canonical_solver,
                    total_steps,
                    low_res.filter(|_| in_low_phase),
                );
                let cond = comps.dit.forward_prepared_with_memory(
                    x,
                    &t,
                    &conditioning.positive,
                    candle_gen::ATTN_SCORES_BUDGET,
                    crate::transformer::DEFAULT_TRANSFORMER_WINDOW,
                    &req.cancel,
                )?;
                let v_base = if let Some(negative) = &conditioning.negative {
                    let negative = comps.dit.forward_prepared_with_memory(
                        x,
                        &t,
                        negative,
                        candle_gen::ATTN_SCORES_BUDGET,
                        crate::transformer::DEFAULT_TRANSFORMER_WINDOW,
                        &req.cancel,
                    )?;
                    krea_cfg_combine(&cond, &negative, guidance)?
                } else {
                    cond.clone()
                };
                let v = match pag_step {
                    Some(pag_step) => {
                        let perturbed = comps.dit.forward_prepared_with_memory_and_pag(
                            x,
                            &t,
                            &conditioning.positive,
                            pag_step.layers,
                            candle_gen::ATTN_SCORES_BUDGET,
                            crate::transformer::DEFAULT_TRANSFORMER_WINDOW,
                            &req.cancel,
                        )?;
                        krea_pag_combine(&v_base, &cond, &perturbed, pag_step.scale)?
                    }
                    None => v_base,
                };

                Ok(v.to_dtype(DType::F32)?)
            },
        )
    };
    let decode = |lat: Tensor, progress: &mut dyn FnMut(Progress)| {
        progress(Progress::Decoding);
        // PiD (super-resolving) decode when the toggle resolved one; else the native VAE. Both consume
        // the same normalized `[1,16,H/8,W/8]` latent (a zero-transform seam); PiD returns a larger
        // `[1,3,4H,4W]` tensor and `to_image` reads the size from it.
        let decoded = decode_via_seam(
            comps.vae.as_ref(),
            pid_decoder.as_ref().map(|pid| pid as &dyn LatentDecoder),
            &lat,
            None,
            Some(&req.cancel),
        )?;
        to_image(&decoded)
    };
    if let Some(run) = run {
        if total_steps > 0 && phased {
            run.images_with_denoise_phases(
                on_progress,
                |seed| {
                    // The shared low-res driver records this draw itself.
                    if chained_active || low_res.is_none() {
                        candle_gen::execution::draw(
                            "image_initial_noise",
                            seed,
                            seed.wrapping_sub(base_seed) as usize,
                        );
                    }
                    init(seed)
                },
                |seed, initial, progress| {
                    candle_gen::synchronize_result(device, denoise(seed, initial, progress))
                },
                |_, lat, progress| candle_gen::synchronize_result(device, decode(lat, progress)),
            )
        } else {
            run.images(
                on_progress,
                |seed| {
                    candle_gen::execution::draw(
                        "image_initial_noise",
                        seed,
                        seed.wrapping_sub(base_seed) as usize,
                    );
                    init(seed)
                },
                |seed, initial, progress| {
                    candle_gen::synchronize_result(device, denoise(seed, initial, progress))
                },
                |_, lat, progress| candle_gen::synchronize_result(device, decode(lat, progress)),
            )
        }
    } else {
        candle_gen::for_each_image_seed(base_seed, req.count, |seed| {
            let latent = denoise(seed, init(seed)?, on_progress)?;
            decode(latent, on_progress)
        })
    }
}

/// Render the **Turbo img2img** (reference-guided latent-init) path (sc-10134, epic 8588) — the CFG-free
/// sibling of [`render`] seeded from a VAE-encoded reference instead of pure noise. The candle/CUDA twin
/// of mlx-gen-krea's `generate_turbo_img2img` (mlx A1, sc-8590). The mechanism (the fork's `LatentCreator`
/// img2img leaves, ported byte-for-byte from `mlx_gen::img2img`):
/// 1. LANCZOS-resize the reference to the target resolution (`preprocess_img2img_init`), VAE-encode it
///    to the normalized `[1,16,H/8,W/8]` **clean** latent — the same space as the init noise.
/// 2. `start = init_time_step(steps, strength)` = `max(1, floor(steps·strength))` (reference fidelity:
///    higher strength → later start → closer to the reference — the fork's convention, NOT SDXL's).
/// 3. Blend `x_start = (1−σ_start)·clean + σ_start·noise` at `σ_start = sigmas[start]`
///    (`add_noise_by_interpolation`).
/// 4. Run the CFG-free rectified-flow Euler loop over `sigmas[start..]` from `x_start` (one DiT
///    forward/step, exactly as [`render`]).
///
/// The condition encode, schedule, and PiD/native decode seam are identical to [`render`] — img2img
/// changes only the initial latent and the schedule start. `strength == 1.0` (start == steps) leaves a
/// single trailing `σ = 0.0`, i.e. the clean reference decoded verbatim (full fidelity, no denoise), the
/// SDXL-edit "empty schedule is a no-op" behaviour.
#[allow(clippy::too_many_arguments)]
pub fn render_img2img(
    comps: &Components,
    vae_encoder: &QwenVaeEncoder,
    req: &GenerationRequest,
    reference: &Image,
    strength: Option<f32>,
    device: &Device,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    validate_render_nag(req, crate::descriptor)?;
    render_turbo(
        comps,
        Some(TurboReference {
            encoder: vae_encoder,
            image: reference,
            strength,
        }),
        req,
        device,
        None,
        on_progress,
    )
}

/// Render the **Raw** (undistilled, full classifier-free-guidance) rectified-flow text-to-image path
/// for `req` (`krea_2_raw`, epic 9992 / sc-9994) — the CFG sibling of [`render`]. Two DiT forwards per
/// step, the conditional (positive prompt) and the unconditional (the user negative prompt, or `""`
/// when none), combined by the **reference** `sampling.py:129` formula via `krea_cfg_combine`
/// (`v = cond + guidance·(cond − uncond)`, NOT the textbook `uncond + g·Δ`: Krea's guidance is offset by
/// one). `guidance ≤ 0` short-circuits to a single conditional forward (the uncond context is never
/// encoded), matching the reference `cfg = guidance > 0`. Unlike Turbo's fixed `mu = 1.15`, the schedule
/// is resolution-**dynamic** ([`base_schedule`]). Everything else — the Qwen3-VL condition encode, the
/// PiD/native decode seam, and the per-seed batch loop — is identical to [`render`].
pub fn render_base(
    comps: &Components,
    req: &GenerationRequest,
    device: &Device,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    render_base_with_run(comps, req, device, None, on_progress)
}

pub(crate) fn render_base_with_run(
    comps: &Components,
    req: &GenerationRequest,
    device: &Device,
    run: Option<&gen_core::RenderRun<'_, '_>>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    validate_render_nag(req, crate::raw_descriptor)?;
    let guidance = req.guidance.unwrap_or(RAW_GUIDANCE);
    candle_gen::execution::policy("krea/pipeline/guidance", format!("{guidance:?}").into());
    let (context, neg_context) = candle_gen::gen_core::with_prompt_encoding(
        on_progress,
        || -> std::result::Result<_, candle_gen::CandleError> {
            let (context, neg_context) = encode_base_contexts(&comps.text, req, guidance)?;
            Ok((context, neg_context))
        },
    )?;
    render_base_from_contexts(
        &comps.heavy,
        req,
        device,
        &context,
        neg_context.as_ref(),
        guidance,
        run,
        on_progress,
    )
}

/// Public render helpers can be called directly with preloaded components, outside the
/// generator's request validator. Check their declared provider before any prompt encoding.
fn validate_render_nag(
    req: &GenerationRequest,
    descriptor: fn() -> gen_core::ModelDescriptor,
) -> Result<()> {
    if req.features.nag.is_some() {
        descriptor()
            .capabilities
            .resolve_nag(req)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
    }
    Ok(())
}

fn encode_base_contexts(
    text: &KreaText,
    req: &GenerationRequest,
    guidance: f32,
) -> Result<(Tensor, Option<Tensor>)> {
    // Positive (conditional) condition encoding (seed-independent): the 12 selected Qwen3-VL hidden
    // layers → the DiT's text_fusion context [1, n_tok, 12, 2560].
    let negative = req.negative_conditioning_prompt(krea_uses_cfg(guidance));
    let context = encode_prompt_context(text, req)?;
    let neg_context = negative
        .map(|prompt| encode_negative_context(text, prompt))
        .transpose()?;

    Ok((context, neg_context))
}

/// The Raw seed-loop + dynamic schedule + two-forward CFG denoise + decode tail (sc-12089): everything
/// downstream of the encoded contexts, shared by both residency modes.
///
/// Takes [`KreaHeavy`] rather than [`Components`] — like [`render_turbo_from_context`], this body cannot
/// observe whether the text phase is still resident, so both residency paths produce byte-identical
/// output.
#[allow(clippy::too_many_arguments)]
fn render_base_from_contexts(
    comps: &KreaHeavy,
    req: &GenerationRequest,
    device: &Device,
    context: &Tensor,
    neg_context: Option<&Tensor>,
    guidance: f32,
    run: Option<&gen_core::RenderRun<'_, '_>>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    candle_gen::check_cancel(&req.cancel)?;
    let steps = req.steps.map(|s| s as usize).unwrap_or(RAW_STEPS);
    let base_seed = run.map_or_else(
        || req.seed.unwrap_or_else(gen_core::default_seed),
        |r| r.plan().base_seed(),
    );
    let prepared = comps
        .dit
        .prepare_conditioning(context, req.width, req.height)?;
    let prepared_neg = neg_context
        .map(|context| {
            comps
                .dit
                .prepare_conditioning(context, req.width, req.height)
        })
        .transpose()?;
    let (prepared, prepared_neg) = prepared.bind_negative(prepared_neg, req.active_nag())?;
    if let Some(run) = run {
        run.end_conditioning()?;
        run.begin_rendering()?;
    }

    // Resolution-dynamic Raw sigma schedule (mu from the image-token count); a curated scheduler
    // reshapes over the same dynamic mu. Raw sigma → DiT timestep, raw velocity → Euler
    // `x + v·(σ_{i+1} − σ_i)`.
    let sigmas = base_schedule(steps, req.width, req.height, req.scheduler.as_deref());
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        dynamic_mu((req.width / 16 * (req.height / 16)) as f64) as f32,
        steps,
        &sigmas,
    )
    .map_err(|error| CandleError::Msg(error.to_string()))?;

    // Resolve the decode seam once for the whole batch (epic 7840 / sc-7853): a per-generation PiD
    // decoder bound to this prompt when `req.use_pid` is set (errors if requested but not loaded), else
    // `None` → the native QwenVae decode.
    let pid_decoder = candle_gen_pid::resolve_pid_decoder(
        comps.pid.as_deref(),
        req,
        base_seed,
        crate::KREA_2_RAW_ID,
    )?;
    let pag = resolve_pag_for_id(crate::KREA_2_RAW_ID, req)?;
    let total_steps = sigmas.len().saturating_sub(1);
    let canonical_solver = gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());

    let spans = run.map_or_else(
        || std::iter::once(0..total_steps).collect(),
        |r| r.plan().denoise_spans(),
    );
    let images = candle_gen::for_each_image_seed(base_seed, req.count, |seed| {
        if let Some(run) = run {
            run.reset_image_denoise_phases();
        }
        let noise = init_noise(req.height, req.width, seed, device)?;
        // The hook sees the running latent `x`, never the CFG pair: both forwards happen inside this
        // closure and only the combined velocity leaves it, so no unconditional half can be projected.
        let preview = crate::preview::hook(&req.preview);
        let mut eval_idx = 0usize;
        let lat = candle_gen::run_flow_sampler_spans(
            req.sampler.as_deref(),
            TimestepConvention::Sigma,
            &sigmas,
            &spans,
            run,
            false,
            noise,
            seed,
            &req.cancel,
            on_progress,
            Some(&preview),
            |x, timestep| -> Result<Tensor> {
                let t = Tensor::from_vec(vec![timestep], (1,), device)?;
                let pag_step =
                    PagStep::for_eval(pag.as_ref(), &mut eval_idx, canonical_solver, total_steps);
                let cond = comps.dit.forward_prepared_with_memory(
                    x,
                    &t,
                    &prepared,
                    candle_gen::ATTN_SCORES_BUDGET,
                    crate::transformer::DEFAULT_TRANSFORMER_WINDOW,
                    &req.cancel,
                )?;
                // Two-forward CFG when a negative context was prepared; else the bare
                // conditional velocity. Combined by the shared reference formula (`krea_cfg_combine`).
                let v_base = match &prepared_neg {
                    Some(negative) => {
                        let uncond = comps.dit.forward_prepared_with_memory(
                            x,
                            &t,
                            negative,
                            candle_gen::ATTN_SCORES_BUDGET,
                            crate::transformer::DEFAULT_TRANSFORMER_WINDOW,
                            &req.cancel,
                        )?;
                        krea_cfg_combine(&cond, &uncond, guidance)?
                    }
                    None => cond.clone(),
                };
                let v = match pag_step {
                    Some(pag_step) => {
                        let perturbed = comps.dit.forward_prepared_with_memory_and_pag(
                            x,
                            &t,
                            &prepared,
                            pag_step.layers,
                            candle_gen::ATTN_SCORES_BUDGET,
                            crate::transformer::DEFAULT_TRANSFORMER_WINDOW,
                            &req.cancel,
                        )?;
                        krea_pag_combine(&v_base, &cond, &perturbed, pag_step.scale)?
                    }
                    None => v_base,
                };
                Ok(v.to_dtype(DType::F32)?)
            },
        )?;
        if let Some(run) = run {
            run.finish_image_denoise_phases()?;
        }
        on_progress(Progress::Decoding);
        let decoded = decode_via_seam(
            comps.vae.as_ref(),
            pid_decoder.as_ref().map(|pid| pid as &dyn LatentDecoder),
            &lat,
            None,
            Some(&req.cancel),
        )?;
        to_image(&decoded)
    })?;
    if let Some(run) = run {
        run.finish_rendering();
    }
    Ok(images)
}

// ---- Multi-phase Raw denoise (epic 13879, sc-13887) ----------------------------------------------
//
// The candle mirror of mlx-gen-krea's sc-13884 multi-phase render. One Krea render runs an ordered list
// of phases within ONE denoise trajectory over ONE coherent global Raw sigma schedule: each phase owns a
// contiguous slice of that shared schedule, its own guidance (true-CFG on/off), and its own active
// adapter subset — the "N steps Raw (CFG on) then M steps Raw+turbo-LoRA (CFG off)" workflow. The host
// decomposition (slices / guidance / adapter resolution + bounds) lives in [`crate::multiphase`]; this is
// the GPU driver. See [`crate::multiphase`]'s module docs for the adapter-seam difference vs. MLX.

/// Encode the multi-phase contexts from one text phase: the positive (conditional) context always, plus
/// the unconditional (negative) context iff ANY phase uses CFG (`need_neg`) — the single-encode seam both
/// residency modes share. A phase with `guidance == 0` never consults the negative, so it is encoded
/// once for the whole trajectory only when at least one phase needs it (matching
/// [`encode_base_contexts`]'s CFG gate). An absent/empty negative prompt defaults to `""`.
pub(crate) fn encode_multiphase_contexts(
    text: &KreaText,
    req: &GenerationRequest,
    need_neg: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let negative = req.negative_conditioning_prompt(need_neg);
    let context = encode_prompt_context(text, req)?;
    let neg = negative
        .map(|prompt| encode_negative_context(text, prompt))
        .transpose()?;
    Ok((context, neg))
}

/// Compile the provider's original global Raw schedule, then lower it once through the shared
/// phase Feature. Keep the full schedule for PAG and preview coordinates even if authored
/// ranges consume a shorter prefix.
pub(crate) fn compile_multiphase_plan(
    descriptor: &gen_core::ModelDescriptor,
    spec: &gen_core::LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<gen_core::RenderPlan> {
    let authored = req.features.phases.as_deref().ok_or_else(|| {
        gen_core::Error::Unsupported("Krea multi-phase plan requires phases".into())
    })?;
    let guidance = req.guidance.unwrap_or(RAW_GUIDANCE);
    let resolved =
        crate::multiphase::resolve_phases(authored, guidance, spec.adapters.len(), descriptor.id)?;
    let total = resolved.last().map_or(0, |phase| phase.slice.end);
    let tokens = (req.width / 16)
        .checked_mul(req.height / 16)
        .ok_or_else(|| {
            gen_core::Error::Unsupported("Krea multi-phase packed token count overflow".into())
        })?;
    let native = base_schedule(total, req.width, req.height, req.scheduler.as_deref());
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        dynamic_mu(f64::from(tokens)) as f32,
        total,
        &native,
    )?;
    let sampler = gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
    gen_core::RenderPlan::krea_multiphase(
        descriptor,
        spec,
        req,
        gen_core::render::PackedImagePass {
            pixel_stride: 16,
            token_width: 64,
            sampler: sampler.name(),
            guidance,
            executed_steps: sigmas.len().saturating_sub(1),
            capture_sigma: 0.0,
            sigmas,
        },
    )
}

/// Execute with the exact resident or request-placed DiT that owns the installed model factors.
/// The shared runner owns phase, sample, and decode boundaries. This callback retains the legacy
/// fresh sampler and original image seed for each slice, while arguments select residuals without
/// mutating or reloading the model.
#[allow(clippy::too_many_arguments)]
fn render_multiphase_driver<T>(
    dit: &Krea2Transformer,
    run: &gen_core::RenderRun<'_, '_>,
    context: &Tensor,
    neg_context: Option<&Tensor>,
    req: &GenerationRequest,
    on_progress: &mut dyn FnMut(Progress),
    mut observe: impl FnMut(usize, &crate::adapters::PhaseAdapterSelection<'_>, &Krea2Transformer),
    mut decode: impl FnMut(&Tensor) -> Result<T>,
) -> Result<Vec<T>> {
    let device = dit.device();
    let mut topology = dit.phase_topology()?;
    let pag = resolve_pag_for_id(crate::KREA_2_RAW_ID, req)?;
    let sigmas = run.plan().sigmas();
    let full_total_steps = sigmas.len().saturating_sub(1);
    let canonical_solver =
        gen_core::sampling::canonical_solver_or_euler(Some(run.plan().sampler()));
    let images = run.images_with_denoise_phases(
        on_progress,
        |seed| init_noise(req.height, req.width, seed, device),
        |image_seed, initial, progress| {
            let preview_counter = crate::preview::multiphase_counter(sigmas);
            let preview = crate::preview::multiphase_hook(&req.preview, &preview_counter, sigmas);
            run.denoise_adapter_phases(image_seed, initial, |phase, sub, seed, latent| {
                let args = phase.arguments();
                let selection = topology.phase(args.adapters(), &req.cancel)?;
                // The installed factors stay immutable. Prepare only the active phase's text
                // fusion and hold it with that phase's alternate factors for its solver evaluations.
                let positive = dit.prepare_phase_conditioning(context, req.width, req.height, &selection)?;
                let negative = if args.uses_classifier_free_guidance() || req.active_nag().is_some() {
                    let negative = neg_context.ok_or_else(|| {
                        CandleError::Msg("krea_2 multi-phase: a CFG phase requires the unconditional context, but none was encoded".into())
                    })?;
                    Some(dit.prepare_phase_conditioning(negative, req.width, req.height, &selection)?)
                } else {
                    None
                };
                let (positive, negative) = positive.bind_negative(negative, req.active_nag())?;
                observe(phase.index(), &selection, dit);
                let mut eval_idx = 0;
                let start = phase.span().start;
                let phase_steps = sub.len().saturating_sub(1);
                let guidance = args.guidance();
                candle_gen::execution::policy("krea/pipeline/guidance", format!("{guidance:?}").into());
                let span = 0..phase_steps;
                let output = candle_gen::run_flow_sampler_spans(
                    req.sampler.as_deref(),
                    TimestepConvention::Sigma,
                    sub,
                    std::slice::from_ref(&span),
                    None,
                    false,
                    latent,
                    seed,
                    &req.cancel,
                    progress,
                    Some(&preview),
                    |x, timestep| -> Result<Tensor> {
                        let t = Tensor::from_vec(vec![timestep], (1,), device)?;
                        let step_idx = start + gen_core::sampling::step_index_for_eval(canonical_solver, eval_idx, phase_steps);
                        eval_idx += 1;
                        let pag_step = PagStep::for_step(pag.as_ref(), step_idx, full_total_steps);
                        let evaluate = |prepared, perturbed_layers| {
                            dit.forward_prepared_phase(
                                x, &t, prepared, perturbed_layers, candle_gen::ATTN_SCORES_BUDGET,
                                crate::transformer::DEFAULT_TRANSFORMER_WINDOW, &req.cancel, Some(&selection),
                            )
                        };
                        let cond = evaluate(&positive, &[])?;
                        let v_base = if let Some(negative) = negative.as_ref() {
                            krea_cfg_combine(&cond, &evaluate(negative, &[])?, guidance)?
                        } else {
                            cond.clone()
                        };
                        let v = match pag_step {
                            Some(pag_step) => {
                                let perturbed = evaluate(&positive, pag_step.layers)?;
                                krea_pag_combine(&v_base, &cond, &perturbed, pag_step.scale)?
                            }
                            None => v_base,
                        };
                        Ok(v.to_dtype(DType::F32)?)
                    },
                );
                // Finish pending factor uploads and latent work before the compiled scope exits
                // and its phase-local alternate LoKr factors are dropped.
                let output = candle_gen::synchronize_result(device, output)?;
                dit.verify_phase_sources()?;
                Ok(output)
            })
        },
        |_, latent, progress| {
            progress(Progress::Decoding);
            candle_gen::synchronize_result(device, decode(&latent))
        },
    )?;
    Ok(images)
}

pub(crate) fn render_multiphase(
    heavy: &KreaHeavy,
    run: &gen_core::RenderRun<'_, '_>,
    context: &Tensor,
    neg_context: Option<&Tensor>,
    req: &GenerationRequest,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    render_multiphase_driver(
        &heavy.dit,
        run,
        context,
        neg_context,
        req,
        on_progress,
        |_, _, _| {},
        |latent| {
            let decoded =
                decode_via_seam(heavy.vae.as_ref(), None, latent, None, Some(&req.cancel))?;
            to_image(&decoded)
        },
    )
}

/// Render the **Raw img2img** (reference-guided latent-init under full classifier-free guidance) path
/// (sc-10226, epic 8588) — the img2img sibling of [`render_base`] seeded from a VAE-encoded reference
/// instead of pure noise, and the full-CFG sibling of the CFG-free Turbo [`render_img2img`]. The
/// candle/CUDA twin of mlx-gen-krea's `generate_base_img2img_with_progress` (mlx A5a, sc-10224). It is
/// exactly [`render_base`]'s undistilled two-forward CFG denoise (resolution-dynamic [`base_schedule`],
/// the reference `krea_cfg_combine` combine, an optional user negative prompt) run over the
/// reference-seeded init latent + reduced schedule of [`render_img2img`]:
/// 1. LANCZOS-resize the reference to the target resolution (`preprocess_img2img_init`), VAE-encode it
///    to the normalized `[1,16,H/8,W/8]` **clean** latent (the same space as the init noise).
/// 2. `start = init_time_step(steps, strength)` (the fork's reference-fidelity convention: higher
///    strength → later start → closer to the reference — NOT SDXL's).
/// 3. Blend `x_start = (1−σ_start)·clean + σ_start·noise` at `σ_start = sigmas[start]`
///    (`add_noise_by_interpolation`).
/// 4. Run the Raw CFG rectified-flow Euler loop over `sigmas[start..]` from `x_start` — two DiT forwards
///    per step when `guidance > 0` (cond vs uncond, combined by `krea_cfg_combine`), one otherwise,
///    exactly as [`render_base`].
///
/// The condition/uncondition encode, dynamic schedule, and PiD/native decode seam are identical to
/// [`render_base`]; img2img changes only the initial latent and the schedule start. `strength == 1.0`
/// (start == steps) leaves a single trailing `σ = 0.0` — the clean reference decoded verbatim (no
/// denoise), matching [`render_img2img`].
#[allow(clippy::too_many_arguments)]
pub fn render_base_img2img(
    comps: &Components,
    vae_encoder: &QwenVaeEncoder,
    req: &GenerationRequest,
    reference: &Image,
    strength: Option<f32>,
    device: &Device,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    render_base_img2img_with_run(
        comps,
        vae_encoder,
        req,
        reference,
        strength,
        device,
        None,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_base_img2img_with_run(
    comps: &Components,
    vae_encoder: &QwenVaeEncoder,
    req: &GenerationRequest,
    reference: &Image,
    strength: Option<f32>,
    device: &Device,
    run: Option<&gen_core::RenderRun<'_, '_>>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    validate_render_nag(req, crate::raw_descriptor)?;
    let guidance = req.guidance.unwrap_or(RAW_GUIDANCE);
    candle_gen::execution::policy("krea/pipeline/guidance", format!("{guidance:?}").into());

    // The conditional + unconditional condition encoding (seed-independent), identical to `render_base`
    // (the shared `encode_base_contexts` seam): img2img changes only the init latent + schedule start,
    // not the conditioning.
    let (context, neg_context) = candle_gen::gen_core::with_prompt_encoding(
        on_progress,
        || -> std::result::Result<_, candle_gen::CandleError> {
            let (context, neg_context) = encode_base_contexts(&comps.text, req, guidance)?;
            Ok((context, neg_context))
        },
    )?;
    render_base_img2img_from_contexts(
        &comps.heavy,
        vae_encoder,
        req,
        reference,
        strength,
        device,
        &context,
        neg_context.as_ref(),
        guidance,
        run,
        on_progress,
    )
}

/// The Raw img2img reference-encode + seed-loop + CFG denoise + decode tail (sc-12089): everything
/// downstream of the encoded contexts, shared by both residency modes. Takes [`KreaHeavy`], so both
/// residency paths are byte-identical.
#[allow(clippy::too_many_arguments)]
fn render_base_img2img_from_contexts(
    comps: &KreaHeavy,
    vae_encoder: &QwenVaeEncoder,
    req: &GenerationRequest,
    reference: &Image,
    strength: Option<f32>,
    device: &Device,
    context: &Tensor,
    neg_context: Option<&Tensor>,
    guidance: f32,
    run: Option<&gen_core::RenderRun<'_, '_>>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    candle_gen::check_cancel(&req.cancel)?;
    let steps = req.steps.map(|s| s as usize).unwrap_or(RAW_STEPS);
    let base_seed = run.map_or_else(
        || req.seed.unwrap_or_else(gen_core::default_seed),
        |r| r.plan().base_seed(),
    );
    let prepared = comps
        .dit
        .prepare_conditioning(context, req.width, req.height)?;
    let prepared_neg = neg_context
        .map(|context| {
            comps
                .dit
                .prepare_conditioning(context, req.width, req.height)
        })
        .transpose()?;
    let (prepared, prepared_neg) = prepared.bind_negative(prepared_neg, req.active_nag())?;

    // Resolution-dynamic Raw sigma schedule (mu from the image-token count), identical to `render_base`.
    let sigmas = base_schedule(steps, req.width, req.height, req.scheduler.as_deref());
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        dynamic_mu((req.width / 16 * (req.height / 16)) as f64) as f32,
        steps,
        &sigmas,
    )
    .map_err(|error| CandleError::Msg(error.to_string()))?;

    // The img2img start step + the σ that seeds the blend (the fork's leaves, shared with the Turbo
    // `render_img2img`). Clamp `start` to the last schedule index defensively so `sigmas[start]` is always
    // valid (a curated scheduler may re-stride the schedule to a length other than `steps + 1`).
    let start = init_time_step(steps, strength).min(sigmas.len().saturating_sub(1));
    let sigma_start = sigmas[start];

    // The clean reference latent (seed-independent): LANCZOS-resize → `[-1,1]` pixels → the normalized
    // 16-ch latent (f32, the noise's dtype for the blend + sampler).
    let init_pixels = preprocess_img2img_init(reference, req.width, req.height, device)?;
    let clean = vae_encoder.encode(&init_pixels)?;
    candle_gen::execution::component_runtime("krea/vae_encoder", clean.device(), clean.dtype());
    let clean = clean.to_dtype(DType::F32)?;

    let pid_decoder = candle_gen_pid::resolve_pid_decoder(
        comps.pid.as_deref(),
        req,
        base_seed,
        crate::KREA_2_RAW_ID,
    )?;
    let pag = resolve_pag_for_id(crate::KREA_2_RAW_ID, req)?;
    if let Some(run) = run {
        run.end_conditioning()?;
        run.begin_rendering()?;
    }

    let images = candle_gen::for_each_image_seed(base_seed, req.count, |seed| {
        if let Some(run) = run {
            run.reset_image_denoise_phases();
        }
        let noise = init_noise(req.height, req.width, seed, device)?;
        let x_start = add_noise_by_interpolation(&clean, &noise, sigma_start)?;
        // `sigmas[start..]` seeds the sampler at `sigma_start` (= its first element, the state x_start is
        // at). A single-element tail (strength == 1.0) has no Euler step — decode x_start (= clean) as-is.
        let sub = &sigmas[start..];
        let lat = if sub.len() < 2 {
            if let Some(run) = run {
                run.begin_denoise_phase(0)?;
                run.end_denoise_phase(0)?;
            }
            x_start
        } else {
            // Numbered against the executed window `sub` (as the Turbo img2img route is), and blind to
            // the CFG pair, which is formed and combined inside the closure below.
            let preview = crate::preview::hook(&req.preview);
            let canonical_solver =
                gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
            let total_steps = sub.len().saturating_sub(1);
            let mut eval_idx = 0usize;
            let spans = run.map_or_else(
                || std::iter::once(0..total_steps).collect(),
                |r| r.plan().denoise_spans(),
            );
            candle_gen::run_flow_sampler_spans(
                req.sampler.as_deref(),
                TimestepConvention::Sigma,
                sub,
                &spans,
                run,
                false,
                x_start,
                seed,
                &req.cancel,
                on_progress,
                Some(&preview),
                |x, timestep| -> Result<Tensor> {
                    let t = Tensor::from_vec(vec![timestep], (1,), device)?;
                    let pag_step = PagStep::for_eval(
                        pag.as_ref(),
                        &mut eval_idx,
                        canonical_solver,
                        total_steps,
                    );
                    let cond = comps.dit.forward_prepared_with_memory(
                        x,
                        &t,
                        &prepared,
                        candle_gen::ATTN_SCORES_BUDGET,
                        crate::transformer::DEFAULT_TRANSFORMER_WINDOW,
                        &req.cancel,
                    )?;
                    // Two-forward CFG when a negative context was prepared; else the bare
                    // conditional velocity. Combined by the shared reference formula (`krea_cfg_combine`),
                    // exactly as `render_base`.
                    let v_base = match &prepared_neg {
                        Some(negative) => {
                            let uncond = comps.dit.forward_prepared_with_memory(
                                x,
                                &t,
                                negative,
                                candle_gen::ATTN_SCORES_BUDGET,
                                crate::transformer::DEFAULT_TRANSFORMER_WINDOW,
                                &req.cancel,
                            )?;
                            krea_cfg_combine(&cond, &uncond, guidance)?
                        }
                        None => cond.clone(),
                    };
                    let v = match pag_step {
                        Some(pag_step) => {
                            let perturbed = comps.dit.forward_prepared_with_memory_and_pag(
                                x,
                                &t,
                                &prepared,
                                pag_step.layers,
                                candle_gen::ATTN_SCORES_BUDGET,
                                crate::transformer::DEFAULT_TRANSFORMER_WINDOW,
                                &req.cancel,
                            )?;
                            krea_pag_combine(&v_base, &cond, &perturbed, pag_step.scale)?
                        }
                        None => v_base,
                    };
                    Ok(v.to_dtype(DType::F32)?)
                },
            )?
        };
        if let Some(run) = run {
            run.finish_image_denoise_phases()?;
        }
        on_progress(Progress::Decoding);
        let decoded = decode_via_seam(
            comps.vae.as_ref(),
            pid_decoder.as_ref().map(|pid| pid as &dyn LatentDecoder),
            &lat,
            None,
            Some(&req.cancel),
        )?;
        to_image(&decoded)
    })?;
    if let Some(run) = run {
        run.finish_rendering();
    }
    Ok(images)
}

/// The resident image-edit-only component (epic 10871), loaded lazily on the first edit so the txt2img
/// paths keep their footprint. The Qwen3-VL vision tower moved into the `KreaText` phase in sc-12129 so grounded
/// conditioning completes inside the droppable text phase; only the Qwen-Image VAE encoder remains
/// here for the resident path.
pub struct EditComponents {
    vae_encoder: QwenVaeEncoder,
}

/// Load the resident image-edit-only VAE encoder from a Krea 2 snapshot. The vision tower is lazy on
/// `KreaText` and loads only when grounded conditioning is first requested.
pub fn load_edit_components(root: &Path, device: &Device) -> Result<EditComponents> {
    Ok(EditComponents {
        vae_encoder: load_vae_encoder(root, device)?,
    })
}

/// Render the **image-edit** path (epic 10871 / sc-10877, sc-10878) — a source reference (or two:
/// image 1, then image 2) plus an instruction produce an edited image with identity/subject
/// preserved. Kontext-style: each reference is VAE-encoded at the **target** resolution and prepended to
/// the DiT sequence at its own RoPE frame ([`Krea2Transformer::forward_edit`]); the denoise runs the Raw
/// true-CFG loop **from pure noise** (the source is in-context conditioning, NOT a noised init — the key
/// difference from an img2img latent-blend). `references` is the fixed-order source set (1 or 2).
///
/// **Dual conditioning (R2).** BOTH wires the edit LoRA was trained against are supplied: (a) the
/// in-context VAE tokens (references VAE-encoded at target res, seq-concat in `forward_edit`), and (b)
/// the image-grounded Qwen3-VL encoding (references run through the vision tower, spliced into the
/// condition encoder — [`KreaTextEncoder::forward_with_images`]). The vision tower runs once per
/// reference and is reused across the positive/negative instruction encodings.
#[allow(clippy::too_many_arguments)]
pub fn render_edit(
    comps: &Components,
    edit: &EditComponents,
    req: &GenerationRequest,
    references: &[Image],
    // `true` = the CFG-free distilled Turbo edit (`krea_2_turbo_edit`, sc-11640): few-step
    // `turbo_schedule` (fixed mu), guidance forced to 0 (a single conditional forward). `false` = the
    // undistilled Raw edit (`krea_2_edit`, epic 10871): the resolution-dynamic `base_schedule` under
    // full CFG. Mirrors mlx-gen-krea `render_edit(distilled)`.
    distilled: bool,
    device: &Device,
    edit_regions: &mut Vec<gen_core::EditRegionReport>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    validate_render_nag(
        req,
        if distilled {
            crate::turbo_edit_descriptor
        } else {
            crate::edit_descriptor
        },
    )?;
    let encoded = candle_gen::gen_core::with_prompt_encoding(on_progress, || {
        encode_edit_context(&comps.text, req, references, distilled, device)
    })?;
    render_edit_from_context(
        &comps.heavy,
        &edit.vae_encoder,
        encoded,
        req,
        references,
        device,
        edit_regions,
        on_progress,
    )
}

/// The complete Qwen3-VL-grounded edit conditioning produced while [`KreaText`] is resident. It owns
/// its tensors so the text encoder and lazily loaded vision tower can drop before the DiT/VAE bundle
/// loads under sequential residency.
pub(crate) struct EditContext {
    context: Tensor,
    neg_context: Option<Tensor>,
    steps: usize,
    base_seed: u64,
    guidance: f32,
    distilled: bool,
}

/// Run the full grounded Qwen3-VL encode inside the text phase (sc-12129). The vision tower is loaded
/// lazily by [`KreaText::vision`], used for every reference, and retained only as part of the text
/// phase. The returned tensors do not borrow it, so sequential residency can drop the entire phase
/// before loading the DiT and VAE.
pub(crate) fn encode_edit_context(
    text: &KreaText,
    req: &GenerationRequest,
    references: &[Image],
    distilled: bool,
    device: &Device,
) -> Result<EditContext> {
    check_reference_count(references.len())?;
    let steps =
        req.steps
            .map(|s| s as usize)
            .unwrap_or(if distilled { TURBO_STEPS } else { RAW_STEPS });
    let base_seed = req.seed.unwrap_or_else(gen_core::default_seed);
    // Turbo edit is CFG-free: force guidance 0 so the unconditional grounded encode is skipped and the
    // sampler runs a single conditional forward. Raw edit honors the request guidance (default 3.5).
    let guidance = req
        .guidance
        .unwrap_or(if distilled { 0.0 } else { RAW_GUIDANCE });
    candle_gen::execution::policy("krea/pipeline/guidance", format!("{guidance:?}").into());

    let negative = req.negative_conditioning_prompt(krea_uses_cfg(guidance));

    // Wire (b): run the vision tower ONCE per reference (shared across the pos/neg instruction encodings).
    let vision = text.vision()?;
    let grounding = encode_vision(&vision, references, device)?;

    // Positive (+ optional unconditional) image-grounded conditioning: the instruction is tokenized with
    // the vision blocks, and the tower's merged embeds + deepstack features are spliced in. The optional
    // "text style" tap-reweight gain (sc-12009) applies to the POSITIVE grounded context — it carries the
    // same 12-tap structure the plain encode does, so `apply_tap_weights` is shape-safe. The negative
    // (CFG-uncond) grounded context is left untouched so the knob steers only the conditional prediction.
    let context = maybe_apply_style_gain(
        grounding.condition(&text.tok, &text.te, &req.prompt)?,
        req.extensions
            .krea
            .as_ref()
            .and_then(|ext| ext.text_style_gain),
    )?;
    let neg_context = negative
        .map(|prompt| grounding.condition(&text.tok, &text.te, prompt))
        .transpose()?;

    Ok(EditContext {
        context,
        neg_context,
        steps,
        base_seed,
        guidance,
        distilled,
    })
}

/// Render a sequential edit after its grounded context escaped the text phase. [`ResidencyHeavy`]
/// supplies the same DiT/VAE/PiD bundle and VAE encoder used by the existing img2img residency path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_edit_residency(
    heavy: &ResidencyHeavy,
    encoded: EditContext,
    req: &GenerationRequest,
    references: &[Image],
    device: &Device,
    edit_regions: &mut Vec<gen_core::EditRegionReport>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    render_edit_from_context(
        &heavy.heavy,
        &heavy.vae_encoder,
        encoded,
        req,
        references,
        device,
        edit_regions,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_edit_from_context(
    heavy: &KreaHeavy,
    vae_encoder: &QwenVaeEncoder,
    encoded: EditContext,
    req: &GenerationRequest,
    references: &[Image],
    device: &Device,
    edit_regions: &mut Vec<gen_core::EditRegionReport>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<Image>> {
    let EditContext {
        context,
        neg_context,
        steps,
        base_seed,
        guidance,
        distilled,
    } = encoded;

    candle_gen::check_cancel(&req.cancel)?;

    // Wire (a): VAE-encode each reference at the TARGET resolution → the normalized 16-ch latent (static
    // across steps). Fixed order preserved (image 1, then image 2 — sc-10878).
    let ref_latents = encode_references(vae_encoder, references, req.width, req.height, device)?;
    let prepared =
        heavy
            .dit
            .prepare_edit_conditioning(&context, &ref_latents, req.width, req.height)?;
    let prepared_neg = neg_context
        .as_ref()
        .map(|context| {
            if req.active_nag().is_some() {
                // The negative branch shares the positive reference tokens and their RoPE.
                heavy
                    .dit
                    .prepare_conditioning(context, req.width, req.height)
            } else {
                heavy
                    .dit
                    .prepare_edit_conditioning(context, &ref_latents, req.width, req.height)
            }
        })
        .transpose()?;
    // A region edit rebuilds the conditioning from each prompt's own text.
    let unbound = req
        .features
        .edit_region
        .map(|_| (prepared.clone(), prepared_neg.clone()));
    let conditioning = prepared.bind_negative(prepared_neg, req.active_nag())?;

    // Turbo edit runs the distilled few-step `turbo_schedule` (fixed mu) the CFG-free student expects;
    // Raw edit runs the resolution-dynamic `base_schedule` (undistilled, like `render_base`).
    let sigmas = if distilled {
        turbo_schedule(steps, req.scheduler.as_deref())
    } else {
        base_schedule(steps, req.width, req.height, req.scheduler.as_deref())
    };
    let mu = if distilled {
        TURBO_MU
    } else {
        dynamic_mu((req.width / 16 * (req.height / 16)) as f64)
    };
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        mu as f32,
        steps,
        &sigmas,
    )
    .map_err(|error| CandleError::Msg(error.to_string()))?;

    // Resolve the decode seam once for the whole batch (epic 7840 / sc-7853, sc-11197): a per-generation
    // PiD decoder bound to this request when `req.use_pid` is set (errors if requested but not loaded),
    // else `None` → the native QwenVae decode. The edit id honors `use_pid` exactly like its `render` /
    // `render_base` txt2img siblings — an edit generator loaded with a PiD engine (`spec.pid`) is no
    // longer a dead wire. `model_id` names the surface for the error message (Raw vs distilled Turbo edit).
    let model_id = edit_pid_model_id(distilled);
    let pid_decoder =
        candle_gen_pid::resolve_pid_decoder(heavy.pid.as_deref(), req, base_seed, model_id)?;
    let pag = resolve_pag_for_id(model_id, req)?;
    let total_steps = sigmas.len().saturating_sub(1);
    let canonical_solver = gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());

    candle_gen::for_each_image_seed(base_seed, req.count, |seed| {
        let noise = init_noise(req.height, req.width, seed, device)?;
        if let (Some(spec), Some((whole, whole_neg))) = (req.features.edit_region, &unbound) {
            match splittable(pid_decoder.is_some(), spec.read_step(total_steps)) {
                Ok(read_step) => {
                    let (image, report) = render_region(
                        RegionRender {
                            sources: references,
                            source_latent: &ref_latents[0],
                            size: (req.width, req.height),
                            spec,
                            read_step,
                            sigmas: &sigmas,
                            noise,
                            seed,
                            sampler: req.sampler.as_deref(),
                            cancel: &req.cancel,
                            preview: &req.preview,
                        },
                        RegionModel {
                            encode: &|image| {
                                encode_reference(
                                    vae_encoder,
                                    image,
                                    image.width,
                                    image.height,
                                    device,
                                )
                            },
                            decode: &|latent| {
                                to_image(&decode_via_seam(
                                    heavy.vae.as_ref(),
                                    None,
                                    latent,
                                    crate::edit_region::decode_tile((req.width, req.height)),
                                    Some(&req.cancel),
                                )?)
                            },
                            condition: &|size, references| {
                                edit_region_conditioning(
                                    &heavy.dit,
                                    (whole, whole_neg.as_ref()),
                                    req.active_nag(),
                                    size,
                                    references,
                                )
                            },
                            velocity: &|x, sigma, step, region| {
                                edit_velocity(
                                    &heavy.dit,
                                    x,
                                    sigma,
                                    region.unwrap_or(&conditioning),
                                    guidance,
                                    PagStep::for_step(pag.as_ref(), step, total_steps),
                                    &req.cancel,
                                )
                            },
                        },
                        on_progress,
                    )?;
                    edit_regions.push(report);
                    return Ok(image);
                }
                Err(reason) => edit_regions.push(gen_core::EditRegionReport::WholeFrame {
                    reason,
                    frame_share: None,
                }),
            }
        }
        // The running latent `x` is the TARGET alone: `forward_edit_with_memory` concatenates the
        // encoded reference latents into the DiT sequence internally, and both CFG legs are combined
        // inside the closure. A preview here can therefore only ever be the image being generated.
        let preview = crate::preview::hook(&req.preview);
        let mut eval_idx = 0usize;
        let span = 0..total_steps;
        let lat = candle_gen::run_flow_sampler_spans(
            req.sampler.as_deref(),
            TimestepConvention::Sigma,
            &sigmas,
            std::slice::from_ref(&span),
            None,
            false,
            noise,
            seed,
            &req.cancel,
            on_progress,
            Some(&preview),
            |x, timestep| -> Result<Tensor> {
                let pag_step =
                    PagStep::for_eval(pag.as_ref(), &mut eval_idx, canonical_solver, total_steps);
                edit_velocity(
                    &heavy.dit,
                    x,
                    timestep,
                    &conditioning,
                    guidance,
                    pag_step,
                    &req.cancel,
                )
            },
        )?;
        on_progress(Progress::Decoding);
        // PiD (super-resolving) decode when the toggle resolved one; else the native VAE. Both consume
        // the same normalized `[1,16,H/8,W/8]` latent (a zero-transform seam); PiD returns a larger
        // `[1,3,4H,4W]` tensor and `to_image` reads the size from it — matching `render` / `render_base`.
        let decoded = decode_via_seam(
            heavy.vae.as_ref(),
            pid_decoder.as_ref().map(|pid| pid as &dyn LatentDecoder),
            &lat,
            None,
            Some(&req.cancel),
        )?;
        to_image(&decoded)
    })
}

/// An edit's positive conditioning and, for separate-pass CFG, its negative one.
pub(crate) type EditConditioning = (PreparedConditioning, Option<PreparedConditioning>);

/// One guided edit velocity: the conditional pass, then CFG and PAG when they are active.
pub(crate) fn edit_velocity(
    dit: &Krea2Transformer,
    x: &Tensor,
    sigma: f32,
    (positive, negative): &EditConditioning,
    guidance: f32,
    pag_step: Option<PagStep<'_>>,
    cancel: &gen_core::CancelFlag,
) -> Result<Tensor> {
    let t = Tensor::from_vec(vec![sigma], (1,), x.device())?;
    // Thread the request's cancel flag into the block loop (sc-16003): an edit step at
    // 2048² is ~45 s (a ~37k-token joint sequence), far too long for the sampler's
    // between-steps poll to be the only checkpoint. Both CFG legs honor it.
    let forward_edit = |prepared: &PreparedConditioning, layers: &[u32]| {
        dit.forward_edit_prepared_with_memory_and_pag(
            x,
            &t,
            prepared,
            layers,
            candle_gen::ATTN_SCORES_BUDGET,
            cancel,
        )
    };
    let cond = forward_edit(positive, &[])?;
    let v_base = match negative {
        Some(negative) => {
            let uncond = forward_edit(negative, &[])?;
            krea_cfg_combine(&cond, &uncond, guidance)?
        }
        None => cond.clone(),
    };
    let v = match pag_step {
        Some(pag_step) => {
            let perturbed = forward_edit(positive, pag_step.layers)?;
            krea_pag_combine(&v_base, &cond, &perturbed, pag_step.scale)?
        }
        None => v_base,
    };
    Ok(v.to_dtype(DType::F32)?)
}

/// The whole-frame edit's conditioning rebuilt for a `(width, height)` region: the same instructions
/// and guidance with the region's own references.
pub(crate) fn edit_region_conditioning(
    dit: &Krea2Transformer,
    (positive, negative): (&PreparedConditioning, Option<&PreparedConditioning>),
    nag: Option<&gen_core::NagConfig>,
    (width, height): (u32, u32),
    references: &[Tensor],
) -> Result<EditConditioning> {
    // Under NAG the negative prompt shares the positive reference tokens.
    let negative_references = if nag.is_some() { &[] } else { references };
    let negative = negative
        .map(|whole| dit.prepare_edit_region(whole, negative_references, width, height))
        .transpose()?;
    dit.prepare_edit_region(positive, references, width, height)?
        .bind_negative(negative, nag)
}

/// VAE-encode each source `references` image at the target `(width, height)` → the normalized 16-ch
/// latent `[1, 16, H/8, W/8]` the DiT's `img_in` consumes (same space as the noise). Fixed order is
/// preserved (the returned vec is in `references` order — image 1, then image 2; sc-10878).
fn encode_references(
    vae_encoder: &QwenVaeEncoder,
    references: &[Image],
    width: u32,
    height: u32,
    device: &Device,
) -> Result<Vec<Tensor>> {
    references
        .iter()
        .map(|image| encode_reference(vae_encoder, image, width, height, device))
        .collect()
}

fn encode_reference(
    vae_encoder: &QwenVaeEncoder,
    image: &Image,
    width: u32,
    height: u32,
    device: &Device,
) -> Result<Tensor> {
    let pixels = image_to_pixels(image, width, height, device)?;
    let encoded = vae_encoder.encode(&pixels)?;
    candle_gen::execution::component_runtime("krea/vae_encoder", encoded.device(), encoded.dtype());
    Ok(encoded)
}

/// Validate the source-reference count against the fixed-order [`MAX_EDIT_REFERENCES`] cap (sc-10878):
/// at least one (an edit needs a source) and at most two (image 1, then image 2). Pure so it is unit-testable.
fn check_reference_count(n: usize) -> Result<()> {
    if n == 0 {
        return Err(CandleError::Msg(
            "krea edit: at least one source reference image is required".into(),
        ));
    }
    if n > MAX_EDIT_REFERENCES {
        return Err(CandleError::Msg(format!(
            "krea edit: at most {MAX_EDIT_REFERENCES} references are supported (image 1, \
             then image 2); got {n}"
        )));
    }
    Ok(())
}

/// The vision-tower output for the source references (epic 10871 / sc-10880), shared across the
/// positive/negative instruction encodings: each reference's merged image embeds + 3 deepstack features
/// + patch grid, and the per-reference `<|image_pad|>` placeholder count for the tokenizer.
struct Grounding {
    embeds: Vec<Tensor>,
    deepstack: Vec<Vec<Tensor>>,
    grids: Vec<[i32; 3]>,
    n_per_ref: Vec<usize>,
}

impl Grounding {
    /// Image-grounded condition encoding for one instruction: tokenize `prompt` with the reference
    /// vision blocks, then splice the tower's embeds/deepstack into the condition encoder.
    fn condition(
        &self,
        tok: &crate::tokenizer::KreaTokenizer,
        te: &KreaTextEncoder,
        prompt: &str,
    ) -> Result<Tensor> {
        let ids = tok.encode_with_images(prompt, &self.n_per_ref, MAX_EDIT_TOKENS)?;
        Ok(te.forward_with_images(&ids, &self.embeds, &self.deepstack, &self.grids)?)
    }
}

/// Run the Qwen3-VL vision tower over each source reference (in fixed order — sc-10878) → the shared
/// [`Grounding`]. Preprocess + tower `forward` per reference (epic 10871 / sc-10880).
fn encode_vision(
    vision: &crate::vision::VisionTower,
    references: &[Image],
    device: &Device,
) -> Result<Grounding> {
    let merge = vision.config().spatial_merge_size;
    let mut g = Grounding {
        embeds: Vec::with_capacity(references.len()),
        deepstack: Vec::with_capacity(references.len()),
        grids: Vec::with_capacity(references.len()),
        n_per_ref: Vec::with_capacity(references.len()),
    };
    for im in references {
        let (embeds, deepstack, grid) = crate::vision::encode_image(
            vision,
            &im.pixels,
            im.height as usize,
            im.width as usize,
            device,
        )?;
        candle_gen::execution::component_runtime("krea/vision", embeds.device(), embeds.dtype());
        g.n_per_ref
            .push(crate::vision::merged_token_count(grid, merge));
        g.embeds.push(embeds);
        g.deepstack.push(deepstack);
        g.grids.push(grid);
    }
    Ok(g)
}

/// One RGB8 [`Image`] (HWC, `[0, 255]`) resized to `(target_w, target_h)` → the VAE input tensor
/// `[1, 3, H, W]` in `[-1, 1]` (f32, on `device`). BICUBIC resample (gen-core's PIL-exact
/// [`resize_bicubic_u8`], the same used by the vision preprocess), then `(x/255)·2 − 1`.
pub(crate) fn image_to_pixels(
    im: &Image,
    target_w: u32,
    target_h: u32,
    device: &Device,
) -> Result<Tensor> {
    let (w, h) = (target_w as usize, target_h as usize);
    if im.pixels.len()
        != candle_gen::gen_core::imageops::checked_image_buffer_len(
            im.width as usize,
            im.height as usize,
            3,
        )
        .unwrap_or(usize::MAX)
    {
        return Err(CandleError::Msg(format!(
            "krea edit: reference pixel buffer {} != {}x{}x3",
            im.pixels.len(),
            im.width,
            im.height
        )));
    }
    let resized: Vec<f32> = if (im.width, im.height) == (target_w, target_h) {
        im.pixels.iter().map(|&p| p as f32).collect()
    } else {
        resize_bicubic_u8(&im.pixels, im.height as usize, im.width as usize, h, w)?
    };
    // HWC [0,255] → CHW [-1,1].
    let mut chw = vec![0f32; 3 * h * w];
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                chw[c * h * w + y * w + x] = resized[(y * w + x) * 3 + c] / 127.5 - 1.0;
            }
        }
    }
    Ok(Tensor::from_vec(chw, (1, 3, h, w), device)?)
}

/// The **Raw** flow-match sigma schedule for `steps` at a given resolution: the exponential-mu shift
/// with a resolution-**dynamic** `mu` interpolated in image-token count ([`dynamic_mu`]), unlike the
/// Turbo fixed `mu = 1.15`. Length `steps + 1`, descending with a trailing `0.0`; a curated scheduler
/// (epic 7114) reshapes over the same dynamic mu. Mirrors mlx-gen-krea `base_schedule`.
pub fn base_schedule(steps: usize, width: u32, height: u32, scheduler: Option<&str>) -> Vec<f32> {
    // Image token count = (W/16)·(H/16) (latent /8 then patch /2) — the reference `x.shape[1]`.
    let seq_len = (width as f64 / 16.0) * (height as f64 / 16.0);
    let mu = dynamic_mu(seq_len);
    let native = krea_sigmas(steps, mu);
    candle_gen::resolve_flow_schedule(scheduler, mu as f32, steps, &native)
}

/// The **Turbo** flow-match sigma schedule for `steps`: the TDM-distilled fixed-mu (`TURBO_MU = 1.15`)
/// exponential-shift `turbo_sigmas`, optionally reshaped by a curated scheduler over the same mu. Length
/// `steps + 1`, descending with a trailing `0.0`. The distilled CFG-free Turbo edit (`krea_2_turbo_edit`,
/// sc-11640) denoises on this trajectory the few-step student was trained on, NOT the resolution-dynamic
/// `base_schedule`. Mirrors mlx-gen-krea `turbo_schedule` + the `render_turbo` inline build.
pub fn turbo_schedule(steps: usize, scheduler: Option<&str>) -> Vec<f32> {
    let native = turbo_sigmas(steps);
    candle_gen::resolve_flow_schedule(scheduler, TURBO_MU as f32, steps, &native)
}

/// The surface id for the image-edit PiD decode-seam error message (sc-11197): the registered Raw edit
/// ([`crate::KREA_2_EDIT_ID`]) vs the distilled Turbo edit ([`crate::KREA_2_TURBO_EDIT_ID`], driven
/// through the worker's bespoke lane with `distilled = true`). Pure so the routing is unit-testable.
fn edit_pid_model_id(distilled: bool) -> &'static str {
    if distilled {
        crate::KREA_2_TURBO_EDIT_ID
    } else {
        crate::KREA_2_EDIT_ID
    }
}

/// Whether classifier-free guidance (an unconditional branch) is active for Krea 2 (SW-7176).
///
/// Krea's CFG formula `v = v_cond + guidance·(v_cond − v_uncond)` is offset by one from standard
/// CFG, so `guidance == 0.0` is CFG-off (`v = v_cond`, 1-pass baseline / 2-pass PAG), whereas
/// `guidance != 0.0` (including `guidance == 1.0`, `v = 2·v_cond − v_uncond`) runs active true CFG
/// (2-pass baseline / 3-pass CFG + PAG), matching [`gen_core_family::krea_multiphase::phase_uses_cfg`].
pub fn krea_uses_cfg(guidance: f32) -> bool {
    gen_core_family::krea_multiphase::phase_uses_cfg(guidance)
}

/// Active per-step Perturbed-Attention Guidance parameters resolved against the executed schedule
/// (SW-7176). `None` outside `[start, stop)` or when `pag` is unset / `scale == 0.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PagStep<'a> {
    pub(crate) scale: f32,
    pub(crate) layers: &'a [u32],
}

impl<'a> PagStep<'a> {
    pub(crate) fn for_step(
        pag: Option<&'a gen_core::PagResolved>,
        step_index: usize,
        total_steps: usize,
    ) -> Option<Self> {
        let pag = pag?;
        if total_steps == 0 {
            return None;
        }
        let scale = pag.step_scale(step_index, total_steps);
        if scale <= 0.0 {
            return None;
        }
        let layers = pag.step_layers(step_index, total_steps);
        if layers.is_empty() {
            return None;
        }
        Some(Self { scale, layers })
    }

    /// Resolve PAG for the current predictor evaluation, preferring the active chained-pass
    /// `(outer_step, total_outer_steps)` coordinates when running inside the shared chained
    /// driver so pass-local solver overrides (e.g. Euler request -> Heun pass) and multi-pass
    /// boundaries never skew PAG step windows (`SW-7051`).
    pub(crate) fn for_eval(
        pag: Option<&'a gen_core::PagResolved>,
        eval_idx: &mut usize,
        canonical_solver: gen_core::sampling::Solver,
        total_steps: usize,
    ) -> Option<Self> {
        let (step_idx, pag_total_steps) = candle_gen::active_chained_pass_step_coords()
            .unwrap_or_else(|| {
                let current_eval = *eval_idx;
                *eval_idx += 1;
                (
                    gen_core::sampling::step_index_for_eval(
                        canonical_solver,
                        current_eval,
                        total_steps,
                    ),
                    total_steps,
                )
            });
        Self::for_step(pag, step_idx, pag_total_steps)
    }

    /// [`Self::for_eval`] for a possibly two-phase trajectory. The extra clean-estimate evaluation
    /// `low_res_start` makes at its boundary belongs to the boundary step and must not advance the
    /// step counter, or every full-resolution step would read the next step's PAG window.
    fn for_phase_eval(
        pag: Option<&'a gen_core::PagResolved>,
        eval_idx: &mut usize,
        canonical_solver: gen_core::sampling::Solver,
        total_steps: usize,
        active_low_phase: Option<LowResPhase>,
    ) -> Option<Self> {
        if let Some(low_res) = active_low_phase {
            let candidate =
                gen_core::sampling::step_index_for_eval(canonical_solver, *eval_idx, total_steps);
            if candidate >= low_res.boundary_step {
                return Self::for_step(pag, low_res.boundary_step, total_steps);
            }
        }
        Self::for_eval(pag, eval_idx, canonical_solver, total_steps)
    }
}

pub(crate) fn resolve_pag_for_id(
    id: &str,
    req: &GenerationRequest,
) -> Result<Option<gen_core::PagResolved>> {
    let cap = match id {
        crate::KREA_2_RAW_ID | crate::KREA_2_EDIT_ID => Some(crate::raw_pag_capability()),
        crate::KREA_2_TURBO_ID | crate::KREA_2_TURBO_EDIT_ID => Some(crate::turbo_pag_capability()),
        _ => None,
    };
    let effective = req
        .effective_pag()
        .map_err(|err| CandleError::Msg(format!("{id}: {err}")))?;
    gen_core::resolve_pag(cap.as_ref(), id, effective).map_err(|err| match err.kind() {
        gen_core::PagPolicyErrorKind::Unsupported => CandleError::Unsupported(err.to_string()),
        gen_core::PagPolicyErrorKind::Invalid => CandleError::Msg(format!("{id}: {err}")),
    })
}

/// Resolve the exact Turbo window at the authored reference fidelity. The shift is fixed
/// for every resolution, including img2img; only the selected start node depends on fidelity.
fn turbo_schedule_window(
    req: &GenerationRequest,
    reference_strength: Option<Option<f32>>,
) -> Result<Vec<f32>> {
    let steps = req.steps.map(|s| s as usize).unwrap_or(TURBO_STEPS);
    let native = turbo_sigmas(steps);
    let mut sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        TURBO_MU as f32,
        steps,
        &native,
    )?;
    if let Some(strength) = reference_strength {
        let start = init_time_step(steps, strength).min(sigmas.len().saturating_sub(1));
        sigmas.drain(..start);
    }
    Ok(sigmas)
}

pub(crate) fn compile_turbo_plan(
    descriptor: &gen_core::ModelDescriptor,
    req: &GenerationRequest,
    admitted_load: Option<&gen_core::LoadSpec>,
) -> gen_core::Result<gen_core::RenderPlan> {
    let reference = crate::img2img_reference(req).map(|(_, strength)| strength);
    let sigmas = turbo_schedule_window(req, reference)?;
    let executed_steps = sigmas.len().saturating_sub(1);
    let solver = gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
    let pass = gen_core::render::PackedImagePass {
        pixel_stride: 16,
        token_width: 64,
        sampler: solver.name(),
        guidance: req.guidance.unwrap_or(0.0),
        sigmas,
        executed_steps,
        capture_sigma: 0.0,
    };
    // Immediate generation uses the sources already owned by the generator. A plan
    // compiled before load instead binds the caller's prepared source identities.
    match admitted_load {
        Some(spec) => gen_core::RenderPlan::packed_image_trajectory_with_exact_load(
            descriptor, spec, req, pass,
        ),
        None => gen_core::RenderPlan::packed_image_trajectory(descriptor, req, pass),
    }
}

pub(crate) fn compile_raw_single_phase_plan(
    descriptor: &gen_core::ModelDescriptor,
    req: &GenerationRequest,
    admitted_load: Option<&gen_core::LoadSpec>,
) -> gen_core::Result<gen_core::RenderPlan> {
    let steps = req.steps.map(|s| s as usize).unwrap_or(RAW_STEPS);
    let native = base_schedule(steps, req.width, req.height, req.scheduler.as_deref());
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        dynamic_mu((req.width / 16 * (req.height / 16)) as f64) as f32,
        steps,
        &native,
    )
    .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
    let start = match crate::img2img_reference(req) {
        Some((_, strength)) => init_time_step(steps, strength).min(sigmas.len().saturating_sub(1)),
        None => 0,
    };
    let sigmas = sigmas[start..].to_vec();
    let executed_steps = sigmas.len().saturating_sub(1);
    let solver = gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
    let pass = gen_core::render::PackedImagePass {
        pixel_stride: 16,
        token_width: 64,
        sampler: solver.name(),
        guidance: req.guidance.unwrap_or(RAW_GUIDANCE),
        sigmas,
        executed_steps,
        capture_sigma: 0.0,
    };
    match admitted_load {
        Some(spec) => gen_core::RenderPlan::packed_image_trajectory_with_exact_load(
            descriptor, spec, req, pass,
        ),
        None => gen_core::RenderPlan::packed_image_trajectory(descriptor, req, pass),
    }
}

/// Executed step count for an ordinary Krea image request. Planned renders already carry
/// their global schedule and derive the PAG report without a second scheduler invocation.
pub(crate) fn executed_steps_for_request(
    raw_schedule: bool,
    img2img_strength: Option<Option<f32>>,
    req: &GenerationRequest,
) -> Result<u32> {
    if !raw_schedule {
        return Ok(turbo_schedule_window(req, img2img_strength)?
            .len()
            .saturating_sub(1) as u32);
    }
    let steps = req.steps.map(|s| s as usize).unwrap_or(RAW_STEPS);
    let native = base_schedule(steps, req.width, req.height, req.scheduler.as_deref());
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        dynamic_mu((req.width / 16 * (req.height / 16)) as f64) as f32,
        steps,
        &native,
    )?;
    if let Some(strength) = img2img_strength {
        let start = init_time_step(steps, strength).min(sigmas.len().saturating_sub(1));
        let sub = &sigmas[start..];
        if sub.len() < 2 {
            return Ok(0);
        }
        return Ok((sub.len() - 1) as u32);
    }
    Ok(sigmas.len().saturating_sub(1) as u32)
}

/// Krea's classifier-free-guidance velocity combine — the reference `sampling.py:129`
/// `v = v_cond + guidance·(v_cond − v_uncond)`, **NOT** the standard `v_uncond + g·Δ`. Krea's guidance
/// is offset by one: the standard form applies one full step LESS guidance, and at `guidance = 1.0`
/// collapses to exactly `v_cond` (zero effective CFG — the washed-out-render trap). Single source of
/// truth so the Raw inference path (sc-9994) and the trainer preview (`training::render_sample`) can
/// never drift again (mirrors the mlx-gen sc-10009 dedupe). The caller runs this only when
/// [`krea_uses_cfg`] holds (a single conditional forward otherwise).
pub(crate) fn krea_cfg_combine(
    v_cond: &Tensor,
    v_uncond: &Tensor,
    guidance: f32,
) -> Result<Tensor> {
    let guidance = candle_gen::resolve_active_chained_pass_guidance(guidance);
    let guided = ((v_cond - v_uncond)? * guidance as f64)?;
    Ok((v_cond + guided)?)
}

/// Perturbed-Attention Guidance velocity combine (`v_base + pag_scale · (v_cond − v_perturbed)`,
/// SW-7176), delegating to [`gen_core::guidance::pag_apply`].
pub(crate) fn krea_pag_combine(
    v_base: &Tensor,
    v_cond: &Tensor,
    v_perturbed: &Tensor,
    pag_scale: f32,
) -> Result<Tensor> {
    gen_core::guidance::pag_apply(
        &candle_gen::sampler::CandleLatentOps,
        v_base,
        v_cond,
        v_perturbed,
        pag_scale,
    )
    .map_err(CandleError::from)
}

/// Resolve the img2img start step — the candle port of `mlx_gen::img2img::init_time_step` (the fork's
/// `Config.init_time_step`): for `strength` in `(0, 1]`, `max(1, floor(num_steps · strength))`; otherwise
/// `0` (pure txt2img — the blend at `σ = sigmas[0] = 1.0` is exactly the noise). Higher strength → later
/// start → fewer denoise steps → output stays closer to the reference (the fork's reference-fidelity
/// convention, the INVERSE of SDXL's "higher strength = more change"). Pure, so it is unit-testable.
pub(crate) fn init_time_step(num_steps: usize, strength: Option<f32>) -> usize {
    candle_gen::gen_core::sampling::init_time_step(num_steps, strength)
}

/// The img2img noise-interpolation blend — the candle port of `mlx_gen::img2img::add_noise_by_interpolation`
/// (the fork's `LatentCreator.add_noise_by_interpolation`): `(1 − σ)·clean + σ·noise`, seeding the denoise
/// loop at `σ = sigmas[init_time_step]`. `clean` and `noise` share the normalized `[1,16,H/8,W/8]` latent
/// space + f32 dtype.
fn add_noise_by_interpolation(clean: &Tensor, noise: &Tensor, sigma: f32) -> Result<Tensor> {
    let clean_part = (clean * (1.0 - sigma) as f64)?;
    let noise_part = (noise * sigma as f64)?;
    Ok((clean_part + noise_part)?)
}

/// Preprocess an RGB8 reference [`Image`] to the VAE-encoder input `[1, 3, H, W]` in `[-1, 1]` (f32) at the
/// target `(width, height)` — the candle port of `mlx_gen::img2img::preprocess_init_image`. PIL **LANCZOS**
/// resample (`resize_lanczos_u8`, the fork's `scale_to_dimensions`; a no-op when already sized), then
/// `(v/255)·2 − 1`. Distinct from [`image_to_pixels`] (the edit path's BICUBIC vision-preprocess mirror) —
/// the img2img init mirrors the mlx img2img leaf's LANCZOS filter exactly.
fn preprocess_img2img_init(
    im: &Image,
    target_w: u32,
    target_h: u32,
    device: &Device,
) -> Result<Tensor> {
    let (w, h) = (target_w as usize, target_h as usize);
    if im.pixels.len()
        != candle_gen::gen_core::imageops::checked_image_buffer_len(
            im.width as usize,
            im.height as usize,
            3,
        )
        .unwrap_or(usize::MAX)
    {
        return Err(CandleError::Msg(format!(
            "krea img2img: reference pixel buffer {} != {}x{}x3",
            im.pixels.len(),
            im.width,
            im.height
        )));
    }
    let resized: Vec<f32> = if (im.width, im.height) == (target_w, target_h) {
        im.pixels.iter().map(|&p| p as f32).collect()
    } else {
        resize_lanczos_u8(&im.pixels, im.height as usize, im.width as usize, h, w)?
    };
    // HWC [0,255] → CHW [-1,1] (`(v/255)·2 − 1` == `v/127.5 − 1`), matching the fork's `to_array`.
    let mut chw = vec![0f32; 3 * h * w];
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                chw[c * h * w + y * w + x] = resized[(y * w + x) * 3 + c] / 127.5 - 1.0;
            }
        }
    }
    Ok(Tensor::from_vec(chw, (1, 3, h, w), device)?)
}

/// Seeded initial Gaussian latent noise `[1, 16, H/8, W/8]` (f32; the VAE's 8× spatial compression).
/// Deterministic, launch-portable CPU RNG (sc-3673 parity), exactly as the z-image/ideogram/boogu
/// providers. The model layer offsets `seed` per image in a batch (reference `seed + i`).
pub(crate) fn init_noise(height: u32, width: u32, seed: u64, device: &Device) -> Result<Tensor> {
    let (lat_h, lat_w) = (
        (height / SPATIAL_SCALE) as usize,
        (width / SPATIAL_SCALE) as usize,
    );
    let n = LATENT_CHANNELS * lat_h * lat_w;
    let mut rng = StdRng::seed_from_u64(candle_gen::execution::seed("krea/pipeline", seed));
    let noise = candle_gen::seeded_normal_vec(&mut rng, n);
    Ok(
        Tensor::from_vec(noise, (1, LATENT_CHANNELS, lat_h, lat_w), &Device::Cpu)?
            .to_device(device)?,
    )
}

/// Route both the native Qwen VAE and an optional PiD override through the same decoder seam. A
/// selected native tile tuple becomes a typed [`gen_core::tiling::TilingConfig`]; decoders with their
/// own policy inherit the trait's forwarding default and ignore that native geometry. The untiled
/// default remains the exact historical `decode` call.
fn decode_via_seam(
    native: &dyn LatentDecoder,
    decoder: Option<&dyn LatentDecoder>,
    latents: &Tensor,
    tile: Option<(u32, u32)>,
    cancel: Option<&gen_core::CancelFlag>,
) -> Result<Tensor> {
    if cancel.is_some_and(gen_core::CancelFlag::is_cancelled) {
        return Err(CandleError::Canceled);
    }
    let selected_pid = decoder.is_some();
    let component = if selected_pid {
        "krea/pid_decoder"
    } else {
        "krea/vae"
    };
    let decoder: &dyn LatentDecoder = decoder.unwrap_or(native);
    candle_gen::ensure_decoder_compatible(
        Some(&candle_gen::gen_core::QWEN_KREA_Z16_LATENT_SPACE),
        decoder,
    )?;
    let decoded = match tile {
        Some((edge, overlap)) if !selected_pid => {
            let tiling = gen_core::tiling::TilingConfig::spatial_only(
                edge.try_into().map_err(|_| {
                    CandleError::Msg(format!("Krea decode tile edge {edge} exceeds i32"))
                })?,
                overlap.try_into().map_err(|_| {
                    CandleError::Msg(format!("Krea decode overlap {overlap} exceeds i32"))
                })?,
            );
            decoder.decode_tiled(latents, &tiling, cancel)?
        }
        _ => decoder.decode(latents)?,
    };
    candle_gen::execution::component_runtime(component, decoded.device(), decoded.dtype());
    Ok(decoded.to_dtype(DType::F32)?)
}

/// Convert a decoded pixel tensor `[1, 3, H, W]` in `[-1, 1]` (f32) → RGB8 [`Image`]. Shared by the
/// native VAE decode (`QwenVae::decode` applies the per-channel `z·std + mean` de-normalize internally)
/// and the PiD super-resolving decode (which already emits `[-1, 1]` pixels, possibly at 4× the size).
/// The reference `clamp(-1,1)·0.5 + 0.5` denormalize is the `(x+1)·127.5` below; the output size is read
/// from the tensor, never assumed (PiD may be larger than VAE-native).
pub(crate) fn to_image(decoded: &Tensor) -> Result<Image> {
    let scaled = ((decoded.clamp(-1f32, 1f32)? + 1.0)? * 127.5)?;
    let img = candle_gen::round_rgb8(&scaled)?;
    let img = img.i(0)?.to_device(&Device::Cpu)?;
    let (c, h, w) = img.dims3()?;
    if c != 3 {
        return Err(CandleError::Msg(format!(
            "krea: expected 3 channels, got {c}"
        )));
    }
    let pixels = img.permute((1, 2, 0))?.flatten_all()?.to_vec1::<u8>()?;
    Ok(Image {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn load_activity_names_real_component_work_and_unwinds_failed_loads() {
        let fixture = tempfile::tempdir().unwrap();
        gen_core_testkit::write_encoder_contract_fixture(
            &fixture.path().join("text_encoder"),
            crate::ENCODER_CONTRACT,
        )
        .unwrap();
        let source = resolve_components_text_encoder(fixture.path(), None).unwrap();
        let file = fixture.path().join("native.safetensors");
        std::fs::write(&file, b"invalid transformer fixture").unwrap();
        let pin = gen_core::PinnedWeightsFile::pin(&file).unwrap();
        let activities = Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = activities.clone();
        let _observer = gen_core::LoadActivityObserver::new(move |activity| {
            candle_gen::lock_recover(&captured).push(activity);
        });
        assert!(load_text_with_source(fixture.path(), &source, &Device::Cpu).is_ok());
        assert!(load_heavy_native_with(
            fixture.path(),
            &pin,
            &Device::Cpu,
            AdapterLoad::ordinary(&[]),
            None,
            false,
            &gen_core::CheckpointFactsSink::new(),
        )
        .is_err());
        let activities = candle_gen::lock_recover(&activities);
        // The shared weight lifecycle reports its header pin/plan stages as `Verifying` file
        // counts; hashing would read content bytes, and none of these loads hashes anything.
        assert!(
            activities
                .iter()
                .flatten()
                .filter(|event| event.phase == gen_core::LoadActivityPhase::Verifying)
                .all(|event| event.bytes_read == 0 && event.total_bytes.is_none()),
            "cached metadata checks and malformed component loads must not claim hashing"
        );
        let text_encoder = fixture.path().join("text_encoder");
        for event in activities.iter().flatten() {
            if std::path::absolute(&event.file)
                .unwrap()
                .starts_with(std::path::absolute(&text_encoder).unwrap())
            {
                assert_eq!(
                    event.component, "text encoder",
                    "text-encoder work must name its own component: {event:?}"
                );
            }
        }
        assert_eq!(
            activities.last(),
            Some(&None),
            "failed read ends its shared I/O phase"
        );
    }

    /// sc-21483: a Kitchen NVFP4 import admits low-rank **LoRA/LoKr** adapters (they ride as
    /// additive residuals over the packed base) and still refuses a **diff-patch**, which would
    /// have to fold into a dense base weight an NVFP4-planned row does not have.
    ///
    /// Before sc-21483 this guard refused *every* adapter form on an NVFP4 import, so the real
    /// Krea NVFP4 + LoRA render failed at load with "do not yet support LoRA/LoKr or diff-patch
    /// adapters" — which is how the real-weight test caught it.
    #[test]
    fn nvfp4_import_admits_low_rank_adapters_and_still_refuses_a_diff_patch() {
        use candle_gen::candle_core::safetensors::save as save_tensors;
        use candle_gen::candle_core::{Device, Tensor};
        use candle_gen::gen_core::AdapterKind;
        use std::collections::HashMap;

        let dev = Device::Cpu;
        let dir = tempfile::tempdir().unwrap();

        let lora_path = dir.path().join("lowrank.safetensors");
        let mut lora: HashMap<String, Tensor> = HashMap::new();
        lora.insert(
            "transformer_blocks.0.attn.to_q.lora_A.weight".to_owned(),
            Tensor::zeros((2, 8), candle_gen::candle_core::DType::F32, &dev).unwrap(),
        );
        lora.insert(
            "transformer_blocks.0.attn.to_q.lora_B.weight".to_owned(),
            Tensor::zeros((8, 2), candle_gen::candle_core::DType::F32, &dev).unwrap(),
        );
        save_tensors(&lora, &lora_path).unwrap();

        let diff_path = dir.path().join("patch.safetensors");
        let mut diff: HashMap<String, Tensor> = HashMap::new();
        diff.insert(
            "transformer_blocks.0.attn.to_q.diff".to_owned(),
            Tensor::zeros((8, 8), candle_gen::candle_core::DType::F32, &dev).unwrap(),
        );
        save_tensors(&diff, &diff_path).unwrap();

        let lora_spec = vec![AdapterSpec::new(lora_path, 1.0, AdapterKind::Lora)];
        let diff_spec = vec![AdapterSpec::new(diff_path, 1.0, AdapterKind::Lora)];

        // The low-rank adapter is admitted on an NVFP4 import…
        ensure_nvfp4_adapters_supported(true, &lora_spec)
            .expect("a low-rank LoRA rides additively over the packed NVFP4 base");
        // …the diff-patch is not.
        let error = ensure_nvfp4_adapters_supported(true, &diff_spec)
            .expect_err("a diff-patch has no dense base weight to fold into on an NVFP4 import")
            .to_string();
        assert!(error.contains("diff-patch"), "{error}");
        assert!(
            error.contains("no dense form to fold into"),
            "the refusal must say WHY, not just that it is unsupported: {error}"
        );
        assert!(
            error.contains("LoRA/LoKr adapters are supported"),
            "the refusal must not read as a blanket adapter ban: {error}"
        );

        // A non-NVFP4 import is unaffected by this gate in either direction (a dense/int8 import
        // folds diff-patches normally).
        ensure_nvfp4_adapters_supported(false, &diff_spec)
            .expect("a dense import still folds diff-patches");
        ensure_nvfp4_adapters_supported(true, &[]).expect("an adapter-free NVFP4 import loads");
    }

    #[test]
    fn language_only_snapshot_is_admitted_until_the_edit_only_vision_read() {
        let fixture = tempfile::tempdir().unwrap();
        gen_core_testkit::write_encoder_contract_fixture(
            &fixture.path().join("text_encoder"),
            crate::ENCODER_CONTRACT,
        )
        .unwrap();

        let source = resolve_vision_encoder_source(fixture.path())
            .expect("ordinary text construction must admit a language-valid vision-less snapshot");
        let opened = Cell::new(false);
        let error = read_validated_vision_source::<()>(&source, |_| {
            opened.set(true);
            Err(CandleError::Msg(
                "vision payload unexpectedly opened".into(),
            ))
        })
        .unwrap_err()
        .to_string();
        assert!(error.contains("vision_config"), "{error}");
        assert!(
            !opened.get(),
            "edit admission must fail before the vision payload loader runs"
        );
    }

    #[test]
    fn selected_text_encoder_admission_is_exact_and_uses_the_builtin_default() {
        let fixture = tempfile::tempdir().unwrap();
        let builtin = fixture.path().join("text_encoder");
        gen_core_testkit::write_encoder_contract_fixture(&builtin, crate::ENCODER_CONTRACT)
            .unwrap();

        let default = resolve_components_text_encoder(fixture.path(), None).unwrap();
        default
            .read_unchanged::<(), gen_core::Error>(|source| match source {
                gen_core::WeightsSource::Dir(path) if path == &builtin => Ok(()),
                other => Err(gen_core::Error::Msg(format!(
                    "unexpected builtin encoder source: {other:?}"
                ))),
            })
            .unwrap();

        let compatible = fixture.path().join("compatible-encoder");
        gen_core_testkit::write_encoder_contract_fixture(&compatible, crate::ENCODER_CONTRACT)
            .unwrap();
        let selected = resolve_components_text_encoder(
            fixture.path(),
            Some(&gen_core::WeightsSource::Dir(compatible.clone())),
        )
        .unwrap();
        selected
            .read_unchanged::<(), gen_core::Error>(|source| match source {
                gen_core::WeightsSource::Dir(path) if path == &compatible => Ok(()),
                other => Err(gen_core::Error::Msg(format!(
                    "unexpected selected encoder source: {other:?}"
                ))),
            })
            .unwrap();

        let incompatible = fixture.path().join("incompatible-encoder");
        gen_core_testkit::write_encoder_contract_fixture(
            &incompatible,
            gen_core::EncoderContract {
                hidden_size: crate::ENCODER_CONTRACT.hidden_size + 1,
                ..crate::ENCODER_CONTRACT
            },
        )
        .unwrap();
        let error = resolve_components_text_encoder(
            fixture.path(),
            Some(&gen_core::WeightsSource::Dir(incompatible)),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("field hidden_size"), "{error}");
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

        fn decode(&self, _latents: &Tensor) -> Result<Tensor> {
            self.calls.set(self.calls.get() + 1);
            Ok(self.output.clone())
        }
    }

    fn legacy_decode_image(decoder: &dyn LatentDecoder, latents: &Tensor) -> Image {
        let decoded = decoder
            .decode(latents)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        to_image(&decoded).unwrap()
    }

    /// SC-18309 N1: the actual Krea decode helper stays byte-identical to each historical match arm.
    /// The asymmetric NCHW fixture detects channel/layout changes, while the larger PiD fixture proves
    /// override precedence and dynamic output sizing survive a caller-selected native tile policy.
    #[test]
    fn decode_route_keeps_native_and_pid_bytes_exact() {
        let device = Device::Cpu;
        let latents = Tensor::zeros((1, 16, 2, 3), DType::F32, &device).unwrap();
        let native_values = vec![
            -1.0f32, -0.5, 0.0, 0.5, 1.0, 0.25, 1.0, 0.5, 0.0, -0.5, -1.0, -0.25, -0.75, -0.25,
            0.25, 0.75, -1.0, 1.0,
        ];
        let native_output = Tensor::from_vec(native_values, (1, 3, 2, 3), &device).unwrap();
        let legacy = DecodeSpy::new(native_output.clone());
        let expected = legacy_decode_image(&legacy, &latents);
        let native = DecodeSpy::new(native_output);
        let got = decode_via_seam(&native, None, &latents, None, None).unwrap();
        assert_eq!(to_image(&got).unwrap(), expected);
        assert_eq!(native.calls.get(), 1);

        let native = DecodeSpy::new(Tensor::zeros((1, 3, 2, 3), DType::F32, &device).unwrap());
        let pid_output = Tensor::ones((1, 3, 4, 5), DType::F32, &device).unwrap();
        let legacy_pid = DecodeSpy::new(pid_output.clone());
        let expected_pid = legacy_decode_image(&legacy_pid, &latents);
        let pid = DecodeSpy::new(pid_output);
        let cancel = gen_core::CancelFlag::default();
        let got =
            decode_via_seam(&native, Some(&pid), &latents, Some((16, 4)), Some(&cancel)).unwrap();
        assert_eq!(to_image(&got).unwrap(), expected_pid);
        assert_eq!(native.calls.get(), 0);
        assert_eq!(pid.calls.get(), 1);
    }

    #[test]
    fn decode_report_binds_selected_component_before_output_promotion() {
        use candle_gen::gen_core::generator::{ExecutionFact, ExecutionIdentity};

        let device = Device::Cpu;
        let latents = Tensor::zeros((1, 16, 2, 3), DType::F32, &device).unwrap();
        for (pid_selected, expected_component, dtype) in [
            (false, "krea/vae", DType::BF16),
            (true, "krea/pid_decoder", DType::F32),
        ] {
            let native = DecodeSpy::new(Tensor::zeros((1, 3, 2, 3), dtype, &device).unwrap());
            let pid = pid_selected
                .then(|| DecodeSpy::new(Tensor::zeros((1, 3, 2, 3), dtype, &device).unwrap()));
            let completed = candle_gen::execution::capture_direct(
                &crate::descriptor(),
                &gen_core::CancelFlag::default(),
                || {
                    candle_gen::execution::rng_scheme("fixture");
                    candle_gen::execution::draw("noise", 7, 0);
                    candle_gen::execution::schedule("euler", &[1.0, 0.0], "flow");
                    decode_via_seam(
                        &native,
                        pid.as_ref().map(|decoder| decoder as &dyn LatentDecoder),
                        &latents,
                        None,
                        None,
                    )
                    .unwrap();
                    Ok(gen_core::GenerationOutput::Images(vec![Image {
                        width: 1,
                        height: 1,
                        pixels: vec![0; 3],
                    }]))
                },
            )
            .unwrap();
            let ExecutionIdentity::Resolved { identity } = completed.execution else {
                panic!("completed stub report should resolve")
            };
            let ExecutionFact::Resolved { value } = identity.quality_policy else {
                panic!("quality policy")
            };
            let operations = &value["operations"];
            assert_eq!(
                operations[format!("compute_component/{expected_component}")][0]["value"]["dtype"],
                format!("{dtype:?}")
            );
            let other = if pid_selected {
                "krea/vae"
            } else {
                "krea/pid_decoder"
            };
            let other_key = format!("compute_component/{other}");
            assert!(operations.get(other_key.as_str()).is_none());
        }
    }

    /// **sc-21484 follow-up: the production single-file load is what publishes the facts.**
    ///
    /// `lib`'s `a_loaded_generator_exposes_the_checkpoint_facts_of_a_native_nvfp4_import` asserts
    /// the consumer end (sink → `Generator::checkpoint_weight_facts`) on the Kitchen NVFP4 fixture.
    /// This is the other end: the real provider-build seam, driven end to end on a whole tiny DiT,
    /// proving the sink a `KreaGenerator` holds is actually written to by a load rather than only
    /// by a test. The tiny fixture is dense, so its inventory is the dense codec — the codec-neutral
    /// half of the same contract.
    ///
    /// # Mutation
    ///
    /// Delete the `facts.publish_optional(...)` line at the end of `load_native_dit_at_dtype`: the
    /// sink stays empty and the `expect` below goes red.
    #[test]
    fn the_native_file_load_publishes_its_checkpoint_facts_into_the_generators_sink() {
        let tmp = tempfile::tempdir().unwrap();
        let (root, source, _) = crate::testfix::tiny_native_transformer_fixture(&tmp);
        let pinned = gen_core::PinnedWeightsFile::pin(&source).unwrap();

        // The generator's end of the seam, cloned BEFORE the load — exactly as `build()` mints it.
        let generator_side = gen_core::CheckpointFactsSink::new();
        let load_side = generator_side.clone();
        assert!(generator_side.is_empty(), "nothing has been read yet");

        load_native_dit_at_dtype(
            &root,
            &pinned,
            &Device::Cpu,
            AdapterLoad::ordinary(&[]),
            None,
            false,
            DType::F32,
            &load_side,
        )
        .expect("the tiny native fixture loads");

        let facts = generator_side
            .facts()
            .expect("the production load path publishes into the sink the generator holds");
        assert_eq!(
            facts
                .source_binding()
                .expect("the pin travels with them")
                .stable_token(),
            format!(
                "tiny-native.safetensors@{}",
                std::fs::metadata(&source).unwrap().len()
            ),
        );
        assert!(
            facts.capability().is_dense_only(),
            "a CPU host executes nothing in its stored packing"
        );
        // Fact 2 is the whole file, compiled by the shared reader: every dense projection of the
        // tiny DiT, in the dense codec, with the file's real byte total.
        let entry = facts
            .source()
            .entries
            .first()
            .expect("the plan compiled a codec inventory");
        assert_eq!(facts.source().tensor_count, entry.tensor_count);
        assert!(entry.tensor_count > 0 && entry.source_bytes > 0);
        assert_eq!(
            entry.planned_native_packed_tensors, 0,
            "nothing is packed here"
        );
        // Fact 3 is measured: since the sc-11045 fix round widened the reader gate from
        // NVFP4-only to every planned single-file native load, a dense native trunk's reads go
        // through the shared logical reader too, so the receipt carries measured dense rows —
        // and, this being a dense file on a dense-only host, nothing native and no demotions.
        assert!(
            !facts.materialized().is_empty(),
            "a planned dense native load measures its reads through the shared reader"
        );
        assert!(facts.materialized().iter().all(|row| row.representation
            == gen_core::checkpoint_facts::ExecutionRepresentation::DenseFallback));
        assert!(facts.receipt().demotions.is_empty());
    }

    /// SW-6135 (E5): a native W4A8 tier is refused upfront, by type and naming the backend, on a
    /// device that cannot execute it — before any projection is constructed. A diff-patch is
    /// refused by class, and a Q4/Q8 request cannot requantize the packed tier.
    #[test]
    fn native_w4a8_tier_is_refused_upfront_off_cuda() {
        let tmp = tempfile::tempdir().unwrap();
        let (root, source, _) = crate::testfix::tiny_native_w4a8_fixture(&tmp);
        let pinned = gen_core::PinnedWeightsFile::pin(&source).unwrap();
        let load = |quant| {
            load_native_dit_at_dtype(
                &root,
                &pinned,
                &Device::Cpu,
                AdapterLoad::ordinary(&[]),
                quant,
                false,
                DType::F32,
                &gen_core::CheckpointFactsSink::new(),
            )
            .err()
            .expect("the W4A8 tier does not load on the CPU")
        };
        let err = load(None);
        assert!(
            matches!(&err, CandleError::Unsupported(m) if m.contains("sm_80") && m.contains("cpu")),
            "{err:?}"
        );
        let err = load(Some(gen_core::Quant::Q8));
        assert!(
            matches!(&err, CandleError::Unsupported(m) if m.contains("requantized")),
            "{err:?}"
        );
        assert!(ensure_w4a8_adapters_supported(&[]).is_ok());
    }

    #[test]
    fn native_file_entrypoint_postchecks_after_provider_payload_consumption() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};

        let tmp = tempfile::tempdir().unwrap();
        let (root, source, _) = crate::testfix::tiny_native_transformer_fixture(&tmp);
        let replacement = tmp.path().join("tiny-native.replacement.safetensors");
        std::fs::copy(&source, &replacement).unwrap();
        let pinned = gen_core::PinnedWeightsFile::pin(&source).unwrap();

        let first_consumed = Arc::new(Barrier::new(2));
        let replacement_done = Arc::new(Barrier::new(2));
        let payload_consumed = Arc::new(AtomicBool::new(false));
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

        let hook_first = Arc::clone(&first_consumed);
        let hook_done = Arc::clone(&replacement_done);
        let hook_consumed = Arc::clone(&payload_consumed);
        NATIVE_DIT_LOAD_TEST_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move |weights, device| {
                let first = weights
                    .get("img_in.weight")?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert!(!first.is_empty());
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
                )?;
                hook_consumed.store(true, Ordering::SeqCst);
                hook_first.wait();
                hook_done.wait();
                Ok(())
            }));
        });

        let result = load_native_dit_at_dtype(
            &root,
            &pinned,
            &Device::Cpu,
            AdapterLoad::ordinary(&[]),
            None,
            false,
            DType::F32,
            &gen_core::CheckpointFactsSink::new(),
        );
        NATIVE_DIT_LOAD_TEST_HOOK.with(|slot| *slot.borrow_mut() = None);
        writer
            .join()
            .unwrap()
            .expect("replace the pinned source mid-load");

        assert!(payload_consumed.load(Ordering::SeqCst));
        let error = result
            .err()
            .expect("mid-load replacement must invalidate the production native-file entrypoint");
        assert!(
            matches!(
                error,
                CandleError::Unsupported(ref reason)
                    if reason.starts_with("artifact seal mismatch after load: ")
            ),
            "unexpected: {error:?}"
        );
    }

    /// `low_res_start` runs steps `0..k` plus the boundary's clean-estimate evaluation at the low
    /// geometry, then `k..M` at the output geometry, and the extra evaluation must not shift the
    /// PAG step window of the output-resolution steps.
    #[test]
    fn turbo_low_res_start_switches_geometry_once_without_shifting_pag_steps() {
        let pag = crate::turbo_pag_capability()
            .resolve(Some(&gen_core::PagConfig {
                scale: 1.0,
                start: Some(0.0),
                stop: Some(0.75),
                ..Default::default()
            }))
            .unwrap();
        let request = GenerationRequest {
            prompt: "a courtyard".into(),
            width: 1024,
            height: 512,
            steps: Some(4),
            seed: Some(7),
            features: gen_core::FeatureParams {
                low_res_start: Some(gen_core::LowResStartSpec::new(2, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let load = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir("/unused".into()));
        let plan = compile_turbo_plan(&crate::descriptor(), &request, Some(&load)).unwrap();
        let low_res = LowResPhase::of(Some(&plan)).expect("active low-res phase");
        assert_eq!(low_res.size, (512, 256));
        let run = gen_core::RenderRun::with_phase_observer(&plan, &request.cancel, None);
        run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
        run.begin_rendering().unwrap();

        let solver = gen_core::sampling::canonical_solver_or_euler(Some(plan.sampler()));
        let total_steps = plan.executed_steps();
        let mut eval_idx = 0usize;
        let mut observed = Vec::new();
        let initial = init_noise(low_res.size.1, low_res.size.0, 7, &Device::Cpu).unwrap();
        let latent = candle_gen::run_flow_sampler_spans(
            Some(plan.sampler()),
            TimestepConvention::Sigma,
            plan.denoise_sigmas(),
            &plan.denoise_spans(),
            Some(&run),
            false,
            initial,
            7,
            &request.cancel,
            &mut |_| {},
            None,
            |x, _| {
                let in_low_phase = low_res.contains(x)?;
                let pag_active = PagStep::for_phase_eval(
                    Some(&pag),
                    &mut eval_idx,
                    solver,
                    total_steps,
                    Some(low_res).filter(|_| in_low_phase),
                )
                .is_some();
                let (_, _, h, w) = x.dims4()?;
                observed.push((h, w, pag_active));
                Ok(x.zeros_like()?)
            },
        )
        .unwrap();

        assert_eq!(latent.dims(), &[1, LATENT_CHANNELS, 64, 128]);
        // PAG covers steps 0..3 of 4: both low steps, the boundary estimate, then step 2 only.
        assert_eq!(
            observed,
            [
                (32, 64, true),
                (32, 64, true),
                (32, 64, true),
                (64, 128, true),
                (64, 128, false),
            ]
        );
    }

    #[test]
    fn turbo_conditioning_prep_finishes_before_planned_denoise() {
        use gen_core::{render::RenderPhaseIdentity, MemoryPhase, PhaseObserver};
        use std::cell::RefCell;

        #[derive(Debug, PartialEq)]
        enum Event {
            Enter(MemoryPhase),
            Prepare,
            Leave(MemoryPhase),
        }

        struct Observer<'a>(&'a RefCell<Vec<Event>>);
        impl PhaseObserver for Observer<'_> {
            fn on_enter_phase(
                &mut self,
                phase: MemoryPhase,
                _identity: &RenderPhaseIdentity,
            ) -> gen_core::Result<()> {
                self.0.borrow_mut().push(Event::Enter(phase));
                Ok(())
            }
            fn on_leave_phase(&mut self, phase: MemoryPhase) -> gen_core::Result<()> {
                self.0.borrow_mut().push(Event::Leave(phase));
                Ok(())
            }
        }

        let request = GenerationRequest {
            prompt: "a courtyard".into(),
            width: 512,
            height: 512,
            steps: Some(2),
            ..Default::default()
        };
        let load = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir("/unused".into()));
        let plan = compile_turbo_plan(&crate::descriptor(), &request, Some(&load)).unwrap();
        let events = RefCell::new(Vec::new());
        let mut observer = Observer(&events);
        let run =
            gen_core::RenderRun::with_phase_observer(&plan, &request.cancel, Some(&mut observer));
        run.begin_conditioning().unwrap();
        assert!(run.begin_rendering().is_err());
        let prepared = complete_turbo_conditioning(Some(&run), &Device::Cpu, || {
            assert_eq!(*events.borrow(), [Event::Enter(MemoryPhase::Conditioning)]);
            events.borrow_mut().push(Event::Prepare);
            Ok(5_u8)
        })
        .unwrap();
        let images = run
            .images(
                &mut |_| {},
                |_| Ok::<_, CandleError>(prepared),
                |_, supplied, _| Ok(supplied),
                |_, supplied, _| Ok(supplied),
            )
            .unwrap();
        assert_eq!(images, [5]);
        assert_eq!(
            *events.borrow(),
            [
                Event::Enter(MemoryPhase::Conditioning),
                Event::Prepare,
                Event::Leave(MemoryPhase::Conditioning),
                Event::Enter(MemoryPhase::Denoise),
                Event::Leave(MemoryPhase::Denoise),
                Event::Enter(MemoryPhase::Decode),
                Event::Leave(MemoryPhase::Decode),
            ]
        );
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn request_scoped_residencies_keep_multiphase_on_the_pinned_native_loader() {
        use candle_gen::gen_core::{AdapterKind, GenerationPhase, PhaseAdapter};
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex};

        struct DropWitness {
            event: &'static str,
            log: Arc<Mutex<Vec<&'static str>>>,
        }
        impl Drop for DropWitness {
            fn drop(&mut self) {
                candle_gen::lock_recover(&self.log).push(self.event);
            }
        }
        struct ResidentHeavy {
            // The render must evaluate this exact DiT, without another loader call.
            dit: Krea2Transformer,
            _release: DropWitness,
        }

        fn write_lora(
            tmp: &tempfile::TempDir,
            file: &str,
            target: &str,
            out_dim: usize,
            sign: f32,
        ) -> PathBuf {
            let path = tmp.path().join(file);
            let down = Tensor::from_vec(vec![0.05f32; 32], (1, 32), &Device::Cpu).unwrap();
            let up = Tensor::from_vec(vec![sign * 0.05f32; out_dim], (out_dim, 1), &Device::Cpu)
                .unwrap();
            candle_gen::candle_core::safetensors::save(
                &HashMap::from([
                    (format!("{target}.lora_A.weight"), down),
                    (format!("{target}.lora_B.weight"), up),
                ]),
                &path,
            )
            .unwrap();
            path
        }

        let tmp = tempfile::tempdir().unwrap();
        let (root, imported, cfg) = crate::testfix::tiny_native_transformer_fixture(&tmp);
        let pinned = gen_core::PinnedWeightsFile::pin(&imported).unwrap();
        assert!(
            !root.join("transformer/model.safetensors").exists(),
            "fixture must make snapshot fallback impossible"
        );

        let adapter_a = AdapterSpec::new(
            write_lora(
                &tmp,
                "phase-a.safetensors",
                "transformer_blocks.0.attn.to_q",
                cfg.q_dim(),
                1.0,
            ),
            1.0,
            AdapterKind::Lora,
        );
        let adapter_b = AdapterSpec::new(
            write_lora(
                &tmp,
                "phase-b.safetensors",
                "transformer_blocks.0.attn.to_k",
                cfg.kv_dim(),
                -1.0,
            ),
            1.0,
            AdapterKind::Lora,
        );
        let all_specs = vec![adapter_a.clone(), adapter_b.clone()];
        let file_pin_spec = gen_core::LoadSpec::new(gen_core::WeightsSource::File(imported))
            .with_component(
                crate::BASE_SNAPSHOT_COMPONENT,
                gen_core::WeightsSource::Dir(root.clone()),
            )
            .with_adapters(all_specs);
        let request = GenerationRequest {
            width: 32,
            height: 32,
            count: 1,
            seed: Some(0x5eed),
            guidance: Some(0.0),
            features: candle_gen::gen_core::FeatureParams {
                phases: Some(vec![
                    GenerationPhase {
                        steps: 1,
                        guidance: None,
                        adapters: vec![PhaseAdapter {
                            adapter: 0,
                            weight: None,
                        }],
                    },
                    GenerationPhase {
                        steps: 1,
                        guidance: None,
                        adapters: vec![
                            PhaseAdapter {
                                adapter: 1,
                                weight: Some(0.75),
                            },
                            PhaseAdapter {
                                adapter: 1,
                                weight: Some(-0.25),
                            },
                        ],
                    },
                    GenerationPhase {
                        steps: 1,
                        guidance: None,
                        adapters: vec![],
                    },
                ]),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan =
            compile_multiphase_plan(&crate::raw_descriptor(), &file_pin_spec, &request).unwrap();

        // Exercise both production residency arms using their real native loader at F32 so
        // CPU Candle can execute the learned fixture in its separately dispatched proof.
        let mut previous_output = None;
        for stage_residency in [false, true] {
            let log = Arc::new(Mutex::new(Vec::new()));
            let text_log = Arc::clone(&log);
            let heavy_log = Arc::clone(&log);
            let heavy_root = root.clone();
            let heavy_pin = pinned.clone();
            let heavy_spec = file_pin_spec.clone();
            let residency = candle_gen::Residency::<DropWitness, ResidentHeavy>::request_scoped(
                move |_| {
                    candle_gen::lock_recover(&text_log).push("load-text");
                    Ok(DropWitness {
                        event: "drop-text",
                        log: Arc::clone(&text_log),
                    })
                },
                move |_, _| {
                    candle_gen::lock_recover(&heavy_log).push("load-heavy");
                    Ok(ResidentHeavy {
                        dit: load_native_dit_at_dtype(
                            &heavy_root,
                            &heavy_pin,
                            &Device::Cpu,
                            AdapterLoad {
                                specs: &heavy_spec.adapters,
                                phase_source: Some(&heavy_spec),
                            },
                            None,
                            false,
                            DType::F32,
                            &gen_core::CheckpointFactsSink::new(),
                        )?,
                        _release: DropWitness {
                            event: "drop-heavy",
                            log: Arc::clone(&heavy_log),
                        },
                    })
                },
            );

            residency
                .stage_driver(
                    None,
                    crate::krea_component_lifetimes(),
                    stage_residency,
                    false,
                )
                .unwrap()
                .run_two_phase(
                    &gen_core::CancelFlag::new(),
                    false,
                    &mut |_| {},
                    |_| {
                        candle_gen::lock_recover(&log).push("encode");
                        Ok(())
                    },
                    |_| {
                        candle_gen::lock_recover(&log).push("materialize-encoding");
                        Ok(())
                    },
                    |heavy, _, _| {
                        candle_gen::lock_recover(&log).push("render");
                        let (_, context, _) = crate::testfix::tiny_batch(&cfg);
                        let context = context.unsqueeze(0)?;
                        let run =
                            gen_core::RenderRun::with_phase_observer(&plan, &request.cancel, None);
                        run.encode(|| Ok::<_, CandleError>(()))?;
                        let adapter_log = Arc::clone(&log);
                        let images = render_multiphase_driver(
                            &heavy.dit,
                            &run,
                            &context,
                            None,
                            &request,
                            &mut |_| {},
                            |phase, selection, dit| {
                                assert!(std::ptr::eq(dit, &heavy.dit));
                                let q = dit.phase_projection_scales(
                                    "transformer_blocks.0.attn.to_q",
                                    selection,
                                );
                                let k = dit.phase_projection_scales(
                                    "transformer_blocks.0.attn.to_k",
                                    selection,
                                );
                                let event = match phase {
                                    0 => {
                                        assert_eq!(q, vec![1.0]);
                                        assert!(k.is_empty());
                                        "materialize-phase-a"
                                    }
                                    1 => {
                                        assert!(q.is_empty());
                                        assert_eq!(k, vec![0.75, -0.25]);
                                        "materialize-phase-b"
                                    }
                                    2 => {
                                        assert!(q.is_empty() && k.is_empty());
                                        "base-only-phase"
                                    }
                                    index => panic!("unexpected phase {index}"),
                                };
                                candle_gen::lock_recover(&adapter_log).push(event);
                            },
                            |latent| {
                                assert_eq!(latent.dims(), &[1, LATENT_CHANNELS, 4, 4]);
                                Ok(latent.flatten_all()?.to_vec1::<f32>()?)
                            },
                        )?;
                        assert_eq!(images.len(), 1);
                        if let Some(previous) = previous_output.as_ref() {
                            assert_eq!(
                                &images[0], previous,
                                "identical model and phase plan across residencies"
                            );
                        }
                        previous_output = images.into_iter().next();
                        Ok(())
                    },
                )
                .unwrap();

            let before_owner_drop = candle_gen::lock_recover(&log).clone();
            let phase_a = before_owner_drop
                .iter()
                .position(|event| *event == "materialize-phase-a")
                .unwrap();
            let phase_b = before_owner_drop
                .iter()
                .position(|event| *event == "materialize-phase-b")
                .unwrap();
            let base = before_owner_drop
                .iter()
                .position(|event| *event == "base-only-phase")
                .unwrap();
            assert!(phase_a < phase_b && phase_b < base);
            assert_eq!(
                before_owner_drop
                    .iter()
                    .filter(|&&event| event == "load-heavy")
                    .count(),
                1
            );
            if stage_residency {
                let text_drop = before_owner_drop
                    .iter()
                    .position(|event| *event == "drop-text")
                    .unwrap();
                let heavy_load = before_owner_drop
                    .iter()
                    .position(|event| *event == "load-heavy")
                    .unwrap();
                let heavy_drop = before_owner_drop
                    .iter()
                    .position(|event| *event == "drop-heavy")
                    .unwrap();
                assert!(text_drop < heavy_load && base < heavy_drop);
            } else {
                assert!(!before_owner_drop.contains(&"drop-text"));
                assert!(!before_owner_drop.contains(&"drop-heavy"));
            }
            drop(residency);
            let after_owner_drop = candle_gen::lock_recover(&log);
            assert!(after_owner_drop.contains(&"drop-text"));
            assert!(after_owner_drop.contains(&"drop-heavy"));
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED pipeline::tests::request_scoped_residencies_keep_multiphase_on_the_pinned_native_loader");
    }

    #[test]
    fn calibration_faults_are_request_local_and_default_path_is_inert() {
        let clean = gen_core::GenerationMemory::default();
        for phase in [
            gen_core::MemoryPhase::Conditioning,
            gen_core::MemoryPhase::Denoise,
            gen_core::MemoryPhase::Decode,
        ] {
            assert!(maybe_inject_calibration_error(clean, phase).is_ok());
            let faulted = gen_core::GenerationMemory {
                calibration_error_phase: Some(phase),
                calibration_fault_harness_authorized: true,
                ..clean
            };
            let error = maybe_inject_calibration_error(faulted, phase)
                .expect_err("the selected calibration phase must fail");
            assert!(error.to_string().contains(&format!("{phase:?}")));
            assert!(
                maybe_inject_calibration_error(clean, phase).is_ok(),
                "a warm follow-up request must not inherit the prior request's fault"
            );
        }
    }

    #[test]
    fn decoding_progress_callback_can_cancel_before_decode_starts() {
        let request = GenerationRequest {
            prompt: "test".to_owned(),
            ..Default::default()
        };
        let cancel = request.cancel.clone();
        let error = enter_decode_boundary(
            &request,
            gen_core::GenerationMemory::default(),
            &mut |progress| {
                assert_eq!(progress, Progress::Decoding);
                cancel.cancel();
            },
        )
        .expect_err("decode-boundary cancellation must be observed");
        assert!(matches!(error, CandleError::Canceled));
    }

    #[test]
    fn decode_loading_cancel_and_fault_prevent_vae_open() {
        use std::cell::Cell;

        for fault in [false, true] {
            let request = GenerationRequest {
                prompt: "test".to_owned(),
                ..Default::default()
            };
            let mut memory = gen_core::GenerationMemory::default();
            if fault {
                memory.authorize_calibration_fault(gen_core::MemoryPhase::Decode);
            }
            let cancel = request.cancel.clone();
            let opens = Cell::new(0usize);
            let error = open_decode_component(
                &request,
                memory,
                &mut |progress| {
                    assert_eq!(progress, Progress::Loading(gen_core::LoadPhase::Renderer));
                    if !fault {
                        cancel.cancel();
                    }
                },
                || {
                    opens.set(opens.get() + 1);
                    Ok(())
                },
            )
            .expect_err("decode loading boundary must stop before the VAE open");
            assert_eq!(opens.get(), 0);
            if fault {
                assert!(error.to_string().contains("Decode"));
            } else {
                assert!(matches!(error, CandleError::Canceled));
            }
        }
    }

    #[test]
    fn loading_progress_callbacks_can_cancel_before_component_loads_start() {
        for (load_phase, memory_phase) in [
            (
                gen_core::LoadPhase::TextEncoder,
                gen_core::MemoryPhase::Conditioning,
            ),
            (
                gen_core::LoadPhase::Renderer,
                gen_core::MemoryPhase::Denoise,
            ),
        ] {
            let request = GenerationRequest {
                prompt: "test".to_owned(),
                ..Default::default()
            };
            let cancel = request.cancel.clone();
            let error = enter_loading_boundary(
                &request,
                gen_core::GenerationMemory::default(),
                load_phase,
                memory_phase,
                &mut |progress| {
                    assert_eq!(progress, Progress::Loading(load_phase));
                    cancel.cancel();
                },
            )
            .expect_err("loading-boundary cancellation must be observed");
            assert!(matches!(error, CandleError::Canceled));
        }
    }

    /// sc-12828: `load_text` stores the Qwen3-VL TE at **bf16**, not f32 — the deliberate, non-default
    /// choice the ~7.6 GB/tier resident saving rides on (the encoder still computes f32 via
    /// `forward_upcast`, bit-identical — see `text_encoder::tests`). Pinned so a revert to an f32 store
    /// (which would silently restore the tax) fails here rather than only showing up in a VRAM probe.
    #[test]
    fn te_is_stored_bf16() {
        assert_eq!(TE_STORE_DTYPE, DType::BF16);
        assert_eq!(DIT_DTYPE, DType::BF16);
    }

    /// sc-12828 H1: `load_te_weights` stores bf16 **only** when the snapshot's TE ships bf16 on disk
    /// (probed from a norm weight); a wider snapshot keeps its f32 store rather than being silently
    /// truncated to bf16. Guards the premise the bit-identity claim rests on.
    #[test]
    fn te_store_falls_back_to_f32_off_bf16_disk() {
        fn write_te(dir: &std::path::Path, dtype: DType) {
            let te = dir.join("text_encoder");
            std::fs::create_dir_all(&te).unwrap();
            let w = Tensor::ones(4usize, DType::F32, &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let mut m = std::collections::HashMap::new();
            m.insert(
                "language_model.layers.0.input_layernorm.weight".to_string(),
                w,
            );
            candle_gen::candle_core::safetensors::save(&m, te.join("model.safetensors")).unwrap();
            std::fs::write(te.join("config.json"), b"{}").unwrap();
        }
        let base_tmp = tempfile::tempdir().unwrap();
        let base = base_tmp.path().to_path_buf();

        let bf = base.join("bf16");
        write_te(&bf, DType::BF16);
        assert_eq!(
            load_te_weights(&bf, &Device::Cpu).unwrap().dtype(),
            DType::BF16,
            "bf16-on-disk TE → bf16 store (the win)"
        );

        let f = base.join("f32");
        write_te(&f, DType::F32);
        assert_eq!(
            load_te_weights(&f, &Device::Cpu).unwrap().dtype(),
            DType::F32,
            "non-bf16 TE → f32 store (never silently truncated)"
        );
    }

    /// F-177 (sc-12089): the PiD student is loaded only when the request will actually decode through
    /// it, so a `Sequential` generate that never asked for PiD does not pay for the student + its
    /// gemma-2-2b caption encoder — per generate, resident through the whole denoise, inside the peak
    /// the path exists to bound.
    ///
    /// The resident loader passes `use_pid = true` unconditionally and that is correct, not an
    /// oversight: it builds one cached set BEFORE any request exists, so the overlay has to be there for
    /// whichever later request wants it.
    #[test]
    fn pid_loads_only_when_the_request_uses_it() {
        let spec = PidWeights {
            checkpoint: gen_core::WeightsSource::File("/pid.safetensors".into()),
            gemma: gen_core::WeightsSource::Dir("/gemma".into()),
        };

        // Opted in at load AND wanted by this request → load it.
        assert!(pid_to_load(Some(&spec), true).is_some());
        // Opted in at load but NOT wanted by this request → skip it. This is the F-177 arm: before the
        // fix this loaded the engine and `resolve_pid_decoder` then returned `None` for it, so not a byte
        // was ever read.
        assert!(pid_to_load(Some(&spec), false).is_none());
        // Never opted in → nothing to load, whatever the request asked for. (`use_pid` with no `pid`
        // spec is `resolve_pid_decoder`'s error to report, not a reason to load anything here.)
        assert!(pid_to_load(None, true).is_none());
        assert!(pid_to_load(None, false).is_none());
    }

    /// SPIKE (sc-8596): all-ones tap weights are an identity reweight (byte-exact), and a per-layer
    /// scalar scales exactly its select-layer slice along axis 2.
    #[test]
    fn apply_tap_weights_scales_layer_axis() {
        // context [b=1, n_tok=2, num_layers=3, hidden=2], all ones.
        let ctx = Tensor::ones((1, 2, 3, 2), DType::F32, &Device::Cpu).unwrap();

        // Identity: all-ones weights reproduce the input.
        let id = apply_tap_weights(&ctx, &[1.0, 1.0, 1.0]).unwrap();
        assert_eq!(
            id.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            ctx.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );

        // Per-layer scale: layer 0 → 2, layer 1 → 0, layer 2 → 0.5, along axis 2 only.
        let out = apply_tap_weights(&ctx, &[2.0, 0.0, 0.5]).unwrap();
        // out[.., layer, ..] equals the weight for that layer (input was all ones).
        let l0 = out
            .narrow(2, 0, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let l1 = out
            .narrow(2, 1, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let l2 = out
            .narrow(2, 2, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(l0.iter().all(|&x| (x - 2.0).abs() < 1e-6));
        assert!(l1.iter().all(|&x| x.abs() < 1e-6));
        assert!(l2.iter().all(|&x| (x - 0.5).abs() < 1e-6));
    }

    /// sc-11878: the single "text style" gain scalar maps to the validated tap ramp — g=1 is a no-op
    /// (all ones), g=1.75 reproduces the spike's early_ramp (1.75→0.25), and out-of-range clamps.
    #[test]
    fn tap_gain_weights_maps_scalar_to_ramp() {
        // g = 1 → all ones (no-op).
        assert_eq!(tap_gain_weights(1.0, 12), vec![1.0; 12]);

        // g = 1.75 → linear ramp 1.75 → 0.25 across 12 taps (the spike's early_ramp).
        let w = tap_gain_weights(1.75, 12);
        assert!((w[0] - 1.75).abs() < 1e-6);
        assert!((w[11] - 0.25).abs() < 1e-6);
        // Monotonically decreasing, centered on 1.0 at the midpoint.
        assert!(w.windows(2).all(|p| p[0] > p[1]));
        assert!((w[0] + w[11] - 2.0).abs() < 1e-6);

        // g = 0.5 → mirror ramp 0.5 → 1.5 (late emphasis).
        let lo = tap_gain_weights(0.5, 12);
        assert!((lo[0] - 0.5).abs() < 1e-6);
        assert!((lo[11] - 1.5).abs() < 1e-6);

        // Clamp: 3.0 → 1.75, 0.0 → 0.25.
        assert!((tap_gain_weights(3.0, 12)[0] - 1.75).abs() < 1e-6);
        assert!((tap_gain_weights(0.0, 12)[0] - 0.25).abs() < 1e-6);

        // Degenerate n.
        assert_eq!(tap_gain_weights(1.5, 1), vec![1.5]);
    }

    /// `maybe_apply_style_gain` is a no-op for `None` and for a gain within 1e-4 of 1.0, and reweights
    /// otherwise (byte-identical to the explicit `apply_tap_weights` with the mapped ramp).
    #[test]
    fn maybe_apply_style_gain_noop_and_apply() {
        let ctx = Tensor::ones((1, 2, 12, 4), DType::F32, &Device::Cpu).unwrap();
        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();

        // None → untouched.
        assert_eq!(
            flat(&maybe_apply_style_gain(ctx.clone(), None).unwrap()),
            flat(&ctx)
        );

        // g ≈ 1 → untouched (no-op fast path).
        assert_eq!(
            flat(&maybe_apply_style_gain(ctx.clone(), Some(1.00005)).unwrap()),
            flat(&ctx)
        );

        // g = 1.5 → equals the explicit ramp apply.
        let got = maybe_apply_style_gain(ctx.clone(), Some(1.5)).unwrap();
        let want = apply_tap_weights(&ctx, &tap_gain_weights(1.5, 12)).unwrap();
        assert_eq!(flat(&got), flat(&want));
    }

    /// A mis-sized weight vector must fail loudly (not silently truncate/broadcast).
    #[test]
    fn apply_tap_weights_rejects_wrong_len() {
        let ctx = Tensor::ones((1, 2, 3, 2), DType::F32, &Device::Cpu).unwrap();
        assert!(apply_tap_weights(&ctx, &[1.0, 1.0]).is_err());
        assert!(apply_tap_weights(&ctx, &[1.0; 4]).is_err());
    }

    /// `image_to_pixels` normalizes an RGB8 image to `[1, 3, H, W]` in `[-1, 1]` and, when the source is
    /// already at the target size, maps pixel `v` → `v/127.5 − 1` per channel with no resample (a mid-gray
    /// 128 → ~0.0039, black 0 → −1, white 255 → +1).
    #[test]
    fn image_to_pixels_normalizes_and_shapes() {
        // 2×2 image, channel-constant: R=0, G=128, B=255.
        let mut px = Vec::new();
        for _ in 0..4 {
            px.extend_from_slice(&[0u8, 128, 255]);
        }
        let im = Image {
            width: 2,
            height: 2,
            pixels: px,
        };
        let t = image_to_pixels(&im, 2, 2, &Device::Cpu).unwrap();
        assert_eq!(t.dims(), &[1, 3, 2, 2]);
        let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // CHW: first 4 = R (−1), next 4 = G (~0), last 4 = B (+1).
        assert!(v[0..4].iter().all(|&x| (x - (-1.0)).abs() < 1e-6));
        assert!(v[4..8].iter().all(|&x| x.abs() < 0.01));
        assert!(v[8..12].iter().all(|&x| (x - 1.0).abs() < 1e-6));
    }

    #[test]
    fn image_to_pixels_rejects_bad_buffer() {
        let im = Image {
            width: 4,
            height: 4,
            pixels: vec![0u8; 10],
        };
        assert!(image_to_pixels(&im, 4, 4, &Device::Cpu).is_err());
    }

    #[test]
    fn reference_count_enforces_fixed_order_cap() {
        // 0 → error (an edit needs a source); 1 and 2 ok; 3 → error (past the image 1 / image 2 cap).
        assert!(check_reference_count(0).is_err());
        assert!(check_reference_count(1).is_ok());
        assert!(check_reference_count(2).is_ok());
        let err = check_reference_count(3).unwrap_err().to_string();
        assert!(err.contains('2'), "names the cap: {err}");
        assert!(
            err.contains("image 1") && err.contains("image 2"),
            "documents order: {err}"
        );
    }

    /// The Krea CFG combine is the reference `cond + g·(cond − uncond)`, not the standard
    /// `uncond + g·Δ`. With cond = 2, uncond = 1 (Δ = 1): g = 1 → 3 (the standard form would give 2 —
    /// exactly `cond` — which is why the shared default `sample_guidance_scale = 1.0` washed previews
    /// out, sc-10009); a larger g pushes further from cond, away from uncond; g = 0 → cond.
    #[test]
    fn cfg_combine_is_reference_offset_by_one() {
        let cond = Tensor::from_vec(vec![2.0f32], (1,), &Device::Cpu).unwrap();
        let uncond = Tensor::from_vec(vec![1.0f32], (1,), &Device::Cpu).unwrap();
        for (g, want) in [(1.0f32, 3.0f32), (3.5, 5.5), (0.0, 2.0)] {
            let v = krea_cfg_combine(&cond, &uncond, g).unwrap();
            let got = v.to_vec1::<f32>().unwrap()[0];
            assert!((got - want).abs() < 1e-5, "g={g}: got {got}, want {want}");
        }
    }

    /// The edit path names the right surface for the PiD decode-seam error (sc-11197): the registered
    /// Raw edit id when undistilled, the distilled Turbo-edit tag when `distilled = true`.
    #[test]
    fn edit_pid_model_id_names_the_surface() {
        assert_eq!(edit_pid_model_id(false), crate::KREA_2_EDIT_ID);
        assert_eq!(edit_pid_model_id(true), crate::KREA_2_TURBO_EDIT_ID);
    }

    /// The image-edit decode seam honors `req.use_pid` exactly like `render` / `render_base` (sc-11197,
    /// F-088). Before the fix `render_edit` never consulted `use_pid` and always decoded with the native
    /// VAE — the descriptor-accepts / render-drops trap. This asserts the shared seam `render_edit` now
    /// calls (`resolve_pid_decoder` with the edit id): `use_pid = true` with no loaded engine is a hard
    /// error (no longer silently dropped), and `use_pid = false` resolves to the native path (`None`).
    #[test]
    fn edit_decode_seam_honors_use_pid() {
        // use_pid requested but no PiD engine loaded → the same hard error the txt2img siblings raise
        // (previously `render_edit` swallowed the flag and returned a native-resolution image).
        let want_pid = GenerationRequest {
            prompt: "make it autumn".into(),
            width: 512,
            height: 512,
            features: candle_gen::gen_core::FeatureParams {
                pid: Some(candle_gen::gen_core::PidParams::enabled()),
                ..Default::default()
            },
            ..Default::default()
        };
        // (`PidDecoder` is not `Debug`, so match the seam result rather than `unwrap_err`.)
        let err =
            match candle_gen_pid::resolve_pid_decoder(None, &want_pid, 0, edit_pid_model_id(false))
            {
                Ok(_) => panic!("use_pid = true with no loaded PiD engine must be a hard error"),
                Err(e) => e.to_string(),
            };
        assert!(
            err.contains(crate::KREA_2_EDIT_ID) && err.contains("use_pid"),
            "use_pid on the edit id must error when unloaded, naming the surface: {err}"
        );

        // use_pid unset → the native QwenVae decode (no decoder resolved), decoupled from any engine.
        let no_pid = GenerationRequest {
            prompt: "make it autumn".into(),
            width: 512,
            height: 512,
            features: candle_gen::gen_core::FeatureParams {
                pid: None,
                ..Default::default()
            },
            ..Default::default()
        };
        let resolved =
            candle_gen_pid::resolve_pid_decoder(None, &no_pid, 0, edit_pid_model_id(false));
        assert!(
            matches!(resolved, Ok(None)),
            "use_pid = false must resolve to the native decode path (None)"
        );
    }

    /// The Raw schedule uses the resolution-dynamic mu (vs Turbo's fixed 1.15): at 1024² the image-token
    /// count is `(1024/16)² = 4096`, so `mu = dynamic_mu(4096) = 0.90625`, and the native (unscheduled)
    /// sigmas match the reference `timesteps(seq_len=4096)` — a descending `[1.0 … 0.0]` of length
    /// `steps + 1`. Distinct from `turbo_sigmas`, confirming Raw is not on the distilled fixed-mu curve.
    #[test]
    fn base_schedule_is_resolution_dynamic() {
        let sig = base_schedule(4, 1024, 1024, None);
        assert_eq!(sig.len(), 5);
        assert_eq!(sig.first().copied(), Some(1.0));
        assert_eq!(sig.last().copied(), Some(0.0));
        // Reference `timesteps(seq_len=4096, steps=4)` at f64 precision (narrowed to the f32 the sampler
        // stores) — the same values schedule.rs asserts for the dynamic-mu path.
        let want = [1.0f64, 0.88130659, 0.71223223, 0.45205718, 0.0];
        for (i, (&g, w)) in sig.iter().zip(want).enumerate() {
            assert!((g as f64 - w).abs() < 1e-5, "sigma[{i}] = {g}, want {w}");
        }
        assert_ne!(
            sig,
            turbo_sigmas(4),
            "Raw dynamic-mu differs from Turbo fixed-mu"
        );
    }

    /// `init_time_step` is the fork's `max(1, floor(steps·strength))` for strength in (0,1], else 0.
    /// Higher strength → later start (closer to the reference); a tiny positive strength still starts at
    /// 1 (never 0, which is txt2img); >1 clamps to full; None / 0 is pure txt2img (start 0).
    #[test]
    fn init_time_step_is_the_fork_convention() {
        assert_eq!(init_time_step(8, None), 0);
        assert_eq!(init_time_step(8, Some(0.0)), 0);
        assert_eq!(init_time_step(8, Some(-0.5)), 0);
        assert_eq!(init_time_step(8, Some(0.5)), 4);
        assert_eq!(init_time_step(8, Some(1.0)), 8);
        // floor(8·0.01) = 0 → clamped up to the minimum denoise start of 1.
        assert_eq!(init_time_step(8, Some(0.01)), 1);
        // strength clamps to 1.0 before the multiply.
        assert_eq!(init_time_step(8, Some(2.0)), 8);
        assert_eq!(init_time_step(52, Some(0.5)), 26);
    }

    /// `add_noise_by_interpolation` is the `(1−σ)·clean + σ·noise` blend: σ=0 → clean, σ=1 → noise,
    /// σ=0.5 → the midpoint.
    #[test]
    fn add_noise_by_interpolation_blends_clean_and_noise() {
        let clean = Tensor::from_vec(vec![2.0f32, 4.0], (2,), &Device::Cpu).unwrap();
        let noise = Tensor::from_vec(vec![0.0f32, 0.0], (2,), &Device::Cpu).unwrap();
        for (sigma, want) in [
            (0.0f32, [2.0f32, 4.0]),
            (1.0, [0.0, 0.0]),
            (0.5, [1.0, 2.0]),
        ] {
            let out = add_noise_by_interpolation(&clean, &noise, sigma).unwrap();
            let got = out.to_vec1::<f32>().unwrap();
            assert!(
                (got[0] - want[0]).abs() < 1e-6 && (got[1] - want[1]).abs() < 1e-6,
                "σ={sigma}: got {got:?}, want {want:?}"
            );
        }
    }

    /// `preprocess_img2img_init` normalizes an RGB8 reference to `[1, 3, H, W]` in `[-1, 1]` (the same
    /// `v/127.5 − 1` mapping as the edit `image_to_pixels`, but the img2img LANCZOS filter), and rejects a
    /// malformed pixel buffer. At the source size it is a no-op resize (R=0 → −1, G=128 → ~0, B=255 → +1).
    #[test]
    fn preprocess_img2img_init_normalizes_and_shapes() {
        let mut px = Vec::new();
        for _ in 0..4 {
            px.extend_from_slice(&[0u8, 128, 255]);
        }
        let im = Image {
            width: 2,
            height: 2,
            pixels: px,
        };
        let t = preprocess_img2img_init(&im, 2, 2, &Device::Cpu).unwrap();
        assert_eq!(t.dims(), &[1, 3, 2, 2]);
        let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(v[0..4].iter().all(|&x| (x - (-1.0)).abs() < 1e-6));
        assert!(v[4..8].iter().all(|&x| x.abs() < 0.01));
        assert!(v[8..12].iter().all(|&x| (x - 1.0).abs() < 1e-6));

        let bad = Image {
            width: 4,
            height: 4,
            pixels: vec![0u8; 10],
        };
        assert!(preprocess_img2img_init(&bad, 4, 4, &Device::Cpu).is_err());
    }

    #[test]
    fn pag_step_window_and_combine_cover_noop_2pass_3pass_and_multiphase() {
        use candle_gen::gen_core::sampling::{canonical_solver_or_euler, step_index_for_eval};
        use candle_gen::gen_core::PagConfig;

        // 8-step Turbo schedule with default window [0.0, 0.75): steps 0..6 active (2-pass),
        // steps 6..8 inactive (1-pass), across both Euler and two-stage solvers (`heun`, `dpmpp_sde`).
        let turbo_cap = crate::turbo_pag_capability();
        let turbo_pag = turbo_cap
            .resolve(Some(&PagConfig {
                scale: 1.2,
                ..Default::default()
            }))
            .unwrap();
        let euler = canonical_solver_or_euler(None);
        let active_turbo: Vec<usize> = (0..8)
            .filter(|&eval_idx| {
                let step_idx = step_index_for_eval(euler, eval_idx, 8);
                PagStep::for_step(Some(&turbo_pag), step_idx, 8).is_some()
            })
            .collect();
        assert_eq!(active_turbo, vec![0, 1, 2, 3, 4, 5]);
        for solver_name in ["heun", "dpmpp_sde"] {
            let solver = canonical_solver_or_euler(Some(solver_name));
            let active_evals: Vec<usize> = (0..16)
                .filter(|&eval_idx| {
                    let step_idx = step_index_for_eval(solver, eval_idx, 8);
                    PagStep::for_step(Some(&turbo_pag), step_idx, 8).is_some()
                })
                .collect();
            assert_eq!(active_evals, (0..12).collect::<Vec<_>>());
        }
        assert_eq!(PagStep::for_step(None, 0, 8), None);
        let turbo_report = turbo_pag.execution_report(8);
        assert_eq!(turbo_report.active_steps, 6);
        assert_eq!(turbo_report.total_steps, 8);
        assert_eq!(turbo_report.layers, vec![14]);

        // `krea_uses_cfg` follows `phase_uses_cfg` (guidance != 0.0): 0.0 is CFG-off (2-pass PAG),
        // whereas 1.0 and 3.5 both run active true CFG (3-pass CFG + PAG).
        assert!(!krea_uses_cfg(0.0));
        assert!(krea_uses_cfg(1.0));
        assert!(krea_uses_cfg(3.5));

        // 2-pass (`cond + scale * (cond - perturbed)`) vs 3-pass (`cfg + scale * (cond - perturbed)`).
        let cond = Tensor::from_vec(vec![3.0f32, -1.0], (2,), &Device::Cpu).unwrap();
        let uncond = Tensor::from_vec(vec![1.0f32, 0.5], (2,), &Device::Cpu).unwrap();
        let perturbed = Tensor::from_vec(vec![2.0f32, -2.0], (2,), &Device::Cpu).unwrap();
        let two_pass = krea_pag_combine(&cond, &cond, &perturbed, 1.5)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(two_pass, vec![4.5, 0.5]);

        // At guidance == 1.0, Krea CFG is active: cond + 1.0*(cond - uncond) = [5.0, -2.5],
        // and 3-pass PAG adds 1.5*(cond - perturbed) = [1.5, 1.5] -> [6.5, -1.0].
        let cfg_one = krea_cfg_combine(&cond, &uncond, 1.0).unwrap();
        let three_pass_one = krea_pag_combine(&cfg_one, &cond, &perturbed, 1.5)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(three_pass_one, vec![6.5, -1.0]);

        let cfg = krea_cfg_combine(&cond, &uncond, 3.5).unwrap();
        let three_pass = krea_pag_combine(&cfg, &cond, &perturbed, 1.5)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(three_pass, vec![11.5, -4.75]);

        let noop = krea_pag_combine(&cfg, &cond, &perturbed, 0.0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(noop, cfg.to_vec1::<f32>().unwrap());

        // Multiphase global schedule [4 + 4 = 8 steps] with PAG window [0.25, 0.75):
        // phase 0 runs steps 0..4 (active at 2, 3), phase 1 runs steps 4..8 (active at 4, 5).
        let raw_cap = crate::raw_pag_capability();
        let mp_pag = raw_cap
            .resolve(Some(&PagConfig {
                scale: 1.5,
                start: Some(0.25),
                stop: Some(0.75),
                ..Default::default()
            }))
            .unwrap();
        let heun = canonical_solver_or_euler(Some("heun"));
        let p0_active: Vec<usize> = (0..8)
            .filter(|&eval_idx| {
                let step_idx = step_index_for_eval(heun, eval_idx, 4);
                PagStep::for_step(Some(&mp_pag), step_idx, 8).is_some()
            })
            .collect();
        let p1_active: Vec<usize> = (0..8)
            .filter(|&eval_idx| {
                let step_idx = 4 + step_index_for_eval(heun, eval_idx, 4);
                PagStep::for_step(Some(&mp_pag), step_idx, 8).is_some()
            })
            .collect();
        assert_eq!(p0_active, vec![4, 5, 6, 7]);
        assert_eq!(p1_active, vec![0, 1, 2, 3]);
        assert_eq!(mp_pag.execution_report(8).active_steps, 4);
    }

    #[test]
    fn chained_pass_heun_override_uses_active_pass_step_coords_for_pag_window() {
        use candle_gen::candle_core::{DType, Device};
        use gen_core::sampling::canonical_solver_or_euler;
        use gen_core::{
            ChainedDenoiseHistoryPolicy, ChainedDenoisePassEntry, ChainedDenoisePassesSpec,
            ChainedDenoiseTransitionMode, FeatureParams, PagConfig, RenderPlan, RenderRun,
        };

        let raw_cap = crate::raw_pag_capability();
        let pag = raw_cap
            .resolve(Some(&PagConfig {
                scale: 2.0,
                start: Some(0.0),
                stop: Some(0.5),
                ..Default::default()
            }))
            .unwrap();
        let req = GenerationRequest {
            prompt: "test".into(),
            width: 64,
            height: 64,
            steps: Some(4),
            seed: Some(7),
            sampler: Some("euler".into()),
            guidance: Some(1.0),
            features: FeatureParams {
                chained_denoise_passes: Some(ChainedDenoisePassesSpec::new(vec![
                    ChainedDenoisePassEntry {
                        steps: Some(4),
                        denoise: Some(1.0),
                        sampler: Some("heun".into()),
                        transition: Some(ChainedDenoiseTransitionMode::Start),
                        history: Some(ChainedDenoiseHistoryPolicy::Reset),
                        ..Default::default()
                    },
                    ChainedDenoisePassEntry {
                        steps: Some(4),
                        denoise: Some(0.5),
                        sampler: Some("heun".into()),
                        transition: Some(ChainedDenoiseTransitionMode::Renoise),
                        history: Some(ChainedDenoiseHistoryPolicy::Reset),
                        ..Default::default()
                    },
                ])),
                ..Default::default()
            },
            ..Default::default()
        };
        let desc = crate::raw_descriptor();
        let sigmas = vec![1.0f32, 0.75, 0.5, 0.25, 0.0];
        let plan = RenderPlan::base_image(
            &desc,
            &req,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 16,
                sampler: "euler",
                guidance: 1.0,
                sigmas: sigmas.clone(),
                executed_steps: 4,
                capture_sigma: 0.0,
            },
        )
        .unwrap();
        let run = RenderRun::with_phase_observer(&plan, &req.cancel, None);
        run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
        run.begin_rendering().unwrap();
        let spans = plan.denoise_spans();
        let canonical_solver = canonical_solver_or_euler(req.sampler.as_deref());
        let total_steps = 4usize;
        let mut eval_idx = 0usize;
        let mut observed: Vec<(Option<(usize, usize)>, bool)> = Vec::new();
        let lat = Tensor::zeros((1, 4, 4, 4), DType::F32, &Device::Cpu).unwrap();

        let _ = candle_gen::run_flow_sampler_spans(
            req.sampler.as_deref(),
            candle_gen::gen_core::sampling::TimestepConvention::Sigma,
            &sigmas,
            &spans,
            Some(&run),
            false,
            lat,
            7,
            &req.cancel,
            &mut |_| {},
            None,
            |x, _timestep| {
                let coords = candle_gen::active_chained_pass_step_coords();
                let pag_active =
                    PagStep::for_eval(Some(&pag), &mut eval_idx, canonical_solver, total_steps)
                        .is_some();
                observed.push((coords, pag_active));
                Ok(x.clone())
            },
        )
        .expect("chained pass-local Heun override must execute through shared sampler");

        // Heun performs 2 evaluations on steps 0, 1, 2 (next_sigma > 0) and 1 on final step 3
        // (next_sigma == 0) -> 7 evaluations per 4-step pass, 14 total.
        // With window [0.0, 0.5) over 4 steps, active outer steps are 0 and 1 (both evals of step 0
        // and both evals of step 1 -> 4 active evals per pass, NOT 2 from request-level Euler!).
        assert_eq!(
            observed.len(),
            14,
            "expected 7 Heun evals per pass x 2 passes"
        );
        let pass0 = &observed[..7];
        let pass1 = &observed[7..];
        let expected_pass = vec![
            (Some((0, 4)), true),
            (Some((0, 4)), true),
            (Some((1, 4)), true),
            (Some((1, 4)), true),
            (Some((2, 4)), false),
            (Some((2, 4)), false),
            (Some((3, 4)), false),
        ];
        assert_eq!(pass0, expected_pass.as_slice(), "pass 0 PAG coordinates");
        assert_eq!(pass1, expected_pass.as_slice(), "pass 1 PAG coordinates");
        assert_eq!(
            eval_idx, 0,
            "chained execution must not rely on persistent eval_idx"
        );
        assert_eq!(candle_gen::active_chained_pass_step_coords(), None);
    }
}

#[cfg(test)]
mod execution_policy_tests {
    use super::*;
    #[test]
    fn execution_style_gain_records_effective_noop_and_override() {
        let report = |gain| {
            candle_gen::testkit::execution_policy(|| {
                effective_style_gain(gain);
            })
        };
        assert_eq!(report(None), report(Some(1.00005)));
        assert_ne!(report(None), report(Some(0.75)));
    }
}
