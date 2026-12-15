//! Ideogram 4 text-to-image **and edit** pipeline: Qwen3-VL text encode → flow-matching denoise →
//! latent de-normalize + (ph,pw,c) unpatchify + VAE decode. Port of `mlx-gen-ideogram`'s
//! `Ideogram4Pipeline` (T2I + the sc-6303/6330 img2img/Remix + mask inpaint edit, sc-6598).
//!
//! **Edit (img2img / mask inpaint).** With an [`EditInit`] (a source `Reference` + optional `Mask`),
//! the denoise starts from the VAE-encoded source latent noised to a strength-derived step instead of
//! pure noise (img2img / Remix); an optional latent-grid mask additionally pins the keep region
//! (mask 0) to the source re-noised to each step's σ while regenerating the white region (mask 1) —
//! masked img2img inpaint on the same flow-match loop. With no [`EditInit`] the path is identical to
//! the original text-to-image render.
//!
//! Two denoise modes share the loop, selected by whether the **unconditional** DiT is present:
//! * **Quality (asymmetric CFG, default)** — the conditional DiT runs over the full `[text ; image]`
//!   sequence; the unconditional DiT runs over the **image-only** slice with zeroed conditioning.
//!   Per step `v = g·pos_v + (1−g)·neg_v` (guidance drops to 3.0 for the final 3 polish steps).
//! * **Turbo (CFG-free single DiT)** — `uncond` is `None` and the conditional DiT carries the ostris
//!   TurboTime LoRA (merged at load via [`load_components_turbo`]); per step `v = pos_v`, few-step.
//!
//! The VAE is reused from `candle-gen-flux2` (`AutoencoderKLFlux2`), but Ideogram packs the 128
//! transformer channels as `(ph,pw,c)` (c innermost) vs FLUX.2's `(c,ph,pw)`, so the bn-denorm +
//! unpatchify are done here (via [`Flux2Vae::bn_stats`] / [`Flux2Vae::decode_latent`]) rather than
//! flux2's `decode_packed`.

use std::path::Path;

use candle_gen::candle_core::{DType, Device, IndexOp, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::driver::{
    run_candle_driver_slices, DriverEvaluationKind, DriverRefusalReasons, DriverRunState,
    DriverStepInfo, DriverSupport, FamilyDriver, SliceInput, SliceSpec, StepHooks,
};
use candle_gen::gen_core::imageops::{resize_lanczos_u8, resize_nearest_u8};
use candle_gen::gen_core::nag::AttnNag;
use candle_gen::gen_core::sampling::init_time_step;
use candle_gen::gen_core::{
    self, AdapterSpec, CancelFlag, Conditioning, GenerationRequest, Image, NagConfig, PidWeights,
    Progress,
};
use candle_gen::{CandleError, Result as CResult};
use candle_gen_flux2::vae::Flux2Vae;
use candle_gen_pid::{PidDecoder, PidEngine};
use gen_core_tokenizer::{ChatTemplate, TextTokenizer, TokenizerConfig};
use rand::rngs::StdRng;
use rand::SeedableRng;

/// The PiD backbone (latent-space) tag for Ideogram (epic 7840 / sc-7853). Ideogram 4 reuses the
/// FLUX.2 VAE, so its latent space is `flux2` — but its DiT packs the 128 channels in `(ph,pw,c)`
/// order (c innermost) vs FLUX.2's canonical `(c,ph,pw)`, so the decode branch reconstructs the
/// canonical packed BN-normalized latent the `flux2` student trained on before handing it to PiD.
const PID_BACKBONE: &str = "flux2";

pub(crate) mod dev;
pub(crate) mod magic_prompt;

use crate::config::{
    Ideogram4DitConfig, Ideogram4TextEncoderConfig, DEFAULT_GUIDANCE, DEFAULT_IMG2IMG_STRENGTH,
    DEFAULT_INPAINT_STRENGTH, DEFAULT_STEPS, DEFAULT_TURBO_STEPS, EXTRACTED_LAYERS,
    MAX_TEXT_TOKENS, MODEL_ID, MODEL_ID_TURBO, PAD_TOKEN_ID, TURBO_LORA_FILE, TURBO_LORA_SCALE,
};
use crate::scheduler::{make_step_intervals, preset_mu_std, LogitNormalSchedule};
use crate::text_encoder::Ideogram4TextEncoder;
use crate::transformer::{
    model::{HostConditioningIdentity, PreparedConditioning},
    Ideogram4Transformer,
};

/// The conditional DiT is the bottleneck — bf16. The Qwen3-VL encoder **computes f32** but its weights
/// are **stored bf16** ([`TE_STORE_DTYPE`], sc-12828); the VAE runs f32.
const DIT_DTYPE: DType = DType::BF16;
/// f32 for the VAE build (decode-precision-sensitive) and the zero `llm` context (which must match the
/// encoder's f32 output). NOT the TE weight store — see [`TE_STORE_DTYPE`].
const ENC_DTYPE: DType = DType::F32;
/// The Qwen3-VL-8B text-encoder weight **storage** dtype (sc-12828). The encoder still computes f32
/// (it upcasts the embedding and each projection via `forward_upcast`, RMSNorm weights loaded f32), so
/// bf16 storage is bit-identical to an f32 store — the disk weights are bf16 — at half the ~16 GB
/// resident TE. Applied by [`te_store_dtype`] only when the snapshot's TE is bf16 on disk (else f32,
/// never truncated). Only the `text_encoder` VarBuilder loads at this dtype; the VAE and the llm-zeros
/// context stay [`ENC_DTYPE`] (f32).
const TE_STORE_DTYPE: DType = DType::BF16;

/// patch (2) × VAE scale (8) — height/width must be a multiple of this (=16).
const PATCH_AE: u32 = 16;
const IMAGE_POSITION_OFFSET: i64 = 65536;
const LLM_TOKEN_INDICATOR: i64 = 3;
const OUTPUT_IMAGE_INDICATOR: i64 = 2;
/// The final `POLISH_STEPS` low-noise steps use the reduced `POLISH_GUIDANCE` (the reference
/// `DEFAULT_GUIDANCE_SCHEDULE`); a constant high guidance over-cooks the detail steps.
const POLISH_STEPS: usize = 3;
const POLISH_GUIDANCE: f32 = 3.0;

/// The loaded Ideogram 4 components.
pub struct Components {
    cond: Ideogram4Transformer,
    /// The unconditional DiT (asymmetric-CFG negative branch). `None` for turbo.
    uncond: Option<Ideogram4Transformer>,
    te: Ideogram4TextEncoder,
    vae: Flux2Vae,
    /// Qwen3-VL tokenizer, loaded+parsed **once** at component load and reused across every prompt
    /// encode (sc-8991 / F-011) instead of re-parsing `tokenizer.json` per request.
    tokenizer: TextTokenizer,
    dit: Ideogram4DitConfig,
    /// Optional NVIDIA PiD super-resolving decoder (epic 7840 / sc-7853), loaded once when the model
    /// was loaded with `LoadSpec::pid`. `None` ⇒ the native `Flux2Vae` decode (the default path).
    pid: Option<PidEngine>,
    turbo_lora_report: Option<crate::adapters::TurboLoraReport>,
}

struct TextComponents {
    te: Ideogram4TextEncoder,
    tokenizer: TextTokenizer,
}

struct DenoiseComponents {
    cond: Ideogram4Transformer,
    uncond: Option<Ideogram4Transformer>,
    dit: Ideogram4DitConfig,
}

struct SynchronizedPhase<T> {
    component: Option<T>,
    device: Device,
    label: &'static str,
}

impl<T> SynchronizedPhase<T> {
    fn new(component: T, device: Device, label: &'static str) -> Self {
        Self {
            component: Some(component),
            device,
            label,
        }
    }

    fn release(mut self) -> CResult<()> {
        let component = self
            .component
            .take()
            .expect("phase component remains available before release");
        crate::synchronized_release(component, || {
            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            )
        })
        .map_err(|error| {
            CandleError::Msg(format!(
                "ideogram: synchronize {} before release: {error}",
                self.label
            ))
        })
    }
}

impl<T> std::ops::Deref for SynchronizedPhase<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        self.component
            .as_ref()
            .expect("phase component remains available before release")
    }
}

impl<T> Drop for SynchronizedPhase<T> {
    fn drop(&mut self) {
        if self.component.is_none() {
            return;
        }
        if let Some(component) = self.component.take() {
            let _ = crate::synchronized_release(component, || {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
            });
        }
    }
}

impl Components {
    /// Structured TurboTime adapter-install outcome. `None` for the quality pipeline, which has no
    /// bundled adapter; `Some` for turbo loads.
    pub fn turbo_lora_report(&self) -> Option<crate::adapters::TurboLoraReport> {
        self.turbo_lora_report
    }
}

fn load_text_components(root: &Path, device: &Device) -> CResult<TextComponents> {
    let cfg = Ideogram4TextEncoderConfig::qwen3_vl_8b();

    Ok(TextComponents {
        te: Ideogram4TextEncoder::new(
            &cfg,
            &EXTRACTED_LAYERS,
            MAX_TEXT_TOKENS,
            component_vb(root, "text_encoder", te_store_dtype(root, device), device)?,
        )?,
        tokenizer: build_tokenizer(root)?,
    })
}

fn load_denoise_components(
    root: &Path,
    turbo: bool,
    adapters: &[AdapterSpec],
    device: &Device,
    memory: gen_core::GenerationMemory,
) -> CResult<DenoiseComponents> {
    let dit = Ideogram4DitConfig::v4();
    let cond_w = crate::loader::Weights::from_dir(&root.join("transformer"), device, DIT_DTYPE)?;
    let window = memory.stream_transformer_blocks.then(|| {
        memory
            .transformer_window_size
            .unwrap_or(crate::memory_strategy::TRANSFORMER_WINDOW_SIZE) as usize
    });
    let mut cond = if let Some(window) = window {
        Ideogram4Transformer::load_streamed(
            cond_w,
            &dit,
            window,
            turbo.then(|| root.join(TURBO_LORA_FILE)).as_deref(),
            adapters,
        )?
    } else {
        Ideogram4Transformer::load(&cond_w, &dit)?
    };
    let uncond = if turbo {
        if window.is_none() {
            crate::adapters::install_turbo_lora_additive_with_report(
                &mut cond,
                &root.join(TURBO_LORA_FILE),
                TURBO_LORA_SCALE,
            )?;
            candle_gen::quant::install_dotted_adapters(
                "ideogram turbo",
                adapters,
                device,
                |visitor| cond.visit_adaptable_mut(visitor),
            )?;
        }
        None
    } else {
        if window.is_none() {
            candle_gen::quant::install_dotted_adapters(
                "ideogram quality conditional",
                adapters,
                device,
                |visitor| cond.visit_adaptable_mut(visitor),
            )?;
        }
        let uncond_w = crate::loader::Weights::from_dir(
            &root.join("unconditional_transformer"),
            device,
            DIT_DTYPE,
        )?;
        let mut uncond = if let Some(window) = window {
            Ideogram4Transformer::load_streamed(uncond_w, &dit, window, None, adapters)?
        } else {
            Ideogram4Transformer::load(&uncond_w, &dit)?
        };
        if window.is_none() {
            candle_gen::quant::install_dotted_adapters(
                "ideogram quality unconditional",
                adapters,
                device,
                |visitor| uncond.visit_adaptable_mut(visitor),
            )?;
        }
        Some(uncond)
    };
    Ok(DenoiseComponents { cond, uncond, dit })
}

fn load_vae(root: &Path, device: &Device) -> CResult<Flux2Vae> {
    Ok(Flux2Vae::new_with_encoder(component_vb(
        root, "vae", ENC_DTYPE, device,
    )?)?)
}

fn tokenize(tokenizer: &TextTokenizer, prompt: &str) -> CResult<Vec<i32>> {
    let ids = tokenizer
        .encode_chat_ids(prompt, false)
        .map_err(|error| CandleError::Msg(format!("ideogram: tokenize: {error}")))?;
    if ids.len() > MAX_TEXT_TOKENS {
        return Err(CandleError::Msg(format!(
            "ideogram: prompt has {} tokens, exceeds max_text_tokens={MAX_TEXT_TOKENS}",
            ids.len()
        )));
    }
    Ok(ids)
}

fn encode_prompt(text: &TextComponents, ids: &[i32], device: &Device) -> CResult<Tensor> {
    encode_prompt_ids(&text.te, ids, device)
}

fn encode_prompt_ids(text: &Ideogram4TextEncoder, ids: &[i32], device: &Device) -> CResult<Tensor> {
    let ids_u32 = ids.iter().map(|&id| id as u32).collect::<Vec<_>>();
    let id_tensor = Tensor::from_vec(ids_u32, (1, ids.len()), device)?;
    let attn = Tensor::ones((1, ids.len()), DType::U32, device)?;
    Ok(text.prompt_embeds(&id_tensor, &attn)?)
}

/// Build the Ideogram tokenizer from `root/tokenizer/tokenizer.json` **once** (sc-8991 / F-011).
/// Byte-identical [`TokenizerConfig`] to the old per-encode load, so the cached ids match.
pub(crate) fn build_tokenizer(root: &Path) -> CResult<TextTokenizer> {
    build_tokenizer_file(&root.join("tokenizer/tokenizer.json"))
}

pub(crate) fn build_tokenizer_file(path: &Path) -> CResult<TextTokenizer> {
    TextTokenizer::from_file(
        path,
        TokenizerConfig {
            max_length: MAX_TEXT_TOKENS,
            pad_token_id: PAD_TOKEN_ID,
            chat_template: ChatTemplate::QwenInstruct,
            pad_to_max_length: false,
        },
    )
    .map_err(|e| CandleError::Msg(format!("ideogram: load tokenizer: {e}")))
}

fn component_vb(
    root: &Path,
    sub: &str,
    dtype: DType,
    device: &Device,
) -> CResult<VarBuilder<'static>> {
    let dir = root.join(sub);
    if !dir.is_dir() {
        return candle_gen::component_vb(root, sub, dtype, device, "ideogram");
    }
    let plan = crate::weight_plan::component_load_plan(sub);
    let source = candle_gen::gen_core::WeightsSource::Dir(dir);
    let cancel = candle_gen::gen_core::CancelFlag::default();
    let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
    let (vb, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
        &plan,
        sub,
        &source,
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| candle_gen::component_vb(root, sub, dtype, device, "ideogram"),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |vb, receipt| Ok((vb, receipt)),
    )?;
    Ok(vb)
}

/// The TE weight **store** dtype for this snapshot (sc-12828): [`TE_STORE_DTYPE`] (bf16) when the
/// Qwen3-VL text encoder ships bf16 on disk — the hosted case, where the f32 compute upcasts it
/// losslessly and the resident TE halves — else f32, so a snapshot whose TE is a wider dtype is never
/// silently truncated (the encoder computes f32 either way; only the footprint differs). Probed from
/// one tiny norm weight in the `text_encoder` shards (the bit-identity of bf16-store rests on the disk
/// weights already being bf16).
fn te_store_dtype(root: &Path, device: &Device) -> DType {
    let dir = root.join("text_encoder");
    let disk_is_bf16 = candle_gen::sorted_safetensors(&dir, "ideogram")
        .ok()
        .and_then(|files| candle_gen::mmap_safetensors_multi(&files).ok())
        .and_then(|st| {
            st.load("language_model.layers.0.input_layernorm.weight", device)
                .ok()
        })
        .map(|t| t.dtype() == TE_STORE_DTYPE)
        .unwrap_or(false);
    if disk_is_bf16 {
        TE_STORE_DTYPE
    } else {
        DType::F32
    }
}

/// Load all components from a candle-readable (bf16) Ideogram 4 snapshot dir (`transformer/`,
/// `unconditional_transformer/`, `text_encoder/`, `vae/`, `tokenizer/`) — the quality (asymmetric
/// CFG) mode.
pub fn load_components(
    root: &Path,
    device: &Device,
    pid_spec: Option<&PidWeights>,
    adapters: &[AdapterSpec],
) -> CResult<Components> {
    let dit = Ideogram4DitConfig::v4();
    let te_cfg = Ideogram4TextEncoderConfig::qwen3_vl_8b();

    let cond = crate::loader::Weights::from_dir(&root.join("transformer"), device, DIT_DTYPE)?;
    let mut cond = Ideogram4Transformer::load(&cond, &dit)?;
    candle_gen::quant::install_dotted_adapters(
        "ideogram quality conditional",
        adapters,
        device,
        |visitor| cond.visit_adaptable_mut(visitor),
    )?;

    let uncond = crate::loader::Weights::from_dir(
        &root.join("unconditional_transformer"),
        device,
        DIT_DTYPE,
    )?;
    let mut uncond = Ideogram4Transformer::load(&uncond, &dit)?;
    candle_gen::quant::install_dotted_adapters(
        "ideogram quality unconditional",
        adapters,
        device,
        |visitor| uncond.visit_adaptable_mut(visitor),
    )?;
    let uncond = Some(uncond);

    let te = Ideogram4TextEncoder::new(
        &te_cfg,
        &EXTRACTED_LAYERS,
        MAX_TEXT_TOKENS,
        component_vb(root, "text_encoder", te_store_dtype(root, device), device)?,
    )?;
    // With the encoder (img2img/edit needs `vae.encode`); the encoder adds only ~the decoder's worth
    // of weights on top of the multi-GB DiTs, so it is always loaded — a Generator serves both T2I and
    // edit requests and does not know which at load time.
    let vae = Flux2Vae::new_with_encoder(component_vb(root, "vae", ENC_DTYPE, device)?)?;

    Ok(Components {
        cond,
        uncond,
        te,
        vae,
        tokenizer: build_tokenizer(root)?,
        dit,
        pid: load_pid(pid_spec, device)?,
        turbo_lora_report: None,
    })
}

/// Load the optional PiD super-resolving decoder once (epic 7840 / sc-7853) when the caller opted in
/// via `LoadSpec::pid`; Ideogram shares the FLUX.2 VAE latent space (`flux2` student). `None` keeps the
/// byte-exact native `Flux2Vae` decode.
fn load_pid(pid_spec: Option<&PidWeights>, device: &Device) -> CResult<Option<PidEngine>> {
    match pid_spec {
        Some(spec) => Ok(Some(PidEngine::from_spec(spec, PID_BACKBONE, device)?)),
        None => Ok(None),
    }
}

/// Load the **turbo** components: the conditional DiT with the bundled TurboTime LoRA merged in (no
/// unconditional DiT). CFG-free single-DiT few-step path.
pub fn load_components_turbo(
    root: &Path,
    device: &Device,
    pid_spec: Option<&PidWeights>,
    adapters: &[AdapterSpec],
) -> CResult<Components> {
    let dit = Ideogram4DitConfig::v4();
    let te_cfg = Ideogram4TextEncoderConfig::qwen3_vl_8b();

    let cond_w = crate::loader::Weights::from_dir(&root.join("transformer"), device, DIT_DTYPE)?;
    // Build the DiT with its base (dense or packed) loaded straight from the mmap, then attach the
    // bundled TurboTime LoRA as forward-time additive residuals (sc-11104). The base is never mutated —
    // it stays a clean disk-backed mmap the offload/eviction machinery can drop and restore cheaply, and
    // a packed q4/q8 base keeps its footprint. The residual equals a fold `(W+δ)·x` to f32 tolerance.
    let mut cond = Ideogram4Transformer::load(&cond_w, &dit)?;
    let adapter_report = crate::adapters::install_turbo_lora_additive_with_report(
        &mut cond,
        &root.join(TURBO_LORA_FILE),
        TURBO_LORA_SCALE,
    )?;
    candle_gen::quant::install_dotted_adapters("ideogram turbo", adapters, device, |visitor| {
        cond.visit_adaptable_mut(visitor)
    })?;

    let te = Ideogram4TextEncoder::new(
        &te_cfg,
        &EXTRACTED_LAYERS,
        MAX_TEXT_TOKENS,
        component_vb(root, "text_encoder", te_store_dtype(root, device), device)?,
    )?;
    // With the encoder (img2img/edit needs `vae.encode`); the encoder adds only ~the decoder's worth
    // of weights on top of the multi-GB DiTs, so it is always loaded — a Generator serves both T2I and
    // edit requests and does not know which at load time.
    let vae = Flux2Vae::new_with_encoder(component_vb(root, "vae", ENC_DTYPE, device)?)?;

    Ok(Components {
        cond,
        uncond: None,
        te,
        vae,
        tokenizer: build_tokenizer(root)?,
        dit,
        pid: load_pid(pid_spec, device)?,
        turbo_lora_report: Some(adapter_report),
    })
}

impl Components {
    /// Tokenize a prompt to `input_ids` exactly as the reference `_tokenize`: the Qwen3-VL single-user
    /// chat template, `add_special_tokens=false`. Rejects > `MAX_TEXT_TOKENS`.
    fn tokenize(&self, prompt: &str) -> CResult<Vec<i32>> {
        let ids = self
            .tokenizer
            .encode_chat_ids(prompt, false)
            .map_err(|e| CandleError::Msg(format!("ideogram: tokenize: {e}")))?;
        if ids.len() > MAX_TEXT_TOKENS {
            return Err(CandleError::Msg(format!(
                "ideogram: prompt has {} tokens, exceeds max_text_tokens={MAX_TEXT_TOKENS}",
                ids.len()
            )));
        }
        Ok(ids)
    }

    /// Prepare the per-request [`EditInit`] (img2img / inpaint): VAE-encode the source once and build
    /// the optional latent-grid mask. Reused across the per-seed count loop (seed-independent).
    fn prepare_edit(
        &self,
        source: &Image,
        mask: Option<&Image>,
        strength: f32,
        height: u32,
        width: u32,
        device: &Device,
    ) -> CResult<EditInit> {
        prepare_edit_with_vae(&self.vae, source, mask, strength, height, width, device)
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_edit_with_vae(
    vae: &Flux2Vae,
    source: &Image,
    mask: Option<&Image>,
    strength: f32,
    height: u32,
    width: u32,
    device: &Device,
) -> CResult<EditInit> {
    let grid_h = (height / PATCH_AE) as usize;
    let grid_w = (width / PATCH_AE) as usize;
    let pre = preprocess_source_image(source, width, height, device)?;
    let enc = vae.encode(&pre)?;
    crate::observe_component_precision("vae_encoder", enc.device(), enc.dtype());
    let packed = enc
        .reshape((1, 32, grid_h, 2, grid_w, 2))?
        .permute((0, 2, 4, 3, 5, 1))?
        .contiguous()?
        .reshape((1, grid_h * grid_w, 128))?;
    let (bn_std, bn_mean) = vae.bn_stats();
    let z0 = packed
        .broadcast_sub(&bn_mean.reshape((1, 1, 128))?)?
        .broadcast_div(&bn_std.reshape((1, 1, 128))?)?;
    let mask = mask
        .map(|image| preprocess_mask_packed(image, width, height, device))
        .transpose()?;
    Ok(EditInit { z0, mask, strength })
}

/// Render `req.count` images for `req`.
pub fn render(
    comps: &Components,
    req: &GenerationRequest,
    device: &Device,
    on_progress: &mut dyn FnMut(Progress),
) -> CResult<Vec<Image>> {
    // Turbo (no unconditional DiT) defaults to the few-step count; quality to 48.
    let default_steps = if comps.uncond.is_none() {
        DEFAULT_TURBO_STEPS
    } else {
        DEFAULT_STEPS
    };
    let steps = req
        .steps
        .map(|s| s as usize)
        .unwrap_or(default_steps as usize);
    let guidance = req.guidance.unwrap_or(DEFAULT_GUIDANCE);
    candle_gen::execution::policy("ideogram/pipeline/guidance", format!("{guidance:?}").into());
    let base_seed = req.seed.unwrap_or_else(gen_core::default_seed);

    let ids = comps.tokenize(&req.prompt)?;
    let num_text = ids.len();
    if num_text == 0 {
        return Err(CandleError::Msg(
            "ideogram: empty prompt token sequence".into(),
        ));
    }

    // Edit (img2img / inpaint): resolve a source `Reference` (+ optional `Mask`) and VAE-encode the
    // source once (seed-independent). `None` → the text-to-image path (identical to before).
    let edit = match resolve_edit(req)? {
        Some((source, mask, strength)) => {
            Some(comps.prepare_edit(source, mask, strength, req.height, req.width, device)?)
        }
        None => None,
    };

    // Resolve the decode seam once for the whole batch (epic 7840 / sc-7853): a per-generation PiD
    // decoder bound to this prompt when `req.use_pid` is set (errors if requested but not loaded), else
    // `None` → the native Flux2Vae decode. Shared across `count` images (same prompt). The engine id is
    // turbo vs quality per whether the unconditional DiT is present.
    let model_id = if comps.uncond.is_none() {
        crate::config::MODEL_ID_TURBO
    } else {
        crate::config::MODEL_ID
    };
    let pid_decoder =
        candle_gen_pid::resolve_pid_decoder(comps.pid.as_ref(), req, base_seed, model_id)?;

    let ids_u32 = ids.iter().map(|&id| id as u32).collect::<Vec<_>>();
    let id_tensor = Tensor::from_vec(ids_u32, (1, ids.len()), device)?;
    let attn = Tensor::ones((1, ids.len()), DType::U32, device)?;
    let te_out = comps.te.prompt_embeds(&id_tensor, &attn)?;
    let nag = req.active_nag();
    let nag_text = match req
        .negative_conditioning_prompt(false)
        .filter(|_| nag.is_some())
    {
        Some(negative) => Some(encode_prompt_ids(
            &comps.te,
            &comps.tokenize(negative)?,
            device,
        )?),
        None => None,
    };
    candle_gen::for_each_image_seed(base_seed, req.count, |seed| {
        let z = denoise(
            &comps.cond,
            comps.uncond.as_ref(),
            &comps.dit,
            &te_out,
            Some(comps.vae.bn_stats()),
            &ids,
            req,
            steps,
            guidance,
            seed,
            edit.as_ref(),
            nag_text_of(nag, nag_text.as_ref()),
            device,
            on_progress,
        )?;
        on_progress(Progress::Decoding);
        decode(
            comps,
            &z,
            req.width,
            req.height,
            pid_decoder.as_ref(),
            req.memory.unwrap_or_default(),
        )
    })
}

/// Request-authoritative phase residency for Ideogram Base and Turbo. Conditioning, optional source
/// encode, denoise, and decode are independently loaded and synchronously released. Base opens both
/// DiT stacks only in the denoise phase; Turbo opens its DiT with the mandatory bundled residual and
/// then installs the ordered user stack. A warm resident cache is never repopulated from these
/// request-local components.
#[allow(clippy::too_many_arguments)]
pub fn render_staged(
    root: &Path,
    turbo: bool,
    pid_spec: Option<&PidWeights>,
    adapters: &[AdapterSpec],
    req: &GenerationRequest,
    device: &Device,
    on_progress: &mut dyn FnMut(Progress),
) -> CResult<Vec<Image>> {
    candle_gen::check_cancel(&req.cancel)?;
    let default_steps = if turbo {
        DEFAULT_TURBO_STEPS
    } else {
        DEFAULT_STEPS
    };
    let steps = req
        .steps
        .map(|steps| steps as usize)
        .unwrap_or(default_steps as usize);
    let guidance = req.guidance.unwrap_or(DEFAULT_GUIDANCE);
    candle_gen::execution::policy("ideogram/pipeline/guidance", format!("{guidance:?}").into());
    let base_seed = req.seed.unwrap_or_else(gen_core::default_seed);

    let text = SynchronizedPhase::new(
        load_text_components(root, device)?,
        device.clone(),
        "conditioning components",
    );
    let ids = tokenize(&text.tokenizer, &req.prompt)?;
    if ids.is_empty() {
        return Err(CandleError::Msg(
            "ideogram: empty prompt token sequence".into(),
        ));
    }
    let nag = req.active_nag();
    let negative_ids = req
        .negative_conditioning_prompt(false)
        .filter(|_| nag.is_some())
        .map(|negative| tokenize(&text.tokenizer, negative))
        .transpose()?;
    let (te_out, nag_text) = candle_gen::gen_core::with_prompt_encoding(on_progress, || {
        let te_out = encode_prompt(&text, &ids, device)?;
        let nag_text = negative_ids
            .as_deref()
            .map(|ids| encode_prompt(&text, ids, device))
            .transpose()?;
        Ok::<_, CandleError>((te_out, nag_text))
    })?;
    text.release()?;

    candle_gen::check_cancel(&req.cancel)?;
    let resolved_edit = resolve_edit(req)?;
    // Source encoding is genuinely optional. Preview and PiD conversion also need the VAE's tiny
    // BN tensors before decode, so those request axes intentionally stage the VAE here and clone
    // only the statistics before synchronized release. Plain native T2I skips this phase entirely.
    let needs_encode_phase = resolved_edit.is_some() || req.preview.is_active() || req.use_pid();
    let (edit, mut preview_stats) = if needs_encode_phase {
        let encode = SynchronizedPhase::new(
            load_vae(root, device)?,
            device.clone(),
            "optional VAE encode components",
        );
        let (bn_std, bn_mean) = encode.bn_stats();
        let stats = Some((bn_std.clone(), bn_mean.clone()));
        let edit = match resolved_edit {
            Some((source, mask, strength)) => Some(prepare_edit_with_vae(
                &encode, source, mask, strength, req.height, req.width, device,
            )?),
            None => None,
        };
        encode.release()?;
        (edit, stats)
    } else {
        (None, None)
    };

    candle_gen::check_cancel(&req.cancel)?;
    let denoise_components = SynchronizedPhase::new(
        load_denoise_components(
            root,
            turbo,
            adapters,
            device,
            req.memory.unwrap_or_default(),
        )?,
        device.clone(),
        "denoise components",
    );
    let mut latents = Vec::with_capacity(req.count as usize);
    for index in 0..req.count {
        candle_gen::check_cancel(&req.cancel)?;
        let seed = base_seed.wrapping_add(u64::from(index));
        candle_gen::execution::draw("image_initial_noise", seed, index as usize);
        latents.push(denoise(
            &denoise_components.cond,
            denoise_components.uncond.as_ref(),
            &denoise_components.dit,
            &te_out,
            preview_stats.as_ref().map(|(std, mean)| (std, mean)),
            &ids,
            req,
            steps,
            guidance,
            seed,
            edit.as_ref(),
            nag_text_of(nag, nag_text.as_ref()),
            device,
            on_progress,
        )?);
    }
    denoise_components.release()?;

    candle_gen::check_cancel(&req.cancel)?;
    let pid = if req.use_pid() {
        Some(SynchronizedPhase::new(
            load_pid(pid_spec, device)?.ok_or_else(|| {
                CandleError::Msg("ideogram: PiD requested without a sealed PiD load".into())
            })?,
            device.clone(),
            "PiD decode components",
        ))
    } else {
        None
    };
    let vae = if req.use_pid() {
        None
    } else {
        Some(SynchronizedPhase::new(
            load_vae(root, device)?,
            device.clone(),
            "native VAE decode components",
        ))
    };
    let pid_decoder = match pid.as_ref() {
        Some(engine) => candle_gen_pid::resolve_pid_decoder(
            Some(&**engine),
            req,
            base_seed,
            if turbo { MODEL_ID_TURBO } else { MODEL_ID },
        )?,
        None => None,
    };
    if preview_stats.is_none() {
        let native = vae.as_deref().ok_or_else(|| {
            CandleError::Msg("ideogram: decode has no sealed VAE statistics".into())
        })?;
        let (std, mean) = native.bn_stats();
        preview_stats = Some((std.clone(), mean.clone()));
    }
    let preview_stats = preview_stats.expect("decode statistics established above");
    let mut images = Vec::with_capacity(latents.len());
    for (output_index, latent) in latents.iter().enumerate() {
        candle_gen::execution::output_index(output_index);
        candle_gen::check_cancel(&req.cancel)?;
        on_progress(Progress::Decoding);
        images.push(decode_with_vae_and_stats(
            vae.as_deref(),
            &preview_stats,
            latent,
            req.width,
            req.height,
            pid_decoder.as_ref(),
            req.memory.unwrap_or_default(),
        )?);
    }
    drop(pid_decoder);
    if let Some(vae) = vae {
        vae.release()?;
    }
    if let Some(pid) = pid {
        pid.release()?;
    }
    Ok(images)
}

/// Resolve the optional edit conditioning: a single img2img/inpaint source [`Conditioning::Reference`]
/// plus an optional [`Conditioning::Mask`]. Returns `(source, mask, strength)`; `None` for pure
/// text-to-image. A per-reference strength wins over `req.strength`, else the img2img/inpaint default.
/// More than one `Reference`/`Mask`, or a `Mask` without a `Reference`, is an error.
/// Denoise steps one Ideogram 4 image runs: an edit skips the noisiest leading steps.
pub(crate) fn executed_steps(req: &GenerationRequest, turbo: bool) -> CResult<usize> {
    let default_steps = if turbo {
        DEFAULT_TURBO_STEPS
    } else {
        DEFAULT_STEPS
    };
    let steps = req.steps.unwrap_or(default_steps) as usize;
    Ok(match resolve_edit(req)? {
        Some((_, _, strength)) => init_time_step(steps, Some(strength)),
        None => steps,
    })
}

fn resolve_edit(req: &GenerationRequest) -> CResult<Option<(&Image, Option<&Image>, f32)>> {
    let mut source: Option<(&Image, Option<f32>)> = None;
    let mut mask: Option<&Image> = None;
    for c in &req.conditioning {
        match c {
            Conditioning::Reference { image, strength } => {
                if source.is_some() {
                    return Err(CandleError::Msg(
                        "ideogram: only one reference (source) image is supported for edit".into(),
                    ));
                }
                source = Some((image, strength.or(req.strength)));
            }
            Conditioning::Mask { image } => {
                if mask.is_some() {
                    return Err(CandleError::Msg(
                        "ideogram: only one inpaint mask is supported".into(),
                    ));
                }
                mask = Some(image);
            }
            // Other conditioning kinds are rejected by the capability floor in `validate`.
            _ => {}
        }
    }
    match source {
        Some((image, strength)) => {
            let default = if mask.is_some() {
                DEFAULT_INPAINT_STRENGTH
            } else {
                DEFAULT_IMG2IMG_STRENGTH
            };
            Ok(Some((image, mask, strength.unwrap_or(default))))
        }
        None if mask.is_some() => Err(CandleError::Msg(
            "ideogram: an inpaint mask requires a reference (source) image".into(),
        )),
        None => Ok(None),
    }
}

/// Forward evaluation seam for Candle Ideogram 4 flow-matching Euler denoising (`SW-6970`,
/// `PIPE-7`).
///
/// Generic over conditional + optional unconditional velocity prediction so weights-free Tier 0
/// `DriverSupport` conformance tests can drive [`IdeogramEulerDriver`] over mocked forwards
/// without loading model weights.
pub trait IdeogramVelocityForward {
    /// Predict the conditional image-token velocity `[1, num_img, ch]` at clean-fraction time
    /// `t_val` and descending schedule index `schedule_step` (`num_run - 1` down to `run_from`).
    fn predict_cond(
        &self,
        z: &Tensor,
        t_val: f32,
        schedule_step: usize,
        cancel: &CancelFlag,
    ) -> CResult<Tensor>;

    /// Predict the unconditional image-token velocity `[1, num_img, ch]` for asymmetric two-DiT
    /// CFG (`Some` in quality mode, `None` in CFG-free turbo mode).
    fn predict_uncond(
        &self,
        z: &Tensor,
        t_val: f32,
        schedule_step: usize,
        cancel: &CancelFlag,
    ) -> CResult<Option<Tensor>>;
}

/// Typed [`FamilyDriver`] for Candle Ideogram 4 quality (asymmetric two-DiT CFG with polish tail)
/// and turbo (CFG-free single-DiT) flow-matching Euler denoising (`SW-6970`, `PIPE-7`, `PIPE-8`).
pub struct IdeogramEulerDriver<F> {
    times: EulerTimes,
    num_run: usize,
    run_from: usize,
    guidance: f32,
    forward: F,
    support: DriverSupport,
}

enum EulerTimes {
    Parametric {
        schedule: LogitNormalSchedule,
        intervals: Vec<f64>,
    },
    /// Upstream float32 endpoints in the order the denoise loop consumes them.
    Explicit(Vec<f32>),
}

pub(crate) fn euler_driver_support(driver_id: &'static str) -> DriverSupport {
    DriverSupport {
        driver_id,
        arbitrary_slice: true,
        carry_history: true,
        reset_history: true,
        renoise_from_clean: false,
        geometry_change: false,
        read_only_boundary_estimate: false,
        previous_estimate_capture: false,
        uses_global_rng: false,
        refusal_reasons: DriverRefusalReasons {
            renoise_from_clean:
                "native Candle Ideogram Euler driver does not re-noise from clean boundary estimates",
            geometry_change:
                "native Candle Ideogram Euler driver does not support geometry-changing phase boundaries",
            read_only_boundary_estimate:
                "native Candle Ideogram Euler driver does not expose read-only boundary clean estimates",
            ..DriverRefusalReasons::default()
        },
    }
}

impl<F: IdeogramVelocityForward> IdeogramEulerDriver<F> {
    fn build_support(driver_id: &'static str) -> DriverSupport {
        euler_driver_support(driver_id)
    }

    pub fn new(
        driver_id: &'static str,
        schedule: LogitNormalSchedule,
        step_intervals: Vec<f64>,
        num_run: usize,
        run_from: usize,
        guidance: f32,
        forward: F,
    ) -> CResult<Self> {
        if run_from > num_run || step_intervals.len() <= num_run {
            return Err(CandleError::Unsupported(format!(
                "{driver_id}: invalid Ideogram step range run_from={run_from}, num_run={num_run}, intervals={}",
                step_intervals.len()
            )));
        }
        Ok(Self {
            times: EulerTimes::Parametric {
                schedule,
                intervals: step_intervals,
            },
            num_run,
            run_from,
            guidance,
            forward,
            support: Self::build_support(driver_id),
        })
    }

    fn from_sampling_times(
        driver_id: &'static str,
        times: Vec<f32>,
        guidance: f32,
        forward: F,
    ) -> Self {
        Self {
            num_run: times.len() - 1,
            run_from: 0,
            guidance,
            times: EulerTimes::Explicit(times),
            forward,
            support: Self::build_support(driver_id),
        }
    }

    fn guidance_at(&self, schedule_step: usize) -> f32 {
        match &self.times {
            EulerTimes::Parametric { .. } if schedule_step < POLISH_STEPS => POLISH_GUIDANCE,
            _ => self.guidance,
        }
    }

    /// Total executed outer steps (`num_run - run_from`).
    pub fn total_steps(&self) -> usize {
        self.num_run - self.run_from
    }
}

impl<F: IdeogramVelocityForward> FamilyDriver<Tensor> for IdeogramEulerDriver<F> {
    fn support(&self) -> &DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, Tensor>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, Tensor>,
    ) -> gen_core::Result<gen_core::BoundaryState<Tensor>> {
        self.support.validate_slice(&input, state)?;
        state.enter_slice(&input)?;
        if input.span.start == 0 {
            candle_gen::step_cache::reset_cache();
        }
        let total_run = self.total_steps();
        if input.span.end > total_run {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: slice span {:?} exceeds {total_run} steps",
                self.support.driver_id, input.span
            )));
        }

        let mut z = match input.state {
            gen_core::BoundaryState::XSigma(x)
            | gen_core::BoundaryState::CleanEstimate { latent: x, .. }
            | gen_core::BoundaryState::RouteSpecific { state: x, .. } => x,
        };

        for outer_step in input.span.clone() {
            if input.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }
            candle_gen::step_cache::begin_step(outer_step, input.total_steps);
            // Ideogram walks `i = num_run - 1` down to `run_from` (inverted clean-fraction).
            let i = self.num_run - 1 - outer_step;
            let (t_val, s_val) = match &self.times {
                EulerTimes::Parametric {
                    schedule,
                    intervals,
                } => (
                    schedule.eval(intervals[i + 1]) as f32,
                    schedule.eval(intervals[i]) as f32,
                ),
                EulerTimes::Explicit(values) => (values[outer_step], values[outer_step + 1]),
            };
            let info = DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: DriverEvaluationKind::Trajectory,
                sigma: t_val,
                next_sigma: s_val,
            };
            hooks.observe(&info, &z)?;

            let pos_v = self
                .forward
                .predict_cond(&z, t_val, i, input.cancel)
                .map_err(gen_core::Error::from)?;
            let v = match self
                .forward
                .predict_uncond(&z, t_val, i, input.cancel)
                .map_err(gen_core::Error::from)?
            {
                Some(neg_v) => {
                    // Per-step asymmetric CFG (`PIPE-8`): the loop runs i = num_run-1 → 0, so the
                    // final POLISH_STEPS are i ∈ {0, 1, 2}.
                    let gw = self.guidance_at(i);
                    gen_core::guidance::cfg_linear_blend(
                        &candle_gen::CandleLatentOps,
                        &pos_v,
                        &neg_v,
                        gw,
                    )?
                }
                // Turbo: CFG-free single DiT (TurboTime LoRA distilled guided velocity into cond).
                None => pos_v,
            };
            state.record_evaluation(DriverEvaluationKind::Trajectory);

            let step_delta = (v * (s_val - t_val) as f64).map_err(CandleError::from)?;
            z = (&z + step_delta).map_err(CandleError::from)?;
            z = hooks.post_step(&info, z)?;
            hooks.materialize(&info, &z)?;
            state.record_outer_step(outer_step);
            hooks.emit_progress(&info);
        }

        state.finish_slice(input.span.end);
        Ok(gen_core::BoundaryState::XSigma(z))
    }
}

struct ProductionIdeogramForward<'a> {
    cond: &'a Ideogram4Transformer,
    llm_features: &'a Tensor,
    position_ids: &'a Tensor,
    prepared_host: HostConditioningIdentity,
    prepared: &'a PreparedConditioning,
    neg: Option<IdeogramNegativeForward<'a>>,
    text_z_padding: &'a Tensor,
    /// NAG (SW-7519): the packed rows and the latent padding of the trailing negative caption.
    nag: Option<IdeogramNagForward<'a>>,
    num_text: usize,
    num_img: usize,
    attention_budget: usize,
    device: &'a Device,
}

#[derive(Clone, Copy)]
struct IdeogramNagForward<'a> {
    attn: AttnNag<'a>,
    padding: &'a Tensor,
}

struct IdeogramNegativeForward<'a> {
    transformer: &'a Ideogram4Transformer,
    prepared: &'a PreparedConditioning,
    text: &'a Tensor,
    positions: &'a Tensor,
    host: HostConditioningIdentity,
    padding: Option<&'a Tensor>,
}

impl IdeogramVelocityForward for ProductionIdeogramForward<'_> {
    fn predict_cond(
        &self,
        z: &Tensor,
        t_val: f32,
        _schedule_step: usize,
        cancel: &CancelFlag,
    ) -> CResult<Tensor> {
        let t = Tensor::from_vec(vec![t_val], 1, self.device)?;
        let pos_z = match self.nag {
            Some(nag) => Tensor::cat(&[self.text_z_padding, z, nag.padding], 1)?,
            None => Tensor::cat(&[self.text_z_padding, z], 1)?,
        }; // [1, seq, ch]
        let pos_out = self.cond.forward_prepared_guided(
            &pos_z,
            &t,
            self.llm_features,
            self.position_ids,
            self.prepared_host,
            self.prepared,
            self.attention_budget,
            cancel,
            self.nag.map(|nag| nag.attn),
        )?;
        Ok(pos_out.narrow(1, self.num_text, self.num_img)?)
    }

    fn predict_uncond(
        &self,
        z: &Tensor,
        t_val: f32,
        _schedule_step: usize,
        cancel: &CancelFlag,
    ) -> CResult<Option<Tensor>> {
        match &self.neg {
            Some(negative) => {
                let t = Tensor::from_vec(vec![t_val], 1, self.device)?;
                let packed = negative
                    .padding
                    .map(|pad| Tensor::cat(&[pad, z], 1))
                    .transpose()?;
                let velocity = negative.transformer.forward_prepared(
                    packed.as_ref().unwrap_or(z),
                    &t,
                    negative.text,
                    negative.positions,
                    negative.host,
                    negative.prepared,
                    self.attention_budget,
                    cancel,
                )?;
                let velocity = match negative.padding {
                    Some(pad) => velocity.narrow(1, pad.dim(1)?, self.num_img)?,
                    None => velocity,
                };
                Ok(Some(velocity))
            }
            None => Ok(None),
        }
    }
}

/// An encoded NAG negative caption (SW-7519): Qwen3-VL features `[1, tokens, llm_dim]`.
#[derive(Clone, Copy)]
pub(crate) struct NagText<'a> {
    pub(crate) config: &'a NagConfig,
    pub(crate) text: &'a Tensor,
}

fn nag_text_of<'a>(config: Option<&'a NagConfig>, text: Option<&'a Tensor>) -> Option<NagText<'a>> {
    config
        .zip(text)
        .map(|(config, text)| NagText { config, text })
}

/// One flow-matching denoise → packed image latent `[1, num_img, 128]` (f32). With `edit = Some`
/// (img2img / inpaint) the denoise starts from the source latent noised to a strength-derived step
/// and (with a mask) pins the keep region per step; `edit = None` is the original text-to-image path.
#[allow(clippy::too_many_arguments)]
fn denoise(
    cond: &Ideogram4Transformer,
    uncond: Option<&Ideogram4Transformer>,
    dit: &Ideogram4DitConfig,
    te_out: &Tensor,
    preview_stats: Option<(&Tensor, &Tensor)>,
    ids: &[i32],
    req: &GenerationRequest,
    steps: usize,
    guidance: f32,
    seed: u64,
    edit: Option<&EditInit>,
    nag: Option<NagText<'_>>,
    device: &Device,
    on_progress: &mut dyn FnMut(Progress),
) -> CResult<Tensor> {
    let (width, height) = (req.width, req.height);
    let grid_h = (height / PATCH_AE) as usize;
    let grid_w = (width / PATCH_AE) as usize;
    let num_img = grid_h * grid_w;
    let num_text = ids.len();
    let seq = num_text + num_img;
    let llm_dim = dit.llm_features_dim;
    let ch = dit.in_channels;

    // NAG (SW-7519): the negative caption joins the end of the one conditional sequence.
    let num_neg = nag.map_or(Ok(0), |nag| nag.text.dim(1))?;
    let seq = seq + num_neg;
    let llm_zeros = Tensor::zeros((1, num_img, llm_dim), ENC_DTYPE, device)?;
    let llm_features = match nag {
        Some(nag) => Tensor::cat(&[te_out, &llm_zeros, nag.text], 1)?,
        None => Tensor::cat(&[te_out, &llm_zeros], 1)?,
    }; // [1, seq, llm_dim]

    // ── Packed positions / segments / role indicators (host-built) ──
    let pack = Packing::with_negative_text(num_text, &[], grid_h, grid_w, num_neg);
    let position_ids = Tensor::from_vec(pack.position_ids.clone(), (1, seq, 3), device)?;
    let nag_layout = nag
        .map(|_| crate::transformer::model::nag_layout(num_text, 0, num_img, num_neg))
        .transpose()
        .map_err(|error| CandleError::Msg(error.to_string()))?;

    // ── Flow-matching schedule (mu/std from the V4 preset for this step count) ──
    let (mu_eff, std_eff) = preset_mu_std(steps);
    let schedule = LogitNormalSchedule::for_resolution(height, width, mu_eff, std_eff);
    let si = make_step_intervals(steps);

    // Edit: run only `num_run = floor(steps·strength)` of the reversed loop (skip the noisiest leading
    // steps) and start from the source noised to σ = schedule.eval(si[num_run]). T2I runs the full
    // range from pure noise. (Ideogram's schedule is inverted — larger σ = cleaner, so a larger
    // num_run/strength → a smaller start σ → more change.) `init_time_step` floors strength to ≥1 step.
    let num_run = match edit {
        Some(e) => init_time_step(steps, Some(e.strength)),
        None => steps,
    };

    // ── Init: always draw the noise (identical RNG stream); blend with the source for an edit ──
    let noise = create_noise(seed, num_img, ch, device)?; // [1, num_img, ch] f32
    let z0 = match edit {
        Some(e) => add_noise_by_interpolation(&e.z0, &noise, schedule.eval(si[num_run]) as f32)?,
        None => noise.clone(),
    };
    let text_z_padding = Tensor::zeros((1, num_text, ch), DType::F32, device)?;
    let nag_z_padding = Tensor::zeros((1, num_neg, ch), DType::F32, device)?;
    let prepared_input = Tensor::cat(&[&text_z_padding, &z0, &nag_z_padding], 1)?;
    let prepared_host = HostConditioningIdentity::new(&pack.indicator, &pack.segment_ids);
    let prepared = cond.prepare_from_host(
        &llm_features,
        &prepared_input,
        &pack.indicator,
        &pack.segment_ids,
        &position_ids,
        prepared_host,
    )?;
    // NAG replaces CFG: the unconditional DiT does not run.
    let neg = match uncond.filter(|_| nag.is_none()) {
        Some(uncond_dit) => {
            let neg_position_ids =
                Tensor::from_vec(pack.neg_position_ids.clone(), (1, num_img, 3), device)?;
            let neg_llm = Tensor::zeros((1, num_img, llm_dim), ENC_DTYPE, device)?;
            let host = HostConditioningIdentity::new(&pack.neg_indicator, &pack.neg_segment_ids);
            let prepared = uncond_dit.prepare_from_host(
                &neg_llm,
                &z0,
                &pack.neg_indicator,
                &pack.neg_segment_ids,
                &neg_position_ids,
                host,
            )?;
            Some((uncond_dit, prepared, neg_llm, neg_position_ids, host))
        }
        None => None,
    };

    // Per-step latent preview (epic 16948, sc-16955). Ideogram owns a bespoke flow-match loop with no
    // shared-driver call anywhere, so it emits through `candle_gen::preview::emit_preview_at` directly
    // via `StepHooks::on_observe` rather than by handing a hook to a curated sampler — the
    // `Denoise::Bespoke` shape `candle-gen-catalog`'s route inventory declares for this crate.
    //
    // `num_run` — not `steps` — is the total: an edit skips the noisiest leading steps, so a
    // strength-0.5 img2img genuinely runs (and previews) half as many.
    let preview_counter = candle_gen::preview::PreviewCounter::with_steps(num_run);
    let memory = req.memory.unwrap_or_default();
    candle_gen::execution::policy("ideogram/pipeline/memory", format!("{memory:?}").into());
    let attention_budget = if memory.chunk_attention {
        memory
            .attention_chunk_size
            .unwrap_or(crate::memory_strategy::ATTENTION_CHUNK_SIZE) as usize
    } else {
        candle_gen::ATTN_SCORES_BUDGET
    };

    candle_gen::execution::schedule_f64(
        "ideogram-euler-logit-normal",
        &(0..=num_run)
            .rev()
            .map(|i| schedule.eval(si[i]))
            .collect::<Vec<_>>(),
        "clean-fraction-velocity",
    );
    candle_gen::execution::runtime(z0.device(), z0.dtype());
    candle_gen::execution::policy("ideogram_attention_budget", attention_budget.into());

    let driver = IdeogramEulerDriver::new(
        if uncond.is_some() {
            "candle_ideogram_euler_quality"
        } else {
            "candle_ideogram_euler_turbo"
        },
        schedule,
        si,
        num_run,
        0,
        guidance,
        ProductionIdeogramForward {
            cond,
            llm_features: &llm_features,
            position_ids: &position_ids,
            prepared_host,
            prepared: &prepared,
            neg: neg
                .as_ref()
                .map(
                    |(transformer, prepared, text, positions, host)| IdeogramNegativeForward {
                        transformer,
                        prepared,
                        text,
                        positions,
                        host: *host,
                        padding: None,
                    },
                ),
            text_z_padding: &text_z_padding,
            nag: nag
                .zip(nag_layout.as_ref())
                .map(|(nag, layout)| IdeogramNagForward {
                    attn: AttnNag {
                        layout,
                        config: nag.config,
                    },
                    padding: &nag_z_padding,
                }),
            num_text,
            num_img,
            attention_budget,
            device,
        },
    )?;

    let mut driver_state = DriverRunState::new();
    let mut on_observe = |info: &DriverStepInfo, latent: &Tensor| -> gen_core::Result<()> {
        // Emitted BEFORE the step, matching the shared drivers' contract: the frame shows the
        // latent this step is about to advance, so the fully denoised state is never previewed
        // (the finished image lands instead). `info.outer_step` equals `num_run - 1 - i`.
        candle_gen::preview::emit_preview_at(
            &req.preview,
            &preview_counter,
            info.outer_step,
            || match preview_stats {
                Some((bn_std, bn_mean)) => crate::preview::project_packed_tokens_with_stats(
                    bn_std, bn_mean, latent, grid_h, grid_w,
                ),
                None => Err(CandleError::Msg(
                    "ideogram: preview BN statistics unavailable".into(),
                )),
            },
        );
        Ok(())
    };
    let mut mask_blend_hook = |info: &DriverStepInfo, latent: Tensor| -> gen_core::Result<Tensor> {
        // Inpaint: pin the keep region (mask 0) to the source re-noised to this step's σ
        // (= s_val = info.next_sigma, the post-step time) and regenerate the white region
        // (mask 1). At the final step s≈0 the keep region is the clean source.
        if let Some(e) = edit {
            if let Some(mask) = &e.mask {
                let init_noised = add_noise_by_interpolation(&e.z0, &noise, info.next_sigma)
                    .map_err(gen_core::Error::from)?;
                let keep = mask.affine(-1.0, 1.0).map_err(CandleError::from)?;
                return (latent.broadcast_mul(mask).map_err(CandleError::from)?
                    + init_noised
                        .broadcast_mul(&keep)
                        .map_err(CandleError::from)?)
                .map_err(|err| gen_core::Error::from(CandleError::from(err)));
            }
        }
        Ok(latent)
    };
    let mut hooks = StepHooks::new(on_progress);
    hooks.on_observe = Some(&mut on_observe);
    if edit.is_some_and(|e| e.mask.is_some()) {
        hooks.on_post_step = Some(&mut mask_blend_hook);
    }
    let slice = SliceSpec {
        geometry: Some((width, height)),
        ..SliceSpec::full(num_run)
    };
    let out = run_candle_driver_slices(
        &driver,
        [slice],
        gen_core::BoundaryState::XSigma(z0),
        num_run,
        seed,
        &req.cancel,
        None,
        &mut driver_state,
        &mut hooks,
        |_, out, _| Ok(out),
    )?;
    Ok(match out {
        gen_core::BoundaryState::XSigma(x)
        | gen_core::BoundaryState::CleanEstimate { latent: x, .. }
        | gen_core::BoundaryState::RouteSpecific { state: x, .. } => x,
    })
}

/// De-normalize (bn) → (ph,pw,c) unpatchify → VAE decode → RGB image. When a PiD decoder resolved
/// (epic 7840 / sc-7853), the raw NCHW `latent` is instead re-packed into the FLUX.2-canonical
/// `(c,ph,pw)` order + BN-normalized (the tensor the `flux2` student trained on) and fed to PiD, which
/// emits a larger `[1,3,4H,4W]` tensor; `to_image` reads the size from the decoded tensor.
fn decode(
    comps: &Components,
    z: &Tensor,
    width: u32,
    height: u32,
    pid: Option<&PidDecoder>,
    memory: gen_core::GenerationMemory,
) -> CResult<Image> {
    decode_with_vae_and_stats(
        Some(&comps.vae),
        &(
            comps.vae.bn_stats().0.clone(),
            comps.vae.bn_stats().1.clone(),
        ),
        z,
        width,
        height,
        pid,
        memory,
    )
}

fn decode_with_vae_and_stats(
    vae: Option<&Flux2Vae>,
    stats: &(Tensor, Tensor),
    z: &Tensor,
    width: u32,
    height: u32,
    pid: Option<&PidDecoder>,
    memory: gen_core::GenerationMemory,
) -> CResult<Image> {
    let grid_h = (height / PATCH_AE) as usize;
    let grid_w = (width / PATCH_AE) as usize;
    let latent = raw_latent_with_stats(&stats.0, &stats.1, z, grid_h, grid_w)?;
    let decoded = match pid {
        Some(decoder) => {
            candle_gen::ensure_decoder_layout(
                Some(&candle_gen::gen_core::FLUX2_PACKED_LATENT_SPACE),
                decoder,
            )?;
            let patched = candle_gen_flux2::vae::patchify(&latent)?;
            let normed = patched.broadcast_sub(&stats.1)?.broadcast_div(&stats.0)?;
            decoder.decode(&normed)?
        }
        None => {
            let vae =
                vae.ok_or_else(|| CandleError::Msg("ideogram: native decode missing VAE".into()))?;
            if memory.tile_vae_decode {
                vae.decode_latent_tiled(
                    &latent,
                    memory
                        .decode_tile_edge
                        .unwrap_or(crate::memory_strategy::DECODE_TILE_EDGE),
                    memory
                        .decode_overlap
                        .unwrap_or(crate::memory_strategy::DECODE_OVERLAP),
                )?
            } else {
                vae.decode_latent(&latent)?
            }
        }
    };
    crate::observe_component_precision(
        if pid.is_some() { "pid_decoder" } else { "vae" },
        decoded.device(),
        decoded.dtype(),
    );
    to_image(&decoded)
}

/// Recover the **raw 32-channel VAE latent** `[1, 32, gh·2, gw·2]` (NCHW) from Ideogram's packed
/// running latent `z` `[1, gh·gw, 128]`: bn de-normalize in the packed space, then unpatchify in
/// Ideogram's own **`(ph, pw, c)`** channel order.
///
/// ## Why this cannot call the FLUX.2 helper
///
/// Ideogram loads the FLUX.2 VAE — the learned tensors are byte-identical to
/// `black-forest-labs/FLUX.2-klein-9B`'s (sc-16955) — but its DiT packs the 128 channels as
/// `(ph=2, pw=2, c=32)` while FLUX.2 packs them as `(c=32, ph=2, pw=2)`. So
/// [`candle_gen_flux2::vae::raw_latent_from_packed`] would de-normalize against a **permuted** stat
/// vector and unpatchify along the wrong axes, producing a plausible-looking but wrong latent rather
/// than an error. [`Flux2Vae::bn_stats`] / [`Flux2Vae::decode_latent`] exist precisely so a provider in
/// a non-FLUX channel order can do these two steps itself, which is what this does.
///
/// Factored out of [`decode`] because [`crate::preview`] needs exactly this tensor and nothing after
/// it: the epic-16624 32-channel fit is defined over the raw latent, and having the preview and the
/// decode share one function is what keeps a per-step frame from being a differently-unpatchified
/// picture of the same trajectory.
pub(crate) fn raw_latent(
    comps: &Components,
    z: &Tensor,
    grid_h: usize,
    grid_w: usize,
) -> CResult<Tensor> {
    let (bn_std, bn_mean) = comps.vae.bn_stats();
    raw_latent_with_stats(bn_std, bn_mean, z, grid_h, grid_w)
}

pub(crate) fn raw_latent_with_stats(
    bn_std: &Tensor,
    bn_mean: &Tensor,
    z: &Tensor,
    grid_h: usize,
    grid_w: usize,
) -> CResult<Tensor> {
    // bn de-normalize in the packed [1, L, 128] space (Ideogram's (ph,pw,c) channel order).
    let bn_std = bn_std.reshape((1, 1, 128))?;
    let bn_mean = bn_mean.reshape((1, 1, 128))?;
    let denorm = z
        .to_dtype(DType::F32)?
        .broadcast_mul(&bn_std)?
        .broadcast_add(&bn_mean)?; // [1, L, 128]

    // Unpatchify (ph,pw,c) → NCHW [1, 32, gh·2, gw·2]: split 128 = (ph=2, pw=2, c=32),
    // bring c to the channel axis and interleave (gh,ph)/(gw,pw).
    Ok(denorm
        .reshape((1, grid_h, grid_w, 2, 2, 32))?
        .permute((0, 5, 1, 3, 2, 4))? // [1, c, gh, ph, gw, pw]
        .contiguous()?
        .reshape((1, 32, grid_h * 2, grid_w * 2))?)
}

/// `[1, 3, H, W]` f32 ~[-1,1] → RGB8 [`Image`].
fn to_image(decoded: &Tensor) -> CResult<Image> {
    let scaled = ((decoded.clamp(-1f32, 1f32)? + 1.0)? * 127.5)?;
    let img = candle_gen::round_rgb8(&scaled)?;
    let img = img.i(0)?.to_device(&Device::Cpu)?;
    let (c, h, w) = img.dims3()?;
    if c != 3 {
        return Err(CandleError::Msg(format!(
            "ideogram: expected 3 channels, got {c}"
        )));
    }
    let pixels = img.permute((1, 2, 0))?.flatten_all()?.to_vec1::<u8>()?;
    Ok(Image {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

/// Deterministic CPU-seeded standard-normal noise `[1, num_img, ch]` (f32). (RNG differs from MLX's,
/// so renders are deterministic but not bit-identical to the MLX reference — functional parity.)
fn create_noise(seed: u64, num_img: usize, ch: usize, device: &Device) -> CResult<Tensor> {
    let mut rng = StdRng::seed_from_u64(candle_gen::execution::seed("ideogram/pipeline", seed));
    let n = num_img * ch;
    let data = candle_gen::seeded_normal_vec(&mut rng, n);
    Ok(Tensor::from_vec(data, (1, num_img, ch), device)?)
}

/// Edit (img2img / mask inpaint) conditioning prepared **once per request** (seed-independent) by
/// `Components::prepare_edit`: the bn-normalized packed source latent `[1, num_img, 128]`, an
/// optional latent-grid inpaint mask `[1, num_img, 1]` (1 = repaint, 0 = keep), and the strength.
pub struct EditInit {
    /// bn-normalized packed source latent `[1, num_img, 128]` (same space as the running `z`).
    pub z0: Tensor,
    /// Latent-grid inpaint mask `[1, num_img, 1]` (1.0 = repaint/white, 0.0 = keep/black). `None` for
    /// plain img2img (regenerate everywhere from the noised source).
    pub mask: Option<Tensor>,
    /// img2img strength in `(0, 1]` — fraction of the denoise executed from the noised source.
    pub strength: f32,
}

/// Flow-matching interpolation `z = σ·clean + (1−σ)·noise`. Ideogram's [`LogitNormalSchedule`] is
/// inverted from the usual flow-match σ (`eval(0) ≈ clean`, `eval(1) ≈ noise`), so a larger σ weights
/// the clean source more — the mirror of the fork's `add_noise_by_interpolation`.
fn add_noise_by_interpolation(clean: &Tensor, noise: &Tensor, sigma: f32) -> CResult<Tensor> {
    Ok(((clean * sigma as f64)? + (noise * (1.0 - sigma) as f64)?)?)
}

/// Preprocess a source image onto the model's input grid: Lanczos-resize to `width×height`, normalize
/// to `[-1,1]`, NCHW `[1,3,H,W]` f32 (candle VAE layout). Mirrors the MLX `preprocess_source_image`.
fn preprocess_source_image(
    image: &Image,
    width: u32,
    height: u32,
    device: &Device,
) -> CResult<Tensor> {
    let (iw, ih) = (image.width as usize, image.height as usize);
    let (tw, th) = (width as usize, height as usize);
    if image.pixels.len()
        != candle_gen::gen_core::imageops::checked_image_buffer_len(iw, ih, 3).unwrap_or(usize::MAX)
    {
        return Err(CandleError::Msg(format!(
            "ideogram edit: source pixel buffer {} != {iw}x{ih}x3",
            image.pixels.len()
        )));
    }
    let resized: Vec<f32> = if (ih, iw) == (th, tw) {
        image.pixels.iter().map(|&p| p as f32).collect()
    } else {
        resize_lanczos_u8(&image.pixels, ih, iw, th, tw)?
    };
    let norm: Vec<f32> = resized.iter().map(|&v| 2.0 * (v / 255.0) - 1.0).collect();
    let hwc = Tensor::from_vec(norm, (th, tw, 3), device)?; // [H, W, 3]
    Ok(hwc
        .permute((2, 0, 1))?
        .contiguous()?
        .reshape((1, 3, th, tw))?)
}

/// Build the latent-grid inpaint mask `[1, num_img, 1]` (f32; 1.0 = repaint/white, 0.0 = keep/black)
/// from a mask image: luma → nearest `patch·ae = 16×` downsample (top-left of each block, torch
/// `nearest`'s `floor(dst·scale)`) → binarize at 0.5, row-major to match the image-token order
/// (`j = h·grid_w + w`). Mirrors the MLX `preprocess_mask_packed` (downsample factor 16, not 8).
fn preprocess_mask_packed(
    mask: &Image,
    width: u32,
    height: u32,
    device: &Device,
) -> CResult<Tensor> {
    let (w, h) = (width as usize, height as usize);
    let patch = PATCH_AE as usize; // 16
                                   // Nearest (not bicubic): a mask must not gain interpolated grays that flip the 0.5 binarize.
    let luma: Vec<u8> = if (mask.width as usize, mask.height as usize) == (w, h) {
        rgb_to_luma(&mask.pixels)
    } else {
        let resized = resize_nearest_u8(
            &mask.pixels,
            mask.height as usize,
            mask.width as usize,
            h,
            w,
        )?;
        let u8s: Vec<u8> = resized
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        rgb_to_luma(&u8s)
    };
    let (gh, gw) = (h / patch, w / patch);
    let mut packed = Vec::with_capacity(gh * gw);
    for ly in 0..gh {
        for lx in 0..gw {
            let v = luma[(ly * patch) * w + (lx * patch)]; // top-left of the block
            packed.push(if v as f32 / 255.0 >= 0.5 { 1.0f32 } else { 0.0 });
        }
    }
    Ok(Tensor::from_vec(packed, (1, gh * gw, 1), device)?)
}

/// PIL "L" grayscale luma: `round(R·299/1000 + G·587/1000 + B·114/1000)` per RGB pixel.
fn rgb_to_luma(rgb: &[u8]) -> Vec<u8> {
    rgb.chunks_exact(3)
        .map(|p| {
            let l = (p[0] as u32 * 299 + p[1] as u32 * 587 + p[2] as u32 * 114 + 500) / 1000;
            l.min(255) as u8
        })
        .collect()
}

/// Host-built packed sequence metadata: text tokens (`LLM`) then image tokens (`IMAGE`).
struct Packing {
    position_ids: Vec<i64>,
    segment_ids: Vec<i64>,
    indicator: Vec<i64>,
    neg_position_ids: Vec<i64>,
    neg_segment_ids: Vec<i64>,
    neg_indicator: Vec<i64>,
}

impl Packing {
    fn with_references(
        num_text: usize,
        references: &[[i32; 3]],
        grid_h: usize,
        grid_w: usize,
    ) -> Self {
        Self::with_negative_text(num_text, references, grid_h, grid_w, 0)
    }

    /// `[text, references, image]` followed by `negative_text` rows of a NAG negative caption
    /// (SW-7519). Its positions restart at the origin, as they would alone, and it shares the
    /// sample's segment, so the packed segment mask covers both prompt branches. The output image
    /// sits at a fixed offset, so the guided rows read each caption at the offset of a separate run.
    /// Shared references keep the positions the positive caption gives them (they appear once).
    fn with_negative_text(
        num_text: usize,
        references: &[[i32; 3]],
        grid_h: usize,
        grid_w: usize,
        negative_text: usize,
    ) -> Self {
        let num_cond = num_text + references.len();
        let num_img = grid_h * grid_w;
        let mut position_ids = Vec::with_capacity((num_cond + num_img) * 3);
        let mut indicator = Vec::with_capacity(num_cond + num_img);
        for i in 0..num_text {
            let i = i as i64;
            position_ids.extend_from_slice(&[i, i, i]);
            indicator.push(LLM_TOKEN_INDICATOR);
        }
        position_ids.extend(
            references
                .iter()
                .flatten()
                .map(|&position| i64::from(position)),
        );
        indicator.resize(num_cond, crate::transformer::model::REFERENCE_INDICATOR);
        let mut neg_position_ids = Vec::with_capacity(num_img * 3);
        for j in 0..num_img {
            let (h, w) = ((j / grid_w) as i64, (j % grid_w) as i64);
            // Reference `_prepare_ids`: image positions are `[t,h,w] + OFFSET` on ALL THREE axes
            // (t_idx is 0, so t = OFFSET) — keeping image positions disjoint from text (0..num_text);
            // leaving t=0 collides with the text t-axis and corrupts the text→image MRoPE.
            let p = [
                IMAGE_POSITION_OFFSET,
                h + IMAGE_POSITION_OFFSET,
                w + IMAGE_POSITION_OFFSET,
            ];
            position_ids.extend_from_slice(&p);
            neg_position_ids.extend_from_slice(&p);
            indicator.push(OUTPUT_IMAGE_INDICATOR);
        }
        for i in 0..negative_text {
            let i = i as i64;
            position_ids.extend_from_slice(&[i, i, i]);
            indicator.push(LLM_TOKEN_INDICATOR);
        }
        let seq = num_cond + num_img + negative_text;
        Self {
            position_ids,
            segment_ids: vec![1; seq],
            indicator,
            neg_position_ids,
            neg_segment_ids: vec![1; num_img],
            neg_indicator: vec![OUTPUT_IMAGE_INDICATOR; num_img],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct PhaseDropProbe(Arc<AtomicUsize>);

    impl Drop for PhaseDropProbe {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// NAG (SW-7519): the negative caption follows the image, restarts its positions at the
    /// origin, and shares the segment of the sample.
    #[test]
    fn nag_packing_appends_the_negative_caption_at_the_origin() {
        let plain = Packing::with_references(3, &[[3, 9, 9]], 1, 2);
        let nag = Packing::with_negative_text(3, &[[3, 9, 9]], 1, 2, 2);
        let rows = plain.indicator.len();
        assert_eq!(&nag.indicator[..rows], &plain.indicator[..]);
        assert_eq!(&nag.position_ids[..rows * 3], &plain.position_ids[..]);
        assert_eq!(&nag.indicator[rows..], &[LLM_TOKEN_INDICATOR; 2]);
        assert_eq!(&nag.position_ids[rows * 3..], &[0, 0, 0, 1, 1, 1]);
        assert_eq!(nag.segment_ids, vec![1; rows + 2]);
        // The CFG unconditional packing is untouched.
        assert_eq!(nag.neg_indicator, plain.neg_indicator);
        assert_eq!(nag.neg_position_ids, plain.neg_position_ids);
    }

    #[test]
    fn phase_release_is_once_only_on_normal_error_and_panic_unwind() {
        let drops = Arc::new(AtomicUsize::new(0));
        SynchronizedPhase::new(PhaseDropProbe(Arc::clone(&drops)), Device::Cpu, "normal")
            .release()
            .unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        let error_scope =
            SynchronizedPhase::new(PhaseDropProbe(Arc::clone(&drops)), Device::Cpu, "error");
        drop(error_scope);
        assert_eq!(drops.load(Ordering::SeqCst), 2);

        let panic = std::panic::catch_unwind({
            let drops = Arc::clone(&drops);
            move || {
                let _scope = SynchronizedPhase::new(PhaseDropProbe(drops), Device::Cpu, "panic");
                panic!("fixture panic");
            }
        });
        assert!(panic.is_err());
        assert_eq!(drops.load(Ordering::SeqCst), 3);
    }

    /// sc-12828: the text-encoder VarBuilder loads at **bf16** (`TE_STORE_DTYPE`), not `ENC_DTYPE`
    /// (f32) — the deliberate, non-default store the ~half-resident TE saving rides on. The encoder
    /// still computes f32 (`forward_upcast` + f32 norms + f32 packed-embed dequant), bit-identical (see
    /// `text_encoder::tests`). `ENC_DTYPE` stays f32 for the VAE build and the llm-zeros context.
    #[test]
    fn te_is_stored_bf16() {
        assert_eq!(TE_STORE_DTYPE, DType::BF16);
        assert_eq!(ENC_DTYPE, DType::F32);
    }

    /// sc-12828 H1: `te_store_dtype` returns bf16 only when the `text_encoder` ships bf16 on disk
    /// (probed from a norm weight); a wider snapshot resolves to f32, so it is never silently truncated.
    #[test]
    fn te_store_falls_back_to_f32_off_bf16_disk() {
        fn write_te(root: &Path, dtype: DType) {
            let te = root.join("text_encoder");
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
        }
        let base_tmp = tempfile::tempdir().unwrap();
        let base = base_tmp.path().to_path_buf();

        let bf = base.join("bf16");
        write_te(&bf, DType::BF16);
        assert_eq!(te_store_dtype(&bf, &Device::Cpu), DType::BF16);

        let f = base.join("f32");
        write_te(&f, DType::F32);
        assert_eq!(te_store_dtype(&f, &Device::Cpu), DType::F32);
    }

    fn img(w: u32, h: u32, pixels: Vec<u8>) -> Image {
        Image {
            width: w,
            height: h,
            pixels,
        }
    }

    fn solid(w: u32, h: u32, rgb: [u8; 3]) -> Image {
        let mut px = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            px.extend_from_slice(&rgb);
        }
        img(w, h, px)
    }

    #[test]
    fn init_time_step_floors_and_clamps() {
        assert_eq!(init_time_step(48, Some(0.0)), 0); // no strength → no edit steps
        assert_eq!(init_time_step(48, Some(1.0)), 48); // full strength → full range
        assert_eq!(init_time_step(48, Some(0.5)), 24); // floor(48·0.5)
        assert_eq!(init_time_step(48, Some(0.6)), 28); // floor(28.8)
        assert_eq!(init_time_step(48, Some(0.001)), 1); // tiny positive floors to ≥1
        assert_eq!(init_time_step(8, Some(2.0)), 8); // strength clamps to 1.0
    }

    #[test]
    fn add_noise_by_interpolation_blends() {
        let dev = Device::Cpu;
        let clean = Tensor::from_vec(vec![2.0f32, 2.0], (1, 2, 1), &dev).unwrap();
        let noise = Tensor::from_vec(vec![10.0f32, 10.0], (1, 2, 1), &dev).unwrap();
        let at = |s: f32| {
            add_noise_by_interpolation(&clean, &noise, s)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        assert_eq!(at(1.0), vec![2.0, 2.0]); // σ=1 → clean
        assert_eq!(at(0.0), vec![10.0, 10.0]); // σ=0 → noise
        assert_eq!(at(0.5), vec![6.0, 6.0]); // halfway
    }

    #[test]
    fn rgb_to_luma_matches_pil() {
        assert_eq!(rgb_to_luma(&[255, 255, 255]), vec![255]); // white
        assert_eq!(rgb_to_luma(&[0, 0, 0]), vec![0]); // black
                                                      // round(255·0.587) = round(149.685) = 150 for pure green.
        assert_eq!(rgb_to_luma(&[0, 255, 0]), vec![150]);
    }

    #[test]
    fn preprocess_mask_packed_binarizes_and_downsamples() {
        // 32×16, patch 16 → grid 2×1 (gw=2, gh=1) → 2 tokens. Left 16 cols white, right 16 black.
        let (w, h) = (32u32, 16u32);
        let mut px = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..h {
            for x in 0..w {
                let v = if x < 16 { 255 } else { 0 };
                px.extend_from_slice(&[v, v, v]);
            }
        }
        let m = preprocess_mask_packed(&img(w, h, px), w, h, &Device::Cpu).unwrap();
        assert_eq!(m.dims(), &[1, 2, 1]); // [1, num_img, 1]
        let v = m.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(v, vec![1.0, 0.0]); // left block repaint, right block keep
    }

    fn req_with(conditioning: Vec<Conditioning>, strength: Option<f32>) -> GenerationRequest {
        GenerationRequest {
            prompt: "a fox".into(),
            width: 512,
            height: 512,
            conditioning,
            strength,
            ..Default::default()
        }
    }

    #[test]
    fn resolve_edit_defaults_and_pairing() {
        // No conditioning → no edit.
        assert!(resolve_edit(&req_with(vec![], None)).unwrap().is_none());

        // Reference only → img2img default strength.
        let r = req_with(
            vec![Conditioning::Reference {
                image: solid(8, 8, [10, 20, 30]),
                strength: None,
            }],
            None,
        );
        let (_, mask, strength) = resolve_edit(&r).unwrap().expect("edit");
        assert!(mask.is_none());
        assert_eq!(strength, DEFAULT_IMG2IMG_STRENGTH);

        // Reference + Mask → inpaint default strength.
        let r = req_with(
            vec![
                Conditioning::Reference {
                    image: solid(8, 8, [10, 20, 30]),
                    strength: None,
                },
                Conditioning::Mask {
                    image: solid(8, 8, [255, 255, 255]),
                },
            ],
            None,
        );
        let (_, mask, strength) = resolve_edit(&r).unwrap().expect("edit");
        assert!(mask.is_some());
        assert_eq!(strength, DEFAULT_INPAINT_STRENGTH);

        // Per-reference strength wins over the default and over req.strength.
        let r = req_with(
            vec![Conditioning::Reference {
                image: solid(8, 8, [10, 20, 30]),
                strength: Some(0.42),
            }],
            Some(0.9),
        );
        assert_eq!(resolve_edit(&r).unwrap().unwrap().2, 0.42);
        // req.strength is used when the reference carries none.
        let r = req_with(
            vec![Conditioning::Reference {
                image: solid(8, 8, [10, 20, 30]),
                strength: None,
            }],
            Some(0.33),
        );
        assert_eq!(resolve_edit(&r).unwrap().unwrap().2, 0.33);

        // A second Reference is an error.
        let r = req_with(
            vec![
                Conditioning::Reference {
                    image: solid(8, 8, [1, 2, 3]),
                    strength: None,
                },
                Conditioning::Reference {
                    image: solid(8, 8, [4, 5, 6]),
                    strength: None,
                },
            ],
            None,
        );
        assert!(resolve_edit(&r).is_err());

        // A Mask without a Reference is an error.
        let r = req_with(
            vec![Conditioning::Mask {
                image: solid(8, 8, [255, 255, 255]),
            }],
            None,
        );
        assert!(resolve_edit(&r).is_err());
    }

    struct MockIdeogramForward {
        with_uncond: bool,
    }

    impl IdeogramVelocityForward for MockIdeogramForward {
        fn predict_cond(
            &self,
            z: &Tensor,
            t_val: f32,
            schedule_step: usize,
            cancel: &CancelFlag,
        ) -> CResult<Tensor> {
            if cancel.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            let scale = (0.15 + 0.05 * t_val + 0.01 * (schedule_step as f32)) as f64;
            Ok(z.affine(scale, 0.25)?)
        }

        fn predict_uncond(
            &self,
            z: &Tensor,
            t_val: f32,
            schedule_step: usize,
            cancel: &CancelFlag,
        ) -> CResult<Option<Tensor>> {
            if cancel.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            if !self.with_uncond {
                return Ok(None);
            }
            let scale = (-0.08 + 0.02 * t_val - 0.005 * (schedule_step as f32)) as f64;
            Ok(Some(z.affine(scale, -0.1)?))
        }
    }

    fn candle_tensors_bit_equal(a: &Tensor, b: &Tensor) -> bool {
        let va = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let vb = b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        va.len() == vb.len() && va.iter().zip(vb).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn dev_guidance_uses_one_scale_for_the_entire_schedule() {
        let driver = IdeogramEulerDriver::from_sampling_times(
            dev::DRIVER_ID,
            vec![0.0, 0.5, 1.0],
            7.0,
            MockIdeogramForward { with_uncond: true },
        );
        assert_eq!(driver.guidance_at(0), 7.0);
        assert_eq!(driver.guidance_at(1), 7.0);
    }

    #[test]
    fn ideogram_euler_driver_quality_passes_tier0_conformance() {
        use candle_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

        let (mu, std) = preset_mu_std(6);
        let schedule = LogitNormalSchedule::for_resolution(512, 512, mu, std);
        let si = make_step_intervals(6);
        let report = verify_driver_conformance(ConformanceCase {
            total_steps: 6,
            split_at: 3,
            seed: 42,
            base_geometry: (512, 512),
            alt_geometry: (1024, 1024),
            make_driver: || {
                Box::new(
                    IdeogramEulerDriver::new(
                        "candle_ideogram_euler_quality",
                        schedule,
                        si.clone(),
                        6,
                        0,
                        7.0,
                        MockIdeogramForward { with_uncond: true },
                    )
                    .unwrap(),
                )
            },
            make_initial: || {
                Tensor::from_vec(vec![0.4f32, -0.7, 0.25, 1.1], (1, 2, 2), &Device::Cpu).unwrap()
            },
            latents_equal: candle_tensors_bit_equal,
        })
        .expect("Candle Ideogram quality driver must pass Tier 0 conformance");
        assert!(report.verified_inert_split);
        assert!(report.verified_carry_refusal_or_support);
        assert!(report.verified_reset_preserves_draws);
        assert!(report.verified_boundary_estimate_readonly_or_refusal);
        assert!(report.verified_renoise_and_resample_guards);
        assert!(report.verified_cancellation);
    }

    #[test]
    fn ideogram_euler_driver_turbo_passes_tier0_conformance() {
        use candle_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

        let (mu, std) = preset_mu_std(6);
        let schedule = LogitNormalSchedule::for_resolution(512, 512, mu, std);
        let si = make_step_intervals(6);
        let report = verify_driver_conformance(ConformanceCase {
            total_steps: 6,
            split_at: 2,
            seed: 99,
            base_geometry: (512, 512),
            alt_geometry: (1024, 1024),
            make_driver: || {
                Box::new(
                    IdeogramEulerDriver::new(
                        "candle_ideogram_euler_turbo",
                        schedule,
                        si.clone(),
                        6,
                        0,
                        7.0,
                        MockIdeogramForward { with_uncond: false },
                    )
                    .unwrap(),
                )
            },
            make_initial: || {
                Tensor::from_vec(vec![-0.3f32, 0.8, -0.5, 0.2], (1, 2, 2), &Device::Cpu).unwrap()
            },
            latents_equal: candle_tensors_bit_equal,
        })
        .expect("Candle Ideogram turbo driver must pass Tier 0 conformance");
        assert!(report.verified_inert_split);
        assert!(report.verified_cancellation);
    }

    #[test]
    fn ideogram_euler_driver_preserves_polish_mask_blend_preview_and_early_stop_bit_exact() {
        let dev = Device::Cpu;
        let num_steps = 6usize;
        let guidance = 7.0f32;
        let (mu, std) = preset_mu_std(num_steps);
        let schedule = LogitNormalSchedule::for_resolution(512, 512, mu, std);
        let si = make_step_intervals(num_steps);
        let z0_init = Tensor::from_vec(vec![0.5f32, -0.25, 0.75, -1.0], (1, 2, 2), &dev).unwrap();
        let clean = Tensor::from_vec(vec![0.1f32, 0.2, 0.3, 0.4], (1, 2, 2), &dev).unwrap();
        let noise = Tensor::from_vec(vec![-0.6f32, 0.9, -0.2, 0.5], (1, 2, 2), &dev).unwrap();
        let mask = Tensor::from_vec(vec![1.0f32, 0.0], (1, 2, 1), &dev).unwrap();
        let mock = MockIdeogramForward { with_uncond: true };
        let cancel = CancelFlag::new();

        // 1. Quality + inpaint mask blend over full 6 steps vs direct pre-migration reference.
        let mut expected = z0_init.clone();
        let mut expected_sigmas = Vec::new();
        for i in (0..num_steps).rev() {
            let t_val = schedule.eval(si[i + 1]) as f32;
            let s_val = schedule.eval(si[i]) as f32;
            expected_sigmas.push(t_val);
            let pos_v = mock.predict_cond(&expected, t_val, i, &cancel).unwrap();
            let neg_v = mock
                .predict_uncond(&expected, t_val, i, &cancel)
                .unwrap()
                .unwrap();
            let gw = if i < POLISH_STEPS {
                POLISH_GUIDANCE
            } else {
                guidance
            };
            let v = ((pos_v * gw as f64).unwrap() + (neg_v * (1.0 - gw) as f64).unwrap()).unwrap();
            expected = (&expected + (v * (s_val - t_val) as f64).unwrap()).unwrap();
            let init_noised = add_noise_by_interpolation(&clean, &noise, s_val).unwrap();
            let keep = mask.affine(-1.0, 1.0).unwrap();
            expected = (expected.broadcast_mul(&mask).unwrap()
                + init_noised.broadcast_mul(&keep).unwrap())
            .unwrap();
        }

        let driver = IdeogramEulerDriver::new(
            "candle_ideogram_euler_quality",
            schedule,
            si.clone(),
            num_steps,
            0,
            guidance,
            MockIdeogramForward { with_uncond: true },
        )
        .unwrap();
        let mut state = DriverRunState::new();
        let mut observed_positions = Vec::new();
        let mut observed_sigmas = Vec::new();
        let mut progress_seen = Vec::new();
        let mut on_progress = |p: Progress| progress_seen.push(p);
        let mut on_observe = |info: &DriverStepInfo, _z: &Tensor| -> gen_core::Result<()> {
            observed_positions.push(info.outer_step);
            observed_sigmas.push(info.sigma);
            Ok(())
        };
        let mut on_post_step =
            |info: &DriverStepInfo, latent: Tensor| -> gen_core::Result<Tensor> {
                let init_noised =
                    add_noise_by_interpolation(&clean, &noise, info.next_sigma).unwrap();
                let keep = mask.affine(-1.0, 1.0).unwrap();
                Ok((latent.broadcast_mul(&mask).unwrap()
                    + init_noised.broadcast_mul(&keep).unwrap())
                .unwrap())
            };
        let mut hooks = StepHooks::new(&mut on_progress);
        hooks.on_observe = Some(&mut on_observe);
        hooks.on_post_step = Some(&mut on_post_step);

        let out = run_candle_driver_slices(
            &driver,
            [SliceSpec::full(num_steps)],
            gen_core::BoundaryState::XSigma(z0_init.clone()),
            num_steps,
            11,
            &cancel,
            None,
            &mut state,
            &mut hooks,
            |_, out, _| Ok(out),
        )
        .unwrap();
        let got = match out {
            gen_core::BoundaryState::XSigma(x) => x,
            _ => panic!("expected XSigma"),
        };
        assert!(
            candle_tensors_bit_equal(&got, &expected),
            "Candle Ideogram driver must be bit-identical to pre-migration loop"
        );
        assert_eq!(observed_positions, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(observed_sigmas, expected_sigmas);
        assert_eq!(progress_seen.len(), num_steps);

        // 2. Early-stop `run_from = 2` executes only steps i={5,4,3,2} (4 steps).
        let run_from = 2usize;
        let total_run = num_steps - run_from;
        let mut expected_early = z0_init.clone();
        for i in (run_from..num_steps).rev() {
            let t_val = schedule.eval(si[i + 1]) as f32;
            let s_val = schedule.eval(si[i]) as f32;
            let pos_v = mock
                .predict_cond(&expected_early, t_val, i, &cancel)
                .unwrap();
            let neg_v = mock
                .predict_uncond(&expected_early, t_val, i, &cancel)
                .unwrap()
                .unwrap();
            let gw = if i < POLISH_STEPS {
                POLISH_GUIDANCE
            } else {
                guidance
            };
            let v = ((pos_v * gw as f64).unwrap() + (neg_v * (1.0 - gw) as f64).unwrap()).unwrap();
            expected_early = (&expected_early + (v * (s_val - t_val) as f64).unwrap()).unwrap();
        }
        let early_driver = IdeogramEulerDriver::new(
            "candle_ideogram_euler_quality",
            schedule,
            si,
            num_steps,
            run_from,
            guidance,
            MockIdeogramForward { with_uncond: true },
        )
        .unwrap();
        let mut early_state = DriverRunState::new();
        let mut early_progress = Vec::new();
        let mut on_early_progress = |p: Progress| early_progress.push(p);
        let mut early_hooks = StepHooks::new(&mut on_early_progress);
        let early_out = run_candle_driver_slices(
            &early_driver,
            [SliceSpec::full(total_run)],
            gen_core::BoundaryState::XSigma(z0_init),
            total_run,
            11,
            &cancel,
            None,
            &mut early_state,
            &mut early_hooks,
            |_, out, _| Ok(out),
        )
        .unwrap();
        let got_early = match early_out {
            gen_core::BoundaryState::XSigma(x) => x,
            _ => panic!("expected XSigma"),
        };
        assert!(candle_tensors_bit_equal(&got_early, &expected_early));
        assert_eq!(
            early_progress,
            vec![
                Progress::Step {
                    current: 1,
                    total: 4
                },
                Progress::Step {
                    current: 2,
                    total: 4
                },
                Progress::Step {
                    current: 3,
                    total: 4
                },
                Progress::Step {
                    current: 4,
                    total: 4
                },
            ]
        );
    }

    #[test]
    fn ideogram_euler_driver_step_cache_zero_equivalence_skip_and_image_boundary_reset() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct StepCacheMockForward {
            tail_calls: AtomicUsize,
            second_image_step0_eval: AtomicBool,
            in_second_image: AtomicBool,
            second_image_calls: AtomicUsize,
        }

        impl IdeogramVelocityForward for StepCacheMockForward {
            fn predict_cond(
                &self,
                z: &Tensor,
                _t_val: f32,
                _step_idx: usize,
                _cancel: &CancelFlag,
            ) -> CResult<Tensor> {
                let before = self.tail_calls.load(Ordering::Relaxed);
                let out = candle_gen::step_cache::run_single_stream(
                    4,
                    z.clone(),
                    |x| x + 1.0,
                    |x| {
                        self.tail_calls.fetch_add(1, Ordering::Relaxed);
                        x + 0.25
                    },
                    |e| e,
                )?;
                if self.in_second_image.load(Ordering::Relaxed)
                    && self.second_image_calls.fetch_add(1, Ordering::Relaxed) == 0
                {
                    self.second_image_step0_eval.store(
                        self.tail_calls.load(Ordering::Relaxed) > before,
                        Ordering::Relaxed,
                    );
                }
                Ok(out)
            }

            fn predict_uncond(
                &self,
                z: &Tensor,
                _t_val: f32,
                _step_idx: usize,
                _cancel: &CancelFlag,
            ) -> CResult<Option<Tensor>> {
                let out = candle_gen::step_cache::run_single_stream(
                    4,
                    z.clone(),
                    |x| x + 0.5,
                    |x| {
                        self.tail_calls.fetch_add(1, Ordering::Relaxed);
                        x + 0.1
                    },
                    |e| e,
                )?;
                Ok(Some(out))
            }
        }

        let num_steps = 5usize;
        let run_from = 0usize;
        let (mu, std) = preset_mu_std(num_steps);
        let schedule = LogitNormalSchedule::for_resolution(512, 512, mu, std);
        let si = make_step_intervals(num_steps);
        let cancel = CancelFlag::new();
        let z0 =
            Tensor::from_slice(&[1.0f32, -0.5, 0.25, 2.0], (1, 1, 2, 2), &Device::Cpu).unwrap();

        let run_two_images = |cfg: Option<gen_core::StepCacheConfig>| {
            let driver = IdeogramEulerDriver::new(
                "candle_ideogram_step_cache_test",
                schedule,
                si.clone(),
                num_steps,
                run_from,
                4.0,
                StepCacheMockForward {
                    tail_calls: AtomicUsize::new(0),
                    second_image_step0_eval: AtomicBool::new(false),
                    in_second_image: AtomicBool::new(false),
                    second_image_calls: AtomicUsize::new(0),
                },
            )
            .unwrap();
            let (out, tel) = candle_gen::step_cache::with_step_cache(cfg, || {
                let mut s1 = DriverRunState::new();
                let mut p1 = |_: Progress| {};
                let mut h1 = StepHooks::new(&mut p1);
                let out1 = run_candle_driver_slices(
                    &driver,
                    [SliceSpec::full(num_steps)],
                    gen_core::BoundaryState::XSigma(z0.clone()),
                    num_steps,
                    1,
                    &cancel,
                    None,
                    &mut s1,
                    &mut h1,
                    |_, out, _| Ok(out),
                )
                .unwrap();
                let z1 = match out1 {
                    gen_core::BoundaryState::XSigma(x) => x,
                    _ => panic!("expected XSigma"),
                };
                driver
                    .forward
                    .in_second_image
                    .store(true, Ordering::Relaxed);
                let mut s2 = DriverRunState::new();
                let mut p2 = |_: Progress| {};
                let mut h2 = StepHooks::new(&mut p2);
                let out2 = run_candle_driver_slices(
                    &driver,
                    [SliceSpec::full(num_steps)],
                    gen_core::BoundaryState::XSigma(z1),
                    num_steps,
                    2,
                    &cancel,
                    None,
                    &mut s2,
                    &mut h2,
                    |_, out, _| Ok(out),
                )
                .unwrap();
                match out2 {
                    gen_core::BoundaryState::XSigma(x) => x,
                    _ => panic!("expected XSigma"),
                }
            });
            (
                out,
                tel,
                driver.forward.tail_calls.load(Ordering::Relaxed),
                driver
                    .forward
                    .second_image_step0_eval
                    .load(Ordering::Relaxed),
            )
        };

        let (base, base_tel, base_tails, _) = run_two_images(None);
        let (zero, zero_tel, zero_tails, _) =
            run_two_images(Some(gen_core::StepCacheConfig::first_block_cache(0.0)));
        let (_pos, pos_tel, pos_tails, second_img_reset) =
            run_two_images(Some(gen_core::StepCacheConfig::first_block_cache(0.25)));

        assert!(base_tel.is_none());
        assert_eq!(base_tails, num_steps * 4);
        assert!(candle_tensors_bit_equal(&base, &zero));
        let zero_tel = zero_tel.unwrap();
        assert_eq!(zero_tel.skipped_steps, 0);
        assert_eq!(zero_tel.evaluated_steps, (num_steps * 4) as u32);
        assert_eq!(zero_tails, num_steps * 4);
        let pos_tel = pos_tel.unwrap();
        assert!(pos_tel.skipped_steps > 0);
        assert_eq!(pos_tails, pos_tel.evaluated_steps as usize);
        assert!(
            second_img_reset,
            "second image run (span.start == 0) must reset step cache"
        );
    }
}
