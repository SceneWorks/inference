//! # candle-gen-lens
//!
//! The **Lens / Lens-Turbo** text-to-image provider for [`candle-gen`](candle_gen) — the candle
//! (Windows/CUDA) sibling of the `mlx-gen` Lens port (epic 3164). Lens is a three-component model:
//!
//! 1. a **gpt-oss-20b** MoE LLM used **encoder-only** ([`text_encoder`]) — 24-layer / 32-expert /
//!    top-4, attention sinks, alternating sliding/full attention, YaRN RoPE, clamped-SwiGLU experts,
//!    MXFP4-native expert weights; run forward capturing hidden states at `[5, 11, 17, 23]`;
//! 2. a **48-layer dual-stream MMDiT** ([`transformer`], `LensTransformer2DModel`, sc-5112) —
//!    fused-QKV joint attention over `[img, txt]`, complex axial RoPE ([`rope`]), AdaLN dual
//!    modulation, SwiGLU MLPs, multi-layer text front-end;
//! 3. the **Flux.2 VAE** ([`vae`], `AutoencoderKLFlux2`, sc-5113) — reused from `candle-gen-flux2`
//!    via a thin decode shim (reshape the DiT output into the packed NCHW grid → `decode_packed`).
//!
//! This crate is being built story-by-story under epic **5107**. The first landed piece is the
//! gpt-oss encoder decoder block ([`text_encoder`], sc-5108): a from-scratch port — candle-transformers
//! ships no `gpt_oss` model (the Gate-0 spike found upstream PRs #3129/#3581/#3391 all unmerged), so
//! the decoder is adapted from the verified-parity reference in candle PR #3581 onto `candle_nn`.
//!
//! **Dtype:** the encoder runs **bf16** (the checkpoint's native non-expert dtype); the MXFP4 expert
//! weights are dequantized to bf16 at load (sc-5108 bring-up). The eventual MXFP4 → GGUF Q4 `QMatMul`
//! transcode that keeps the ~12 GB footprint is sc-5111.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod adapters;
pub mod preview;
pub mod quant;
pub mod reasoner;
pub mod resolution;
pub mod rope;
pub mod schedule;
pub mod text;
pub mod text_encoder;
pub mod training;
pub mod transformer;
pub mod vae;

#[cfg(test)]
mod testfix;

pub use adapters::{install_additive, merge_adapters, AdditiveReport, MergeReport};
pub use quant::QLinear;
pub use reasoner::{LensReasoner, DEFAULT_MAX_NEW_TOKENS};

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::safetensors::MmapedSafetensors;
use candle_gen::candle_core::{DType, Device, IndexOp, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::{
    self, AdapterSpec, Capabilities, GenerationOutput, GenerationRequest, Generator, Image,
    LoadSpec, Modality, ModelDescriptor, OffloadPolicy, PidWeights, Precision, Progress, Quant,
    WeightsSource,
};
use candle_gen::{CandleError, LatentDecoder, Result as CResult};
use candle_gen_pid::PidEngine;
use rand::{rngs::StdRng, SeedableRng};

/// The PiD backbone (latent-space) tag for Lens (epic 7840 / sc-7853). Lens reuses the FLUX.2 VAE, so
/// its latent space is `flux2` — the same packed 128-ch BN-normalized student FLUX.2 resolves.
const PID_BACKBONE: &str = "flux2";

use candle_gen::gen_core::sampling::TimestepConvention;
use schedule::{cfg_rescale, lens_mu, lens_sigmas, LensSamplingDefaults, BASE, TURBO};
use text::{LensTokenizer, TXT_OFFSET};
use text_encoder::{Config as EncoderConfig, GptOssTextEncoder, DEFAULT_SELECTED_LAYERS};
use transformer::{LensDitConfig, LensTransformer};
use vae::Flux2Vae;

/// Registry id — the distilled turbo variant (4-step / guidance 1.0).
pub const MODEL_ID_TURBO: &str = "lens_turbo";
/// Registry id — the base variant (20-step / CFG 5.0).
pub const MODEL_ID_BASE: &str = "lens";

/// The VAE downsample factor (`vae_scale_factor`): a Lens latent cell maps to a 16×16 pixel tile
/// (Flux.2's 8× conv VAE composed with the 2× DiT patchify). Image dims must be multiples of this.
pub const VAE_SCALE_FACTOR: u32 = 16;

/// The one production text-encoder window SC-15800 publishes.
///
/// Real packed weights, release build, CUDA device 0 (95.59 GiB RTX PRO 6000 Blackwell), driver
/// RESERVED high-water in GiB. Each cell is the maximum over actual 25/47/92-token Lens tokenizer
/// outputs; every captured conditioning tensor and mask was byte-identical to the resident path.
///
/// | tier | resident | w1 | w2 | w4 | w8 | all 24 |
/// |---|---:|---:|---:|---:|---:|---:|
/// | q4 | 13.562 | 1.719 | 2.219 | 3.281 | 5.312 | 13.531 |
/// | q8 | 24.625 | 2.094 | 2.906 | 4.594 | 7.906 | 21.344 |
///
/// Window 1 cuts the binding conditioning peak 87.3% at q4 and 91.5% at q8. The all-covering
/// mutation restores the resident live set (q8 RESERVED is lower because the sidecar path avoids the
/// resident loader's one-time conversion transient). Prompt length changes the minimum-window peak
/// by at most 64 MiB over this sweep, so it does not alter the selected window. No wider window buys
/// a memory advantage; publish the tightest one. An end-to-end q4 Lens-Turbo request (512x512, one
/// denoise step, seed 15800) produced byte-identical pixels while reducing RESERVED request peak from
/// 21.875 GiB resident to 8.281 GiB Sequential+Deferred/window-1 (62.1%). The dense/MXFP4 control
/// measured 38.781 GiB resident, 3.156 GiB at window 1, and 38.969 GiB for all 24 layers, with exact
/// conditioning bytes. It is deliberately ineligible because opening a dense layer performs
/// source-format conversion inside each window rather than the required post-SC-16096 device-format
/// transfer.
pub const DEFAULT_TEXT_ENCODER_WINDOW: usize = 1;
/// Shared Lens/Candle ladder candidates. These match the proved MLX geometry where the backend
/// primitives are equivalent; entry-specific calibration remains owned by the catalog stories.
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512, 448, 384, 320, 256];
pub const DECODE_TILE_EDGE: u32 = 512;
pub const DECODE_OVERLAP: u32 = 128;
pub const ATTENTION_CHUNK_SIZE: u32 = 16_777_216;
pub const TRANSFORMER_WINDOW_SIZES: &[u32] = &[1, 2, 4, 8, 12, 24];
pub const TRANSFORMER_BLOCK_COUNT: u32 = 48;
pub const MEMORY_CALIBRATION_FINGERPRINT: &str =
    "lens-candle-cuda-shared-ladder-device-format-blocks-v1";
/// Static, weights-free identity namespace for the registry declaration walk. Never a measurement.
///
/// A contract built from a real load leaves an unnameable route's calibration `None`, so admission
/// must name an explicit estimate authority. The weights-free surfaces cannot do that: the shared
/// conformance walk needs *some* identity. This namespace supplies one whose value is structural,
/// and it is asserted disjoint from every production string.
pub const STATIC_BEHAVIOR_FINGERPRINT: &str = "lens-candle-registry-behavior-v1";
/// Fixed harmony-preamble `Current date:`. The preamble is the first [`TXT_OFFSET`] tokens, which are
/// **sliced off** before the DiT conditioning, so the date never reaches the image path — a fixed
/// constant keeps generation deterministic regardless of wall-clock.
pub const DEFAULT_DATE: &str = "2025-01-01";

/// The encoder + DiT run **bf16** (the checkpoint dtype). By default the MXFP4 experts dequantize to
/// bf16 at load; with `spec.quantize` they transcode to GGUF Q4/Q8 instead (sc-5111, the quantized
/// experts then compute in f32). The VAE always runs **f32** (the shared Flux.2 decoder).
const ENC_DTYPE: DType = DType::BF16;
const DIT_DTYPE: DType = DType::BF16;
const VAE_DTYPE: DType = DType::F32;

/// The loaded four components, shared by both variants (cloneable `Arc` handles).
#[derive(Clone)]
struct Components {
    text: TextComponents,
    heavy: HeavyComponents,
}

#[derive(Clone)]
struct TextComponents {
    tokenizer: Arc<LensTokenizer>,
    encoder: Arc<GptOssTextEncoder>,
}

#[derive(Clone)]
struct HeavyComponents {
    transformer: Arc<LensTransformer>,
    vae: Arc<Flux2Vae>,
    /// Optional NVIDIA PiD super-resolving decoder (epic 7840 / sc-7853), loaded once when the model
    /// was loaded with `LoadSpec::pid`. `None` ⇒ the native `Flux2Vae` decode (the default path).
    pid: Option<Arc<PidEngine>>,
}

/// A loadable Lens pipeline (the snapshot root + device + any DiT LoRA/LoKr adapters + optional DiT
/// quant level); components are loaded lazily on first use.
struct Pipeline {
    root: PathBuf,
    device: Device,
    /// LoRA/LoKr adapters merged into the `transformer/` weights on load (sc-5116). Empty = the stock
    /// mmap path.
    adapters: Vec<AdapterSpec>,
    /// Q4/Q8 quantization requested at load (`None` = dense bf16). When set it transcodes **both** the
    /// gpt-oss encoder MoE experts to GGUF (sc-5111, the ~12 GB encoder footprint) and the DiT's
    /// compute-heavy linears (sc-5117) — the encoder is the memory hog, the DiT the compute. The VAE
    /// stays f32. One `Quant` drives both; each consumer maps it to the GGUF block dtype it needs.
    quant: Option<Quant>,
    /// The `LoadSpec::pid` component captured at load (epic 7840 / sc-7853), threaded into the lazy
    /// component build so the PiD engine loads once alongside the base model. `None` when not opted in.
    pid_spec: Option<PidWeights>,
    loaded_spec: Option<LoadSpec>,
}

impl Pipeline {
    fn load(
        root: &Path,
        device: &Device,
        adapters: Vec<AdapterSpec>,
        quant: Option<Quant>,
        pid_spec: Option<PidWeights>,
    ) -> Self {
        Self {
            root: root.to_path_buf(),
            device: device.clone(),
            adapters,
            quant,
            pid_spec,
            loaded_spec: None,
        }
    }

    fn with_load_spec(mut self, spec: LoadSpec) -> Self {
        self.loaded_spec = Some(spec);
        self
    }

    /// The sorted `.safetensors` files of a snapshot sub-dir (errors if the dir or its weights are
    /// missing).
    fn component_files(&self, sub: &str) -> CResult<Vec<PathBuf>> {
        let dir = self.root.join(sub);
        if !dir.is_dir() {
            return Err(CandleError::Msg(format!(
                "lens snapshot is missing the {sub}/ dir (expected a Lens diffusers snapshot at {})",
                self.root.display()
            )));
        }
        // Shared sorted-`.safetensors` resolver (sc-8999 / F-019); the crafted "missing dir" message
        // above stays local (it names the expected Lens snapshot).
        candle_gen::sorted_safetensors(&dir, "lens")
    }

    /// A `VarBuilder` over the `.safetensors` of a snapshot sub-dir, mmapped at `dtype`.
    fn component_vb(&self, sub: &str, dtype: DType) -> CResult<VarBuilder<'static>> {
        let files = self.component_files(sub)?;
        candle_gen::mmap_var_builder(&files, dtype, &self.device)
    }

    /// The parsed [`candle_gen::quant::PackedConfig`] of a snapshot sub-dir's `config.json`, when it is a
    /// **pre-quantized MLX-packed tier** (its `config.json` carries a `quantization` block). `None` when
    /// the config is absent/unreadable or dense. Used by [`load_components`](Self::load_components) to
    /// thread the parsed `group_size` into a LOUD guard (sc-9474): the shared packed loaders
    /// (`QLinear::linear_detect` for the DiT, `repack_packed_weight` for the encoder experts) repack at
    /// the MLX default group size 64 that every hosted `SceneWorks/lens-mlx` tier uses, so a hypothetical
    /// future group-32 tier fails at load rather than silently repacking u32 codes to garbage.
    fn packed_config(&self, sub: &str) -> Option<candle_gen::quant::PackedConfig> {
        let path = self.root.join(sub).join("config.json");
        candle_gen::gen_core::__model_input_result!(
            std::fs::read_to_string(&path)
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                .and_then(|v| candle_gen::quant::PackedConfig::from_config(&v)),
            "candle-gen-lens::Pipeline::packed_config/configuration",
            Configuration,
            &[&path]
        )
    }

    fn packed_group_size(&self, sub: &str) -> Option<i32> {
        self.packed_config(sub).map(|config| config.group_size)
    }

    /// Assert a packed component's declared `group_size` is the MLX default 64 the shared packed loaders
    /// assume (sc-9474). A dense/absent config is `None` and skips the guard. A future non-64 tier must
    /// thread the parsed group size through the shared `*_gs` entry points (as candle-gen-boogu, sc-9410)
    /// before it can load.
    fn guard_packed_group_size(&self, sub: &str) -> CResult<()> {
        if let Some(gs) = self.packed_group_size(sub) {
            let default = candle_gen::quant::MLX_GROUP_SIZE as i32;
            if gs != default {
                return Err(CandleError::Msg(format!(
                    "lens {sub}/ packed tier declares quantization.group_size = {gs} but the \
                     candle-gen-lens packed loaders assume the MLX default {default} (sc-9474). Thread \
                     the parsed group_size through the shared `*_gs` entry points (as candle-gen-boogu \
                     does) before loading this tier."
                )));
            }
        }
        Ok(())
    }

    fn packed_sidecars(
        &self,
        sub: &str,
        cancel: &gen_core::CancelFlag,
    ) -> CResult<Option<Arc<candle_gen::quant::PackedWeightSidecars>>> {
        candle_gen::check_cancel(cancel)?;
        let Some(packed) = self.packed_config(sub) else {
            return Ok(None);
        };
        let files = self.component_files(sub)?;
        let prepared = candle_gen::quant::PackedWeightSidecars::open_and_prepare_cancelable(
            &files,
            &self.root.join(sub),
            packed,
            &self.device,
            cancel,
        );
        if cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let (_, sidecars) = prepared?;
        Ok(Some(Arc::new(sidecars)))
    }

    fn load_components(&self) -> CResult<Components> {
        // sc-9474: both already-quantize→packed conversions below (the encoder MoE experts via
        // `repack_packed_weight`, the DiT projections via `QLinear::linear_detect`) repack at the MLX
        // default group size 64. Assert the parsed `quantization.group_size` matches before loading, so a
        // future group-32 tier (as boogu's is) fails LOUD instead of silently repacking to garbage.
        self.guard_packed_group_size("text_encoder")?;
        self.guard_packed_group_size("transformer")?;
        let text = self.load_resident_text_components()?;
        // Adapters ride as **forward-time additive residuals** on the DiT's projections — on BOTH the
        // packed and the dense tier (sc-11105, additive-everywhere for epic 10765). The base weight is
        // never mutated: the packed base stays packed (no dense `W` to fold into anyway), and the dense
        // base stays an unmutated mmap — so the offload/eviction path can drop-and-restore it cheaply
        // (a folded `W += δ` pins an in-memory host copy). `install_additive` equals the old dense fold
        // to f32 tolerance (~1 ULP), so this trades a byte-exact adapter render for an evictable base.
        let mut transformer = LensTransformer::new(
            &LensDitConfig::lens(),
            self.component_vb("transformer", DIT_DTYPE)?,
        )?;
        if !self.adapters.is_empty() {
            adapters::install_additive(&mut transformer, &self.adapters)?;
        }
        // Q4/Q8 the DiT's compute-heavy linears. Two routes compose (sc-9413): a packed MLX tier
        // (`SceneWorks/lens-mlx`, `.scales` present) already loaded each projection straight from the
        // packed parts inside `LensTransformer::new` (no dense staging), so this pass is a **no-op**
        // over those; a dense bf16 tier loaded dense, so this pass folds it to `Q4_0`/`Q8_0` in place.
        // The `install_additive → quantize` ordering: `AdaptLinear::quantize` folds only the **base**
        // (dense→packed) and leaves any forward-time residual attached, so a dense-tier LoRA + Q4 request
        // keeps its residual; the per-`QLinear` `quantize` no-ops on an already-packed base.
        if let Some(quant) = self.quant {
            transformer.quantize(quant)?;
        }
        let vae = Flux2Vae::new(self.component_vb("vae", VAE_DTYPE)?)?;
        // Load the optional PiD super-resolving decoder once (epic 7840 / sc-7853) when the caller
        // opted in via `LoadSpec::pid`; Lens shares the FLUX.2 VAE latent space (`flux2` student).
        let pid = match self.pid_spec.as_ref() {
            Some(spec) => Some(Arc::new(PidEngine::from_spec(
                spec,
                PID_BACKBONE,
                &self.device,
            )?)),
            None => None,
        };
        Ok(Components {
            text,
            heavy: HeavyComponents {
                transformer: Arc::new(transformer),
                vae: Arc::new(vae),
                pid,
            },
        })
    }

    fn load_resident_text_components(&self) -> CResult<TextComponents> {
        self.guard_packed_group_size("text_encoder")?;
        let tokenizer =
            LensTokenizer::from_file(self.root.join("tokenizer").join("tokenizer.json"))?;
        let encoder = GptOssTextEncoder::new_quant(
            &EncoderConfig::gpt_oss_20b(),
            self.component_vb("text_encoder", ENC_DTYPE)?,
            // `ggml_dtype` is `Err` for `Quant::Nvfp4` (no GGUF block type — NVFP4 is served by
            // `Nvfp4Linear`, sc-11042); `transpose()?` surfaces that instead of the GGUF fold path.
            self.quant.map(quant::ggml_dtype).transpose()?,
        )?;
        Ok(TextComponents {
            tokenizer: Arc::new(tokenizer),
            encoder: Arc::new(encoder),
        })
    }

    /// Encode one prompt → its `num_text_layers` captured gpt-oss layers (sliced at [`TXT_OFFSET`]) +
    /// the valid mask `[1, S]` (all-1; a single prompt is unpadded). A prompt shorter than the offset
    /// (never, for real prompts) collapses to length-0 features.
    fn load_streamable_text_components(
        &self,
        cancel: &gen_core::CancelFlag,
    ) -> CResult<TextComponents> {
        candle_gen::check_cancel(cancel)?;
        self.guard_packed_group_size("text_encoder")?;
        let tokenizer =
            LensTokenizer::from_file(self.root.join("tokenizer").join("tokenizer.json"))?;
        let files = self.component_files("text_encoder")?;
        let vb = candle_gen::mmap_var_builder(&files, ENC_DTYPE, &self.device)?;
        let quant = self.quant.map(quant::ggml_dtype).transpose()?;
        let encoder = GptOssTextEncoder::new_quant_streamable(
            &EncoderConfig::gpt_oss_20b(),
            vb,
            files,
            quant,
            self.packed_sidecars("text_encoder", cancel)?,
        )?;
        Ok(TextComponents {
            tokenizer: Arc::new(tokenizer),
            encoder: Arc::new(encoder),
        })
    }

    fn load_heavy_components(
        &self,
        stream_transformer_blocks: bool,
        cancel: &gen_core::CancelFlag,
    ) -> CResult<HeavyComponents> {
        self.guard_packed_group_size("transformer")?;
        candle_gen::check_cancel(cancel)?;
        let mut transformer = if stream_transformer_blocks {
            if !self.adapters.is_empty() {
                return Err(CandleError::Msg(
                    "lens: streamed DiT residency is not calibrated with adapters".into(),
                ));
            }
            let sidecars = self
                .packed_sidecars("transformer", cancel)?
                .ok_or_else(|| {
                    CandleError::Msg(
                        "lens: streamed DiT residency requires an already-packed q4/q8 transformer"
                            .into(),
                    )
                })?;
            LensTransformer::new_block_streamed(
                &LensDitConfig::lens(),
                self.component_vb("transformer", DIT_DTYPE)?,
                sidecars,
            )?
        } else {
            LensTransformer::new(
                &LensDitConfig::lens(),
                self.component_vb("transformer", DIT_DTYPE)?,
            )?
        };
        if !self.adapters.is_empty() {
            adapters::install_additive(&mut transformer, &self.adapters)?;
        }
        if let Some(quant) = self.quant.filter(|_| !stream_transformer_blocks) {
            transformer.quantize(quant)?;
        }
        let vae = Flux2Vae::new(self.component_vb("vae", VAE_DTYPE)?)?;
        let pid = match self.pid_spec.as_ref() {
            Some(spec) => Some(Arc::new(PidEngine::from_spec(
                spec,
                PID_BACKBONE,
                &self.device,
            )?)),
            None => None,
        };
        Ok(HeavyComponents {
            transformer: Arc::new(transformer),
            vae: Arc::new(vae),
            pid,
        })
    }

    fn encode_one(
        &self,
        comps: &TextComponents,
        prompt: &str,
        date: &str,
        window: Option<usize>,
        cancel: &gen_core::CancelFlag,
    ) -> CResult<(Vec<Tensor>, Tensor)> {
        let ids = comps.tokenizer.encode(prompt, date)?;
        let l = ids.len();
        let input_ids = Tensor::from_vec(ids, (1, l), &self.device)?;
        let layers = comps.encoder.capture_with_window(
            &input_ids,
            &DEFAULT_SELECTED_LAYERS,
            window,
            cancel,
        )?;
        if l > TXT_OFFSET {
            let s = l - TXT_OFFSET;
            let features = layers
                .iter()
                .map(|f| f.narrow(1, TXT_OFFSET, s))
                .collect::<candle_gen::candle_core::Result<Vec<_>>>()?;
            let mask = Tensor::ones((1, s), DType::F32, &self.device)?;
            Ok((features, mask))
        } else {
            let dim = layers[0].dim(2)?;
            let features = (0..DEFAULT_SELECTED_LAYERS.len())
                .map(|_| Tensor::zeros((1, 0, dim), ENC_DTYPE, &self.device))
                .collect::<candle_gen::candle_core::Result<Vec<_>>>()?;
            let mask = Tensor::zeros((1, 0), DType::F32, &self.device)?;
            Ok((features, mask))
        }
    }

    /// Encode positives + negatives and assemble the joint CFG batch: each feature layer is
    /// `[2, S_txt, 2880]` (`[pos; neg]`) and the mask is `[2, S_txt]` (`1` = valid). An empty negative
    /// is the **unconditional branch**: zero text features + an all-zero mask (no text tokens), not a
    /// second encode.
    ///
    /// When `guided` is false (effective guidance `== 1.0`, the `lens_turbo` DEFAULT) the joint batch
    /// collapses to `cond` under [`cfg_rescale`], so the uncond half is neither encoded nor batched —
    /// each layer is `[1, S_txt, 2880]` and the mask `[1, S_txt]` (sc-8993). The denoise loop then runs
    /// a single (batch-1) DiT forward per step instead of two.
    #[allow(clippy::too_many_arguments)]
    fn encode_prompt(
        &self,
        comps: &TextComponents,
        prompt: &str,
        negative: &str,
        date: &str,
        guided: bool,
        window: Option<usize>,
        cancel: &gen_core::CancelFlag,
    ) -> CResult<(Vec<Tensor>, Tensor)> {
        let (pos_feats, pos_mask) = self.encode_one(comps, prompt, date, window, cancel)?;
        if !guided {
            // Guidance disabled: skip the uncond encode/batch entirely; cond-only conditioning.
            let features = pos_feats
                .iter()
                .map(|f| f.to_dtype(DIT_DTYPE))
                .collect::<candle_gen::candle_core::Result<Vec<_>>>()?;
            return Ok((features, pos_mask));
        }
        let s_pos = pos_feats[0].dim(1)?;
        let (neg_feats, neg_mask) = if negative.trim().is_empty() {
            let zeros = pos_feats
                .iter()
                .map(|f| f.zeros_like())
                .collect::<candle_gen::candle_core::Result<Vec<_>>>()?;
            (zeros, pos_mask.zeros_like()?)
        } else {
            self.encode_one(comps, negative, date, window, cancel)?
        };
        let s_neg = neg_feats[0].dim(1)?;

        let target = s_pos.max(s_neg);
        let pos_feats = pad_features(&pos_feats, s_pos, target, &self.device)?;
        let neg_feats = pad_features(&neg_feats, s_neg, target, &self.device)?;
        let pos_mask = pad_mask(&pos_mask, s_pos, target, &self.device)?;
        let neg_mask = pad_mask(&neg_mask, s_neg, target, &self.device)?;

        let mut features = Vec::with_capacity(pos_feats.len());
        for (pf, nf) in pos_feats.iter().zip(neg_feats.iter()) {
            features.push(Tensor::cat(&[pf, nf], 0)?.to_dtype(DIT_DTYPE)?);
        }
        let mask = Tensor::cat(&[&pos_mask, &neg_mask], 0)?;
        Ok((features, mask))
    }

    /// The denoising loop over the joint CFG conditioning + an initial latent
    /// (`[1, latent_h·latent_w, 128]`). Returns the final patch-space latents (feed to [`vae::decode`]).
    ///
    /// Routed through the unified curated sampler/scheduler framework (epic 7114 P4, sc-7123): the
    /// `scheduler` axis picks the σ schedule over the Lens empirical-μ shift (`native` = the legacy
    /// `flow_match` `build_flow_sigmas`), the `sampler` axis picks the integrator. The DEFAULT
    /// (`euler` over the native schedule) is the N1 no-op — algebraically the legacy `euler_step` loop
    /// `x + v·(σ_{i+1} − σ_i)` within the framework's `to_d` round-trip tolerance. Lens feeds the raw
    /// (shifted) sigma as the model timestep (`Sigma` convention) and is standard-guidance, so the CFG
    /// (`cfg_rescale`) lives inside the `predict` closure — a multi-eval solver re-runs the whole closure.
    ///
    /// `preview` is the optional per-step latent preview hook (epic 16948, sc-16955). Lens shares the
    /// FLUX.2 32-channel latent space and packed token layout, so it reuses
    /// [`candle_gen_flux2::preview::hook`] rather than owning a projector — see the module docs there
    /// for why the projection runs after the VAE-owned de-normalize + unpatchify. `None` is
    /// byte-identical to a run without it; the render lanes build a hook per image and the
    /// `denoise_for_parity` seam passes `None` (it has no request, and therefore no sink).
    ///
    /// The hook sees the sampler's running latent, which is the single **conditional** token stream:
    /// the joint `[cond, uncond]` batch is fused inside the predict closure and `cfg_rescale` blends
    /// it back to one velocity before returning, so no unconditional half ever becomes the latent.
    #[allow(clippy::too_many_arguments)]
    fn denoise(
        &self,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        comps: &HeavyComponents,
        features: &[Tensor],
        mask: &Tensor,
        init_latents: &Tensor,
        latent_h: usize,
        latent_w: usize,
        sigmas: &[f32],
        spans: &[std::ops::Range<usize>],
        guidance: f32,
        guided: bool,
        sampler: Option<&str>,
        seed: u64,
        cancel: &gen_core::CancelFlag,
        memory: gen_core::GenerationMemory,
        preview: Option<&candle_gen::preview::PreviewHook<'_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<Tensor> {
        let (phase0_latent_h, phase0_latent_w) = match run {
            Some(run) => {
                let (phase0_w, phase0_h) = run.plan().phase_output_size(0);
                (
                    (phase0_h / VAE_SCALE_FACTOR) as usize,
                    (phase0_w / VAE_SCALE_FACTOR) as usize,
                )
            }
            None => (latent_h, latent_w),
        };
        let init = init_latents.to_dtype(DIT_DTYPE)?;
        let attention_budget = if memory.chunk_attention {
            let size = memory.attention_chunk_size.ok_or_else(|| {
                CandleError::Msg("lens: bounded attention is missing its chunk size".into())
            })?;
            gen_core::attention_budget::AttentionBudget::from_score_elements(size as u64, false)
        } else {
            gen_core::attention_budget::AttentionBudget::from_score_elements(
                candle_gen::ATTN_SCORES_BUDGET as u64,
                false,
            )
        };
        candle_gen::execution::policy(
            "lens/lib/attention_budget",
            format!("{attention_budget:?}").into(),
        );
        let attention_plan = gen_core::attention_budget::AttentionPlan::budgeted(attention_budget)
            .with_cancel(cancel);
        let text_valid = if mask.min_all()?.to_scalar::<f32>()? == 1.0 {
            None
        } else {
            Some(mask)
        };
        let transformer_window = if memory.stream_transformer_blocks {
            memory.transformer_window_size.ok_or_else(|| {
                CandleError::Msg("lens: streamed DiT is missing its window size".into())
            })? as usize
        } else {
            TRANSFORMER_BLOCK_COUNT as usize
        };
        candle_gen::execution::policy(
            "lens/lib/transformer_window",
            format!("{transformer_window:?}").into(),
        );
        candle_gen::run_flow_sampler_spans(
            sampler,
            TimestepConvention::Sigma,
            sigmas,
            spans,
            run,
            false,
            init,
            seed,
            cancel,
            on_progress,
            preview,
            |latents, sigma| -> CResult<Tensor> {
                let seq = latents.dim(1)?;
                let (step_h, step_w) = if seq == latent_h * latent_w {
                    (latent_h, latent_w)
                } else {
                    (phase0_latent_h, phase0_latent_w)
                };
                if !guided {
                    return comps.transformer.forward_with_memory(
                        latents,
                        features,
                        text_valid,
                        sigma,
                        1,
                        step_h,
                        step_w,
                        attention_plan,
                        transformer_window,
                        cancel,
                    );
                }
                let hidden = Tensor::cat(&[latents, latents], 0)?;
                let noise = comps.transformer.forward_with_memory(
                    &hidden,
                    features,
                    text_valid,
                    sigma,
                    1,
                    step_h,
                    step_w,
                    attention_plan,
                    transformer_window,
                    cancel,
                )?;
                let cond = noise.narrow(0, 0, 1)?;
                let uncond = noise.narrow(0, 1, 1)?;
                Ok(cfg_rescale(&cond, &uncond, guidance)?)
            },
        )
    }

    fn render_planned(
        &self,
        req: &GenerationRequest,
        run: &gen_core::RenderRun<'_, '_>,
        comps: &Components,
        defaults: Defaults,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<Vec<Image>> {
        let guidance = run.plan().guidance();
        candle_gen::execution::policy("lens/lib/guidance", format!("{guidance:?}").into());
        // Standard CFG with the Lens `cfg_rescale`: at guidance == 1.0 the combine reduces exactly to
        // cond, so guidance is effectively off — skip the uncond encode/forward entirely (sc-8993).
        let guided = guidance != 1.0;
        let negative = req.negative_prompt.as_deref().unwrap_or("");
        let base_seed = run.plan().base_seed();
        let latent_h = (req.height / VAE_SCALE_FACTOR) as usize;
        let latent_w = (req.width / VAE_SCALE_FACTOR) as usize;
        let (phase0_w, phase0_h) = run.plan().phase_output_size(0);
        let init_latent_h = (phase0_h / VAE_SCALE_FACTOR) as usize;
        let init_latent_w = (phase0_w / VAE_SCALE_FACTOR) as usize;
        let sigmas = run.plan().denoise_sigmas();
        let spans = run.plan().denoise_spans();

        let (features, mask) = run.encode(|| -> CResult<_> {
            candle_gen::gen_core::with_prompt_encoding(
                on_progress,
                || -> std::result::Result<_, candle_gen::CandleError> {
                    let (features, mask) = self.encode_prompt(
                        &comps.text,
                        &req.prompt,
                        negative,
                        DEFAULT_DATE,
                        guided,
                        None,
                        &req.cancel,
                    )?;
                    Ok((features, mask))
                },
            )
        })?;
        // Resolve the decode seam once for the whole batch (epic 7840 / sc-7853): a per-generation PiD
        // decoder bound to this prompt when `req.use_pid` is set (errors if requested but not loaded),
        // else `None` → the native Flux2Vae decode. Shared across `count` images (same prompt).
        let pid_decoder = candle_gen_pid::resolve_pid_decoder(
            comps.heavy.pid.as_deref(),
            req,
            base_seed,
            defaults.id,
        )?;

        let memory = req.memory.unwrap_or_default();
        candle_gen::execution::policy("lens/lib/memory", format!("{memory:?}").into());
        run.images_with_denoise_phases(
            on_progress,
            |seed| {
                create_noise(seed, init_latent_h, init_latent_w, &self.device)
                    .map_err(CandleError::from)
            },
            |seed, init, on_progress| {
                let preview = preview::hook_for_plan(&req.preview, &comps.heavy.vae, run.plan());
                self.denoise(
                    Some(run),
                    &comps.heavy,
                    &features,
                    &mask,
                    &init,
                    latent_h,
                    latent_w,
                    sigmas,
                    &spans,
                    guidance,
                    guided,
                    req.sampler.as_deref(),
                    seed,
                    &req.cancel,
                    memory,
                    Some(&preview),
                    on_progress,
                )
            },
            |_seed, latents, on_progress| {
                on_progress(Progress::Decoding);
                let decoded = match &pid_decoder {
                    Some(pid) => {
                        candle_gen::ensure_decoder_layout(
                            Some(&candle_gen::gen_core::LENS_LATENT_SPACE),
                            pid,
                        )?;
                        let (b, _seq, c) = latents.dims3()?;
                        let packed = latents
                            .reshape((b, latent_h, latent_w, c))?
                            .permute((0, 3, 1, 2))?
                            .contiguous()?;
                        let decoded = pid.decode(&packed)?;
                        candle_gen::execution::component_runtime(
                            "lens/pid_decoder",
                            decoded.device(),
                            decoded.dtype(),
                        );
                        decoded
                    }
                    None => vae::decode_with_tiling(
                        &comps.heavy.vae,
                        &latents,
                        latent_h,
                        latent_w,
                        decode_tile(memory, defaults.id)?,
                    )?,
                };
                to_image(&decoded)
            },
        )
    }

    fn render_sequential_planned(
        &self,
        req: &GenerationRequest,
        run: &gen_core::RenderRun<'_, '_>,
        defaults: Defaults,
        stream_text: bool,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<Vec<Image>> {
        // Conditioning is always streamed one GPT-OSS layer at a time on the deferred packed
        // route. The shared rung-4 window belongs to the DiT and is consumed by `denoise` below.
        let window = if stream_text {
            Some(DEFAULT_TEXT_ENCODER_WINDOW)
        } else {
            None
        };

        let guidance = run.plan().guidance();
        candle_gen::execution::policy("lens/lib/guidance", format!("{guidance:?}").into());
        let guided = guidance != 1.0;
        let negative = req.negative_prompt.as_deref().unwrap_or("");
        let base_seed = run.plan().base_seed();
        let latent_h = (req.height / VAE_SCALE_FACTOR) as usize;
        let latent_w = (req.width / VAE_SCALE_FACTOR) as usize;
        let (phase0_w, phase0_h) = run.plan().phase_output_size(0);
        let init_latent_h = (phase0_h / VAE_SCALE_FACTOR) as usize;
        let init_latent_w = (phase0_w / VAE_SCALE_FACTOR) as usize;
        let sigmas = run.plan().denoise_sigmas();
        let spans = run.plan().denoise_spans();

        run.begin_conditioning().map_err(CandleError::from)?;
        let text = if stream_text {
            self.load_streamable_text_components(&req.cancel)?
        } else {
            self.load_resident_text_components()?
        };
        let (features, mask) = candle_gen::gen_core::with_prompt_encoding(
            on_progress,
            || -> std::result::Result<_, candle_gen::CandleError> {
                let (features, mask) = self.encode_prompt(
                    &text,
                    &req.prompt,
                    negative,
                    DEFAULT_DATE,
                    guided,
                    window,
                    &req.cancel,
                )?;
                Ok((features, mask))
            },
        )?;
        drop(text);
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        )?;
        run.end_conditioning().map_err(CandleError::from)?;

        let memory = req.memory.unwrap_or_default();
        candle_gen::execution::policy("lens/lib/memory", format!("{memory:?}").into());
        let stream_transformer_blocks = memory.stream_transformer_blocks;
        let heavy = self.load_heavy_components(stream_transformer_blocks, &req.cancel)?;
        let pid_decoder =
            candle_gen_pid::resolve_pid_decoder(heavy.pid.as_deref(), req, base_seed, defaults.id)?;
        run.images_with_denoise_phases(
            on_progress,
            |seed| {
                create_noise(seed, init_latent_h, init_latent_w, &self.device)
                    .map_err(CandleError::from)
            },
            |seed, init, on_progress| {
                let preview = preview::hook_for_plan(&req.preview, &heavy.vae, run.plan());
                self.denoise(
                    Some(run),
                    &heavy,
                    &features,
                    &mask,
                    &init,
                    latent_h,
                    latent_w,
                    sigmas,
                    &spans,
                    guidance,
                    guided,
                    req.sampler.as_deref(),
                    seed,
                    &req.cancel,
                    memory,
                    Some(&preview),
                    on_progress,
                )
            },
            |_seed, latents, on_progress| {
                on_progress(Progress::Decoding);
                let decoded = match &pid_decoder {
                    Some(pid) => {
                        candle_gen::ensure_decoder_layout(
                            Some(&candle_gen::gen_core::LENS_LATENT_SPACE),
                            pid,
                        )?;
                        let (b, _seq, c) = latents.dims3()?;
                        let packed = latents
                            .reshape((b, latent_h, latent_w, c))?
                            .permute((0, 3, 1, 2))?
                            .contiguous()?;
                        let decoded = pid.decode(&packed)?;
                        candle_gen::execution::component_runtime(
                            "lens/pid_decoder",
                            decoded.device(),
                            decoded.dtype(),
                        );
                        decoded
                    }
                    None => vae::decode_with_tiling(
                        &heavy.vae,
                        &latents,
                        latent_h,
                        latent_w,
                        decode_tile(memory, defaults.id)?,
                    )?,
                };
                to_image(&decoded)
            },
        )
    }
}

fn decode_tile(
    memory: gen_core::GenerationMemory,
    provider_id: &str,
) -> CResult<Option<(u32, u32)>> {
    if !memory.tile_vae_decode {
        return Ok(None);
    }
    let edge = memory.decode_tile_edge.ok_or_else(|| {
        CandleError::Msg(format!(
            "{provider_id}: tiled decode is missing a tile edge"
        ))
    })?;
    let overlap = memory.decode_overlap.ok_or_else(|| {
        CandleError::Msg(format!("{provider_id}: tiled decode is missing an overlap"))
    })?;
    Ok(Some((edge, overlap)))
}

/// Zero-pad each `[B, cur, C]` feature layer along the sequence axis to length `target`.
fn pad_features(
    features: &[Tensor],
    cur: usize,
    target: usize,
    device: &Device,
) -> candle_gen::candle_core::Result<Vec<Tensor>> {
    if cur == target {
        return Ok(features.to_vec());
    }
    let pad = target - cur;
    features
        .iter()
        .map(|f| {
            let (b, _, c) = f.dims3()?;
            let z = Tensor::zeros((b, pad, c), f.dtype(), device)?;
            Tensor::cat(&[f, &z], 1)
        })
        .collect()
}

/// Zero-pad a `[B, cur]` mask along the sequence axis to length `target`.
fn pad_mask(
    mask: &Tensor,
    cur: usize,
    target: usize,
    device: &Device,
) -> candle_gen::candle_core::Result<Tensor> {
    if cur == target {
        return Ok(mask.clone());
    }
    let pad = target - cur;
    let b = mask.dim(0)?;
    let z = Tensor::zeros((b, pad), DType::F32, device)?;
    Tensor::cat(&[mask, &z], 1)
}

/// Deterministic packed initial noise `[1, latent_h·latent_w, 128]` (sc-3673 pattern): N(0,1) from a
/// fixed CPU RNG (NOT candle's CUDA `randn`), then moved to `device`.
fn create_noise(
    seed: u64,
    latent_h: usize,
    latent_w: usize,
    device: &Device,
) -> candle_gen::candle_core::Result<Tensor> {
    let seq = latent_h * latent_w;
    let n = seq * 128;
    let mut rng = StdRng::seed_from_u64(candle_gen::execution::seed("lens/lib", seed));
    let data = candle_gen::seeded_normal_vec(&mut rng, n);
    Tensor::from_vec(data, (1, seq, 128), &Device::Cpu)?.to_device(device)
}

/// Convert a decoded image `[1, 3, H, W]` (NCHW) in `[-1, 1]` to an RGB8 [`Image`].
fn to_image(decoded: &Tensor) -> CResult<Image> {
    let scaled = ((decoded.clamp(-1f32, 1f32)? + 1.0)? * 127.5)?;
    let img = candle_gen::round_rgb8(&scaled)?;
    let img = img.i(0)?.to_device(&Device::Cpu)?;
    let (c, h, w) = img.dims3()?;
    if c != 3 {
        return Err(CandleError::Msg(format!(
            "lens: expected 3 channels, got {c}"
        )));
    }
    let pixels = img.permute((1, 2, 0))?.flatten_all()?.to_vec1::<u8>()?;
    Ok(Image {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

/// Per-variant sampling defaults (`num_steps`, `guidance_scale`) baked into the loaded generator.
#[derive(Clone, Copy)]
struct Defaults {
    id: &'static str,
    steps: u32,
    guidance: f32,
}

impl Defaults {
    const fn from(id: &'static str, d: LensSamplingDefaults) -> Self {
        Self {
            id,
            steps: d.num_steps as u32,
            guidance: d.guidance_scale,
        }
    }
}

const TURBO_DEFAULTS: Defaults = Defaults::from(MODEL_ID_TURBO, TURBO);
const BASE_DEFAULTS: Defaults = Defaults::from(MODEL_ID_BASE, BASE);

fn build_lens_turbo_memory_strategy_contract(spec: &LoadSpec) -> gen_core::MemoryProviderContract {
    build_lens_memory_strategy_contract_with_eligibility(
        MODEL_ID_TURBO,
        spec,
        streams_dit_blocks(spec),
        production_calibration_identity(MODEL_ID_TURBO, spec),
    )
}

#[cfg(test)]
fn build_lens_turbo_memory_strategy_contract_with_eligibility(
    spec: &LoadSpec,
    streamable: bool,
) -> gen_core::MemoryProviderContract {
    build_lens_memory_strategy_contract_with_eligibility(
        MODEL_ID_TURBO,
        spec,
        streamable,
        production_calibration_identity(MODEL_ID_TURBO, spec),
    )
}

/// Architecture axes for the Lens / Lens-Turbo routes (epic SC-22657, E2).
///
/// Lens' geometry is not read from `transformer/config.json`: the loader builds the dual-stream
/// MMDiT from the crate's own [`transformer::LensDitConfig::lens`] preset, which both routes share.
/// Reading a config the loader ignores would describe a model this provider never constructs, so
/// the axes come off the same struct handed to the DiT builder.
///
/// The decoder axes describe the shared FLUX.2 `AutoencoderKL` (`vae.rs` is a thin shim over
/// `candle_gen_flux2::vae::Flux2Vae`) and are read off that crate's own constants rather than
/// restated here (SC-22667): its `LATENT_CHANNELS` (32, exactly the DiT's `out_channels`) and its
/// `BLOCK_OUT` stage list, whose four stages — three halvings — give the x8 scale.
///
/// `vae_temporal_scale` stays `None`: FLUX.2 ships an image VAE with no temporal axis at all. A
/// structurally absent axis is declared absent, never zero (E2).
///
/// A weights-free contract — the registry's sentinel surface path, or a single-file import —
/// publishes `MemoryArchitectureFacts::default()`: nothing that *would* be loaded is resolved
/// there, so no axis is knowable.
fn architecture_facts_from_snapshot(
    _provider_id: &str,
    _root: &Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    // The exact preset the DiT builder receives; Lens and Lens-Turbo share one geometry.
    let dit = crate::transformer::LensDitConfig::lens();
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::declared(dit.num_heads),
        head_dim: af::declared(dit.head_dim),
        transformer_blocks: af::declared(dit.num_layers),
        patch_size: af::declared(dit.patch_size),
        // The decoder's own latent width — which the DiT's `out_channels` must equal, a pin the
        // tests hold — read off the crate that builds the decoder.
        latent_channels: af::declared(candle_gen_flux2::vae::LATENT_CHANNELS),
        // Each `BLOCK_OUT` stage after the first halves both spatial axes.
        vae_spatial_scale: af::declared(candle_gen_flux2::vae::BLOCK_OUT.len())
            .and_then(|stages| stages.checked_sub(1))
            .and_then(|downsamples| (downsamples <= 5).then(|| 1_u32 << downsamples)),
        // FLUX.2 ships an image `AutoencoderKL`: there is no temporal axis to declare.
        vae_temporal_scale: None,
        activation_dtype_width: af::dtype_width(DIT_DTYPE),
    }
}

/// Bytes per element of each component's **load** dtype (SC-22667, E1).
///
/// These are the three constants at the top of this file, restated as widths so the contract can
/// price what `mmap_var_builder` materializes rather than what the shards weigh on disk. The VAE is
/// the one that moves a real number: `Flux2Vae` is opened at [`VAE_DTYPE`] = `DType::F32` from a
/// bf16 checkpoint, so an on-disk sum under-declared the decoder by exactly half.
const ENC_WIDTH: u64 = 2;
const DIT_WIDTH: u64 = 2;
const VAE_WIDTH: u64 = 4;
/// The width `QLinear::fold` promotes a folded projection's `.bias` to (f32, for the post-matmul
/// add) — the one DiT leaf a Q4/Q8 request moves *up* from [`DIT_WIDTH`] (SC-22667 review).
const FOLDED_BIAS_WIDTH: u64 = 4;

/// MLX affine group size the packed Lens tiers ship and the shared loaders assume
/// (`guard_packed_group_size` rejects anything else at load).
const PACKED_GROUP: usize = candle_gen::quant::MLX_GROUP_SIZE;

/// The DiT projections `LensTransformer::quantize` folds, by checkpoint leaf name.
///
/// Everything else in `transformer/` stays dense at [`DIT_WIDTH`]: the AdaLN modulations
/// (`img_mod.1` / `txt_mod.1` are plain `Linear`, deliberately outside the `QLinear` surface), every
/// RMSNorm, and the timestep embedder.
const DIT_FOLDED_LEAVES: [&str; 10] = [
    "img_in.weight",
    "txt_in.weight",
    "proj_out.weight",
    ".img_qkv.weight",
    ".txt_qkv.weight",
    ".to_out.0.weight",
    ".to_add_out.weight",
    ".w1.weight",
    ".w2.weight",
    ".w3.weight",
];

/// Headers of one component directory, or none when it is not on disk — an unresolved component
/// contributes `0` exactly as `PerComponentBytes::from_spec_subdirs` made it.
fn component_headers(path: &Path) -> gen_core::Result<Vec<gen_core::SafetensorsTensorHeader>> {
    if gen_core::safetensors_path_bytes(path) == 0 {
        return Ok(Vec::new());
    }
    gen_core::safetensors_path_tensor_headers(path)
}

/// GGML block bytes for `elements` values at `dtype`.
fn ggml_bytes(
    elements: u64,
    dtype: candle_gen::candle_core::quantized::GgmlDType,
    what: &str,
) -> gen_core::Result<u64> {
    let block = dtype.block_size() as u64;
    if block == 0 || !elements.is_multiple_of(block) {
        return Err(gen_core::Error::Unsupported(format!(
            "lens: {what} has {elements} elements, not a whole number of {block}-wide {dtype:?} \
             blocks"
        )));
    }
    (elements / block)
        .checked_mul(dtype.type_size() as u64)
        .ok_or_else(|| gen_core::Error::Msg(format!("lens: {what} resident bytes overflow")))
}

/// Resident bytes of one MLX affine triple after Candle repacks it to its device format.
///
/// The rank-2 case is `candle_gen::quant::mlx_packed_qtensor_resident_bytes` exactly; this accepts
/// the **rank-3** fused expert triples the packed Lens text encoder ships
/// (`experts.gate_up_proj.{weight,scales,biases}`, `[experts, out, in]`) by folding the leading
/// dimensions into `out`, which is what `packed_experts` does per expert anyway.
fn repacked_triple_bytes(
    weight: &gen_core::SafetensorsTensorHeader,
    scales: &gen_core::SafetensorsTensorHeader,
    biases: &gen_core::SafetensorsTensorHeader,
) -> gen_core::Result<u64> {
    let split = |shape: &[usize]| -> Option<(u64, u64)> {
        let (last, lead) = shape.split_last()?;
        let rows = lead.iter().try_fold(1_u64, |rows, dimension| {
            rows.checked_mul(u64::try_from(*dimension).ok()?)
        })?;
        Some((rows, u64::try_from(*last).ok()?))
    };
    let describe = || format!("packed triple {:?}", weight.name);
    let (rows, packed_columns) = split(&weight.shape).ok_or_else(|| {
        gen_core::Error::Unsupported(format!("lens: {} has no packed shape", describe()))
    })?;
    let (scale_rows, groups) = split(&scales.shape).ok_or_else(|| {
        gen_core::Error::Unsupported(format!("lens: {} has no scale shape", describe()))
    })?;
    if scales.shape != biases.shape
        || rows != scale_rows
        || weight.dtype != gen_core::weightsmeta::Dtype::U32
        || groups == 0
    {
        return Err(gen_core::Error::Unsupported(format!(
            "lens: {} has incompatible shapes or dtype",
            describe()
        )));
    }
    let input = groups
        .checked_mul(PACKED_GROUP as u64)
        .ok_or_else(|| gen_core::Error::Msg(format!("lens: {} width overflow", describe())))?;
    let encoded_bits = packed_columns
        .checked_mul(32)
        .ok_or_else(|| gen_core::Error::Msg(format!("lens: {} bit overflow", describe())))?;
    if input == 0 || !encoded_bits.is_multiple_of(input) {
        return Err(gen_core::Error::Unsupported(format!(
            "lens: {} cannot infer a Q4/Q8 width",
            describe()
        )));
    }
    // Candle's repack lands Q4 as `Q4_1` (20 B per 32 values) and Q8 as `Q8_0` (34 B), the widths
    // `candle_gen::quant::mlx_packed_qtensor_resident_bytes` documents for this exact conversion.
    let bytes_per_block = match encoded_bits / input {
        4 => 20_u64,
        8 => 34_u64,
        bits => {
            return Err(gen_core::Error::Unsupported(format!(
                "lens: {} has unsupported Q{bits} width",
                describe()
            )))
        }
    };
    let elements = rows
        .checked_mul(input)
        .ok_or_else(|| gen_core::Error::Msg(format!("lens: {} element overflow", describe())))?;
    if !elements.is_multiple_of(32) {
        return Err(gen_core::Error::Unsupported(format!(
            "lens: {} has {elements} elements, not a multiple of 32",
            describe()
        )));
    }
    (elements / 32)
        .checked_mul(bytes_per_block)
        .ok_or_else(|| gen_core::Error::Msg(format!("lens: {} resident overflow", describe())))
}

/// Load-exact bytes of the `transformer/` component (SC-22667, E1).
///
/// Three source layouts reach one resident form and each is priced as what lands on the device:
///
/// * a **packed MLX tier** — `LensTransformer::new` builds each projection straight from its affine
///   triple, which Candle repacks to a GGML tensor;
/// * a **dense tier with `spec.quantize`** — `transformer.quantize(quant)` folds the ten projection
///   families in [`DIT_FOLDED_LEAVES`] to `Q4_0`/`Q8_0` and leaves the modulations and norms alone;
/// * a **dense tier without a request** — everything is bf16.
fn transformer_component_bytes(dir: &Path, quant: Option<Quant>) -> gen_core::Result<u64> {
    let headers = component_headers(dir)?;
    let by_name = headers
        .iter()
        .map(|header| (header.name.as_str(), header))
        .collect::<std::collections::BTreeMap<_, _>>();
    // A dense float projection in the fold surface: what `transformer.quantize(quant)` folds.
    let folds_at_request = |header: &gen_core::SafetensorsTensorHeader| {
        header.is_float()
            && DIT_FOLDED_LEAVES
                .iter()
                .any(|leaf| header.name.ends_with(leaf))
    };
    let mut total = 0_u64;
    let mut dense = Vec::new();
    let mut promoted = Vec::new();
    for header in &headers {
        if header.name.ends_with(".scales") || header.name.ends_with(".biases") {
            // Priced with the `.weight` they belong to; an orphan is caught there.
            continue;
        }
        let base = header.name.strip_suffix(".weight");
        let triple = base.and_then(|base| {
            Some((
                *by_name.get(format!("{base}.scales").as_str())?,
                *by_name.get(format!("{base}.biases").as_str())?,
            ))
        });
        let bytes = match (triple, quant) {
            (Some((scales, biases)), _) => repacked_triple_bytes(header, scales, biases)?,
            (None, Some(quant)) if folds_at_request(header) => {
                let dtype = candle_gen::quant::ggml_dtype(quant)
                    .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?;
                let elements = header
                    .element_count()
                    .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
                ggml_bytes(elements, dtype, &header.name)?
            }
            // The `.bias` of a projection the request-time fold quantizes is promoted to f32 by
            // that fold (`QLinear::fold`: "the bias follows the weight's device and is promoted to
            // f32"), so it is priced at 4 B rather than at `DIT_WIDTH` (SC-22667 review). A packed
            // tier's `.bias` stays at the store width: `fold` returns early on a quantized base.
            (None, Some(_))
                if header.name.strip_suffix(".bias").is_some_and(|base| {
                    by_name
                        .get(format!("{base}.weight").as_str())
                        .is_some_and(|weight| folds_at_request(weight))
                }) =>
            {
                promoted.push(header.clone());
                continue;
            }
            _ => {
                dense.push(header.clone());
                continue;
            }
        };
        total = total
            .checked_add(bytes)
            .ok_or_else(|| gen_core::Error::Msg("lens: transformer byte overflow".into()))?;
    }
    total
        .checked_add(gen_core::materialized_header_bytes(&dense, DIT_WIDTH, dir)?)
        .ok_or_else(|| gen_core::Error::Msg("lens: transformer byte overflow".into()))?
        .checked_add(gen_core::materialized_header_bytes(
            &promoted,
            FOLDED_BIAS_WIDTH,
            dir,
        )?)
        .ok_or_else(|| gen_core::Error::Msg("lens: transformer byte overflow".into()))
}

/// Load-exact bytes of the `text_encoder/` component (SC-22667, E1).
///
/// The gpt-oss encoder's fused MoE experts are the whole story here, and an on-disk sum is wrong for
/// them in **both** directions. The hosted dense tier ships them **MXFP4** — two 4-bit codes per
/// stored byte — so `text_encoder.rs`'s three routes land at very different sizes from the same
/// shards:
///
/// * `quantization` present (a packed `SceneWorks/lens-mlx` tier): each expert triple is repacked to
///   its device GGML format, whatever `spec.quantize` asked for;
/// * MXFP4 with `spec.quantize` (sc-5111): each expert is dequantized host-side and re-quantized to
///   `Q4_0`/`Q8_0` — roughly 13 GB at Q4, against an on-disk sum that reads the packed shards;
/// * MXFP4 without one (sc-5108): the experts dequantize to bf16 and settle at **twice the logical
///   element count in bytes**, roughly 40 GB — the case an on-disk sum under-declared by ~4x.
///
/// Every non-expert tensor (embeddings, attention projections, norms, the router) is opened at
/// [`ENC_WIDTH`] like the rest of the component.
fn text_encoder_component_bytes(dir: &Path, quant: Option<Quant>) -> gen_core::Result<u64> {
    let headers = component_headers(dir)?;
    let by_name = headers
        .iter()
        .map(|header| (header.name.as_str(), header))
        .collect::<std::collections::BTreeMap<_, _>>();
    let mut total = 0_u64;
    let mut dense = Vec::new();
    for header in &headers {
        if header.name.ends_with(".scales") || header.name.ends_with(".biases") {
            continue;
        }
        if let Some(base) = header.name.strip_suffix(".weight") {
            if let (Some(scales), Some(biases)) = (
                by_name.get(format!("{base}.scales").as_str()),
                by_name.get(format!("{base}.biases").as_str()),
            ) {
                total = total
                    .checked_add(repacked_triple_bytes(header, scales, biases)?)
                    .ok_or_else(|| {
                        gen_core::Error::Msg("lens: text encoder byte overflow".into())
                    })?;
                continue;
            }
        }
        // `_scales` is the MXFP4 e8m0 exponent plane; it is consumed by the unpack and never lands.
        if header.name.ends_with("_scales") {
            continue;
        }
        let Some(_) = header.name.strip_suffix("_blocks") else {
            dense.push(header.clone());
            continue;
        };
        // Each stored byte of an MXFP4 block plane carries two 4-bit e2m1 codes.
        let elements = header
            .element_count()
            .map_err(|error| gen_core::Error::Msg(error.to_string()))?
            .checked_mul(2)
            .ok_or_else(|| gen_core::Error::Msg("lens: MXFP4 element overflow".into()))?;
        let bytes = match quant {
            Some(quant) => {
                let dtype = candle_gen::quant::ggml_dtype(quant)
                    .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?;
                ggml_bytes(elements, dtype, &header.name)?
            }
            None => elements.checked_mul(ENC_WIDTH).ok_or_else(|| {
                gen_core::Error::Msg("lens: dequantized expert byte overflow".into())
            })?,
        };
        total = total
            .checked_add(bytes)
            .ok_or_else(|| gen_core::Error::Msg("lens: text encoder byte overflow".into()))?;
    }
    total
        .checked_add(gen_core::materialized_header_bytes(&dense, ENC_WIDTH, dir)?)
        .ok_or_else(|| gen_core::Error::Msg("lens: text encoder byte overflow".into()))
}

/// The bytes each Lens component **materializes** for this load (epic SC-22657, E1; feature-end
/// sweep SC-22667).
///
/// Replaces `PerComponentBytes::from_spec_subdirs`, whose on-disk shard sums were wrong for all
/// three components at once: the VAE by a factor of two (opened f32, stored bf16), the DiT by the
/// whole quantization win on any Q4/Q8 request, and the MXFP4 text encoder in whichever direction
/// the requested tier happened to fall.
fn loaded_component_bytes(spec: &LoadSpec) -> gen_core::Result<gen_core::PerComponentBytes> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return Ok(gen_core::PerComponentBytes::default());
    };
    Ok(gen_core::PerComponentBytes {
        text_encoder: text_encoder_component_bytes(&root.join("text_encoder"), spec.quantize)?,
        dit: transformer_component_bytes(&root.join("transformer"), spec.quantize)?,
        vae: vae_component_bytes(&root.join("vae"))?,
    })
}

/// The `vae/` tensors an **inference** construction of `Flux2Vae` leaves on disk (SC-22667 review).
///
/// Both inference sites (`LensBuilder::build` resident and streamed) call `Flux2Vae::new`, which is
/// `build(vb, false)` — decode-only: the `encoder.*` subtree and its `quant_conv` are never read.
/// Only `training.rs` calls `new_with_encoder`. `post_quant_conv` is part of the decode path and is
/// kept; the prefix test is anchored so it cannot match it.
fn vae_tensor_is_encoder_only(name: &str) -> bool {
    name.starts_with("encoder.") || name.starts_with("quant_conv.")
}

/// Load-exact bytes of the `vae/` component (SC-22667, E1): the decode-only surface
/// [`vae_tensor_is_encoder_only`] leaves behind, opened at [`VAE_WIDTH`].
fn vae_component_bytes(dir: &Path) -> gen_core::Result<u64> {
    let decode_only = component_headers(dir)?
        .into_iter()
        .filter(|header| !vae_tensor_is_encoder_only(&header.name))
        .collect::<Vec<_>>();
    gen_core::materialized_header_bytes(&decode_only, VAE_WIDTH, dir)
}

fn build_lens_memory_strategy_contract(
    provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::MemoryProviderContract {
    build_lens_memory_strategy_contract_with_eligibility(
        provider_id,
        spec,
        streams_dit_blocks(spec),
        production_calibration_identity(provider_id, spec),
    )
}

/// `streamable` drives the RUNG declarations; `calibration` is decided by the caller, because the
/// production paths bind it to the artifact on disk while the weights-free surfaces — which have no
/// artifact — must publish the static behavior namespace instead (sc-22732).
fn build_lens_memory_strategy_contract_with_eligibility(
    provider_id: &'static str,
    spec: &LoadSpec,
    streamable: bool,
    calibration: Option<gen_core::MemoryCalibrationIdentity>,
) -> gen_core::MemoryProviderContract {
    use gen_core::{
        MemoryBackendRealization, MemoryFormulaKind, MemoryFormulaVariable,
        MemoryLifecycleCapabilities, MemoryParameterRanges, MemoryPhase, MemoryPrerequisiteScope,
        MemoryProviderContract, MemoryRuntimeSemantics, MemoryStrategy, MemoryStrategyCapability,
        MemoryStrategyPrerequisite, MemoryStrategySupport, MemoryWindowMaterialization,
    };

    let components = loaded_component_bytes(spec).unwrap_or_default();
    let phases = vec![
        MemoryPhase::Conditioning,
        MemoryPhase::Denoise,
        MemoryPhase::Decode,
    ];
    let strategies = MemoryStrategy::ALL
        .into_iter()
        .map(|strategy| MemoryStrategyCapability {
            strategy,
            support: if strategy == MemoryStrategy::BoundedTransformerResidency && !streamable {
                MemoryStrategySupport::Missing
            } else {
                MemoryStrategySupport::Implemented
            },
            parameters: match strategy {
                MemoryStrategy::BoundedDecode => MemoryParameterRanges {
                    decode_tile_edges: DECODE_TILE_EDGES.to_vec(),
                    decode_overlaps: vec![DECODE_OVERLAP],
                    ..Default::default()
                },
                MemoryStrategy::BoundedAttention => MemoryParameterRanges {
                    attention_chunk_sizes: vec![ATTENTION_CHUNK_SIZE],
                    ..Default::default()
                },
                MemoryStrategy::BoundedTransformerResidency if streamable => {
                    MemoryParameterRanges {
                        transformer_window_sizes: TRANSFORMER_WINDOW_SIZES.to_vec(),
                        transformer_window_components: vec![gen_core::TransformerComponent::Dit],
                        ..Default::default()
                    }
                }
                _ => MemoryParameterRanges {
                    ..Default::default()
                },
            },
        })
        .collect();

    MemoryProviderContract {
        phase_facts: None,
        architecture_facts: gen_core::standard_architecture_facts(
            &LENS_MEMORY_PROFILE,
            provider_id,
            spec,
        ),
        provider_id: provider_id.to_owned(),
        backend: MemoryBackendRealization::CandleCuda {
            device_residency: true,
            host_backed_weights: true,
            host_to_device_block_materialization: true,
            // Packed q4/q8 is the only load shape for which rung 4 is Implemented. Component-open
            // prepares content-addressed GGML sidecars; a window maps and transfers those exact
            // bytes, with no MLX-affine conversion or device-to-host round trip in the window.
            block_materialization: MemoryWindowMaterialization::DeviceFormatTransfer,
        },
        strategies,
        decode_geometry_policy_authoritative: false,
        pid_decode_routes: None,
        load_shape: spec.load_shape,
        additional_prerequisites: [
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ]
        .into_iter()
        .map(|strategy| {
            (
                strategy,
                MemoryStrategyPrerequisite::Rung {
                    rung: MemoryStrategy::StagedResidency,
                    scope: MemoryPrerequisiteScope::EngagedInSameRequest,
                },
            )
        })
        .collect(),
        default_engagement_exclusions: Vec::new(),
        resident_request_memory: gen_core::ResidentRequestMemory::PreserveLoadDefaults,
        lifecycle: MemoryLifecycleCapabilities {
            phases: phases.clone(),
            synchronized_phase_release: true,
            decode_tiling: true,
            attention_chunking: true,
            transformer_window_materialization: streamable,
        },
        formula: MemoryFormulaKind::PhaseEnvelope {
            phases,
            variables: vec![
                MemoryFormulaVariable::AssetBytes,
                MemoryFormulaVariable::ConditioningTokenCount,
                MemoryFormulaVariable::PixelCount,
                MemoryFormulaVariable::BatchCount,
                MemoryFormulaVariable::OverlayBytes,
                MemoryFormulaVariable::DecodeTileArea,
                MemoryFormulaVariable::AttentionChunkSize,
                MemoryFormulaVariable::TransformerWindowSize,
            ],
        },
        calibration,
        asset_facts: gen_core::MemoryAssetFacts {
            base_bytes: components
                .text_encoder
                .saturating_add(components.dit)
                .saturating_add(components.vae),
            conditioning_bytes: components.text_encoder,
            transformer_bytes: components.dit,
            decoder_bytes: components.vae,
            overlay_bytes: 0,
        },
        runtime: MemoryRuntimeSemantics::default(),
    }
}

fn lens_memory_strategy_safety_decision(
    loaded_precision: Precision,
    loaded_quant: Option<Quant>,
    component_precision_floors: &'static [gen_core::ComponentPrecisionFloor],
    contract: &gen_core::MemoryProviderContract,
    context: &gen_core::MemoryRunContext,
) -> gen_core::MemorySafetyDecision {
    gen_core::standard_memory_strategy_safety_check(
        contract,
        context,
        Some(gen_core::MemoryNumericTier {
            precision: loaded_precision,
            quant: loaded_quant,
            component_precision_floors,
        }),
        None,
    )
}

struct LensMemoryScope {
    provider_id: &'static str,
    device: Device,
    geometry: gen_core::MemoryGeometry,
    memory: Option<gen_core::GenerationMemory>,
    transformer_window: Option<u32>,
    use_pid: bool,
    finished: bool,
}

#[cfg(test)]
fn lens_generation_memory(
    contract: &gen_core::MemoryProviderContract,
    selection: gen_core::MemorySelection,
) -> Option<gen_core::GenerationMemory> {
    contract.generation_memory(&selection)
}

impl LensMemoryScope {
    fn new(
        provider_id: &'static str,
        device: Device,
        contract: &gen_core::MemoryProviderContract,
        context: &gen_core::MemoryRunContext,
    ) -> Self {
        Self {
            provider_id,
            device,
            geometry: context.geometry,
            memory: contract.generation_memory(&context.selection),
            transformer_window: contract
                .engages(
                    context.selection.strategy,
                    gen_core::MemoryStrategy::BoundedTransformerResidency,
                )
                .then_some(context.selection.parameters.transformer_window_size)
                .flatten(),
            use_pid: context.use_pid,
            finished: false,
        }
    }

    fn ensure_active(&self) -> gen_core::Result<()> {
        if self.finished {
            Err(gen_core::Error::Msg(format!(
                "{} memory-strategy request scope is already finished",
                self.provider_id
            )))
        } else {
            Ok(())
        }
    }

    fn validate_geometry(&self, geometry: gen_core::MemoryGeometry) -> gen_core::Result<()> {
        if geometry.width == self.geometry.width
            && geometry.height == self.geometry.height
            && geometry.frames == self.geometry.frames
            && geometry.reference_count == self.geometry.reference_count
            && geometry.batch > 0
            && geometry.batch <= self.geometry.batch
        {
            return Ok(());
        }
        Err(gen_core::Error::Unsupported(format!(
            "{}: hook geometry does not fit the admitted request geometry",
            self.provider_id
        )))
    }
}

impl gen_core::MemoryRequestScope for LensMemoryScope {
    fn configure_request(&mut self, request: &mut GenerationRequest) -> gen_core::Result<()> {
        self.ensure_active()?;
        if request.use_pid() != self.use_pid
            || !request.conditioning.is_empty()
            || request.features.phases.is_some()
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: optimized memory strategies cover ordinary text-to-image only",
                self.provider_id
            )));
        }
        if request.width != self.geometry.width
            || request.height != self.geometry.height
            || request.count != self.geometry.batch
            || request.image_reference_count() != self.geometry.reference_count
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: request geometry changed after memory admission",
                self.provider_id
            )));
        }
        request.memory = self.memory;
        Ok(())
    }

    fn enter_phase(&mut self, _phase: gen_core::MemoryPhase) -> gen_core::Result<()> {
        self.ensure_active()
    }

    fn leave_phase(&mut self, _phase: gen_core::MemoryPhase) -> gen_core::Result<()> {
        self.ensure_active()
    }

    fn configure_decode(
        &mut self,
        tile_edge: u32,
        overlap: u32,
        geometry: gen_core::MemoryGeometry,
    ) -> gen_core::Result<()> {
        self.ensure_active()?;
        self.validate_geometry(geometry)?;
        if self.use_pid {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: PiD does not consume the native VAE tile plan",
                self.provider_id
            )));
        }
        if DECODE_TILE_EDGES.contains(&tile_edge) && overlap == DECODE_OVERLAP {
            Ok(())
        } else {
            Err(gen_core::Error::Unsupported(format!(
                "{}: native decode tiling does not publish {tile_edge}/{overlap}",
                self.provider_id
            )))
        }
    }

    fn configure_attention(&mut self, chunk_size: u32) -> gen_core::Result<()> {
        self.ensure_active()?;
        if chunk_size == ATTENTION_CHUNK_SIZE {
            Ok(())
        } else {
            Err(gen_core::Error::Unsupported(format!(
                "{}: attention chunk size is fixed at {ATTENTION_CHUNK_SIZE}, got {chunk_size}",
                self.provider_id
            )))
        }
    }

    fn materialize_transformer_window(
        &mut self,
        first_block: u32,
        block_count: u32,
    ) -> gen_core::Result<()> {
        self.ensure_active()?;
        let Some(window) = self.transformer_window else {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: bounded transformer residency was not selected",
                self.provider_id
            )));
        };
        if window == 0 || block_count == 0 || !first_block.is_multiple_of(window) {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: invalid transformer window {block_count} at {first_block}",
                self.provider_id
            )));
        }
        if first_block >= TRANSFORMER_BLOCK_COUNT {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: transformer window starts past the {TRANSFORMER_BLOCK_COUNT}-block stack",
                self.provider_id
            )));
        }
        let expected = window.min(TRANSFORMER_BLOCK_COUNT - first_block);
        if block_count == expected {
            Ok(())
        } else {
            Err(gen_core::Error::Unsupported(format!(
                "{}: admitted window {window} requires {expected} blocks at {first_block}, got {block_count}",
                self.provider_id
            )))
        }
    }

    fn finish(&mut self, _outcome: gen_core::MemoryRunOutcome) -> gen_core::Result<()> {
        self.ensure_active()?;
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        )
        .map_err(gen_core::Error::from)?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for LensMemoryScope {
    fn drop(&mut self) {
        if !self.finished {
            let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            );
            self.finished = true;
        }
    }
}

/// A loaded, dispatchable Lens generator: the pipeline + the variant's descriptor & sampling defaults.
/// Components are cached after the first `generate`.
pub struct LensGenerator {
    descriptor: ModelDescriptor,
    defaults: Defaults,
    pipeline: Pipeline,
    components: Mutex<Option<Components>>,
    /// Serializes the manual conditioning/denoise/decode lifecycle and makes cache eviction safe.
    lifecycle: Mutex<()>,
    sequential: bool,
    stream_text: bool,
    stream_dit: bool,
    loaded_precision: Precision,
    loaded_quant: Option<Quant>,
    memory_contract: Option<gen_core::MemoryProviderContract>,
}

impl LensGenerator {
    /// Test/parity constructor: a generator over a snapshot dir with the turbo defaults (lazy
    /// components). The sampling defaults are irrelevant to `denoise_for_parity` (which takes
    /// explicit `steps`/`guidance`); this just gives the e2e gate a concrete generator to drive.
    pub fn for_parity(root: impl AsRef<Path>) -> CResult<Self> {
        let device = candle_gen::default_device()?;
        Ok(Self {
            descriptor: descriptor_turbo(),
            defaults: TURBO_DEFAULTS,
            pipeline: Pipeline::load(root.as_ref(), &device, Vec::new(), None, None),
            components: Mutex::new(None),
            lifecycle: Mutex::new(()),
            sequential: false,
            stream_text: false,
            stream_dit: false,
            loaded_precision: Precision::Bf16,
            loaded_quant: None,
            memory_contract: None,
        })
    }

    fn components(&self) -> gen_core::Result<Components> {
        // `?` bridges the candle-side `load_components` error into `gen_core::Error`.
        Ok(candle_gen::cached(&self.components, || {
            self.pipeline.load_components()
        })?)
    }

    fn execution_mode(&self, req: &GenerationRequest) -> gen_core::Result<(bool, bool)> {
        let stage_residency = req
            .memory
            .as_ref()
            .map(|memory| memory.stage_residency)
            .unwrap_or(self.sequential);
        let stream_dit = req
            .memory
            .as_ref()
            .map(|memory| memory.stream_transformer_blocks)
            .unwrap_or(false);
        let has_bounded_work = req.memory.as_ref().is_some_and(|memory| {
            memory.tile_vae_decode || memory.chunk_attention || memory.stream_transformer_blocks
        });
        if has_bounded_work && !stage_residency {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: bounded memory strategies require staged residency in the same request",
                self.defaults.id
            )));
        }
        if stream_dit && !self.stream_dit {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: this load is not an eligible packed q4/q8 DiT stream",
                self.defaults.id
            )));
        }
        let stream_text = stage_residency && self.stream_text;
        Ok((stage_residency, stream_text))
    }

    fn cache_components_for_request(&self, stage_residency: bool) -> bool {
        !stage_residency && !self.sequential
    }

    fn effective_load_spec(&self) -> LoadSpec {
        if let Some(spec) = &self.pipeline.loaded_spec {
            return spec.clone();
        }
        let mut spec = LoadSpec::new(WeightsSource::Dir(self.pipeline.root.clone()))
            .with_offload_policy(if self.sequential {
                OffloadPolicy::Sequential
            } else {
                OffloadPolicy::Resident
            });
        spec.precision = self.loaded_precision;
        spec.quantize = self.loaded_quant;
        spec.adapters = self.pipeline.adapters.clone();
        spec.pid = self.pipeline.pid_spec.clone();
        spec
    }

    fn record_execution_policies(&self) {
        candle_gen::execution::unobserved_adapters(
            self.pipeline.adapters.len(),
            "candle-gen-lens/src/lib.rs",
        );
        candle_gen::execution::policy("loaded/sequential", format!("{:?}", self.sequential).into());
        candle_gen::execution::policy(
            "loaded/stream_text",
            format!("{:?}", self.stream_text).into(),
        );
        candle_gen::execution::policy("loaded/stream_dit", format!("{:?}", self.stream_dit).into());
        candle_gen::execution::policy(
            "loaded/loaded_precision",
            format!("{:?}", self.loaded_precision).into(),
        );
        candle_gen::execution::policy(
            "loaded/loaded_quant",
            format!("{:?}", self.loaded_quant).into(),
        );
    }

    /// e2e-parity hook (sc-5115): encode → denoise from **injected** latents → decode, factoring out
    /// the RNG so a cross-build comparison isolates the wiring. Returns the final patch latents
    /// `[1, seq, 128]` and the decoded image `[1, 3, H, W]` in `[-1, 1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_for_parity(
        &self,
        prompt: &str,
        negative: &str,
        date: &str,
        init_latents: &Tensor,
        latent_h: usize,
        latent_w: usize,
        num_steps: usize,
        guidance: f32,
    ) -> CResult<(Tensor, Tensor)> {
        let comps = self
            .components()
            .map_err(|e| CandleError::Msg(e.to_string()))?;
        // Match render's guidance gate: at guidance == 1.0 the uncond branch is skipped (sc-8993).
        let guided = guidance != 1.0;
        let cancel = gen_core::CancelFlag::new();
        let (features, mask) = self.pipeline.encode_prompt(
            &comps.text,
            prompt,
            negative,
            date,
            guided,
            None,
            &cancel,
        )?;
        // Parity hook drives the default (euler over the native flow_match schedule), no cancel, and
        // no preview: this seam takes injected latents rather than a `GenerationRequest`, so there is
        // no `PreviewSink` to emit into and a frame here would have no consumer.
        let mu = lens_mu(num_steps, latent_h, latent_w);
        let native = lens_sigmas(num_steps, latent_h, latent_w);
        let sigmas =
            candle_gen::resolve_flow_schedule_with_shift(None, None, mu, num_steps, &native)
                .map_err(|error| CandleError::Msg(error.to_string()))?;
        let span = 0..sigmas.len().saturating_sub(1);
        let latents = self.pipeline.denoise(
            None,
            &comps.heavy,
            &features,
            &mask,
            init_latents,
            latent_h,
            latent_w,
            &sigmas,
            std::slice::from_ref(&span),
            guidance,
            guided,
            None,
            0,
            &cancel,
            gen_core::GenerationMemory::default(),
            None,
            &mut |_| {},
        )?;
        let decoded = vae::decode(&comps.heavy.vae, &latents, latent_h, latent_w)?;
        Ok((latents, decoded))
    }
}

impl Generator for LensGenerator {
    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let spec = self.effective_load_spec();
        let plan = compile_trajectory_for(self.defaults.id, req)?.bind_load(&spec);
        self.generate_planned_with_execution_report(req, &plan, None, on_progress)
    }

    fn generate_planned_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        plan: &gen_core::RenderPlan,
        scope: Option<&mut dyn gen_core::MemoryRequestScope>,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_planned_with(self, req, plan, scope, on_progress, || {
            self.record_execution_policies()
        })
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory_contract.as_ref()
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        let Some(contract) = self.memory_contract.as_ref() else {
            return gen_core::MemorySafetyDecision::Reject {
                reason: format!("{}: no memory-strategy contract", self.defaults.id),
            };
        };
        lens_memory_strategy_safety_decision(
            self.loaded_precision,
            self.loaded_quant,
            self.descriptor.capabilities.component_precision_floors,
            contract,
            context,
        )
    }

    fn begin_memory_strategy_request(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope + '_>>> {
        #[cfg(feature = "cuda")]
        {
            let Some(contract) = self.memory_contract.as_ref() else {
                return Ok(None);
            };
            if context.mode != gen_core::MemoryMode::TextToImage
                || context.has_reference
                || context.use_pid
                || context.has_phases
            {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: optimized memory strategies cover ordinary text-to-image only",
                    self.defaults.id
                )));
            }
            if let gen_core::MemorySafetyDecision::Reject { reason } =
                self.memory_strategy_safety_check(context)
            {
                return Err(gen_core::Error::Unsupported(reason));
            }
            Ok(Some(Box::new(LensMemoryScope::new(
                self.defaults.id,
                self.pipeline.device.clone(),
                contract,
                context,
            ))))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = context;
            Ok(None)
        }
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_request(self.defaults.id, &self.descriptor.capabilities, req)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_report(req, on_progress)?
            .output
            .ok_or_else(|| {
                gen_core::Error::Msg(format!(
                    "{}: generation completed without output",
                    self.descriptor.id
                ))
            })
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let spec = self.effective_load_spec();
        let plan = compile_trajectory_for(self.defaults.id, req)?.bind_load(&spec);
        self.generate_planned(req, &plan, None, on_progress)
    }

    fn generate_planned(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        scope: Option<&mut dyn gen_core::MemoryRequestScope>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        plan.check_request(&self.descriptor, req)?;
        let spec = self.effective_load_spec();
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&spec))?;
        self.validate(req)?;
        let _lifecycle = candle_gen::lock_recover(&self.lifecycle);
        let (stage_residency, stream_text) = self.execution_mode(req)?;
        let run = gen_core::RenderRun::new(plan, &req.cancel, scope);
        let images = if stage_residency {
            // A prior resident request may have populated the lazy cache. Drop it before entering
            // the staged phase envelope; the lifecycle lock proves no concurrent request holds a
            // clone of those components while we synchronize and release them.
            let cached = candle_gen::lock_recover(&self.components).take();
            let had_cached = cached.is_some();
            drop(cached);
            if had_cached {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.pipeline.device.clone()),
                )?;
            }
            self.pipeline.render_sequential_planned(
                req,
                &run,
                self.defaults,
                stream_text,
                on_progress,
            )?
        } else if !self.cache_components_for_request(stage_residency) {
            // A Sequential-loaded generator may be asked for a resident baseline, but that resident
            // stack is request-local. Caching it would leave the full encoder/heavy bundle alive and
            // invalidate a later rung-4 request's cold calibrated bound on the same generator.
            let comps = self.pipeline.load_components()?;
            self.pipeline
                .render_planned(req, &run, &comps, self.defaults, on_progress)?
        } else {
            let comps = self.components()?;
            self.pipeline
                .render_planned(req, &run, &comps, self.defaults, on_progress)?
        };
        let mut report = gen_core::GenerationReport::from_output(GenerationOutput::Images(images));
        let (dt_label, dt_bytes) = match self.loaded_precision {
            Precision::Fp32 => ("f32", 4),
            Precision::Bf16 => ("bf16", 2),
        };
        report.low_res_start =
            plan.low_res_start_execution_report(dt_label, dt_bytes, "base_dit")?;
        Ok(report)
    }
}

/// Primary typed route declaration for a Candle Lens variant (`SW-6979`, `REG-1`).
pub(crate) fn route_for(id: &'static str) -> gen_core::RouteRecord {
    let defaults = defaults_for(id);
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings = if id == MODEL_ID_BASE {
        gen_core::RouteBindings::generator(descriptor_base, load_base)
            .with_render_plan(compile_lens_base)
    } else {
        gen_core::RouteBindings::generator(descriptor_turbo, load_turbo)
            .with_render_plan(compile_lens_turbo)
    };
    #[cfg(feature = "cuda")]
    {
        bindings = if id == MODEL_ID_BASE {
            bindings
                .with_memory_registration(BASE_MEMORY_REGISTRATION)
                .with_memory_fixture(
                    gen_core::candle_memory_contract_surface_specs,
                    weights_free_lens_base_memory_strategy_contract,
                )
                .with_memory_surface_resolver(weights_free_lens_base_surface_contract)
                .with_memory_behavior_registration(BASE_MEMORY_BEHAVIOR)
        } else {
            bindings
                .with_memory_registration(TURBO_MEMORY_REGISTRATION)
                .with_memory_fixture(
                    gen_core::candle_memory_contract_surface_specs,
                    weights_free_lens_turbo_memory_strategy_contract,
                )
                .with_memory_surface_resolver(weights_free_lens_turbo_surface_contract)
                .with_memory_behavior_registration(TURBO_MEMORY_BEHAVIOR)
        };
    }

    gen_core::RouteRecord {
        route_id: id,
        family: "lens",
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("gpt_oss", None)],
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
                // Unified curated sampler/scheduler menu (epic 7114 P4, sc-7123) + the legacy
                // aliases (`flow_match_euler`/`flow_match`), which fall back to euler / the native
                // schedule (N3).
                samplers: candle_gen::menu_with_aliases(
                    candle_gen::curated_sampler_names(),
                    &["flow_match_euler"],
                ),
                schedulers: candle_gen::menu_with_aliases(
                    candle_gen::curated_scheduler_names(),
                    &["flow_match"],
                ),
                guidance_methods: vec![],
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                // The Lens schedule computes its own empirical-μ shift internally.
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("lens_dit").with_low_res_start(),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("flux2_ae"),
                output_latent_space: Some(&candle_gen::gen_core::LENS_LATENT_SPACE),
                pixel_stride: Some(VAE_SCALE_FACTOR),
                token_width: Some(128),
                supports_diffusion_decoder: false,
            },
            upsamplers: gen_core::UpsamplerSurface {
                components: vec!["pid_decoder"],
                max_temporal_upsample_rounds: 0,
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::FusedMerge,
            ),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["gpt_oss"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["lens_dit"],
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
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 256,
            max_size: 2080,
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
            steps: Some(defaults.steps),
            guidance: Some(defaults.guidance),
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

/// Lens' identity + capabilities for `id`, computed from `route_for`.
fn descriptor_for(id: &'static str) -> ModelDescriptor {
    route_for(id).compute_descriptor()
}

/// Public descriptor accessors (used by the registry submits + tests).
pub fn descriptor_turbo() -> ModelDescriptor {
    descriptor_for(MODEL_ID_TURBO)
}
pub fn descriptor_base() -> ModelDescriptor {
    descriptor_for(MODEL_ID_BASE)
}

fn defaults_for(id: &str) -> Defaults {
    if id == MODEL_ID_BASE {
        BASE_DEFAULTS
    } else {
        TURBO_DEFAULTS
    }
}

fn build_schedule_for(defaults: Defaults, req: &GenerationRequest) -> gen_core::Result<Vec<f32>> {
    let steps = req.steps.unwrap_or(defaults.steps) as usize;
    let latent_h = (req.height / VAE_SCALE_FACTOR) as usize;
    let latent_w = (req.width / VAE_SCALE_FACTOR) as usize;
    let mu = lens_mu(steps, latent_h, latent_w);
    let native = lens_sigmas(steps, latent_h, latent_w);
    candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        mu,
        steps,
        &native,
    )
    .map_err(|error| gen_core::Error::Msg(error.to_string()))
}

/// Capability-driven request validation (unit-testable without loaded weights).
fn validate_request(
    id: &str,
    caps: &Capabilities,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    caps.validate_request(id, req)?;
    if req.source_image.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: source_image is not supported on this route"
        )));
    }
    if req.prompt.is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{id}: prompt must not be empty"
        )));
    }
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg(format!("{id}: steps must be >= 1")));
    }
    if !req.width.is_multiple_of(VAE_SCALE_FACTOR) || !req.height.is_multiple_of(VAE_SCALE_FACTOR) {
        return Err(gen_core::Error::Msg(format!(
            "{id}: width/height must be multiples of {VAE_SCALE_FACTOR} (got {}x{})",
            req.width, req.height
        )));
    }
    if let Some(low_res) = &req.features.low_res_start {
        let defaults = defaults_for(id);
        let desc = descriptor_for(defaults.id);
        let sigmas = build_schedule_for(defaults, req)?;
        low_res.resolve_for_descriptor(
            &desc,
            req,
            sigmas.len().saturating_sub(1),
            VAE_SCALE_FACTOR,
        )?;
    }
    Ok(())
}

/// Compile the weights-free Lens trajectory for `id` (`"lens_turbo"` or `"lens"`).
pub fn compile_trajectory_for(
    id: &'static str,
    req: &GenerationRequest,
) -> gen_core::Result<gen_core::RenderPlan> {
    let defaults = defaults_for(id);
    let descriptor = descriptor_for(defaults.id);
    validate_request(defaults.id, &descriptor.capabilities, req)?;
    let sigmas = build_schedule_for(defaults, req)?;
    let executed_steps = sigmas.len().saturating_sub(1);
    let guidance = req.guidance.unwrap_or(defaults.guidance);
    gen_core::RenderPlan::base_image(
        &descriptor,
        req,
        gen_core::render::PackedImagePass {
            pixel_stride: VAE_SCALE_FACTOR,
            token_width: 128,
            sampler: req.sampler.as_deref().unwrap_or("euler"),
            guidance,
            sigmas,
            executed_steps,
            capture_sigma: 0.0,
        },
    )
}

pub(crate) fn compile_base(
    id: &'static str,
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    validate_load_spec(id, spec)?;
    if req.use_pid() && spec.pid.is_none() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: use_pid was requested but no PiD decoder is loaded (load with LoadSpec::pid)"
        )));
    }
    compile_trajectory_for(id, req)
        .map(|plan| plan.bind_load(spec))
        .map(Some)
}

fn packed_text_encoder_config(spec: &LoadSpec) -> Option<candle_gen::quant::PackedConfig> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return None;
    };
    let component = root.join("text_encoder");
    let json = candle_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(component.join("config.json")),
"crates/media/candle-gen/candle-gen-lens/src/lib.rs::packed_text_encoder_config::std::fs::read_to_string@86323",
ArtifactInput,
component.join("config.json"),
|__model_input_path| std::fs::read_to_string(__model_input_path)
).ok()?;
    let config = serde_json::from_str::<serde_json::Value>(&json).ok()?;
    let packed = candle_gen::quant::PackedConfig::from_config(&config)?;
    let files = candle_gen::sorted_safetensors(&component, "lens").ok()?;
    // Mapped only long enough to inspect the headers. This makes eligibility depend on an actual
    // packed triple, not merely a possibly stale config.
    let source = candle_gen::mmap_safetensors_multi(&files).ok()?;
    let widths = candle_gen::quant::stored_ggml::StoredGgmlWidths::declared(
        Some(&config),
        usize::try_from(packed.bits).ok()?,
    )
    .ok()?;
    packed_encoder_inventory_is_exact(
        &source,
        &EncoderConfig::gpt_oss_20b(),
        &widths,
        packed.group_size,
    )
    .then_some(packed)
}

/// Every stored GGML block tensor of `source` (rank-3 projections and rank-4 stacked experts)
/// admitted against `widths` — the marker's `bits` plus any declared `overrides`, each override's
/// count included (SW-7285, the shared rule).
fn stored_surface_admitted(
    source: &MmapedSafetensors,
    widths: &candle_gen::quant::stored_ggml::StoredGgmlWidths,
) -> bool {
    let tensors = source.tensors();
    widths
        .admit_surface(tensors.iter().filter_map(|(name, view)| {
            let base = name.strip_suffix(".weight")?;
            candle_gen::gen_core::stored_ggml::stored_ggml_geometry(
                view.dtype() == safetensors::tensor::Dtype::U8,
                view.shape(),
            )
            .map(|g| (base, g.block))
        }))
        .is_ok()
}

fn packed_encoder_inventory_is_exact(
    source: &MmapedSafetensors,
    cfg: &EncoderConfig,
    widths: &candle_gen::quant::stored_ggml::StoredGgmlWidths,
    group_size: i32,
) -> bool {
    let bits = widths.bits();
    if !stored_surface_admitted(source, widths) {
        return false;
    }
    let Ok(group_size) = usize::try_from(group_size) else {
        return false;
    };
    if !matches!(bits, 4 | 8) || group_size == 0 || 32 % bits != 0 {
        return false;
    }
    let codes_per_word = 32 / bits;
    for layer in 0..cfg.num_hidden_layers {
        for (projection, out_dim, in_dim) in [
            ("gate_up_proj", 2 * cfg.intermediate_size, cfg.hidden_size),
            ("down_proj", cfg.hidden_size, cfg.intermediate_size),
        ] {
            let base = format!("model.layers.{layer}.mlp.experts.{projection}");
            let Ok(weight) = source.get(&format!("{base}.weight")) else {
                return false;
            };
            // A Candle-native GGML tier (SW-7285) stores each fused expert projection as stacked
            // GGML blocks `U8 [E, out, in / 32, block_bytes]` with no affine sidecars — the same
            // per-expert blocks the triple repacks into, so it streams exactly like the triple.
            if weight.shape().len() == 4 && weight.dtype() == safetensors::tensor::Dtype::U8 {
                if !stored_experts_match(source, &base, &weight, cfg, out_dim, in_dim) {
                    return false;
                }
                continue;
            }
            if !in_dim.is_multiple_of(group_size) || !in_dim.is_multiple_of(codes_per_word) {
                return false;
            }
            let Ok(scales) = source.get(&format!("{base}.scales")) else {
                return false;
            };
            let Ok(biases) = source.get(&format!("{base}.biases")) else {
                return false;
            };
            if weight.dtype() != safetensors::tensor::Dtype::U32
                || scales.dtype() != safetensors::tensor::Dtype::BF16
                || biases.dtype() != safetensors::tensor::Dtype::BF16
                || weight.shape() != [cfg.num_local_experts, out_dim, in_dim / codes_per_word]
                || scales.shape() != [cfg.num_local_experts, out_dim, in_dim / group_size]
                || biases.shape() != scales.shape()
            {
                return false;
            }
        }
    }
    true
}

/// A stored-GGML tier's stacked expert projection (SW-7285): `U8 [E, out, in / 32, block_bytes]`
/// at the encoder's exact `[E, out, in]`, with no `.scales` / `.biases` sibling (a projection is
/// stored one way, never both). Its block width is admitted with the rest of the component by
/// [`stored_surface_admitted`].
fn stored_experts_match(
    source: &MmapedSafetensors,
    base: &str,
    weight: &safetensors::tensor::TensorView<'_>,
    cfg: &EncoderConfig,
    out_dim: usize,
    in_dim: usize,
) -> bool {
    let shape = weight.shape();
    let Some((_, _, cols)) = candle_gen::candle_layers::llm_projection::ggml_block_storage(
        weight.dtype() == safetensors::tensor::Dtype::U8,
        shape,
    ) else {
        return false;
    };
    shape.len() == 4
        && shape[0] == cfg.num_local_experts
        && shape[1] == out_dim
        && cols == in_dim
        && source.get(&format!("{base}.scales")).is_err()
        && source.get(&format!("{base}.biases")).is_err()
}

/// Whether a safetensors view is a rank-3 **stored GGML block** (SW-7285): `U8 [out, in / 32,
/// block_bytes]`, classified from the header.
fn is_stored_block(view: &safetensors::tensor::TensorView<'_>) -> bool {
    view.shape().len() == 3
        && candle_gen::candle_layers::llm_projection::ggml_block_storage(
            view.dtype() == safetensors::tensor::Dtype::U8,
            view.shape(),
        )
        .is_some()
}

fn transformer_numeric_tier_matches(spec: &LoadSpec, expected_bits: usize) -> bool {
    let WeightsSource::Dir(root) = &spec.weights else {
        return false;
    };
    let component = root.join("transformer");
    let Ok(json) = candle_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(component.join("config.json")),
"crates/media/candle-gen/candle-gen-lens/src/lib.rs::transformer_numeric_tier_matches::std::fs::read_to_string@89075",
ArtifactInput,
component.join("config.json"),
|__model_input_path| std::fs::read_to_string(__model_input_path)
) else {
        return false;
    };
    let Ok(config) = serde_json::from_str::<serde_json::Value>(&json) else {
        return false;
    };
    let declared = candle_gen::quant::PackedConfig::from_config(&config);
    let Ok(files) = candle_gen::sorted_safetensors(&component, "lens") else {
        return false;
    };
    // Mapped only for header inspection.
    let Ok(source) = candle_gen::mmap_safetensors_multi(&files) else {
        return false;
    };
    let mut packed_triples = 0usize;
    let mut u32_weights = 0usize;
    // Stored GGML blocks (SW-7285) count as packed linears: the same blocks the triple repacks into,
    // each at a width the marker declares (`bits` or a declared override, the shared rule).
    let Ok(widths) =
        candle_gen::quant::stored_ggml::StoredGgmlWidths::declared(Some(&config), expected_bits)
    else {
        return false;
    };
    if !stored_surface_admitted(&source, &widths) {
        return false;
    }
    let mut stored_blocks = 0usize;
    for (name, view) in source.tensors() {
        if name.ends_with(".weight") && view.dtype() == safetensors::tensor::Dtype::U32 {
            u32_weights += 1;
        }
        if let (Some(base), true) = (name.strip_suffix(".weight"), is_stored_block(&view)) {
            // A projection stored both ways is not this tier.
            if declared.is_none() || source.get(&format!("{base}.scales")).is_ok() {
                return false;
            }
            stored_blocks += 1;
            continue;
        }
        let Some(base) = name.strip_suffix(".scales") else {
            continue;
        };
        let (Ok(weight), Ok(biases)) = (
            source.get(&format!("{base}.weight")),
            source.get(&format!("{base}.biases")),
        ) else {
            return false;
        };
        packed_triples += 1;
        let Some(packed) = declared else {
            return false;
        };
        let Ok(bits) = usize::try_from(packed.bits) else {
            return false;
        };
        let Ok(group_size) = usize::try_from(packed.group_size) else {
            return false;
        };
        if bits != expected_bits
            || group_size != candle_gen::quant::MLX_GROUP_SIZE
            || weight.dtype() != safetensors::tensor::Dtype::U32
            || view.dtype() != safetensors::tensor::Dtype::BF16
            || biases.dtype() != safetensors::tensor::Dtype::BF16
            || view.shape() != biases.shape()
            || !matches!(weight.shape(), [_, _] | [_, _, _])
            || weight.shape().len() != view.shape().len()
            || weight.shape()[..weight.shape().len() - 1] != view.shape()[..view.shape().len() - 1]
            || weight.shape()[weight.shape().len() - 1] * (32 / bits)
                != view.shape()[view.shape().len() - 1] * group_size
        {
            return false;
        }
    }
    matches!(declared, Some(packed)
        if packed.bits == expected_bits as i32
            && packed.group_size == candle_gen::quant::MLX_GROUP_SIZE as i32
            && packed_triples + stored_blocks > 0
            && packed_triples == u32_weights)
}

fn is_plain_measured_load(spec: &LoadSpec) -> bool {
    spec.adapters.is_empty()
        && spec.pid.is_none()
        && spec.control.is_none()
        && spec.extra_controls.is_empty()
        && spec.ip_adapter.is_none()
        && spec.identity.is_none()
        && spec.text_encoder.is_none()
        && spec.components.is_empty()
}

fn streams_text_encoder(spec: &LoadSpec) -> bool {
    let expected_bits = match spec.quantize {
        Some(Quant::Q4) => 4,
        Some(Quant::Q8) => 8,
        _ => return false,
    };
    let Some(packed) = packed_text_encoder_config(spec) else {
        return false;
    };
    matches!(spec.offload_policy, OffloadPolicy::Sequential)
        && matches!(
            spec.load_shape,
            gen_core::LoadShape::DeferredMaterialization
        )
        && spec.precision == Precision::Bf16
        && is_plain_measured_load(spec)
        && packed.bits == expected_bits
        && packed.group_size == candle_gen::quant::MLX_GROUP_SIZE as i32
}

fn streams_dit_blocks(spec: &LoadSpec) -> bool {
    let expected_bits = match spec.quantize {
        Some(Quant::Q4) => 4,
        Some(Quant::Q8) => 8,
        _ => return false,
    };
    streams_text_encoder(spec) && transformer_numeric_tier_matches(spec, expected_bits)
}

/// The declared packed tier of one component, read from its `config.json` `quantization` marker.
///
/// `None` means "no packed marker" — either a dense component or a missing/unreadable config, both
/// of which fail closed at the caller. This is the marker only; the safetensors cross-check for the
/// transformer is [`transformer_numeric_tier_matches`].
fn component_marker_bits(spec: &LoadSpec, component: &str) -> Option<i32> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return None;
    };
    let json = candle_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(root.join(component).join("config.json")),
"crates/media/candle-gen/candle-gen-lens/src/lib.rs::component_marker_bits::std::fs::read_to_string@93300",
ArtifactInput,
root.join(component).join("config.json"),
|__model_input_path| std::fs::read_to_string(__model_input_path)
).ok()?;
    let config = serde_json::from_str::<serde_json::Value>(&json).ok()?;
    candle_gen::quant::PackedConfig::from_config(&config).map(|packed| packed.bits)
}

/// Whether a component is PROVABLY dense: its shards are readable and carry no packed affine
/// triple.
///
/// Both halves matter. A `.scales` tensor is the packed marker in the tensor inventory itself, so a
/// component with no declared tier but packed triples on disk is self-inconsistent, not dense. And
/// an ABSENT component proves nothing at all: without the shard read, a `LoadSpec` pointing at a
/// path that does not exist would read as "no marker, no triples" and borrow the bf16 cell's string.
fn component_is_provably_dense(spec: &LoadSpec, component: &str) -> bool {
    let WeightsSource::Dir(root) = &spec.weights else {
        return false;
    };
    let Ok(files) = candle_gen::sorted_safetensors(&root.join(component), "lens") else {
        return false;
    };
    if files.is_empty() {
        return false;
    }
    // Mapped only long enough to inspect the headers.
    let Ok(source) = candle_gen::mmap_safetensors_multi(&files) else {
        return false;
    };
    // A stored GGML block (SW-7285, rank 3 or a rank-4 stacked expert) is the other packed marker.
    !source.tensors().iter().any(|(name, view)| {
        name.ends_with(".scales")
            || candle_gen::candle_layers::llm_projection::ggml_block_storage(
                view.dtype() == safetensors::tensor::Dtype::U8,
                view.shape(),
            )
            .is_some()
    })
}

/// The tier the snapshot on disk actually is: the declared `config.json` marker cross-checked
/// against the packed triples in the safetensors headers, both components.
///
/// `None` — nothing nameable: not a directory, the components are absent or unreadable, or the two
/// disagree. `Some(None)` — dense bf16: both components are readable, neither declares a tier and
/// neither carries a `.scales` triple. `Some(Some(_))` —
/// both components declare the same 4/8-bit tier AND [`transformer_numeric_tier_matches`] confirms
/// the DiT's packed triples against that declaration (dtypes, matching rows, exact packed-column
/// arithmetic, and every U32 weight belonging to a validated triple).
///
/// The encoder side is proven by its declared marker rather than by
/// [`packed_text_encoder_config`]'s full expert-inventory walk. That walk stays exactly where it is,
/// as the rung-4 streamability gate ([`streams_text_encoder`]) — but it demands the complete
/// gpt-oss-20b packed inventory, roughly 10 GB of expert tensors, so it is not something a fixture
/// can stand up. Naming the (route, tier) CELL does not need it: the DiT half is fully cross-checked
/// here, and the two halves must agree.
fn resolved_artifact_tier(spec: &LoadSpec) -> Option<Option<Quant>> {
    if !matches!(spec.weights, WeightsSource::Dir(_)) {
        return None;
    }
    let text = component_marker_bits(spec, "text_encoder");
    let dit = component_marker_bits(spec, "transformer");
    match (text, dit) {
        (Some(text_bits), Some(dit_bits)) if text_bits == dit_bits => {
            let quant = match dit_bits {
                4 => Quant::Q4,
                8 => Quant::Q8,
                _ => return None,
            };
            transformer_numeric_tier_matches(spec, dit_bits as usize).then_some(Some(quant))
        }
        (None, None) => (component_is_provably_dense(spec, "text_encoder")
            && component_is_provably_dense(spec, "transformer"))
        .then_some(None),
        _ => None,
    }
}

/// Production calibration identity table of the clean Lens base routes, keyed on
/// (route, proven artifact tier) (sc-22732, epic sc-22723 E1/E4).
///
/// This is the TABLE, not the binding: only `production_calibration_identity` — which proves the
/// tier against the artifact on disk first — may turn one of these strings into a contract identity.
///
/// Before sc-22732 this crate published ONE string, [`MEMORY_CALIBRATION_FINGERPRINT`], for all six
/// (route, tier) cells and for all 24 weights-free registry surfaces, gated on nothing but
/// `is_plain_measured_load`. That is an identity collision: a memory anchor binding to it could
/// not tell which cell it had priced. The crate's own measurement record — the
/// [`DEFAULT_TEXT_ENCODER_WINDOW`] doc comment — names exactly one shape behind that string: "An
/// end-to-end q4 Lens-Turbo request (512x512, one denoise step, seed 15800) produced byte-identical
/// pixels while reducing RESERVED request peak from 21.875 GiB resident to 8.281 GiB
/// Sequential+Deferred/window-1 (62.1%)", and it records the dense/MXFP4 control as "deliberately
/// ineligible". So `(lens_turbo, q4)` keeps that string byte-for-byte and the other eight cells —
/// which never had evidence behind it — get their own keys, which no anchor has priced yet but which
/// an anchor can now bind to.
///
/// Offload policy and load shape are deliberately NOT inputs:
/// [`gen_core::MemoryCalibrationIdentity::load_shape`] carries the materialization axis, and the
/// rung declarations this crate gates on `streamable` are unaffected by the identity.
pub fn production_calibration_fingerprint(
    provider_id: &str,
    artifact_tier: Option<Quant>,
) -> Option<String> {
    LENS_MEMORY_PROFILE
        .fingerprint?
        .fingerprint(provider_id, Quant::affine_tier_label(artifact_tier)?)
}

/// The Candle Lens memory profile (sc-27307): the fingerprint spelling and the snapshot-gated
/// preset geometry both routes share. The one measured Candle/CUDA cell (turbo, q4) keeps its
/// SC-15800 identity byte for byte as a pin.
const LENS_MEMORY_PROFILE: gen_core::ProviderMemoryProfile = gen_core::ProviderMemoryProfile {
    fingerprint: Some(gen_core::MemoryFingerprintTable {
        template: "{route}-{tier}-candle-cuda-shared-ladder-v1",
        routes: &[(MODEL_ID_BASE, "lens-base"), (MODEL_ID_TURBO, "lens-turbo")],
        pins: &[gen_core::MemoryFingerprintPin {
            route: "lens-turbo",
            tier: "q4",
            fingerprint: MEMORY_CALIBRATION_FINGERPRINT,
        }],
    }),
    architecture: Some(gen_core::MemoryArchitectureSource::Snapshot(
        architecture_facts_from_snapshot,
    )),
    ..gen_core::ProviderMemoryProfile::STANDARD
};

/// The identity a loaded Lens route publishes, bound to the artifact it opens.
///
/// Three fail-closed gates, all of which the single `is_plain_measured_load` check this replaces
/// left open:
///
/// * [`is_plain_measured_load`] — the base resident envelope carries no typed adapter/PiD component
///   bytes, so an overlay stack is a different resident set. Kept exactly as it was;
/// * bf16 execution precision — the anchors priced the checkpoint dtype; and
/// * the tier must be PROVEN from disk ([`resolved_artifact_tier`]) and must equal `spec.quantize`.
///   `spec.quantize` transcodes the encoder experts and the DiT linears AT LOAD when the snapshot is
///   not already that tier, and no anchor measured that peak.
///
/// Withholding is never fatal: the contract builder is infallible and simply publishes no identity,
/// which leaves admission to explicit estimate authority.
fn production_calibration_identity(
    provider_id: &str,
    spec: &LoadSpec,
) -> Option<gen_core::MemoryCalibrationIdentity> {
    if !is_plain_measured_load(spec) || spec.precision != Precision::Bf16 {
        return None;
    }
    let artifact_tier = resolved_artifact_tier(spec)?;
    if artifact_tier != spec.quantize {
        return None;
    }
    production_calibration_fingerprint(provider_id, artifact_tier)
        .map(|fingerprint| gen_core::MemoryCalibrationIdentity::new(fingerprint, spec.load_shape))
}

/// Per-route static behavior identity for the weights-free declaration surfaces.
///
/// Those surfaces have no snapshot to prove anything against, so they must never carry a production
/// string — before sc-22732 all 24 of them published [`MEMORY_CALIBRATION_FINGERPRINT`], which is a
/// measured q4 Lens-Turbo result. Keying the static identity on the exact axes the contract shape
/// depends on — provider, numeric tier, offload policy, plus the load shape the identity already
/// carries — keeps the declaration walk fail-closed the way the production identities are.
/// Modelled on `mlx-gen-lens/src/memory_strategy.rs`'s `static_behavior_identity`.
fn static_behavior_identity(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryCalibrationIdentity {
    let precision = match spec.precision {
        Precision::Bf16 => "bf16",
        Precision::Fp32 => "fp32",
    };
    let quant = match spec.quantize {
        None => "dense",
        Some(Quant::Q4) => "q4",
        Some(Quant::Q8) => "q8",
        Some(Quant::Nvfp4) => "nvfp4",
        Some(Quant::Fp8Rowwise) => "fp8r",
    };
    let policy = match spec.offload_policy {
        OffloadPolicy::Resident => "resident",
        OffloadPolicy::Sequential => "sequential",
    };
    // `MemoryProviderContract::conformance_errors` requires lowercase kebab tokens, and the provider
    // ids are snake_case, so `lens_turbo` has to be spelled `lens-turbo` here.
    let route = provider_id.replace('_', "-");
    gen_core::MemoryCalibrationIdentity::new(
        format!("{STATIC_BEHAVIOR_FINGERPRINT}-{route}-{precision}-{quant}-{policy}"),
        spec.load_shape,
    )
}

fn validate_load_spec(id: &str, spec: &LoadSpec) -> gen_core::Result<PathBuf> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(format!(
                "{id}: expects a Lens snapshot directory (tokenizer/ text_encoder/ transformer/ vae/), \
                 not a single .safetensors file"
            )));
        }
    };
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: ControlNet / IP-Adapter conditioning is not part of the Lens port"
        )));
    }
    if spec.identity.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: identity weights are not part of the Lens port"
        )));
    }
    if spec.text_encoder.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: an external text encoder is not part of the Lens port"
        )));
    }
    if !spec.components.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: named external components are not part of the Lens port"
        )));
    }
    Ok(root)
}

/// Construct a lazy candle Lens generator with the given per-variant defaults. `spec.weights` must be
/// a `microsoft/Lens` / `microsoft/Lens-Turbo` diffusers snapshot dir (`tokenizer/`, `text_encoder/`,
/// `transformer/`, `vae/`). DiT LoRA/LoKr adapters (`spec.adapters`) are merged into the transformer
/// weights on first use (sc-5116). `spec.quantize` (Q4/Q8) transcodes **both** the gpt-oss encoder
/// experts to GGUF `Q4_0`/`Q8_0` (sc-5111; ~13 GB at Q4 vs ~40 GB bf16, the encoder is the memory hog)
/// and the DiT's compute-heavy linears (sc-5117, folded in after the adapter merge). ControlNet /
/// IP-Adapter are not part of the Lens port and are rejected here.
fn load_with(spec: &LoadSpec, defaults: Defaults) -> gen_core::Result<Box<dyn Generator>> {
    let root = validate_load_spec(defaults.id, spec)?;
    let device = candle_gen::default_device()?;
    #[cfg(feature = "cuda")]
    let memory_contract = Some(build_lens_memory_strategy_contract(defaults.id, spec));
    #[cfg(not(feature = "cuda"))]
    let memory_contract = None;
    Ok(Box::new(LensGenerator {
        descriptor: descriptor_for(defaults.id),
        defaults,
        // PiD is an optional aux decoder (epic 7840 / sc-7853): capture the load-spec component (if
        // any) so the lazy component build loads the engine once. Unlike control/IP above, it is not
        // rejected — `None` simply keeps the byte-exact native-VAE path.
        pipeline: Pipeline::load(
            &root,
            &device,
            spec.adapters.clone(),
            spec.quantize,
            spec.pid.clone(),
        )
        .with_load_spec(spec.clone()),
        components: Mutex::new(None),
        lifecycle: Mutex::new(()),
        sequential: matches!(spec.offload_policy, OffloadPolicy::Sequential),
        // This provider's text-window implementation is physically coupled to the staged lifecycle:
        // conditioning must finish and release before the heavy phase opens. It is also published
        // only for packed q4/q8, whose post-SC-16096 sidecars make each window a device-format
        // transfer. Sequential+Eager remains a valid rung-1-only path with a resident text phase.
        stream_text: streams_text_encoder(spec),
        stream_dit: streams_dit_blocks(spec),
        loaded_precision: spec.precision,
        loaded_quant: spec.quantize,
        memory_contract,
    }))
}

fn load_turbo(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_with(spec, TURBO_DEFAULTS)
}
fn load_base(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_with(spec, BASE_DEFAULTS)
}

fn registered_lens_turbo_memory_strategy_contract(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    Ok(build_lens_turbo_memory_strategy_contract(spec))
}

fn registered_lens_base_memory_strategy_contract(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    Ok(build_lens_memory_strategy_contract(MODEL_ID_BASE, spec))
}

/// Weights-free catalog surface for Lens' declared packed block-streaming shape.
///
/// The production callbacks above intentionally inspect the selected snapshot's config and tensor
/// inventory before advertising rung 4. A catalog fixture has no snapshot, so invoking those
/// callbacks on its synthetic path makes every Q4/Q8 surface look unsupported. This factory states
/// only the load contract: packed Q4/Q8 + Sequential + Deferred is the shape that *may* stream once
/// production has proved the corresponding real tensor inventory. Asset facts remain zero and the
/// production callback remains the authority for an actual load.
fn weights_free_lens_memory_strategy_contract(
    provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::MemoryProviderContract {
    let streamable = matches!(spec.quantize, Some(Quant::Q4 | Quant::Q8))
        && spec.precision == Precision::Bf16
        && matches!(spec.offload_policy, OffloadPolicy::Sequential)
        && matches!(
            spec.load_shape,
            gen_core::LoadShape::DeferredMaterialization
        )
        && is_plain_measured_load(spec);
    build_lens_memory_strategy_contract_with_eligibility(
        provider_id,
        spec,
        streamable,
        Some(static_behavior_identity(provider_id, spec)),
    )
}

fn surface_selector_matches_spec(
    surface: &gen_core::MemoryContractSurfaceSpec,
) -> gen_core::Result<()> {
    let tier_matches = match surface.resolved_artifact_tier() {
        gen_core::MemoryContractSurfaceTier::Bf16 => {
            surface.spec.precision == Precision::Bf16 && surface.spec.quantize.is_none()
        }
        gen_core::MemoryContractSurfaceTier::Q4 => surface.spec.quantize == Some(Quant::Q4),
        gen_core::MemoryContractSurfaceTier::Q8 => surface.spec.quantize == Some(Quant::Q8),
        gen_core::MemoryContractSurfaceTier::Nvfp4
        | gen_core::MemoryContractSurfaceTier::Fp8Rowwise => false,
    };
    if tier_matches
        && surface.selector.offload_policy == surface.spec.offload_policy
        && surface.selector.load_shape == surface.spec.load_shape
    {
        Ok(())
    } else {
        Err(gen_core::Error::Msg(format!(
            "Lens memory surface selector '{}' does not match its weights-free LoadSpec",
            surface.selector.id()
        )))
    }
}

/// Resolve the finite Lens declaration without claiming that a synthetic path contains real packed
/// tensors. The production callback remains authoritative for the matching text-encoder and DiT
/// config/tensor inventories; this resolver publishes only the exact eligible load shape with zero
/// asset facts.
fn weights_free_lens_surface_contract(
    provider_id: &'static str,
    surface: &gen_core::MemoryContractSurfaceSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    surface_selector_matches_spec(surface)?;
    let spec = &surface.spec;
    let streamable = matches!(
        surface.resolved_artifact_tier(),
        gen_core::MemoryContractSurfaceTier::Q4 | gen_core::MemoryContractSurfaceTier::Q8
    ) && spec.precision == Precision::Bf16
        && matches!(spec.weights, WeightsSource::Dir(_))
        && matches!(spec.offload_policy, OffloadPolicy::Sequential)
        && matches!(
            spec.load_shape,
            gen_core::LoadShape::DeferredMaterialization
        )
        && is_plain_measured_load(spec);
    Ok(build_lens_memory_strategy_contract_with_eligibility(
        provider_id,
        spec,
        streamable,
        Some(static_behavior_identity(provider_id, spec)),
    ))
}

fn weights_free_lens_turbo_surface_contract(
    surface: &gen_core::MemoryContractSurfaceSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    weights_free_lens_surface_contract(MODEL_ID_TURBO, surface)
}

fn weights_free_lens_base_surface_contract(
    surface: &gen_core::MemoryContractSurfaceSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    weights_free_lens_surface_contract(MODEL_ID_BASE, surface)
}

fn weights_free_lens_turbo_memory_strategy_contract(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    Ok(weights_free_lens_memory_strategy_contract(
        MODEL_ID_TURBO,
        spec,
    ))
}

fn weights_free_lens_base_memory_strategy_contract(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    Ok(weights_free_lens_memory_strategy_contract(
        MODEL_ID_BASE,
        spec,
    ))
}

fn registered_lens_turbo_memory_strategy_safety_check(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    context: &gen_core::MemoryRunContext,
) -> gen_core::MemorySafetyDecision {
    lens_memory_strategy_safety_decision(
        spec.precision,
        spec.quantize,
        descriptor_turbo().capabilities.component_precision_floors,
        contract,
        context,
    )
}

fn registered_lens_valid_fixture(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    strategy: gen_core::MemoryStrategy,
) -> gen_core::Result<Vec<gen_core::MemoryBehaviorFixture>> {
    if !strategy.is_optimized() {
        return Ok(Vec::new());
    }
    let context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        gen_core::MemoryNumericTier {
            precision: spec.precision,
            quant: spec.quantize,
            component_precision_floors: descriptor_turbo().capabilities.component_precision_floors,
        },
        gen_core::MemoryBehaviorRoute {
            mode: gen_core::MemoryMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
    )?;
    Ok(vec![gen_core::MemoryBehaviorFixture::new(context)])
}

fn registered_lens_begin_request(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    context: &gen_core::MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope>>> {
    if let gen_core::MemorySafetyDecision::Reject { reason } =
        registered_lens_turbo_memory_strategy_safety_check(spec, contract, context)
    {
        return Err(gen_core::Error::Unsupported(reason));
    }
    let provider_id = if contract.provider_id == MODEL_ID_BASE {
        MODEL_ID_BASE
    } else {
        MODEL_ID_TURBO
    };
    Ok(Some(Box::new(LensMemoryScope::new(
        provider_id,
        Device::Cpu,
        contract,
        context,
    ))))
}

#[cfg(test)]
mod weights_free_behavior_tests {
    use super::*;

    /// Header-only safetensors: every assertion below is over tensor geometry, which lives in the
    /// header, and nothing reads a payload value.
    fn write_tensors(path: &Path, tensors: &[(&str, &str, &[usize])]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut header = serde_json::Map::new();
        let mut offset = 0_u64;
        for &(name, dtype, shape) in tensors {
            let width = match dtype {
                "U8" => 1_u64,
                "BF16" | "F16" => 2,
                "F32" | "U32" => 4,
                other => panic!("unhandled fixture dtype {other}"),
            };
            let bytes = shape.iter().product::<usize>() as u64 * width;
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes],
                }),
            );
            offset += bytes;
        }
        let mut json = serde_json::to_vec(&header).unwrap();
        while !json.len().is_multiple_of(8) {
            json.push(b' ');
        }
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend(json);
        bytes.extend(vec![0_u8; offset as usize]);
        std::fs::write(path, bytes).unwrap();
    }

    /// A snapshot in the hosted **dense** layout: bf16 DiT and VAE, MXFP4 fused experts.
    fn dense_snapshot(root: &Path) {
        write_tensors(
            &root.join("text_encoder/model.safetensors"),
            &[
                ("model.embed_tokens.weight", "BF16", &[64, 8]),
                // gpt-oss ships the fused experts MXFP4: two 4-bit codes per stored byte, plus an
                // e8m0 exponent plane the unpack consumes.
                (
                    "model.layers.0.mlp.experts.gate_up_proj_blocks",
                    "U8",
                    &[2, 64, 16],
                ),
                (
                    "model.layers.0.mlp.experts.gate_up_proj_scales",
                    "U8",
                    &[2, 64, 1],
                ),
            ],
        );
        write_tensors(
            &root.join("transformer/model.safetensors"),
            &[
                ("img_in.weight", "BF16", &[64, 64]),
                ("blocks.0.attn.img_qkv.weight", "BF16", &[64, 64]),
                // The fused-QKV projection carries a bias; `QLinear::fold` promotes it to f32 when
                // the weight folds and leaves it bf16 otherwise.
                ("blocks.0.attn.img_qkv.bias", "BF16", &[64]),
                // An AdaLN modulation: a plain `Linear`, outside the `QLinear` fold surface.
                ("blocks.0.img_mod.1.weight", "BF16", &[64, 64]),
            ],
        );
        write_tensors(
            &root.join("vae/model.safetensors"),
            &[
                // The decode path `Flux2Vae::new` materializes: 64 + 16 values.
                ("decoder.conv_out.weight", "BF16", &[8, 8]),
                ("post_quant_conv.weight", "BF16", &[4, 4]),
                // The encoder half ships in the same shard and is never read by an inference
                // construction (`build(vb, false)`); a decoder sum that includes it is wrong.
                ("encoder.conv_in.weight", "BF16", &[8, 8]),
                ("quant_conv.weight", "BF16", &[4, 4]),
            ],
        );
    }

    /// Feature-end review (SC-22667, E1). The three Lens components are opened at three different
    /// widths and two of them are re-encoded at load, so an on-disk shard sum is wrong for all
    /// three at once. Each expectation below is derived from the fixture's own geometry.
    ///
    /// Mutation that fails this: restoring `PerComponentBytes::from_spec_subdirs` as the contract's
    /// byte source — the decoder halves to 128 B, the DiT reads its bf16 file length at every tier,
    /// and the MXFP4 encoder reads its packed shard length instead of what it unpacks to.
    #[test]
    fn asset_facts_follow_the_loaded_widths_not_the_on_disk_shards() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_path_buf();
        dense_snapshot(&root);

        // The decode path is 64 + 16 = 80 values, opened f32 from bf16: 320 B (the whole `vae/`
        // shard weighs 320 B on disk, half of it the encoder the render never reads). Mutations
        // that fail the decoder assertions: dropping `vae_tensor_is_encoder_only` from
        // `vae_component_bytes` (640 B — the encoder charged), or pricing at `data_bytes` (160 B).
        const DECODER_BYTES: u64 = (64 + 16) * 4;
        for (quant, encoder, dit) in [
            // Dense: the MXFP4 experts dequantize to bf16 (4_096 logical values), no DiT
            // projection folds, and the qkv bias stays bf16 (128 B).
            (None, 1_024 + 8_192, 3 * 8_192 + 128),
            // Q4_0 is 18 B per 32 values; the modulation stays bf16 either way, and the folded
            // qkv's bias is promoted to f32 (256 B) — mutation that fails this: pricing `.bias`
            // through the dense arm at `DIT_WIDTH`.
            (Some(Quant::Q4), 1_024 + 2_304, 2_304 + 2_304 + 8_192 + 256),
            // Q8_0 is 34 B per 32 values.
            (Some(Quant::Q8), 1_024 + 4_352, 4_352 + 4_352 + 8_192 + 256),
        ] {
            let mut spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
            spec.quantize = quant;
            let facts = loaded_component_bytes(&spec).unwrap();
            assert_eq!(facts.text_encoder, encoder, "{quant:?} text encoder");
            assert_eq!(facts.dit, dit, "{quant:?} transformer");
            assert_eq!(facts.vae, DECODER_BYTES, "{quant:?} decoder");

            let contract = build_lens_memory_strategy_contract(MODEL_ID_TURBO, &spec);
            assert_eq!(contract.asset_facts.decoder_bytes, DECODER_BYTES);
            assert_eq!(
                contract.asset_facts.base_bytes,
                encoder + dit + DECODER_BYTES,
                "{quant:?} base is its own decomposition"
            );
            gen_core_testkit::check_memory_contract_asset_facts(&contract)
                .unwrap_or_else(|errors| panic!("{quant:?}: {errors:?}"));
        }
    }

    fn rung_four(
        contract: &gen_core::MemoryProviderContract,
    ) -> &gen_core::MemoryStrategyCapability {
        contract
            .capability(gen_core::MemoryStrategy::BoundedTransformerResidency)
            .expect("Lens contracts carry the complete ladder")
    }

    /// AC (epic SC-22657, E2): both Lens routes publish the axes of the `LensDitConfig` preset and
    /// the shared FLUX.2 VAE their loader actually builds, and the weights-free surface publishes
    /// none.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let temp = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(temp.path().to_path_buf()));
        for provider_id in [MODEL_ID_BASE, MODEL_ID_TURBO] {
            let contract = build_lens_memory_strategy_contract(provider_id, &spec);
            assert_eq!(
                contract.architecture_facts,
                gen_core::MemoryArchitectureFacts {
                    // `LensDitConfig::lens()`: `num_heads`, `head_dim`, `num_layers`, `patch_size`.
                    attention_heads: Some(24),
                    head_dim: Some(64),
                    transformer_blocks: Some(48),
                    patch_size: Some(2),
                    // The DiT's `out_channels` is the FLUX.2 latent width the decoder consumes.
                    latent_channels: Some(32),
                    // The shared FLUX.2 VAE has 4 `BLOCK_OUT` stages => 3 halvings => x8.
                    vae_spatial_scale: Some(8),
                    // FLUX.2 ships an image `AutoencoderKL`: no temporal axis exists to declare.
                    vae_temporal_scale: None,
                    // `DIT_DTYPE` is `DType::BF16`.
                    activation_dtype_width: Some(2),
                },
                "{provider_id} architecture facts"
            );
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);
            // SC-22667: the decoder axes are `candle_gen_flux2::vae`'s own constants — the crate
            // that builds the decoder — and the DiT's `out_channels` agrees with them rather than
            // standing in for them. Mutation that fails this: a local `VAE_STAGES` literal (the
            // shape under review) that drifts from `BLOCK_OUT.len()`.
            let facts = contract.architecture_facts;
            assert_eq!(
                facts.latent_channels,
                Some(candle_gen_flux2::vae::LATENT_CHANNELS as u32)
            );
            assert_eq!(
                facts.latent_channels,
                Some(crate::transformer::LensDitConfig::lens().out_channels as u32)
            );
            assert_eq!(
                facts.vae_spatial_scale,
                Some(1 << (candle_gen_flux2::vae::BLOCK_OUT.len() - 1))
            );

            // The registry's weights-free surface resolves no snapshot, so no axis is knowable.
            let surface = LoadSpec::new(WeightsSource::Dir(
                "/__sceneworks_memory_contract_surface__".into(),
            ));
            assert!(build_lens_memory_strategy_contract(provider_id, &surface)
                .architecture_facts
                .is_empty());
        }
    }

    #[test]
    fn cpu_scope_executes_the_registered_lens_behavior() {
        // The weights-free declaration surface, not the production builder: this path resolves no
        // snapshot, so after sc-22732 a production contract over it proves no tier and publishes no
        // identity, and `standard_memory_behavior_context` needs one. The static behavior namespace
        // is exactly what the declaration walk exists to supply.
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/lens".into()))
            .with_quant(Quant::Q4)
            .with_offload_policy(candle_gen::gen_core::OffloadPolicy::Sequential)
            .with_load_shape(candle_gen::gen_core::LoadShape::DeferredMaterialization);
        let contract = weights_free_lens_memory_strategy_contract(MODEL_ID_TURBO, &spec);
        let mut fixture = registered_lens_valid_fixture(
            &spec,
            &contract,
            gen_core::MemoryStrategy::BoundedTransformerResidency,
        )
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
        let mut scope = registered_lens_begin_request(&spec, &contract, &fixture.context)
            .unwrap()
            .unwrap();
        scope.configure_request(&mut fixture.request).unwrap();
        assert_eq!(
            fixture.request.memory,
            contract.generation_memory(&fixture.context.selection)
        );
        scope.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
    }

    #[test]
    fn catalog_surfaces_publish_only_the_contract_eligible_packed_lens_shapes() {
        let mut turbo = route_for(MODEL_ID_TURBO);
        turbo.bindings.memory = Default::default();
        let mut base = route_for(MODEL_ID_BASE);
        base.bindings.memory = Default::default();
        let registry = register_memory_contract_surfaces(
            candle_gen::gen_core::ProviderRegistryBuilder::new()
                .register_route(turbo)
                .register_route(base),
        )
        .build()
        .expect("Lens surface registry");
        let surfaces = registry
            .memory_contract_surfaces()
            .expect("weights-free Lens surfaces");

        for provider_id in [MODEL_ID_BASE, MODEL_ID_TURBO] {
            let provider_surfaces: Vec<_> = surfaces
                .iter()
                .filter(|surface| surface.contract.provider_id == provider_id)
                .collect();
            assert_eq!(provider_surfaces.len(), 12);
            for surface in provider_surfaces {
                let eligible = matches!(
                    surface.selector.tier,
                    gen_core::MemoryContractSurfaceTier::Q4
                        | gen_core::MemoryContractSurfaceTier::Q8
                ) && surface.selector.offload_policy == OffloadPolicy::Sequential
                    && surface.selector.load_shape == gen_core::LoadShape::DeferredMaterialization;
                let rung = rung_four(&surface.contract);
                assert_eq!(
                    rung.support,
                    if eligible {
                        gen_core::MemoryStrategySupport::Implemented
                    } else {
                        gen_core::MemoryStrategySupport::Missing
                    },
                    "{}:{} has the wrong weights-free rung-4 declaration",
                    provider_id,
                    surface.selector.id()
                );
                assert_eq!(
                    surface
                        .contract
                        .lifecycle
                        .transformer_window_materialization,
                    eligible,
                    "{}:{} lifecycle disagrees with rung-4 support",
                    provider_id,
                    surface.selector.id()
                );
                assert_eq!(
                    rung.parameters.transformer_window_sizes,
                    if eligible {
                        TRANSFORMER_WINDOW_SIZES.to_vec()
                    } else {
                        Vec::new()
                    },
                    "{}:{} publishes unsupported window content",
                    provider_id,
                    surface.selector.id()
                );
                assert_eq!(
                    surface.contract.asset_facts,
                    gen_core::MemoryAssetFacts::default(),
                    "weights-free surfaces must not claim real Lens asset bytes"
                );
            }
        }
    }

    #[test]
    fn selector_resolver_and_loader_reject_unsupported_lens_axes() {
        let surface = gen_core::candle_memory_contract_surface_specs()
            .into_iter()
            .find(|surface| {
                surface.resolved_artifact_tier() == gen_core::MemoryContractSurfaceTier::Q4
                    && surface.selector.offload_policy == OffloadPolicy::Sequential
                    && surface.selector.load_shape == gen_core::LoadShape::DeferredMaterialization
            })
            .expect("q4 sequential deferred Lens surface");
        assert_eq!(
            rung_four(&weights_free_lens_base_surface_contract(&surface).unwrap()).support,
            gen_core::MemoryStrategySupport::Implemented
        );

        let assert_missing = |surface: &gen_core::MemoryContractSurfaceSpec| {
            assert_eq!(
                rung_four(&weights_free_lens_base_surface_contract(surface).unwrap()).support,
                gen_core::MemoryStrategySupport::Missing,
                "mutated Lens load surface must fail closed"
            );
        };

        let mut identity = surface.spec.clone();
        identity.identity = Some(gen_core::IdentityWeights::default());
        assert_missing(&gen_core::MemoryContractSurfaceSpec {
            selector: surface.selector,
            spec: identity,
        });

        let mut text_encoder = surface.spec.clone();
        text_encoder.text_encoder = Some(WeightsSource::Dir("/external-text-encoder".into()));
        assert_missing(&gen_core::MemoryContractSurfaceSpec {
            selector: surface.selector,
            spec: text_encoder,
        });

        let component = surface.spec.clone().with_component(
            "unknown",
            WeightsSource::File("/component.safetensors".into()),
        );
        assert_missing(&gen_core::MemoryContractSurfaceSpec {
            selector: surface.selector,
            spec: component,
        });

        let pid = surface.spec.clone().with_pid(
            WeightsSource::File("/pid.safetensors".into()),
            WeightsSource::Dir("/gemma".into()),
        );
        assert_missing(&gen_core::MemoryContractSurfaceSpec {
            selector: surface.selector,
            spec: pid,
        });

        let mut file_source = surface.spec.clone();
        file_source.weights = WeightsSource::File("/lens.safetensors".into());
        assert_missing(&gen_core::MemoryContractSurfaceSpec {
            selector: surface.selector,
            spec: file_source,
        });

        let mut mismatched = surface;
        mismatched.spec.quantize = Some(Quant::Q8);
        assert!(
            weights_free_lens_base_surface_contract(&mismatched).is_err(),
            "selector/quant mismatch must be rejected"
        );

        let mut unsupported_identity = LoadSpec::new(WeightsSource::Dir("/lens".into()));
        unsupported_identity.identity = Some(gen_core::IdentityWeights::default());
        assert!(load_turbo(&unsupported_identity).is_err());

        let mut unsupported_text = LoadSpec::new(WeightsSource::Dir("/lens".into()));
        unsupported_text.text_encoder = Some(WeightsSource::Dir("/text".into()));
        assert!(load_turbo(&unsupported_text).is_err());

        let unsupported_component = LoadSpec::new(WeightsSource::Dir("/lens".into()))
            .with_component(
                "unknown",
                WeightsSource::File("/component.safetensors".into()),
            );
        assert!(load_turbo(&unsupported_component).is_err());
    }

    #[test]
    fn production_contract_still_requires_real_packed_lens_content() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/lens".into()))
            .with_quant(Quant::Q4)
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(gen_core::LoadShape::DeferredMaterialization);
        let production = registered_lens_base_memory_strategy_contract(&spec).unwrap();
        let fixture = weights_free_lens_base_memory_strategy_contract(&spec).unwrap();
        assert_eq!(
            rung_four(&production).support,
            gen_core::MemoryStrategySupport::Missing,
            "a synthetic path is not evidence of real packed Lens tensors"
        );
        assert_eq!(
            rung_four(&fixture).support,
            gen_core::MemoryStrategySupport::Implemented,
            "the fixture records the contract-eligible load shape"
        );
    }
}

const TURBO_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID_TURBO,
    contract: registered_lens_turbo_memory_strategy_contract,
    safety_check: registered_lens_turbo_memory_strategy_safety_check,
};
const BASE_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID_BASE,
    contract: registered_lens_base_memory_strategy_contract,
    safety_check: registered_lens_turbo_memory_strategy_safety_check,
};
const TURBO_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: MODEL_ID_TURBO,
        valid_fixtures: registered_lens_valid_fixture,
        begin_request: registered_lens_begin_request,
    };
const BASE_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: MODEL_ID_BASE,
        valid_fixtures: registered_lens_valid_fixture,
        begin_request: registered_lens_begin_request,
    };

fn compile_lens_turbo(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    compile_base(MODEL_ID_TURBO, spec, req)
}

fn compile_lens_base(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    compile_base(MODEL_ID_BASE, spec, req)
}

/// Add all Candle Lens generators and trainers to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(route_for(MODEL_ID_TURBO))
        .register_route(route_for(MODEL_ID_BASE))
        .register_trainer(training::TRAINER_REGISTRATION)
}

/// Register only weights-free memory-contract surfaces; safe on every build platform.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(TURBO_MEMORY_REGISTRATION)
        .register_memory_contract_fixture(gen_core::MemoryContractFixtureRegistration {
            surface_specs: gen_core::candle_memory_contract_surface_specs,
            provider_id: MODEL_ID_TURBO,
            contract: weights_free_lens_turbo_memory_strategy_contract,
        })
        .register_memory_contract_surface_resolver(
            gen_core::MemoryContractSurfaceResolverRegistration {
                provider_id: MODEL_ID_TURBO,
                contract: weights_free_lens_turbo_surface_contract,
            },
        )
        .register_memory_behavior(TURBO_MEMORY_BEHAVIOR)
        .register_memory_strategy(BASE_MEMORY_REGISTRATION)
        .register_memory_contract_fixture(gen_core::MemoryContractFixtureRegistration {
            surface_specs: gen_core::candle_memory_contract_surface_specs,
            provider_id: MODEL_ID_BASE,
            contract: weights_free_lens_base_memory_strategy_contract,
        })
        .register_memory_contract_surface_resolver(
            gen_core::MemoryContractSurfaceResolverRegistration {
                provider_id: MODEL_ID_BASE,
                contract: weights_free_lens_base_surface_contract,
            },
        )
        .register_memory_behavior(BASE_MEMORY_BEHAVIOR)
}

/// Build the complete explicit Candle Lens provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod sw6979_route_conformance_tests {
    #[test]
    fn sw6979_route_records_pass_tier0_conformance() {
        let registry = super::provider_registry().unwrap();
        assert_eq!(registry.route_records().len(), 2);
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
        let explicit_generators: Vec<String> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();
        let explicit_trainers: Vec<String> = registry
            .trainers()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();

        assert_eq!(explicit_generators, ["lens_turbo", "lens"]);
        assert_eq!(explicit_trainers, ["lens"]);
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;

    fn packed_memory_spec(tmp: &tempfile::TempDir, quant: Quant) -> (PathBuf, LoadSpec) {
        let bits = match quant {
            Quant::Q4 => 4,
            Quant::Q8 => 8,
            other => panic!("packed memory fixture does not support {other:?}"),
        };
        let root = tmp.path().join(format!("sc15800_lens_contract_{bits}"));
        let text = root.join("text_encoder");
        std::fs::create_dir_all(&text).unwrap();
        std::fs::write(
            text.join("config.json"),
            format!(r#"{{"quantization": {{"bits": {bits}, "group_size": 64}}}}"#),
        )
        .unwrap();
        let base = "model.layers.0.mlp.experts.gate_up_proj";
        let tensors = std::collections::HashMap::from([
            (
                format!("{base}.weight"),
                Tensor::from_vec(vec![0u32], (1,), &Device::Cpu).unwrap(),
            ),
            (
                format!("{base}.scales"),
                Tensor::from_vec(vec![1f32], (1,), &Device::Cpu).unwrap(),
            ),
            (
                format!("{base}.biases"),
                Tensor::from_vec(vec![0f32], (1,), &Device::Cpu).unwrap(),
            ),
        ]);
        candle_gen::candle_core::safetensors::save(&tensors, text.join("model.safetensors"))
            .unwrap();
        write_packed_transformer(&root, bits);
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_quant(quant)
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(gen_core::LoadShape::DeferredMaterialization);
        (root, spec)
    }

    /// A `transformer/` half whose declared marker and packed triple satisfy
    /// `transformer_numeric_tier_matches` at `bits`.
    ///
    /// That predicate's arithmetic is `weight_cols * (32 / bits) == scales_cols * group_size`, so at
    /// group size 64 and one scales column the U32 codes column count is exactly `2 * bits`: 8 for
    /// q4, 16 for q8. Every U32 `.weight` must belong to a validated triple, so the shard carries
    /// exactly one.
    fn write_packed_transformer(root: &Path, bits: i32) {
        let component = root.join("transformer");
        std::fs::create_dir_all(&component).unwrap();
        std::fs::write(
            component.join("config.json"),
            format!(r#"{{"quantization": {{"bits": {bits}, "group_size": 64}}}}"#),
        )
        .unwrap();
        let cols = 2 * bits as usize;
        let tensors = std::collections::HashMap::from([
            (
                "proj.weight".to_owned(),
                Tensor::zeros((4, cols), DType::U32, &Device::Cpu).unwrap(),
            ),
            (
                "proj.scales".to_owned(),
                Tensor::zeros((4, 1), DType::BF16, &Device::Cpu).unwrap(),
            ),
            (
                "proj.biases".to_owned(),
                Tensor::zeros((4, 1), DType::BF16, &Device::Cpu).unwrap(),
            ),
        ]);
        candle_gen::candle_core::safetensors::save(&tensors, component.join("model.safetensors"))
            .unwrap();
    }

    /// The dense/bf16 tier of the same fixture family: no `quantization` marker and no packed
    /// triple in either component, which is what `resolved_artifact_tier` proves `Some(None)` from.
    fn dense_memory_spec(tmp: &tempfile::TempDir) -> (PathBuf, LoadSpec) {
        let root = tmp.path().join("sc22732_lens_contract_dense");
        for component in ["text_encoder", "transformer"] {
            let dir = root.join(component);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), r#"{"dtype": "bfloat16"}"#).unwrap();
            let tensors = std::collections::HashMap::from([(
                "proj.weight".to_owned(),
                Tensor::zeros((4, 64), DType::BF16, &Device::Cpu).unwrap(),
            )]);
            candle_gen::candle_core::safetensors::save(&tensors, dir.join("model.safetensors"))
                .unwrap();
        }
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        (root, spec)
    }

    /// One snapshot per production tier, in the layout `resolved_artifact_tier` proves.
    fn tier_fixture(tmp: &tempfile::TempDir, quant: Option<Quant>) -> PathBuf {
        match quant {
            None => dense_memory_spec(tmp).0,
            Some(quant) => packed_memory_spec(tmp, quant).0,
        }
    }

    fn tier_spec(
        root: &Path,
        quant: Option<Quant>,
        offload: OffloadPolicy,
        load_shape: gen_core::LoadShape,
    ) -> LoadSpec {
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.to_path_buf()));
        spec.quantize = quant;
        spec.with_offload_policy(offload)
            .with_load_shape(load_shape)
    }

    fn mini_packed_inventory(tmp: &tempfile::TempDir, complete: bool) -> (PathBuf, EncoderConfig) {
        let root = tmp
            .path()
            .join(format!("sc15800_lens_inventory_{complete}"));
        std::fs::create_dir_all(&root).unwrap();
        let mut cfg = EncoderConfig::gpt_oss_20b();
        cfg.num_hidden_layers = 2;
        cfg.num_local_experts = 2;
        cfg.hidden_size = 64;
        cfg.intermediate_size = 64;
        let mut tensors = std::collections::HashMap::new();
        for layer in 0..cfg.num_hidden_layers {
            for (projection, out_dim, in_dim) in [
                ("gate_up_proj", 2 * cfg.intermediate_size, cfg.hidden_size),
                ("down_proj", cfg.hidden_size, cfg.intermediate_size),
            ] {
                if !complete && layer == cfg.num_hidden_layers - 1 && projection == "down_proj" {
                    continue;
                }
                let base = format!("model.layers.{layer}.mlp.experts.{projection}");
                tensors.insert(
                    format!("{base}.weight"),
                    Tensor::zeros(
                        (cfg.num_local_experts, out_dim, in_dim / 8),
                        DType::U32,
                        &Device::Cpu,
                    )
                    .unwrap(),
                );
                for suffix in ["scales", "biases"] {
                    tensors.insert(
                        format!("{base}.{suffix}"),
                        Tensor::zeros(
                            (cfg.num_local_experts, out_dim, in_dim / 64),
                            DType::BF16,
                            &Device::Cpu,
                        )
                        .unwrap(),
                    );
                }
            }
        }
        candle_gen::candle_core::safetensors::save(&tensors, root.join("model.safetensors"))
            .unwrap();
        (root, cfg)
    }

    /// Every (route, tier) cell the six-cell Candle/CUDA table names.
    const PRODUCTION_TIERS: [(&str, Option<Quant>); 3] = [
        ("bf16", None),
        ("q4", Some(Quant::Q4)),
        ("q8", Some(Quant::Q8)),
    ];

    /// The two shapes an anchor capture drives: the worker's Resident/Eager still-image shape, and
    /// the staged Sequential/Deferred one.
    const CAPTURE_SHAPES: [(OffloadPolicy, gen_core::LoadShape); 2] = [
        (
            OffloadPolicy::Resident,
            gen_core::LoadShape::EagerMaterialization,
        ),
        (
            OffloadPolicy::Sequential,
            gen_core::LoadShape::DeferredMaterialization,
        ),
    ];

    fn production_fingerprints() -> std::collections::BTreeSet<String> {
        [MODEL_ID_BASE, MODEL_ID_TURBO]
            .into_iter()
            .flat_map(|provider| {
                PRODUCTION_TIERS.into_iter().map(move |(_, quant)| {
                    production_calibration_fingerprint(provider, quant).unwrap()
                })
            })
            .collect()
    }

    /// sc-22732 (epic sc-22723, E1 measurable / E4 production loader): all six Candle/CUDA cells —
    /// two routes x three artifact tiers — publish their OWN production calibration identity through
    /// the production builder the loader calls, under the worker's Resident/Eager shape and under
    /// the staged Sequential/Deferred one. Before sc-22732 all six published one string,
    /// `MEMORY_CALIBRATION_FINGERPRINT`, gated on nothing but `is_plain_measured_load`.
    ///
    /// *Mutations this kills:* restoring `memory_calibration`'s `is_plain_measured_load`-only body
    /// (the six strings collapse to one and the distinctness assert reds, and the wrong-quant loop
    /// reds too); dropping the `{tier}` token from the table's format string (the six collapse to
    /// two); dropping the route token (they collapse to three); keying the string on the offload
    /// policy or the load shape (the two shapes below disagree); and deleting the
    /// `artifact_tier != spec.quantize` refusal (the wrong-quant loop reds, because a
    /// requantize-at-load peak is nobody's anchor).
    #[test]
    fn every_lens_tier_publishes_its_routes_production_identity() {
        let tmp = tempfile::tempdir().unwrap();
        let mut published = std::collections::BTreeSet::new();
        for provider in [MODEL_ID_BASE, MODEL_ID_TURBO] {
            for (tier, quant) in PRODUCTION_TIERS {
                let expected = production_calibration_fingerprint(provider, quant).unwrap();
                assert!(
                    expected.contains(tier) || expected == MEMORY_CALIBRATION_FINGERPRINT,
                    "{provider} {tier}: {expected}"
                );
                let root = tier_fixture(&tmp, quant);
                for (offload, load_shape) in CAPTURE_SHAPES {
                    let spec = tier_spec(&root, quant, offload, load_shape);
                    let contract = build_lens_memory_strategy_contract(provider, &spec);
                    let identity = contract.calibration.as_ref().unwrap_or_else(|| {
                        panic!("{provider} {tier} {offload:?} {load_shape:?} publishes none")
                    });
                    assert_eq!(
                        identity.fingerprint, expected,
                        "{provider} {tier} {offload:?} {load_shape:?}"
                    );
                    assert_eq!(identity.load_shape, load_shape);
                    assert!(contract.conformance_errors().is_empty());
                }

                // The request knob never outranks the artifact: every tier the snapshot is NOT.
                for wrong in [None, Some(Quant::Q4), Some(Quant::Q8)] {
                    if wrong == quant {
                        continue;
                    }
                    let spec = tier_spec(
                        &root,
                        wrong,
                        OffloadPolicy::Sequential,
                        gen_core::LoadShape::DeferredMaterialization,
                    );
                    assert!(
                        build_lens_memory_strategy_contract(provider, &spec)
                            .calibration
                            .is_none(),
                        "{provider} {tier} must publish nothing for a {wrong:?} load quant"
                    );
                }
                assert!(
                    published.insert(expected.clone()),
                    "{provider} {tier} repeats another cell's identity: {expected}"
                );
                std::fs::remove_dir_all(root).ok();
            }
        }
        // Six distinct strings: two routes x three tiers. A route-only key collapses this to 3, a
        // tier-only key to 2.
        assert_eq!(published.len(), 6);
    }

    /// The preserved measured string stays on the one cell its evidence covers, the weights-free
    /// namespace is disjoint from the whole production set, and an overlay-carrying load publishes
    /// nothing.
    ///
    /// The evidence for the `(lens_turbo, q4)` cell is this crate's own measurement record, the
    /// `DEFAULT_TEXT_ENCODER_WINDOW` doc comment: an end-to-end q4 Lens-Turbo request at 512x512,
    /// one denoise step, seed 15800, with the dense/MXFP4 control called out as deliberately
    /// ineligible. The other eight (route, tier, lane) cells never had evidence behind that string.
    ///
    /// *Mutations this kills:* moving `MEMORY_CALIBRATION_FINGERPRINT` off the `(lens_turbo, q4)`
    /// cell or letting a second cell reach it; handing a weights-free path a production identity
    /// (the disjointness loops red — this is the leak that put a measured q4 string on all 24
    /// registry surfaces); and dropping `is_plain_measured_load` (the adapter and PiD loads publish
    /// a clean-base string).
    #[test]
    fn the_preserved_lens_fingerprint_is_reachable_at_exactly_one_cell() {
        let tmp = tempfile::tempdir().unwrap();
        let production = production_fingerprints();
        assert_eq!(production.len(), 6);

        let mut measured_cells = Vec::new();
        for provider in [MODEL_ID_BASE, MODEL_ID_TURBO] {
            for (tier, quant) in PRODUCTION_TIERS {
                let root = tier_fixture(&tmp, quant);
                for (offload, load_shape) in CAPTURE_SHAPES {
                    let spec = tier_spec(&root, quant, offload, load_shape);
                    let fingerprint = build_lens_memory_strategy_contract(provider, &spec)
                        .calibration
                        .unwrap()
                        .fingerprint;
                    if fingerprint == MEMORY_CALIBRATION_FINGERPRINT {
                        measured_cells.push((provider, tier));
                    }
                }
                std::fs::remove_dir_all(root).ok();
            }
        }
        assert_eq!(
            measured_cells,
            vec![(MODEL_ID_TURBO, "q4"), (MODEL_ID_TURBO, "q4")],
            "the measured string covers the q4 Lens-Turbo cell on both capture shapes and nothing \
             else"
        );

        // Both weights-free surfaces publish the static namespace, never a production string.
        let mut turbo = route_for(MODEL_ID_TURBO);
        turbo.bindings.memory = Default::default();
        let mut base = route_for(MODEL_ID_BASE);
        base.bindings.memory = Default::default();
        let registry = register_memory_contract_surfaces(
            candle_gen::gen_core::ProviderRegistryBuilder::new()
                .register_route(turbo)
                .register_route(base),
        )
        .build()
        .expect("Lens surface registry");
        let surfaces = registry
            .memory_contract_surfaces()
            .expect("weights-free Lens surfaces");
        assert_eq!(surfaces.len(), 24);
        let mut static_seen = std::collections::BTreeSet::new();
        for surface in &surfaces {
            let fingerprint = &surface.contract.calibration.as_ref().unwrap().fingerprint;
            assert!(
                fingerprint.starts_with(STATIC_BEHAVIOR_FINGERPRINT),
                "{} carries {fingerprint}",
                surface.selector.id()
            );
            assert!(
                !production.contains(fingerprint),
                "{} leaks a production string: {fingerprint}",
                surface.selector.id()
            );
            static_seen.insert(fingerprint.clone());
        }
        // 12 distinct static keys: 3 tiers x 2 policies per route, the load shape riding the
        // identity's own `load_shape` field rather than the string.
        assert_eq!(static_seen.len(), 12);
        for provider_id in [MODEL_ID_BASE, MODEL_ID_TURBO] {
            for (_, quant) in PRODUCTION_TIERS {
                let spec = tier_spec(
                    Path::new("/nonexistent/lens"),
                    quant,
                    OffloadPolicy::Sequential,
                    gen_core::LoadShape::DeferredMaterialization,
                );
                let fingerprint = weights_free_lens_memory_strategy_contract(provider_id, &spec)
                    .calibration
                    .unwrap()
                    .fingerprint;
                assert!(!production.contains(&fingerprint), "{fingerprint}");
            }
        }

        // An overlay stack is a different resident set than any clean-base anchor priced.
        let (root, base) = packed_memory_spec(&tmp, Quant::Q4);
        assert!(build_lens_turbo_memory_strategy_contract(&base)
            .calibration
            .is_some());
        let mut adapted = base.clone();
        adapted.adapters.push(AdapterSpec::new(
            root.join("adapter.safetensors"),
            1.0,
            gen_core::AdapterKind::Lora,
        ));
        let mut external_text = base.clone();
        external_text.text_encoder = Some(WeightsSource::Dir(root.join("te")));
        for (label, spec) in [("adapter", &adapted), ("external encoder", &external_text)] {
            assert!(
                build_lens_turbo_memory_strategy_contract(spec)
                    .calibration
                    .is_none(),
                "an {label} load publishes no clean-base identity"
            );
        }
        std::fs::remove_dir_all(root).ok();
    }

    /// A snapshot whose two components declare different tiers publishes NO identity, and the
    /// contract builder still returns a usable contract — nothing about a self-inconsistent tree may
    /// turn a loadable snapshot into a refused one.
    ///
    /// *Mutations this kills:* dropping the `text_bits == dit_bits` agreement arm (a half-packed
    /// tree borrows a tier's string); and dropping `transformer_numeric_tier_matches` from the
    /// packed arm (a tree whose DiT declares q4 while its tensors are dense borrows the q4 string).
    #[test]
    fn a_disagreeing_component_marker_withholds_the_identity_without_failing_the_contract() {
        let tmp = tempfile::tempdir().unwrap();
        let (root, _) = packed_memory_spec(&tmp, Quant::Q4);
        // The DiT half now declares q8 while the text encoder still declares q4.
        write_packed_transformer(&root, 8);
        for quant in [None, Some(Quant::Q4), Some(Quant::Q8)] {
            for provider in [MODEL_ID_BASE, MODEL_ID_TURBO] {
                let spec = tier_spec(
                    &root,
                    quant,
                    OffloadPolicy::Sequential,
                    gen_core::LoadShape::DeferredMaterialization,
                );
                assert!(resolved_artifact_tier(&spec).is_none());
                let contract = build_lens_memory_strategy_contract(provider, &spec);
                assert!(
                    contract.calibration.is_none(),
                    "{provider} {quant:?} must publish no identity for a disagreeing tree"
                );
                assert!(contract.conformance_errors().is_empty());
            }
        }

        // A declared tier whose tensors do not back it is likewise unnameable.
        std::fs::write(
            root.join("transformer").join("config.json"),
            r#"{"quantization": {"bits": 4, "group_size": 64}}"#,
        )
        .unwrap();
        let spec = tier_spec(
            &root,
            Some(Quant::Q4),
            OffloadPolicy::Sequential,
            gen_core::LoadShape::DeferredMaterialization,
        );
        assert!(
            resolved_artifact_tier(&spec).is_none(),
            "the q8-shaped packed triple does not back a q4 declaration"
        );
        assert!(build_lens_memory_strategy_contract(MODEL_ID_TURBO, &spec)
            .calibration
            .is_none());
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn packed_inventory_requires_both_expert_projections_in_every_layer() {
        let tmp = tempfile::tempdir().unwrap();
        for complete in [true, false] {
            let (root, cfg) = mini_packed_inventory(&tmp, complete);
            let files = vec![root.join("model.safetensors")];
            // SAFETY: immutable test fixture, alive for the duration of this assertion.
            let source = unsafe { MmapedSafetensors::multi(&files).unwrap() };
            assert_eq!(
                packed_encoder_inventory_is_exact(&source, &cfg, &uniform(4), 64),
                complete
            );
            std::fs::remove_dir_all(root).ok();
        }
    }

    #[test]
    fn transformer_artifact_must_match_the_selected_numeric_tier() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        let component = root.join("transformer");
        std::fs::create_dir_all(&component).unwrap();
        std::fs::write(
            component.join("config.json"),
            r#"{"quantization": {"bits": 4, "group_size": 64}}"#,
        )
        .unwrap();
        let mut packed = std::collections::HashMap::from([
            (
                "proj.weight".to_owned(),
                Tensor::zeros((4, 8), DType::U32, &Device::Cpu).unwrap(),
            ),
            (
                "proj.scales".to_owned(),
                Tensor::zeros((4, 1), DType::BF16, &Device::Cpu).unwrap(),
            ),
            (
                "proj.biases".to_owned(),
                Tensor::zeros((4, 1), DType::BF16, &Device::Cpu).unwrap(),
            ),
        ]);
        candle_gen::candle_core::safetensors::save(&packed, component.join("model.safetensors"))
            .unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        assert!(transformer_numeric_tier_matches(&spec, 4));
        assert!(!transformer_numeric_tier_matches(&spec, 8));
        packed.insert(
            "orphan.weight".to_owned(),
            Tensor::zeros((4, 8), DType::U32, &Device::Cpu).unwrap(),
        );
        candle_gen::candle_core::safetensors::save(&packed, component.join("model.safetensors"))
            .unwrap();
        assert!(
            !transformer_numeric_tier_matches(&spec, 4),
            "every U32 packed weight must belong to a validated affine triple"
        );

        std::fs::write(component.join("config.json"), r#"{"dtype": "bfloat16"}"#).unwrap();
        assert!(
            !transformer_numeric_tier_matches(&spec, 4),
            "packed tensors with an absent tier declaration must fail closed"
        );
        let dense = std::collections::HashMap::from([(
            "proj.weight".to_owned(),
            Tensor::zeros((4, 64), DType::BF16, &Device::Cpu).unwrap(),
        )]);
        candle_gen::candle_core::safetensors::save(&dense, component.join("model.safetensors"))
            .unwrap();
        assert!(
            !transformer_numeric_tier_matches(&spec, 4),
            "rung 4 requires a packed transformer whose blocks are transfer-ready"
        );
    }

    /// SW-7285: a Candle-native GGML tier passes the same streamability / tier gates the MLX triple
    /// does — stored DiT blocks count as packed linears and stacked stored experts satisfy the
    /// encoder inventory — while a mismatched width, a both-forms projection or a stored block under
    /// a dense declaration is still refused. Header inspection only.
    #[test]
    fn stored_ggml_tiers_pass_the_stream_and_tier_gates() {
        let u8_zeros = |shape: &[usize]| Tensor::zeros(shape, DType::U8, &Device::Cpu).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_path_buf();
        let component = root.join("transformer");
        std::fs::create_dir_all(&component).unwrap();
        let ggml =
            |bits: i32| format!(r#"{{"quantization": {{"bits": {bits}, "storage": "ggml"}}}}"#);
        std::fs::write(component.join("config.json"), ggml(4)).unwrap();
        let mut stored = std::collections::HashMap::from([
            ("proj.weight".to_owned(), u8_zeros(&[4, 2, 20])),
            (
                "norm.weight".to_owned(),
                Tensor::zeros(64, DType::BF16, &Device::Cpu).unwrap(),
            ),
        ]);
        let save = |tensors: &std::collections::HashMap<String, Tensor>| {
            candle_gen::candle_core::safetensors::save(tensors, component.join("model.safetensors"))
                .unwrap()
        };
        save(&stored);
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        assert!(
            transformer_numeric_tier_matches(&spec, 4),
            "Q4_1 blocks back q4"
        );
        assert!(!transformer_numeric_tier_matches(&spec, 8), "but not q8");
        assert!(
            !component_is_provably_dense(&spec, "transformer"),
            "stored blocks are a packed marker"
        );
        std::fs::write(component.join("config.json"), ggml(8)).unwrap();
        stored.insert("proj.weight".to_owned(), u8_zeros(&[4, 2, 34]));
        save(&stored);
        assert!(
            transformer_numeric_tier_matches(&spec, 8),
            "Q8_0 blocks back q8"
        );
        stored.insert(
            "proj.scales".to_owned(),
            Tensor::zeros((4, 1), DType::BF16, &Device::Cpu).unwrap(),
        );
        save(&stored);
        assert!(
            !transformer_numeric_tier_matches(&spec, 8),
            "a projection stored both ways is refused"
        );
        stored.remove("proj.scales");
        save(&stored);
        std::fs::write(component.join("config.json"), r#"{"dtype": "bfloat16"}"#).unwrap();
        assert!(
            !transformer_numeric_tier_matches(&spec, 8),
            "stored blocks under an absent declaration fail closed"
        );

        // The encoder inventory: every layer's stacked stored experts at the declared width.
        let mut cfg = EncoderConfig::gpt_oss_20b();
        cfg.num_hidden_layers = 2;
        cfg.num_local_experts = 2;
        cfg.hidden_size = 64;
        cfg.intermediate_size = 64;
        for (bits, block) in [(4, 20usize), (8, 34)] {
            let mut experts = std::collections::HashMap::new();
            for layer in 0..cfg.num_hidden_layers {
                for (projection, out_dim, in_dim) in [
                    ("gate_up_proj", 2 * cfg.intermediate_size, cfg.hidden_size),
                    ("down_proj", cfg.hidden_size, cfg.intermediate_size),
                ] {
                    experts.insert(
                        format!("model.layers.{layer}.mlp.experts.{projection}.weight"),
                        u8_zeros(&[cfg.num_local_experts, out_dim, in_dim / 32, block]),
                    );
                }
            }
            let file = root.join(format!("experts-q{bits}.safetensors"));
            candle_gen::candle_core::safetensors::save(&experts, &file).unwrap();
            // SAFETY: immutable test fixture, alive for the duration of these assertions.
            let source = unsafe { MmapedSafetensors::multi(std::slice::from_ref(&file)).unwrap() };
            assert!(packed_encoder_inventory_is_exact(
                &source,
                &cfg,
                &uniform(bits),
                64
            ));
            let other = if bits == 4 { 8 } else { 4 };
            assert!(
                !packed_encoder_inventory_is_exact(&source, &cfg, &uniform(other), 64),
                "q{bits} blocks do not back a q{other} declaration"
            );
            let mut wrong = cfg.clone();
            wrong.num_local_experts = 3;
            assert!(!packed_encoder_inventory_is_exact(
                &source,
                &wrong,
                &uniform(bits),
                64
            ));
            if bits == 8 {
                // SW-7285 review: Q8_0 down_proj experts a q4 marker declares as a `--keep-q8`
                // override back the q4 tier; the same blocks undeclared or miscounted do not.
                let declared = |count: usize| {
                    candle_gen::quant::stored_ggml::StoredGgmlWidths::from_config(
                        &serde_json::json!({"quantization": {"bits": 4, "storage": "ggml",
                            "overrides": [{"pattern": r"\.experts\.", "bits": 8, "count": count}]}}),
                    )
                    .unwrap()
                    .unwrap()
                };
                let layers = 2 * cfg.num_hidden_layers;
                assert!(packed_encoder_inventory_is_exact(
                    &source,
                    &cfg,
                    &declared(layers),
                    64
                ));
                assert!(!packed_encoder_inventory_is_exact(
                    &source,
                    &cfg,
                    &declared(layers + 1),
                    64
                ));
                assert!(!packed_encoder_inventory_is_exact(
                    &source,
                    &cfg,
                    &uniform(4),
                    64
                ));
            }
        }
    }

    fn uniform(bits: usize) -> candle_gen::quant::stored_ggml::StoredGgmlWidths {
        candle_gen::quant::stored_ggml::StoredGgmlWidths::uniform(bits)
    }

    #[test]
    fn pre_cancelled_streamable_component_open_is_typed_and_does_no_io() {
        let pipeline = Pipeline::load(
            Path::new("/nonexistent/lens"),
            &Device::Cpu,
            Vec::new(),
            Some(Quant::Q4),
            None,
        );
        let cancel = gen_core::CancelFlag::new();
        cancel.cancel();
        assert!(matches!(
            pipeline.load_streamable_text_components(&cancel),
            Err(CandleError::Canceled)
        ));
    }

    #[cfg(feature = "cuda")]
    fn sc15800_quiesce(device: &Device, pool: candle_gen::cuda_mempool::MemPool) -> CResult<()> {
        device.synchronize()?;
        assert!(pool.trim(), "cuMemPoolTrimTo failed");
        assert!(pool.reset_high_water(), "CUDA pool high-water reset failed");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn sc15800_cpu_f32(tensors: &[Tensor]) -> CResult<Vec<Vec<f32>>> {
        tensors
            .iter()
            .map(|tensor| -> CResult<Vec<f32>> {
                Ok(tensor
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_device(&Device::Cpu)?
                    .to_vec1::<f32>()?)
            })
            .collect()
    }

    /// SC-15800's real-weight Candle calibration. This deliberately lives beside the private phase
    /// loaders so it measures the production Lens encoder, tokenizer, sidecar path, and shared
    /// `block_window::run_windowed` driver rather than a look-alike loop.
    ///
    /// Run one tier per process (the CUDA allocator's high-water is process-global):
    ///
    /// ```text
    /// SC15800_LENS_ROOT=<snapshot/q4> SC15800_LENS_QUANT=q4 \
    /// cargo test -p candle-gen-lens --features cuda --release \
    ///   rung4_real_weights_conditioning_window_sweep -- --ignored --nocapture --test-threads=1
    /// ```
    ///
    /// Repeat with the q8 snapshot / `q8`, and the dense snapshot / `dense`. Packed q4/q8 use the
    /// post-SC-16096 device-format sidecars; dense is measured as a control but is not eligible for a
    /// streamed production contract because its MXFP4-to-bf16 conversion would occur per window.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "real Lens weights + CUDA; set SC15800_LENS_ROOT"]
    fn rung4_real_weights_conditioning_window_sweep() -> CResult<()> {
        let Ok(root) = std::env::var("SC15800_LENS_ROOT") else {
            println!("[sc-15800] SKIP: SC15800_LENS_ROOT not set");
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/media/candle-gen/candle-gen-lens/src/lib.rs:3712 (rung4_real_weights_conditioning_window_sweep): Required selected model/reference/capture/device/matrix branch is absent, so a return/continue/implicit helper None leaves requested work incomplete even if other neural work already ran.");
            return Ok(());
        };
        let quant_tag = std::env::var("SC15800_LENS_QUANT").unwrap_or_else(|_| "q4".to_owned());
        let quant = match quant_tag.as_str() {
            "q4" => Some(Quant::Q4),
            "q8" => Some(Quant::Q8),
            "dense" => None,
            other => panic!("SC15800_LENS_QUANT must be q4, q8, or dense; got {other}"),
        };
        let device = Device::new_cuda(0)?;
        let pool = candle_gen::cuda_mempool::MemPool::device_default(0)
            .expect("CUDA device 0 default memory pool");
        let (_, total) = candle_gen::cuda_mempool::mem_info()
            .expect("cuMemGetInfo after creating a CUDA context");
        let gib = 1024.0 * 1024.0 * 1024.0;
        println!(
            "[sc-15800] Candle Lens {quant_tag}; host CUDA device 0 {:.2} GiB; root={root}",
            total as f64 / gib
        );

        let pipeline = Pipeline::load(Path::new(&root), &device, Vec::new(), quant, None);
        let prompts = [
            "a red fox",
            "a cinematic portrait of an astronaut botanist in a humid glasshouse, soft window light, detailed leaves, 85mm lens",
            "An intricate editorial photograph of a coastal research station at sunrise, with weathered timber, solar arrays, scientists carrying instrument cases, seabirds above the cliffs, sea mist catching warm light, layered foreground grasses, realistic materials, restrained colors, natural depth, and documentary composition. Preserve fine structural details, legible spatial relationships, and a calm atmospheric horizon.",
        ];

        // Resident references first, so no streamable embedding/norm allocation biases their floor.
        // References move to CPU before the resident encoder is released.
        let resident = pipeline.load_resident_text_components()?;
        assert!(!resident.encoder.is_streamable());
        let mut references = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            sc15800_quiesce(&device, pool)?;
            let (features, mask) = pipeline.encode_prompt(
                &resident,
                prompt,
                "",
                DEFAULT_DATE,
                false,
                None,
                &gen_core::CancelFlag::default(),
            )?;
            device.synchronize()?;
            let live = pool.used_high().expect("USED_MEM_HIGH") as f64 / gib;
            let reserved = pool.reserved_high().expect("RESERVED_MEM_HIGH") as f64 / gib;
            let tokens = mask.dim(1)?;
            println!(
                "[sc-15800] prompt_tokens={tokens:>3} resident: live={live:.3} GiB reserved={reserved:.3} GiB"
            );
            references.push((
                tokens,
                sc15800_cpu_f32(&features)?,
                mask.to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                reserved,
            ));
        }
        drop(resident);
        device.synchronize()?;
        assert!(pool.trim());

        // Component-open prepares/reuses content-addressed device-format sidecars once. No source
        // conversion occurs inside any measured window below.
        let streamed = pipeline.load_streamable_text_components(&gen_core::CancelFlag::new())?;
        assert!(streamed.encoder.is_streamable());
        // Dense is a measured control, not a publishable tier: it performs MXFP4-to-bf16 source
        // conversion while opening each window. Resident vs minimum/all-covering is sufficient to
        // show its bound and mutation; the production q4/q8 sidecar tiers receive the full curve.
        let windows: &[usize] = if quant_tag == "dense" {
            &[1, 24]
        } else {
            &[1, 2, 4, 8, 24]
        };
        for (prompt_index, prompt) in prompts.iter().enumerate() {
            let (tokens, ref_features, ref_mask, resident_reserved) = &references[prompt_index];
            let mut rows = Vec::new();
            for &window in windows {
                sc15800_quiesce(&device, pool)?;
                let (features, mask) = pipeline.encode_prompt(
                    &streamed,
                    prompt,
                    "",
                    DEFAULT_DATE,
                    false,
                    Some(window),
                    &gen_core::CancelFlag::default(),
                )?;
                device.synchronize()?;
                let live = pool.used_high().expect("USED_MEM_HIGH") as f64 / gib;
                let reserved = pool.reserved_high().expect("RESERVED_MEM_HIGH") as f64 / gib;
                let got = sc15800_cpu_f32(&features)?;
                let got_mask = mask
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert_eq!(got_mask, *ref_mask, "window {window} changed the mask");
                assert_eq!(
                    got, *ref_features,
                    "window {window} changed conditioning bytes for {tokens} tokens"
                );
                println!(
                    "[sc-15800] prompt_tokens={tokens:>3} window={window:>2}: live={live:.3} GiB reserved={reserved:.3} GiB"
                );
                rows.push((window, reserved));
            }
            let w1 = rows[0].1;
            let w24 = rows.last().expect("window 24 row").1;
            assert!(
                w24 > w1 * 1.5,
                "mutation/control failed for {tokens} tokens: all-covering window {w24:.3} GiB did not restore materially more peak than window 1 {w1:.3} GiB"
            );
            assert!(
                resident_reserved > &(w1 * 1.5),
                "window 1 did not materially reduce conditioning peak for {tokens} tokens: resident {resident_reserved:.3} GiB vs {w1:.3} GiB"
            );
        }
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED integration_tests::rung4_real_weights_conditioning_window_sweep");
        Ok(())
    }

    /// End-to-end companion to the conditioning sweep: the same packed Lens-Turbo request is run
    /// resident and Sequential+Deferred in one process after sidecar preparation. Pixel bytes must
    /// be identical, and the driver-reserved request peak reports whether staging changes the actual
    /// admission-gate envelope rather than merely the encoder sub-phase.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "real Lens weights + CUDA; set SC15800_LENS_ROOT"]
    fn rung4_real_weights_request_peak_and_pixels() -> CResult<()> {
        let Ok(root) = std::env::var("SC15800_LENS_ROOT") else {
            println!("[sc-15800] SKIP: SC15800_LENS_ROOT not set");
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/media/candle-gen/candle-gen-lens/src/lib.rs:3843 (rung4_real_weights_request_peak_and_pixels): Required selected model/reference/capture/device/matrix branch is absent, so a return/continue/implicit helper None leaves requested work incomplete even if other neural work already ran.");
            return Ok(());
        };
        let quant_tag = std::env::var("SC15800_LENS_QUANT").unwrap_or_else(|_| "q4".to_owned());
        let quant = match quant_tag.as_str() {
            "q4" => Some(Quant::Q4),
            "q8" => Some(Quant::Q8),
            "dense" => None,
            other => panic!("SC15800_LENS_QUANT must be q4, q8, or dense; got {other}"),
        };
        let device = Device::new_cuda(0)?;
        let pool = candle_gen::cuda_mempool::MemPool::device_default(0)
            .expect("CUDA device 0 default memory pool");
        let gib = 1024.0 * 1024.0 * 1024.0;

        // Keep artifact creation outside both request peaks. Dense has no sidecars, but opening its
        // streamable encoder would perform no layer conversion and remains a valid setup step.
        let pipeline = Pipeline::load(Path::new(&root), &device, Vec::new(), quant, None);
        let prepared = pipeline.load_streamable_text_components(&gen_core::CancelFlag::new())?;
        drop(prepared);
        device.synchronize()?;
        assert!(pool.trim());

        let req = GenerationRequest {
            prompt: "a red fox in soft window light".to_owned(),
            width: 512,
            height: 512,
            count: 1,
            seed: Some(15_800),
            steps: Some(1),
            guidance: Some(1.0),
            ..Default::default()
        };
        let run = |policy: OffloadPolicy,
                   load_shape: gen_core::LoadShape|
         -> CResult<(Image, f64, f64)> {
            let mut spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from(&root)))
                .with_offload_policy(policy)
                .with_load_shape(load_shape);
            if let Some(quant) = quant {
                spec = spec.with_quant(quant);
            }
            let generator = provider_registry()?.load(MODEL_ID_TURBO, &spec)?;
            sc15800_quiesce(&device, pool)?;
            let output = generator.generate(&req, &mut |_| {})?;
            device.synchronize()?;
            let live = pool.used_high().expect("USED_MEM_HIGH") as f64 / gib;
            let reserved = pool.reserved_high().expect("RESERVED_MEM_HIGH") as f64 / gib;
            let image = match output {
                GenerationOutput::Images(mut images) if images.len() == 1 => images.remove(0),
                GenerationOutput::Images(images) => {
                    return Err(CandleError::Msg(format!(
                        "expected one image, got {}",
                        images.len()
                    )))
                }
                // `ImagesRgba` is unreachable here — this harness never sets
                // `output_channels: Rgba`, and lens does not advertise `supports_alpha_output`,
                // so the shared floor would refuse it (sc-24111). Named rather than wildcarded so
                // a future output variant still breaks this match.
                GenerationOutput::ImagesRgba(_)
                | GenerationOutput::Video { .. }
                | GenerationOutput::Audio(_)
                | GenerationOutput::Interleaved { .. }
                | GenerationOutput::Vector(_)
                | GenerationOutput::Latents { .. } => {
                    return Err(CandleError::Msg("expected image output".to_owned()))
                }
            };
            drop(generator);
            device.synchronize()?;
            assert!(pool.trim());
            Ok((image, live, reserved))
        };

        let (resident, resident_live, resident_reserved) = run(
            OffloadPolicy::Resident,
            gen_core::LoadShape::EagerMaterialization,
        )?;
        let (staged, staged_live, staged_reserved) = run(
            OffloadPolicy::Sequential,
            gen_core::LoadShape::DeferredMaterialization,
        )?;
        assert_eq!(
            (staged.width, staged.height),
            (resident.width, resident.height)
        );
        assert_eq!(
            staged.pixels, resident.pixels,
            "Sequential+Deferred changed Lens-Turbo pixels"
        );
        println!(
            "[sc-15800] request {quant_tag} 512x512/1-step: resident live={resident_live:.3} GiB reserved={resident_reserved:.3} GiB; sequential-window1 live={staged_live:.3} GiB reserved={staged_reserved:.3} GiB; reserved change={:.1}%",
            100.0 * (staged_reserved / resident_reserved - 1.0)
        );
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED integration_tests::rung4_real_weights_request_peak_and_pixels");
        Ok(())
    }

    /// SC-15819 authoritative serial smoke: one production request per cumulative ladder rung on a
    /// single q4 Lens-Turbo artifact. This is implementation evidence only; catalog calibration and
    /// promotion remain owned by the entry-level stories.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "real Lens q4 weights + CUDA; set SC15819_LENS_ROOT"]
    fn sc15819_real_weights_five_rung_sequence() -> CResult<()> {
        let Ok(root) = std::env::var("SC15819_LENS_ROOT") else {
            println!("[sc-15819] SKIP: SC15819_LENS_ROOT not set");
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/media/candle-gen/candle-gen-lens/src/lib.rs:3946 (sc15819_real_weights_five_rung_sequence): Required selected model/reference/capture/device/matrix branch is absent, so a return/continue/implicit helper None leaves requested work incomplete even if other neural work already ran.");
            return Ok(());
        };
        let device = Device::new_cuda(0)?;
        let pool = candle_gen::cuda_mempool::MemPool::device_default(0)
            .expect("CUDA device 0 default memory pool");
        let gib = 1024.0 * 1024.0 * 1024.0;
        let optimized_spec = || {
            LoadSpec::new(WeightsSource::Dir(PathBuf::from(&root)))
                .with_quant(Quant::Q4)
                .with_offload_policy(OffloadPolicy::Sequential)
                .with_load_shape(gen_core::LoadShape::DeferredMaterialization)
        };
        let contract = build_lens_memory_strategy_contract(MODEL_ID_TURBO, &optimized_spec());
        assert!(contract.conformance_errors().is_empty());
        assert_eq!(
            contract
                .calibration
                .as_ref()
                .map(|value| value.fingerprint.as_str()),
            Some(MEMORY_CALIBRATION_FINGERPRINT)
        );

        // Prepare content-addressed sidecars outside every measured request.
        let prep = Pipeline::load(Path::new(&root), &device, Vec::new(), Some(Quant::Q4), None);
        drop(prep.load_streamable_text_components(&gen_core::CancelFlag::new())?);
        drop(prep.load_heavy_components(true, &gen_core::CancelFlag::new())?);
        sc15800_quiesce(&device, pool)?;

        let staged = gen_core::GenerationMemory {
            stage_residency: true,
            ..Default::default()
        };
        let decode = gen_core::GenerationMemory {
            tile_vae_decode: true,
            decode_tile_edge: Some(DECODE_TILE_EDGE),
            decode_overlap: Some(DECODE_OVERLAP),
            ..staged
        };
        let attention = gen_core::GenerationMemory {
            chunk_attention: true,
            attention_chunk_size: Some(ATTENTION_CHUNK_SIZE),
            ..decode
        };
        let transformer = gen_core::GenerationMemory {
            stream_transformer_blocks: true,
            transformer_window_size: Some(4),
            transformer_window_component: Some(gen_core::TransformerComponent::Dit),
            ..attention
        };
        let rows = [
            (
                "resident",
                OffloadPolicy::Resident,
                gen_core::LoadShape::EagerMaterialization,
                None,
            ),
            (
                "staged",
                OffloadPolicy::Sequential,
                gen_core::LoadShape::DeferredMaterialization,
                Some(staged),
            ),
            (
                "decode",
                OffloadPolicy::Sequential,
                gen_core::LoadShape::DeferredMaterialization,
                Some(decode),
            ),
            (
                "attention",
                OffloadPolicy::Sequential,
                gen_core::LoadShape::DeferredMaterialization,
                Some(attention),
            ),
            (
                "transformer",
                OffloadPolicy::Sequential,
                gen_core::LoadShape::DeferredMaterialization,
                Some(transformer),
            ),
        ];
        let mut images = Vec::new();
        for (label, policy, shape, memory) in rows {
            let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from(&root)))
                .with_quant(Quant::Q4)
                .with_offload_policy(policy)
                .with_load_shape(shape);
            let generator = provider_registry()?.load(MODEL_ID_TURBO, &spec)?;
            let req = GenerationRequest {
                prompt: "a red fox in soft window light".to_owned(),
                width: 1024,
                height: 1024,
                count: 1,
                seed: Some(15_819),
                steps: Some(1),
                guidance: Some(1.0),
                memory,
                ..Default::default()
            };
            sc15800_quiesce(&device, pool)?;
            let output = generator.generate(&req, &mut |_| {})?;
            device.synchronize()?;
            let live = pool.used_high().expect("USED_MEM_HIGH") as f64 / gib;
            let reserved = pool.reserved_high().expect("RESERVED_MEM_HIGH") as f64 / gib;
            let image = match output {
                GenerationOutput::Images(mut values) if values.len() == 1 => values.remove(0),
                _ => return Err(CandleError::Msg("expected one image".to_owned())),
            };
            let checksum = image.pixels.iter().fold(0_u64, |sum, value| {
                sum.wrapping_mul(16777619) ^ u64::from(*value)
            });
            println!(
                "[sc-15819] {label}: live={live:.3} GiB reserved={reserved:.3} GiB checksum={checksum:016x}"
            );
            assert_eq!((image.width, image.height), (1024, 1024));
            assert!(!image.pixels.is_empty());
            images.push((label, image));
            drop(generator);
            sc15800_quiesce(&device, pool)?;
        }
        assert_eq!(
            images[0].1.pixels, images[1].1.pixels,
            "staging changed pixels"
        );
        assert_eq!(
            images[2].1.pixels, images[3].1.pixels,
            "attention changed tiled pixels"
        );
        assert_eq!(
            images[3].1.pixels, images[4].1.pixels,
            "DiT windows changed pixels"
        );

        let generator = provider_registry()?.load(MODEL_ID_TURBO, &optimized_spec())?;
        let canceled = GenerationRequest {
            prompt: "cancel cleanup".to_owned(),
            width: 1024,
            height: 1024,
            count: 1,
            memory: Some(transformer),
            ..Default::default()
        };
        canceled.cancel.cancel();
        assert!(matches!(
            generator.generate(&canceled, &mut |_| {}),
            Err(gen_core::Error::Canceled)
        ));
        let invalid = GenerationRequest {
            prompt: "invalid prerequisite cleanup".to_owned(),
            memory: Some(gen_core::GenerationMemory {
                chunk_attention: true,
                attention_chunk_size: Some(ATTENTION_CHUNK_SIZE),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(generator.generate(&invalid, &mut |_| {}).is_err());
        drop(generator);
        sc15800_quiesce(&device, pool)?;
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED integration_tests::sc15819_real_weights_five_rung_sequence");
        Ok(())
    }

    #[test]
    fn descriptors_are_lens() {
        for (d, id, steps, g) in [
            (descriptor_turbo(), MODEL_ID_TURBO, 4u32, 1.0f32),
            (descriptor_base(), MODEL_ID_BASE, 20, 5.0),
        ] {
            assert_eq!(d.id, id);
            assert_eq!(d.family, "lens");
            assert_eq!(d.backend, "candle");
            assert_eq!(d.modality, Modality::Image);
            assert!(d.capabilities.supports_guidance);
            assert!(d.capabilities.supports_negative_prompt);
            assert!(!d.capabilities.supports_true_cfg);
            assert!(d.capabilities.conditioning.is_empty());
            assert!(!d.capabilities.mac_only);
            let def = if id == MODEL_ID_TURBO {
                TURBO_DEFAULTS
            } else {
                BASE_DEFAULTS
            };
            assert_eq!((def.steps, def.guidance), (steps, g));
        }
    }

    /// **The parsed packed `group_size` is threaded into a LOUD guard, not discarded** (sc-9474). A
    /// `transformer/` (or `text_encoder/`) `config.json` carrying `quantization: { bits, group_size }`
    /// parses to its on-disk group size; the guard passes for the MLX default 64 (every hosted
    /// `SceneWorks/lens-mlx` tier) and errors for a group-32 tier rather than silently repacking u32 codes
    /// to garbage through the group-64 shared loaders. A dense/absent config skips the guard.
    #[test]
    fn packed_group_size_guard_rejects_non_default() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        let sub_dir = root.join("transformer");
        std::fs::create_dir_all(&sub_dir).unwrap();
        let write_cfg = |json: &str| std::fs::write(sub_dir.join("config.json"), json).unwrap();
        let pipe = || Pipeline::load(&root, &Device::Cpu, Vec::new(), Some(Quant::Q4), None);

        // group-64 (the MLX default): the parsed group size survives and the guard passes.
        write_cfg(r#"{"quantization": {"bits": 4, "group_size": 64}}"#);
        assert_eq!(
            pipe().packed_group_size("transformer"),
            Some(candle_gen::quant::MLX_GROUP_SIZE as i32),
            "parsed group_size must be threaded, not discarded"
        );
        assert!(
            pipe().guard_packed_group_size("transformer").is_ok(),
            "group-64 (the default) must pass the guard"
        );

        // group-32 (boogu's group size): the guard fails LOUD instead of silently repacking to garbage.
        write_cfg(r#"{"quantization": {"bits": 4, "group_size": 32}}"#);
        assert_eq!(pipe().packed_group_size("transformer"), Some(32));
        assert!(
            pipe().guard_packed_group_size("transformer").is_err(),
            "a group-32 tier must be rejected LOUD, not silently repacked (sc-9474)"
        );

        // A dense config (no `quantization`) ⇒ None ⇒ the guard is skipped.
        write_cfg(r#"{"in_channels": 128}"#);
        assert!(pipe().packed_group_size("transformer").is_none());
        assert!(pipe().guard_packed_group_size("transformer").is_ok());

        // An absent config dir ⇒ None ⇒ skipped (a dense snapshot with no packed config still loads).
        assert!(pipe().packed_group_size("text_encoder").is_none());
        assert!(pipe().guard_packed_group_size("text_encoder").is_ok());
    }

    #[test]
    fn both_ids_resolve_in_registry() {
        // The family catalog resolves both ids. Loading is **lazy** (weights are read on first
        // `generate`), so construction succeeds even with a bogus directory.
        for id in [MODEL_ID_TURBO, MODEL_ID_BASE] {
            let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/lens".into()));
            assert!(
                crate::provider_registry().unwrap().load(id, &spec).is_ok(),
                "{id} should resolve + lazily construct in the registry"
            );
        }
    }

    #[test]
    fn text_window_requires_sequential_deferred_packed_load() {
        let tmp = tempfile::tempdir().unwrap();
        let base = || LoadSpec::new(WeightsSource::Dir("/nonexistent/lens".into()));
        assert!(!streams_text_encoder(&base()));
        assert!(!streams_text_encoder(
            &base()
                .with_quant(Quant::Q4)
                .with_load_shape(gen_core::LoadShape::DeferredMaterialization)
        ));
        assert!(!streams_text_encoder(
            &base()
                .with_quant(Quant::Q4)
                .with_offload_policy(OffloadPolicy::Sequential)
        ));
        assert!(!streams_text_encoder(
            &base()
                .with_offload_policy(OffloadPolicy::Sequential)
                .with_load_shape(gen_core::LoadShape::DeferredMaterialization)
        ));
        for quant in [Quant::Q4, Quant::Q8] {
            let (root, spec) = packed_memory_spec(&tmp, quant);
            assert!(
                !streams_text_encoder(&spec),
                "a config plus one pseudo-triple must not advertise a 24-layer transfer-only encoder"
            );
            let wrong_quant = if quant == Quant::Q4 {
                Quant::Q8
            } else {
                Quant::Q4
            };
            assert!(
                !streams_text_encoder(&spec.clone().with_quant(wrong_quant)),
                "the requested quant must match the on-disk packed tier"
            );
            let mut adapted = spec.clone();
            adapted.adapters.push(AdapterSpec::new(
                root.join("adapter.safetensors"),
                1.0,
                gen_core::AdapterKind::Lora,
            ));
            assert!(!streams_text_encoder(&adapted));
            std::fs::remove_dir_all(root).ok();
        }
    }

    #[test]
    fn memory_contract_is_load_exact_and_dit_scoped() {
        let tmp = tempfile::tempdir().unwrap();
        use gen_core::{LoadShape, MemoryStrategy, MemoryStrategySupport, TransformerComponent};

        let base = || LoadSpec::new(WeightsSource::Dir("/nonexistent/lens".into()));
        let (eligible_root, eligible) = packed_memory_spec(&tmp, Quant::Q4);
        let contract = build_lens_turbo_memory_strategy_contract_with_eligibility(&eligible, true);
        let _detected_contract = build_lens_memory_strategy_contract(MODEL_ID_BASE, &eligible);
        let base_contract = build_lens_memory_strategy_contract_with_eligibility(
            MODEL_ID_BASE,
            &eligible,
            true,
            production_calibration_identity(MODEL_ID_BASE, &eligible),
        );
        assert_eq!(base_contract.provider_id, MODEL_ID_BASE);
        assert!(base_contract.conformance_errors().is_empty());
        gen_core_testkit::check_memory_strategy_contract(&contract).unwrap();
        assert!(matches!(
            contract
                .capability(MemoryStrategy::StagedResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::Implemented
        ));
        let bounded = contract
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap();
        assert!(matches!(
            bounded.support,
            MemoryStrategySupport::Implemented
        ));
        assert_eq!(
            bounded.parameters.transformer_window_sizes,
            TRANSFORMER_WINDOW_SIZES
        );
        assert_eq!(
            bounded.parameters.transformer_window_components,
            [TransformerComponent::Dit]
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedDecode)
                .unwrap()
                .parameters
                .decode_tile_edges,
            DECODE_TILE_EDGES
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedAttention)
                .unwrap()
                .parameters
                .attention_chunk_sizes,
            [ATTENTION_CHUNK_SIZE]
        );
        assert!(contract.calibration.is_some());
        assert_eq!(
            contract.calibration.as_ref().unwrap().fingerprint,
            MEMORY_CALIBRATION_FINGERPRINT
        );
        // sc-22732: q4 and q8 are two different resident sets, so they are two different cells. The
        // pre-sc-22732 `assert_eq!` here was the identity collision itself, asserted as a property.
        let (q8_root, q8_spec) = packed_memory_spec(&tmp, Quant::Q8);
        let q8_contract =
            build_lens_turbo_memory_strategy_contract_with_eligibility(&q8_spec, true);
        assert_ne!(contract.calibration, q8_contract.calibration);
        assert_eq!(
            q8_contract.calibration.as_ref().unwrap().fingerprint,
            "lens-turbo-q8-candle-cuda-shared-ladder-v1"
        );
        let mut adapted = eligible.clone();
        adapted.adapters.push(AdapterSpec::new(
            eligible_root.join("adapter.safetensors"),
            1.0,
            gen_core::AdapterKind::Lora,
        ));
        assert!(
            build_lens_turbo_memory_strategy_contract(&adapted)
                .calibration
                .is_none(),
            "unaccounted auxiliary resident bytes must fail closed"
        );

        for ineligible in [
            base().with_quant(Quant::Q4),
            base()
                .with_quant(Quant::Q4)
                .with_offload_policy(OffloadPolicy::Sequential),
            base()
                .with_offload_policy(OffloadPolicy::Sequential)
                .with_load_shape(LoadShape::DeferredMaterialization),
        ] {
            let contract = build_lens_turbo_memory_strategy_contract(&ineligible);
            gen_core_testkit::check_memory_strategy_contract(&contract).unwrap();
            assert!(matches!(
                contract
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Missing
            ));
            // sc-22732: these three specs point at `/nonexistent/lens`, so no tier is provable and
            // no cell is nameable. Before sc-22732 they all published the measured q4 Lens-Turbo
            // string, which is the weights-free/unprovable leak this story closes.
            assert!(contract.calibration.is_none());
        }
        std::fs::remove_dir_all(eligible_root).ok();
        std::fs::remove_dir_all(q8_root).ok();
    }

    #[test]
    fn safety_check_rejects_stale_calibration_and_wrong_numeric_tier() {
        let tmp = tempfile::tempdir().unwrap();
        let (root, spec) = packed_memory_spec(&tmp, Quant::Q4);
        let contract = build_lens_turbo_memory_strategy_contract_with_eligibility(&spec, true);
        let calibration = contract.calibration.clone().unwrap();
        let generator = LensGenerator {
            descriptor: descriptor_turbo(),
            defaults: TURBO_DEFAULTS,
            pipeline: Pipeline::load(&root, &Device::Cpu, Vec::new(), Some(Quant::Q4), None),
            components: Mutex::new(None),
            lifecycle: Mutex::new(()),
            sequential: true,
            stream_text: true,
            stream_dit: true,
            loaded_precision: Precision::Bf16,
            loaded_quant: Some(Quant::Q4),
            memory_contract: Some(contract),
        };
        let mut context = gen_core::MemoryRunContext {
            reference_resources: None,
            low_res_start: None,
            optimization_authority: gen_core::MemoryOptimizationAuthority::Calibrated,
            selection: gen_core::MemorySelection {
                strategy: gen_core::MemoryStrategy::BoundedTransformerResidency,
                parameters: gen_core::MemoryStrategyParameters {
                    stage_residency: None,
                    decode_tile_edge: Some(DECODE_TILE_EDGE),
                    decode_overlap: Some(DECODE_OVERLAP),
                    attention_chunk_size: Some(ATTENTION_CHUNK_SIZE),
                    transformer_window_size: Some(1),
                    transformer_window_component: Some(gen_core::TransformerComponent::Dit),
                },
                tier: gen_core::MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: Some(Quant::Q4),
                    component_precision_floors: &[],
                },
            },
            calibration_abi: calibration.abi,
            calibration_fingerprint: calibration.fingerprint.clone(),
            load_shape: calibration.load_shape,
            mode: gen_core::MemoryMode::TextToImage,
            has_reference: false,
            use_pid: false,
            has_phases: false,
            geometry: gen_core::MemoryGeometry {
                width: 512,
                height: 512,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
            overlay: None,
            budget: gen_core::MemoryBudget {
                total_bytes: u64::MAX,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1,
            cache_state: gen_core::MemoryCacheState::Cold,
            evidence_revision: "test".to_owned(),
        };
        assert_eq!(
            generator.memory_strategy_safety_check(&context),
            gen_core::MemorySafetyDecision::Accept
        );
        context.calibration_fingerprint = "stale".to_owned();
        assert!(matches!(
            generator.memory_strategy_safety_check(&context),
            gen_core::MemorySafetyDecision::Reject { .. }
        ));
        context.calibration_fingerprint = calibration.fingerprint;
        context.selection.tier.quant = Some(Quant::Q8);
        assert!(matches!(
            generator.memory_strategy_safety_check(&context),
            gen_core::MemorySafetyDecision::Reject { .. }
        ));
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn selected_dit_window_reaches_the_request_scope() {
        let tmp = tempfile::tempdir().unwrap();
        use gen_core::MemoryRequestScope;

        let (root, spec) = packed_memory_spec(&tmp, Quant::Q4);
        let contract = build_lens_turbo_memory_strategy_contract_with_eligibility(&spec, true);
        let tier = gen_core::MemoryNumericTier {
            precision: gen_core::Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        };
        let select = |strategy, parameters| gen_core::MemorySelection {
            strategy,
            parameters,
            tier,
        };
        assert_eq!(
            lens_generation_memory(
                &contract,
                select(
                    gen_core::MemoryStrategy::Resident,
                    gen_core::MemoryStrategyParameters::default()
                )
            ),
            None
        );
        assert_eq!(
            lens_generation_memory(
                &contract,
                select(
                    gen_core::MemoryStrategy::StagedResidency,
                    gen_core::MemoryStrategyParameters::default()
                )
            ),
            Some(gen_core::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            })
        );
        let selection = select(
            gen_core::MemoryStrategy::BoundedTransformerResidency,
            gen_core::MemoryStrategyParameters {
                stage_residency: None,
                decode_tile_edge: Some(DECODE_TILE_EDGE),
                decode_overlap: Some(DECODE_OVERLAP),
                attention_chunk_size: Some(ATTENTION_CHUNK_SIZE),
                transformer_window_size: Some(4),
                transformer_window_component: Some(gen_core::TransformerComponent::Dit),
            },
        );
        let memory = lens_generation_memory(&contract, selection).unwrap();
        candle_gen::execution::policy("lens/lib/memory", format!("{memory:?}").into());
        assert!(memory.stage_residency);
        assert!(memory.stream_transformer_blocks);
        assert_eq!(memory.decode_tile_edge, Some(DECODE_TILE_EDGE));
        assert_eq!(memory.attention_chunk_size, Some(ATTENTION_CHUNK_SIZE));
        assert_eq!(memory.transformer_window_size, Some(4));
        assert_eq!(
            memory.transformer_window_component,
            Some(gen_core::TransformerComponent::Dit)
        );

        let mut request = GenerationRequest::default();
        let mut scope = LensMemoryScope {
            provider_id: MODEL_ID_TURBO,
            device: Device::Cpu,
            geometry: gen_core::MemoryGeometry {
                width: request.width,
                height: request.height,
                batch: request.count,
                frames: 1,
                reference_count: 0,
            },
            memory: Some(memory),
            transformer_window: Some(4),
            use_pid: false,
            finished: false,
        };
        scope.configure_request(&mut request).unwrap();
        assert_eq!(request.memory, Some(memory));
        scope.materialize_transformer_window(0, 4).unwrap();
        scope.materialize_transformer_window(44, 4).unwrap();
        assert!(scope.materialize_transformer_window(0, 2).is_err());
        assert!(scope.materialize_transformer_window(48, 1).is_err());
        scope.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn request_memory_overrides_load_defaults_without_cross_run_leakage() {
        let generator = LensGenerator {
            descriptor: descriptor_turbo(),
            defaults: TURBO_DEFAULTS,
            pipeline: Pipeline::load(
                Path::new("/nonexistent/lens"),
                &Device::Cpu,
                Vec::new(),
                Some(Quant::Q4),
                None,
            ),
            components: Mutex::new(None),
            lifecycle: Mutex::new(()),
            sequential: true,
            stream_text: true,
            stream_dit: true,
            loaded_precision: Precision::Bf16,
            loaded_quant: Some(Quant::Q4),
            memory_contract: None,
        };
        let resolved = |memory: Option<gen_core::GenerationMemory>| {
            generator
                .execution_mode(&GenerationRequest {
                    memory,
                    ..Default::default()
                })
                .unwrap()
        };
        assert_eq!(resolved(None), (true, true));
        assert_eq!(
            resolved(Some(gen_core::GenerationMemory::default())),
            (false, false)
        );
        assert_eq!(
            resolved(Some(gen_core::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            })),
            (true, true)
        );
        for memory in [
            gen_core::GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(DECODE_TILE_EDGE),
                decode_overlap: Some(DECODE_OVERLAP),
                ..Default::default()
            },
            gen_core::GenerationMemory {
                chunk_attention: true,
                attention_chunk_size: Some(ATTENTION_CHUNK_SIZE),
                ..Default::default()
            },
        ] {
            assert!(generator
                .execution_mode(&GenerationRequest {
                    memory: Some(memory),
                    ..Default::default()
                })
                .is_err());
        }
        assert_eq!(resolved(None), (true, true));
        assert!(
            !generator.cache_components_for_request(false),
            "a resident baseline on a Sequential-loaded generator must stay request-local"
        );
        assert!(candle_gen::lock_recover(&generator.components).is_none());

        let ineligible = LensGenerator {
            stream_text: false,
            stream_dit: false,
            ..generator
        };
        assert!(ineligible
            .execution_mode(&GenerationRequest {
                memory: Some(gen_core::GenerationMemory {
                    stage_residency: true,
                    stream_transformer_blocks: true,
                    transformer_window_size: Some(1),
                    transformer_window_component: Some(gen_core::TransformerComponent::Dit),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .is_err());
    }

    #[test]
    fn validate_rejects_bad_inputs() {
        let caps = descriptor_turbo().capabilities;
        let ok = GenerationRequest {
            prompt: "a fox".into(),
            width: 1024,
            height: 1024,
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID_TURBO, &caps, &ok).is_ok());
        let empty = GenerationRequest {
            prompt: "".into(),
            ..ok.clone()
        };
        assert!(validate_request(MODEL_ID_TURBO, &caps, &empty).is_err());
        let bad_dims = GenerationRequest {
            width: 1000,
            ..ok.clone()
        };
        assert!(validate_request(MODEL_ID_TURBO, &caps, &bad_dims).is_err());

        // sc-12612: `VAE_SCALE_FACTOR` is the pinned stride SceneWorks ties every advertised Lens
        // image bucket to. Pin the value and mutation-check that a size which is a multiple of 8 (a
        // lower divisor) but not VAE_SCALE_FACTOR (16) is still rejected with the stride error, and
        // an on-stride in-range size passes.
        assert_eq!(VAE_SCALE_FACTOR, 16);
        let off_stride = validate_request(
            MODEL_ID_TURBO,
            &caps,
            &GenerationRequest {
                width: 1000, // 125×8 — a multiple of 8 but not VAE_SCALE_FACTOR
                ..ok.clone()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            off_stride.contains("multiples of 16"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(validate_request(
            MODEL_ID_TURBO,
            &caps,
            &GenerationRequest {
                width: 1024, // 64×16 — on-stride
                ..ok.clone()
            }
        )
        .is_ok());
    }
}

#[cfg(test)]
mod fingerprint_pin_tests {
    use super::*;

    /// sc-27307: every production calibration fingerprint the Candle Lens routes publish, pinned
    /// byte for byte before the spelling moved into a `MemoryFingerprintTable`.
    #[test]
    fn production_calibration_fingerprints_are_pinned() {
        let cells = [
            (
                MODEL_ID_BASE,
                None,
                Some("lens-base-bf16-candle-cuda-shared-ladder-v1"),
            ),
            (
                MODEL_ID_BASE,
                Some(Quant::Q4),
                Some("lens-base-q4-candle-cuda-shared-ladder-v1"),
            ),
            (
                MODEL_ID_BASE,
                Some(Quant::Q8),
                Some("lens-base-q8-candle-cuda-shared-ladder-v1"),
            ),
            (MODEL_ID_BASE, Some(Quant::Nvfp4), None),
            (MODEL_ID_BASE, Some(Quant::Fp8Rowwise), None),
            (
                MODEL_ID_TURBO,
                None,
                Some("lens-turbo-bf16-candle-cuda-shared-ladder-v1"),
            ),
            (
                MODEL_ID_TURBO,
                Some(Quant::Q4),
                Some(MEMORY_CALIBRATION_FINGERPRINT),
            ),
            (
                MODEL_ID_TURBO,
                Some(Quant::Q8),
                Some("lens-turbo-q8-candle-cuda-shared-ladder-v1"),
            ),
            (MODEL_ID_TURBO, Some(Quant::Nvfp4), None),
            ("lens_unknown", None, None),
            ("lens_unknown", Some(Quant::Q4), None),
        ];
        for (provider_id, tier, expected) in cells {
            assert_eq!(
                production_calibration_fingerprint(provider_id, tier).as_deref(),
                expected,
                "{provider_id} {tier:?}"
            );
        }
    }

    #[test]
    fn sw6945_candle_lens_render_plan_and_low_res_start_conformance() {
        use candle_gen::gen_core::{GenerationRequest, LoadSpec, LowResStartSpec, WeightsSource};

        let registry = provider_registry().unwrap();
        let all_features = registry.all_route_feature_applicability();
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        for id in ["lens_turbo", "lens"] {
            assert!(all_features[id]["low_res_start"].applicable);
            let req = GenerationRequest {
                prompt: "a mountain lake".into(),
                width: 1024,
                height: 1024,
                steps: Some(4),
                seed: Some(91),
                features: candle_gen::gen_core::FeatureParams {
                    low_res_start: Some(LowResStartSpec::new(2, Some(0.5))),
                    ..Default::default()
                },
                ..Default::default()
            };
            let plan = registry
                .compile_render_plan(id, &spec, &req)
                .unwrap()
                .expect("lens render plan");
            assert_eq!(plan.denoise_spans(), vec![0..2, 2..4]);
            assert_eq!(plan.phase_output_size(0), (512, 512));
            assert_eq!(plan.phase_output_size(1), (1024, 1024));
        }
    }
}
