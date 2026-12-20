//! LTX-2.x model configuration.
//!
//! Two sources, one set of structs:
//!
//! * **Hardcoded LTX-2.3 constants** (`*::ltx_2_3()`) for the shipped dense BF16 checkpoint. The
//!   original `Lightricks/LTX-2.3` repo ships no `embedded_config.json`; the same values live in the
//!   safetensors `__metadata__["config"]` blob and are fixed for that model family.
//! * **Per-component configs read from a split bundle** (`*::from_bundle`, sc-18757). LTX-2.5 ships
//!   one file per component, each carrying only its own config section, so every struct below reads
//!   **its own** component's section from **its own** file. Nothing is defaulted across components:
//!   a video-VAE file with no `config.vae` is an error, never a 2.3-shaped fallback.
//!
//! The 2.3 constants remain the *fallback within a section* (a key the section omits keeps its 2.3
//! value, exactly as the MLX sibling's `embedded_config.json` readers do); they are never a fallback
//! for a whole missing section.
//!
//! Legacy note — LTX-2.3 (distilled 22B): hardcoded constants for the shipped dense BF16
//! checkpoint (`ltx-2.3-22b-distilled.safetensors`). The mlx provider reads `embedded_config.json`
//! to support the quantized split checkpoints; we load the single dense file and pin the LTX-2.3
//! values directly (they are fixed for this model family).
//!
//! This is **video+audio**: the video-stack DiT, the Gemma-3-12B text encoder, the video connector,
//! and the video VAE decoder, plus the synchronized-audio stack (audio text head + connector, the
//! dual-modal AV DiT, the audio VAE decoder, and the vocoder — sc-5495) are all consumed. The 2-stage
//! learned latent upsampler and its second distilled refinement pass are consumed by the provider.
//! I2V/keyframes/IC-LoRA clips and inference LoRA/PEFT-LoKr are wired by the package pipeline.

use candle_gen::gen_core::{self, Error as GenError};
use gen_core_ltx::ltx_checkpoint::{
    caption_feature_version, CaptionFeatureVersion, LtxBundle, LtxComponent,
};
use serde_json::Value;

/// Registry id (the distilled 22B text-to-video model).
pub const MODEL_ID: &str = "ltx_2_3_distilled";
/// Registry id for LoRA training.
///
/// Training targets the base LTX-2.3 family recipe, while generation remains the separately pinned
/// distilled engine [`MODEL_ID`]. Keep these ids distinct so callers can select the trainer without
/// changing the generator route.
pub const TRAINER_ID: &str = "ltx_2_3";

/// The `model_version` this engine's checkpoints declare, used to resolve generation params
/// (sc-18759 — see [`crate::params`]). This crate loads only `ltx_2_3` checkpoints today (the
/// `ltx_2_5_distilled` engine descriptor is sc-18778), so the literal is correct as written, not a
/// placeholder: once split-checkpoint loading (sc-18757) threads a loaded checkpoint's declared
/// `model_version` onto [`LtxGenerator`](crate::LtxGenerator), swap this constant for that field.
pub const CHECKPOINT_MODEL_VERSION: &str = "2.3.0";

// --- VAE compression factors + sampling defaults (mlx-gen-ltx positions.rs) ----------------------
/// Temporal VAE compression: pixel frames → latent frames is `(F-1)/8 + 1`.
pub const TEMPORAL_SCALE: usize = 8;
/// Spatial VAE compression (per axis): pixel H/W → latent H/W is `/32`.
pub const SPATIAL_SCALE: usize = 32;
/// Latent voxel channels (the DiT in/out + VAE latent channels).
pub const LATENT_CHANNELS: usize = 128;

/// Default output framerate.
pub const DEFAULT_FPS: u32 = 24;
/// Default pixel frame count — `% TEMPORAL_SCALE == 1` (49 → 7 latent frames). Kept modest for the
/// first-slice verification render; the request may override.
pub const DEFAULT_FRAMES: u32 = 49;
/// Default pixel width/height (multiples of `SPATIAL_SCALE`).
pub const DEFAULT_WIDTH: u32 = 704;
pub const DEFAULT_HEIGHT: u32 = 512;

/// Gemma prompt token budget (left-padded). The connector replaces the left-pad slots with its
/// learnable registers, so this caps the real-token context fed to the DiT cross-attention.
pub const TEXT_MAX_LENGTH: usize = 256;

/// Upper bound on a render's video **latent token count** (`t_lat · h_lat · w_lat`). This is the
/// AvDiT denoise-loop sequence length and the real memory driver — the video self-attn scores
/// `[b, h, s, s]` working set plus the per-token q/k/v activations across the 48 video-DiT layers.
/// `validate` bounded only `frames % TEMPORAL_SCALE == 1` with no upper limit, so a `frames: 2001`
/// request at 1280² (≈400k latent tokens) passed every guard except the VAE's and OOM'd mid-denoise
/// in the 22B loop instead of failing catchably up front (F-131, sc-11234). Sized against the target
/// GPU envelope: at 131072 tokens the per-layer f32 q/k/v working set is ≈6.4 GB — comfortably
/// generous for real clips (704×480 → ~400 latent frames; 1280² → ~80 latent frames ≈ 640 pixel
/// frames) while rejecting pathological requests. Overridable per-GPU via [`max_latent_tokens`].
pub const MAX_LATENT_TOKENS: usize = 131_072;

/// Resolve the latent-token cap: the `LTX_MAX_LATENT_TOKENS` env override (a positive integer) when
/// set, else [`MAX_LATENT_TOKENS`]. Mirrors the seedvr2 `SEEDVR2_BUDGET_GIB` per-GPU tuning knob so
/// a larger-VRAM worker can lift the ceiling without a recompile.
pub fn max_latent_tokens() -> usize {
    if let Ok(raw) = std::env::var("LTX_MAX_LATENT_TOKENS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n > 0 {
                candle_gen::gen_core::report_env_override("LTX_MAX_LATENT_TOKENS", n);
                return n;
            }
        }
    }
    MAX_LATENT_TOKENS
}

/// Half-resolution stage-one rectified-flow schedule (`DEFAULT_STAGE_1_SIGMAS`, 8 denoise steps:
/// σ goes 1.0 → 0.0). Its denoised latent is VAE-denormalized, transformed by the learned 2×
/// upsampler, re-normalized and freshly re-noised for [`STAGE2_SIGMAS`] at full resolution. The
/// distilled model bakes guidance in → **no CFG**.
pub const STAGE1_SIGMAS: [f32; 9] = gen_core_ltx::LTX_STAGE1_SIGMAS;

/// The learned-upsampled full-resolution refinement schedule.  It is intentionally
/// separate from `NATIVE_STEPS`: the public distilled stage-one contract remains
/// eight steps while an Eros render executes 8 + 3 learned refinement steps.
pub const STAGE2_SIGMAS: [f32; 4] = gen_core_ltx::LTX_STAGE2_SIGMAS;

/// DFR temporal-round sigmas (`dfr_pipeline`'s `DISTILLED_SIGMAS[4:]`, 4 denoise steps).
/// `TEMPORAL_SIGMAS[0]` doubles as the tile-entry re-noise scale (sc-18789).
pub const TEMPORAL_SIGMAS: [f32; 5] = gen_core_ltx::LTX_TEMPORAL_SIGMAS;

/// The number of denoise steps the distilled [`STAGE1_SIGMAS`] schedule performs (`len − 1`). This is
/// the ONLY step count the distilled model supports — the σ waypoints are baked into training, so an
/// arbitrary `req.steps` cannot be honored by resampling without going out-of-distribution. `render`
/// runs this many steps unconditionally; [`crate::descriptor`]'s `validate` rejects any other explicit
/// `req.steps` rather than silently ignoring it (sc-9027 / F-043).
pub const NATIVE_STEPS: u32 = STAGE1_SIGMAS.len() as u32 - 1;

#[cfg(test)]
mod stage_tests {
    use super::*;

    #[test]
    fn stage_two_is_exactly_three_refinement_steps() {
        assert_eq!(STAGE2_SIGMAS, [0.909375, 0.725, 0.421875, 0.0]);
        assert_eq!(STAGE2_SIGMAS.len() - 1, 3);
        assert_eq!(NATIVE_STEPS, 8);
    }
}

/// The LTX-2.3 video DiT (`AVTransformer3DModel`, video stack) dimensions.
#[derive(Clone, Debug)]
pub struct TransformerConfig {
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f64,
    pub rope_theta: f64,
    pub rope_max_pos: [i32; 3],
    pub timestep_scale_multiplier: f64,
    /// sc-18758 — the measured LTX-2.3→2.5 delta's video-stream half: `true` for 2.3 (both FFN
    /// Linears carry a bias, the reference default when `ff_bias` is absent from the config), `false`
    /// for 2.5 (the checkpoint carries no `ff.proj_{in,out}.bias`).
    pub ff_bias: bool,
    /// sc-18758 — whether the video stream carries a learned `(1, inner_dim)` absolute-position
    /// marker added to single-pixel generated-keyframe tokens (the DFR keyframe-slot path). `false`
    /// for 2.3 (no such tensor); `true` for 2.5.
    pub use_keyframes_abs_pos_embedding: bool,
}

impl TransformerConfig {
    pub fn ltx_2_3() -> Self {
        Self {
            num_layers: 48,
            num_heads: 32,
            head_dim: 128,
            norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_max_pos: [20, 2048, 2048],
            timestep_scale_multiplier: 1000.0,
            ff_bias: true,
            use_keyframes_abs_pos_embedding: false,
        }
    }

    /// The LTX-2.5 video DiT: identical dims to 2.3 (per the epic orientation, the *entire* measured
    /// config delta is `ff_bias`/`use_keyframes_abs_pos_embedding`) with `ff_bias:false` and
    /// `use_keyframes_abs_pos_embedding:true`.
    pub fn ltx_2_5() -> Self {
        Self {
            ff_bias: false,
            use_keyframes_abs_pos_embedding: true,
            ..Self::ltx_2_3()
        }
    }

    /// Inner dim `heads × head_dim` = 4096.
    pub fn inner_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// Read the video-stack dims from a `config.transformer` object (sc-18757). Keys the section
    /// omits keep their [`ltx_2_3`](Self::ltx_2_3) value; the section itself is never defaulted.
    pub fn from_transformer_config(t: &Value) -> Self {
        let mut cfg = Self::ltx_2_3();
        cfg.num_layers = get_usize(t, "num_layers", cfg.num_layers);
        cfg.num_heads = get_usize(t, "num_attention_heads", cfg.num_heads);
        cfg.head_dim = get_usize(t, "attention_head_dim", cfg.head_dim);
        cfg.norm_eps = get_f64(t, "norm_eps", cfg.norm_eps);
        cfg.rope_theta = get_f64(t, "positional_embedding_theta", cfg.rope_theta);
        cfg.rope_max_pos = get_i32_3(t, "positional_embedding_max_pos", cfg.rope_max_pos);
        cfg.timestep_scale_multiplier = get_f64(
            t,
            "timestep_scale_multiplier",
            cfg.timestep_scale_multiplier,
        );
        // sc-18758's two video-stream flags, parsed from the SECTION rather than inherited from the
        // 2.3 constants — this is the whole point of a config-driven reader, and the real 2.5 header
        // stamps `ff_bias:false` / `use_keyframes_abs_pos_embedding:true`. The defaults are the
        // reference's own absent-key fallbacks (`True` / `False`), written as literals so they stay
        // anchored to the reference rather than to whichever constant `ltx_2_3()` happens to carry.
        // Mirrors mlx-gen-ltx's reader exactly.
        cfg.ff_bias = get_bool(t, "ff_bias", true);
        cfg.use_keyframes_abs_pos_embedding = get_bool(t, "use_keyframes_abs_pos_embedding", false);
        cfg
    }
}

/// The dual-modal `AVTransformer3DModel` dims (sc-5495): the video stack ([`TransformerConfig`]) plus
/// the audio stack + the cross-modal RoPE geometry. The audio stack mirrors the video block at the
/// audio inner dim (heads 32 × head_dim 64 = 2048); the cross-modal attns + their 1-D time RoPE run
/// at `cross_inner` (2048). Fixed for the shipped LTX-2.3 checkpoint.
#[derive(Clone, Debug)]
pub struct AvConfig {
    pub video: TransformerConfig,
    pub audio_heads: usize,
    pub audio_head_dim: usize,
    /// 1-D audio-self RoPE max position (`audio_positional_embedding_max_pos = [20]`).
    pub audio_max_pos: i32,
    /// Cross-modal RoPE inner dim (`audio_cross_attention_dim`, 2048).
    pub cross_inner: usize,
    /// Cross-modal (time-axis) RoPE max position (`cross_pe_max_pos`, 20).
    pub cross_max_pos: i32,
    /// Which caption feature extractor the checkpoint's config selects — resolved from the
    /// transformer section's four `caption_proj*` keys by
    /// [`caption_feature_version`], never from a per-model constant.
    /// [`ltx_2_3`](Self::ltx_2_3) carries the value the shipped LTX-2.3 config **resolves to**
    /// (V2, through the measured legacy carve-out), so the constant and the config agree by
    /// construction rather than by assertion.
    pub caption_feature_version: CaptionFeatureVersion,
    /// sc-18758 — `audio_ff_bias`, the audio-stream analog of `video.ff_bias`.
    pub audio_ff_bias: bool,
}

impl AvConfig {
    pub fn ltx_2_3() -> Self {
        Self {
            video: TransformerConfig::ltx_2_3(),
            audio_heads: 32,
            audio_head_dim: 64,
            audio_max_pos: 20,
            cross_inner: 2048,
            cross_max_pos: 20,
            // Measured off the shipped `SceneWorks/ltx-2.3-mlx` `embedded_config.json`: it declares
            // only `caption_projection_{first,second}_linear: false` plus
            // `text_encoder_norm_type: "per_token_rms"`, which the carve-out resolves to V2.
            caption_feature_version: CaptionFeatureVersion::V2,
            audio_ff_bias: true,
        }
    }

    /// The LTX-2.5 dual-modal config: [`TransformerConfig::ltx_2_5`]'s video half; `audio_ff_bias`
    /// stays `true` — verified against the real shipped header (both the distilled and dev
    /// `transformer.safetensors`), the 2.5 metadata carries **no** `audio_ff_bias` key at all (only
    /// `ff_bias:false`), so it takes the reference's absent-key default (`True`) same as 2.3, and all
    /// 96 `transformer_blocks.*.audio_ff.net.{0.proj,2}.bias` tensors are present and required. Only
    /// the **video** FFN drops its bias.
    pub fn ltx_2_5() -> Self {
        Self {
            video: TransformerConfig::ltx_2_5(),
            ..Self::ltx_2_3()
        }
    }

    /// Audio inner dim `heads × head_dim` = 2048.
    pub fn audio_inner(&self) -> usize {
        self.audio_heads * self.audio_head_dim
    }

    /// Read the full dual-modal dims from a `config.transformer` object (sc-18757).
    ///
    /// `cross_max_pos` mirrors `LTXModel.__init__`'s `cross_pe_max_pos = max(video_max_pos[0],
    /// audio_max_pos)` rather than being read directly — it is derived, not declared.
    ///
    /// Fallible because the caption feature-extractor selection is config-driven and an
    /// undetectable `caption_proj*` shape is a load error, not a default.
    pub fn from_transformer_config(t: &Value) -> gen_core::Result<Self> {
        let mut cfg = Self::ltx_2_3();
        cfg.video = TransformerConfig::from_transformer_config(t);
        cfg.audio_heads = get_usize(t, "audio_num_attention_heads", cfg.audio_heads);
        cfg.audio_head_dim = get_usize(t, "audio_attention_head_dim", cfg.audio_head_dim);
        cfg.cross_inner = get_usize(t, "audio_cross_attention_dim", cfg.cross_inner);
        cfg.audio_max_pos =
            get_i32_array_first(t, "audio_positional_embedding_max_pos", cfg.audio_max_pos);
        cfg.cross_max_pos = cfg.video.rope_max_pos[0].max(cfg.audio_max_pos);
        // The audio-stream FFN bias flag. Defaults `true` (the reference's absent-key fallback):
        // measured against the real 2.5 headers, they carry NO `audio_ff_bias` key at all, so it is
        // NOT part of the 2.3→2.5 delta and must not be flipped alongside `ff_bias`.
        cfg.audio_ff_bias = get_bool(t, "audio_ff_bias", true);
        cfg.caption_feature_version = caption_feature_version(t)?;
        Ok(cfg)
    }

    /// Read the dual-modal dims from a split bundle's **transformer** component (sc-18757).
    pub fn from_bundle(bundle: &LtxBundle) -> gen_core::Result<Self> {
        let transformer = bundle.require(LtxComponent::Transformer)?;
        Self::from_transformer_config(transformer.config()?)
    }
}

/// The 8-layer learnable-register text connector (video stream).
#[derive(Clone, Debug)]
pub struct ConnectorConfig {
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub num_registers: usize,
    pub max_pos: i32,
    pub norm_eps: f64,
    pub rope_theta: f64,
    /// sc-18758 — `connector_ff_bias` (reference `Embeddings1DConnectorConfigurator`/
    /// `AudioEmbeddings1DConnectorConfigurator`). Independent of the DiT's own `ff_bias`; neither the
    /// 2.3 nor the shipped 2.5 checkpoint sets it, so it is `true` on both in practice today — parsed
    /// for fidelity to the reference config surface, not because it is part of the measured delta.
    pub ff_bias: bool,
}

impl ConnectorConfig {
    pub fn ltx_2_3() -> Self {
        Self {
            num_layers: 8,
            num_heads: 32,
            head_dim: 128,
            num_registers: 128,
            max_pos: 4096,
            norm_eps: 1e-6,
            rope_theta: 10000.0,
            ff_bias: true,
        }
    }
    pub fn inner_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// The audio text connector (`audio_embeddings_connector`): 8 layers, heads 32 × head_dim 64 =
    /// 2048, 128 registers, max_pos 4096. Same structure as the video connector at the audio dim.
    pub fn ltx_2_3_audio() -> Self {
        Self {
            num_layers: 8,
            num_heads: 32,
            head_dim: 64,
            num_registers: 128,
            max_pos: 4096,
            norm_eps: 1e-6,
            rope_theta: 10000.0,
            ff_bias: true,
        }
    }

    /// Read the **video** connector dims from a `config.transformer` object (sc-18757). Both
    /// connectors are declared on the transformer's own section — they are part of the DiT's config,
    /// not a component of their own.
    pub fn from_transformer_config(t: &Value) -> Self {
        let mut cfg = Self::ltx_2_3();
        cfg.num_layers = get_usize(t, "connector_num_layers", cfg.num_layers);
        cfg.num_heads = get_usize(t, "connector_num_attention_heads", cfg.num_heads);
        cfg.head_dim = get_usize(t, "connector_attention_head_dim", cfg.head_dim);
        cfg.num_registers = get_usize(t, "connector_num_learnable_registers", cfg.num_registers);
        cfg.max_pos = get_i32_array_first(t, "connector_positional_embedding_max_pos", cfg.max_pos);
        cfg.norm_eps = get_f64(t, "norm_eps", cfg.norm_eps);
        cfg.rope_theta = get_f64(t, "positional_embedding_theta", cfg.rope_theta);
        // The connector's OWN FFN bias flag, independent of the DiT's `ff_bias`. Neither the 2.3 nor
        // the shipped 2.5 checkpoint sets it, so it takes the reference's absent-key default
        // (`True`) — but it is read rather than assumed, so a checkpoint that does set it is honored.
        cfg.ff_bias = get_bool(t, "connector_ff_bias", true);
        cfg
    }

    /// Read the **audio** connector dims from a `config.transformer` object (sc-18757). Layer count,
    /// register count and RoPE geometry are shared with the video connector; only the head geometry
    /// has its own `audio_connector_*` keys.
    pub fn audio_from_transformer_config(t: &Value) -> Self {
        let mut cfg = Self::from_transformer_config(t);
        let audio = Self::ltx_2_3_audio();
        cfg.num_heads = get_usize(t, "audio_connector_num_attention_heads", audio.num_heads);
        cfg.head_dim = get_usize(t, "audio_connector_attention_head_dim", audio.head_dim);
        cfg
    }

    /// Read the video connector dims from a split bundle's transformer component (sc-18757).
    pub fn from_bundle(bundle: &LtxBundle) -> gen_core::Result<Self> {
        let transformer = bundle.require(LtxComponent::Transformer)?;
        Ok(Self::from_transformer_config(transformer.config()?))
    }

    /// Read the audio connector dims from a split bundle's transformer component (sc-18757).
    pub fn audio_from_bundle(bundle: &LtxBundle) -> gen_core::Result<Self> {
        let transformer = bundle.require(LtxComponent::Transformer)?;
        Ok(Self::audio_from_transformer_config(transformer.config()?))
    }
}

/// Gemma-3-12B (used as a text encoder — all hidden states extracted).
#[derive(Clone, Debug)]
pub struct GemmaConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_eps: f64,
    /// Global-attention RoPE base (layers where `(i+1) % sliding_window_pattern == 0`).
    pub rope_theta_global: f64,
    /// Local (sliding-window) RoPE base.
    pub rope_theta_local: f64,
    /// Every Nth layer is global attention (1-indexed): `(i+1) % pattern == 0`.
    pub sliding_window_pattern: usize,
    /// Attention scale denominator (query_pre_attn_scalar = head_dim for 12B → scale 256^-0.5).
    pub query_pre_attn_scalar: f64,
    /// Token-embedding vocabulary size (`[vocab, hidden]` table) — Gemma-3's 262144. Only used to size
    /// the packed-detecting `embed_tokens` loader's shape hint (sc-9417).
    pub vocab_size: usize,
}

impl GemmaConfig {
    pub fn gemma_3_12b() -> Self {
        Self {
            num_layers: 48,
            hidden_size: 3840,
            num_heads: 16,
            num_kv_heads: 8,
            head_dim: 256,
            intermediate_size: 15360,
            rms_eps: 1e-6,
            rope_theta_global: 1_000_000.0,
            rope_theta_local: 10_000.0,
            sliding_window_pattern: 6,
            query_pre_attn_scalar: 256.0,
            vocab_size: 262_144,
        }
    }
    pub fn is_global_layer(&self, i: usize) -> bool {
        (i + 1).is_multiple_of(self.sliding_window_pattern)
    }
}

// =================================================================================================
// Synchronized audio (sc-5495) — the LTX-2.3 audio VAE decoder + HiFi-GAN/BigVGAN vocoder + the
// audio-stream dimensions of the dual-modal `AVTransformer3DModel`. These mirror `mlx-gen-ltx`
// (`config.rs` / `positions.rs`), but the values are **hardcoded** to the shipped LTX-2.3 dense
// checkpoint rather than parsed from `embedded_config.json` (the original `Lightricks/LTX-2.3` repo
// ships no such file; the same values live in the safetensors `__metadata__["config"]` blob and are
// fixed for this model family). Channel counts still ride on the weight shapes at load time.
// =================================================================================================

// --- Audio latent geometry (mlx-gen-ltx positions.rs `AUDIO_*`) ----------------------------------
/// Audio VAE internal sample rate (`AUDIO_LATENT_SAMPLE_RATE`).
pub const AUDIO_LATENT_SAMPLE_RATE: i64 = 16000;
/// Mel hop length (`AUDIO_HOP_LENGTH`).
pub const AUDIO_HOP_LENGTH: i64 = 160;
/// Latent temporal downsample factor (`AUDIO_LATENT_DOWNSAMPLE_FACTOR`).
pub const AUDIO_LATENT_DOWNSAMPLE_FACTOR: i64 = 4;
/// Audio latent channels before patchifying (`AUDIO_LATENT_CHANNELS`).
pub const AUDIO_LATENT_CHANNELS: i64 = 8;
/// Audio latent mel bins (`AUDIO_MEL_BINS`) — the latent is `(1, 8, T, 16)`.
pub const AUDIO_MEL_BINS: i64 = 16;
/// `AUDIO_LATENT_SAMPLE_RATE / AUDIO_HOP_LENGTH / AUDIO_LATENT_DOWNSAMPLE_FACTOR` = 25.
pub const AUDIO_LATENTS_PER_SECOND: f64 = 25.0;

/// Python `round()` (round-half-to-even) — matches `compute_audio_frames`'s `round(...)`.
fn py_round(x: f64) -> i64 {
    // Request validation rejects zero fps before the render path derives duration. Keep this helper
    // fail-closed for direct/internal callers too: casting an infinite or NaN duration to an integer
    // would otherwise produce a platform-dependent saturated frame count.
    if !x.is_finite() {
        return 0;
    }
    let f = x.floor();
    let diff = x - f;
    if diff < 0.5 {
        f as i64
    } else if diff > 0.5 {
        f as i64 + 1
    } else {
        let fi = f as i64;
        if fi % 2 == 0 {
            fi
        } else {
            fi + 1
        }
    }
}

/// Audio latent-frame count for a video duration — port of `compute_audio_frames`
/// (`round(num_video_frames / fps · AUDIO_LATENTS_PER_SECOND)`). Computed in f64 (Python floats).
pub fn compute_audio_frames(num_video_frames: usize, fps: f64) -> usize {
    let duration = num_video_frames as f64 / fps;
    py_round(duration * AUDIO_LATENTS_PER_SECOND).max(0) as usize
}

// --- Audio VAE decoder (`audio_vae.model.params.ddconfig`) ----------------------------------------
/// The LTX-2.3 audio VAE decoder structure (2-D conv autoencoder, causal-on-time, PixelNorm). Fixed
/// for the shipped checkpoint; channels are inferred from the weights at load (see `audio_vae.rs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioVaeConfig {
    pub ch: i32,
    pub out_ch: i32,
    pub ch_mult: Vec<i32>,
    pub num_res_blocks: i32,
    pub z_channels: i32,
    pub mel_bins: i32,
    /// `mid_block_add_attention` — `false` for the shipped 2.3 (no `mid.attn_1` weights).
    pub mid_block_add_attention: bool,
}

impl AudioVaeConfig {
    /// The shipped LTX-2.3 audio-VAE structure.
    pub fn ltx_2_3() -> Self {
        Self {
            ch: 128,
            out_ch: 2,
            ch_mult: vec![1, 2, 4],
            num_res_blocks: 2,
            z_channels: 8,
            mel_bins: 64,
            mid_block_add_attention: false,
        }
    }

    /// Number of resolution levels (`len(ch_mult)`); the decoder upsamples on levels `1..num`.
    pub fn num_resolutions(&self) -> usize {
        self.ch_mult.len()
    }

    /// Read the decoder structure from an `audio_vae.model.params.ddconfig` object (sc-18757).
    pub fn from_ddconfig(dd: &Value) -> Self {
        let mut cfg = Self::ltx_2_3();
        cfg.ch = get_i32(dd, "ch", cfg.ch);
        cfg.out_ch = get_i32(dd, "out_ch", cfg.out_ch);
        if let Some(mult) = get_i32_vec(dd, "ch_mult") {
            cfg.ch_mult = mult;
        }
        cfg.num_res_blocks = get_i32(dd, "num_res_blocks", cfg.num_res_blocks);
        cfg.z_channels = get_i32(dd, "z_channels", cfg.z_channels);
        cfg.mel_bins = get_i32(dd, "mel_bins", cfg.mel_bins);
        cfg.mid_block_add_attention =
            get_bool(dd, "mid_block_add_attention", cfg.mid_block_add_attention);
        cfg
    }

    /// Read the decoder structure from a split bundle's **audio VAE** component (sc-18757).
    ///
    /// The `ddconfig` sits at `audio_vae.model.params.ddconfig`; a file that flattens it onto the
    /// `audio_vae` block itself is accepted too, since both spellings appear across LTX-2.x extracts
    /// — either way the values come from this component's own config. An absent `config.audio_vae`
    /// is an error, not the 2.3 shape.
    pub fn from_bundle(bundle: &LtxBundle) -> gen_core::Result<Self> {
        let audio = bundle.require(LtxComponent::AudioVae)?;
        let block = audio.config()?;
        let dd = block
            .get("model")
            .and_then(|v| v.get("params"))
            .and_then(|v| v.get("ddconfig"))
            .unwrap_or(block);
        Ok(Self::from_ddconfig(dd))
    }
}

// --- Vocoder (`vocoder.{vocoder,bwe}`) ------------------------------------------------------------
/// One vocoder generator's config (HiFi-GAN / BigVGAN). Drives the `ConvTranspose1d` upsample
/// strides + the dilated ResBlock/AMPBlock kernel sizes/dilations (channel counts ride on the
/// weights). `is_bigvgan()` selects SnakeBeta+AMPBlock1 vs leaky-ReLU+ResBlock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocoderGenConfig {
    pub upsample_rates: Vec<i32>,
    pub upsample_kernel_sizes: Vec<i32>,
    pub resblock_kernel_sizes: Vec<i32>,
    pub resblock_dilation_sizes: Vec<Vec<i32>>,
    pub resblock: String,
    pub activation: String,
    pub use_tanh_at_final: bool,
    pub apply_final_activation: bool,
}

impl VocoderGenConfig {
    /// SnakeBeta + AMPBlock1 (BigVGAN) vs leaky-ReLU + ResBlock (HiFi-GAN).
    pub fn is_bigvgan(&self) -> bool {
        self.activation.eq_ignore_ascii_case("snakebeta")
            || self.resblock.eq_ignore_ascii_case("AMP1")
    }

    /// The shipped LTX-2.3 **core** vocoder (BigVGAN, 6× upsample → 16 kHz).
    pub fn ltx_2_3_core() -> Self {
        Self {
            upsample_rates: vec![5, 2, 2, 2, 2, 2],
            upsample_kernel_sizes: vec![11, 4, 4, 4, 4, 4],
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
            resblock: "AMP1".into(),
            activation: "snakebeta".into(),
            use_tanh_at_final: false,
            apply_final_activation: true,
        }
    }

    /// The shipped LTX-2.3 **BWE** generator (BigVGAN, 5× upsample, 16 → 48 kHz; no final activation).
    pub fn ltx_2_3_bwe() -> Self {
        Self {
            upsample_rates: vec![6, 5, 2, 2, 2],
            upsample_kernel_sizes: vec![12, 11, 4, 4, 4],
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
            resblock: "AMP1".into(),
            activation: "snakebeta".into(),
            use_tanh_at_final: false,
            apply_final_activation: false,
        }
    }

    /// Read one generator's structure from a `config.vocoder.{vocoder,bwe}` object (sc-18757),
    /// falling back per-key to `base` (the matching LTX-2.3 generator).
    fn read(v: &Value, base: &VocoderGenConfig) -> Self {
        let mut cfg = base.clone();
        if let Some(a) = get_i32_vec(v, "upsample_rates") {
            cfg.upsample_rates = a;
        }
        if let Some(a) = get_i32_vec(v, "upsample_kernel_sizes") {
            cfg.upsample_kernel_sizes = a;
        }
        if let Some(a) = get_i32_vec(v, "resblock_kernel_sizes") {
            cfg.resblock_kernel_sizes = a;
        }
        if let Some(rows) = v.get("resblock_dilation_sizes").and_then(Value::as_array) {
            let parsed: Vec<Vec<i32>> = rows
                .iter()
                .filter_map(|row| {
                    row.as_array()
                        .map(|r| r.iter().filter_map(json_i32).collect())
                })
                .collect();
            if !parsed.is_empty() {
                cfg.resblock_dilation_sizes = parsed;
            }
        }
        if let Some(s) = v.get("resblock").and_then(Value::as_str) {
            cfg.resblock = s.to_string();
        }
        if let Some(s) = v.get("activation").and_then(Value::as_str) {
            cfg.activation = s.to_lowercase();
        }
        cfg.use_tanh_at_final = get_bool(v, "use_tanh_at_final", cfg.use_tanh_at_final);
        cfg.apply_final_activation =
            get_bool(v, "apply_final_activation", cfg.apply_final_activation);
        cfg
    }
}

/// The full vocoder config: the core generator + the bandwidth-extension (BWE) stage. The shipped
/// 2.3 path is BigVGAN core (16 kHz) → BWE → 48 kHz.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocoderConfig {
    pub core: VocoderGenConfig,
    pub bwe: Option<VocoderGenConfig>,
    /// Core generator output sample rate (the BWE input rate).
    pub output_sample_rate: i32,
    pub bwe_input_sample_rate: i32,
    pub bwe_output_sample_rate: i32,
    pub bwe_hop_length: i32,
    pub bwe_win_length: i32,
}

impl VocoderConfig {
    /// The shipped LTX-2.3 vocoder (BigVGAN core + BWE, 48 kHz stereo output).
    pub fn ltx_2_3() -> Self {
        Self {
            core: VocoderGenConfig::ltx_2_3_core(),
            bwe: Some(VocoderGenConfig::ltx_2_3_bwe()),
            output_sample_rate: 16000,
            bwe_input_sample_rate: 16000,
            bwe_output_sample_rate: 48000,
            bwe_hop_length: 80,
            bwe_win_length: 512,
        }
    }

    /// The audio-track sample rate: the BWE output when present, else the core output.
    pub fn final_sample_rate(&self) -> i32 {
        if self.bwe.is_some() {
            self.bwe_output_sample_rate
        } else {
            self.output_sample_rate
        }
    }

    /// Read the core + BWE generators from a `config.vocoder` object (sc-18757).
    ///
    /// An absent `bwe` sub-object means a **single-stage** vocoder (the pre-2.3 shape upstream's
    /// `VocoderConfigurator` still supports) — the BWE stage is dropped, not defaulted to the 2.3
    /// one, because a checkpoint without BWE weights would otherwise be built with a randomly
    /// initialized second generator.
    pub fn from_vocoder_config(v: &Value) -> Self {
        let mut cfg = Self::ltx_2_3();
        cfg.core = VocoderGenConfig::read(
            v.get("vocoder").unwrap_or(v),
            &VocoderGenConfig::ltx_2_3_core(),
        );
        match v.get("bwe").filter(|b| b.is_object()) {
            Some(bwe) => {
                cfg.bwe = Some(VocoderGenConfig::read(
                    bwe,
                    &VocoderGenConfig::ltx_2_3_bwe(),
                ));
                cfg.bwe_input_sample_rate =
                    get_i32(bwe, "input_sampling_rate", cfg.bwe_input_sample_rate);
                cfg.output_sample_rate = cfg.bwe_input_sample_rate;
                cfg.bwe_output_sample_rate =
                    get_i32(bwe, "output_sampling_rate", cfg.bwe_output_sample_rate);
                cfg.bwe_hop_length = get_i32(bwe, "hop_length", cfg.bwe_hop_length);
                // Upstream builds the BWE mel-STFT window from `n_fft` (`filter_length` = `n_fft`).
                cfg.bwe_win_length = get_i32(bwe, "n_fft", cfg.bwe_win_length);
            }
            None => {
                cfg.bwe = None;
                cfg.output_sample_rate = get_i32(
                    v.get("vocoder").unwrap_or(v),
                    "output_sampling_rate",
                    cfg.output_sample_rate,
                );
            }
        }
        cfg
    }

    /// Read the vocoder from a split bundle's **audio VAE** component (sc-18757).
    ///
    /// The vocoder has no file of its own: LTX-2.5 ships it inside the audio-VAE component, whose
    /// metadata carries `config.audio_vae` **and** `config.vocoder`. An absent sibling section is an
    /// error naming the component, not the HiFi-GAN defaults.
    pub fn from_bundle(bundle: &LtxBundle) -> gen_core::Result<Self> {
        let audio = bundle.require(LtxComponent::AudioVae)?;
        Ok(Self::from_vocoder_config(audio.config_section("vocoder")?))
    }
}

/// The video-VAE structure a split bundle's video-VAE component declares (sc-18757).
///
/// candle's `LtxVideoVae` currently infers its block ladder from the weight shapes rather than from
/// a config, so this carries the declared facts the loader needs to *route* — which decoder family
/// the file holds, and the latent/patch geometry — instead of a full block list. Reading it proves
/// the component's own `config.vae` is present and well-formed before any weight is touched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoVaeDeclaration {
    /// `config.vae._class_name` — `CausalVideoAutoencoder` (conv) or `CausalDiffusionVAE` (DiffVAE).
    pub class_name: String,
    /// `latent_channels` — the DiT in/out width.
    pub latent_channels: i32,
    /// `patch_size` — the pixel-shuffle patchify factor.
    pub patch_size: i32,
}

impl VideoVaeDeclaration {
    /// The shipped LTX-2.3 convolutional VAE declaration.
    pub fn ltx_2_3() -> Self {
        Self {
            class_name: gen_core_ltx::ltx_checkpoint::CONV_VIDEO_VAE_CLASS.to_string(),
            latent_channels: LATENT_CHANNELS as i32,
            patch_size: 4,
        }
    }

    /// True when the file holds the diffusion decoder rather than the convolutional one.
    pub fn is_diffusion(&self) -> bool {
        self.class_name == gen_core_ltx::ltx_checkpoint::DIFFUSION_VIDEO_VAE_CLASS
    }

    /// Read the declaration from a `config.vae` object.
    pub fn from_vae_config(v: &Value) -> Self {
        let mut cfg = Self::ltx_2_3();
        if let Some(s) = v.get("_class_name").and_then(Value::as_str) {
            cfg.class_name = s.to_string();
        }
        // `CausalDiffusionVAE` nests the encoder/decoder geometry; the latent width it reports is
        // the encoder's `out_channels` (upstream `_prepare_video_encoder_kwargs`).
        cfg.latent_channels = get_i32(v, "latent_channels", cfg.latent_channels);
        let geometry = v.get("decoder").filter(|d| d.is_object()).unwrap_or(v);
        cfg.patch_size = get_i32(geometry, "patch_size", cfg.patch_size);
        cfg
    }

    /// Read the declaration from a split bundle's video-VAE component (sc-18757).
    ///
    /// `component` selects which of the two LTX-2.5 video VAEs to read — they are separate files
    /// with separate structures, so there is no silent pick between them. A component file with no
    /// `config.vae` is an error, never a 2.3-shaped default.
    pub fn from_bundle(bundle: &LtxBundle, component: LtxComponent) -> gen_core::Result<Self> {
        match component {
            LtxComponent::ConvVideoVae | LtxComponent::DiffusionVideoVae => {}
            other => {
                return Err(GenError::Msg(format!(
                    "ltx: `{}` is not a video VAE component",
                    other.id()
                )))
            }
        }
        let vae = bundle.require(component)?;
        Ok(Self::from_vae_config(vae.config()?))
    }
}

// --- JSON readers ---------------------------------------------------------------------------------
// Float-aware: the LTX converters emit some integer config values as floats (e.g.
// `av_ca_timestep_scale_multiplier: 1000.0`), which `as_i64` silently drops.

fn json_i32(n: &Value) -> Option<i32> {
    n.as_i64()
        .map(|x| x as i32)
        .or_else(|| n.as_f64().map(|f| f as i32))
}

fn get_i32(v: &Value, key: &str, default: i32) -> i32 {
    v.get(key).and_then(json_i32).unwrap_or(default)
}

fn get_usize(v: &Value, key: &str, default: usize) -> usize {
    v.get(key)
        .and_then(json_i32)
        .filter(|n| *n >= 0)
        .map_or(default, |n| n as usize)
}

fn get_f64(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(default)
}

fn get_bool(v: &Value, key: &str, default: bool) -> bool {
    v.get(key).and_then(Value::as_bool).unwrap_or(default)
}

fn get_i32_vec(v: &Value, key: &str) -> Option<Vec<i32>> {
    let out: Vec<i32> = v
        .get(key)?
        .as_array()?
        .iter()
        .filter_map(json_i32)
        .collect();
    (!out.is_empty()).then_some(out)
}

/// First element of an int array (the single-element `*_max_pos` arrays LTX ships).
fn get_i32_array_first(v: &Value, key: &str, default: i32) -> i32 {
    v.get(key)
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(json_i32)
        .unwrap_or(default)
}

fn get_i32_3(v: &Value, key: &str, default: [i32; 3]) -> [i32; 3] {
    match v.get(key).and_then(Value::as_array) {
        Some(a) if a.len() == 3 => {
            let mut out = default;
            for (slot, value) in out.iter_mut().zip(a) {
                if let Some(n) = json_i32(value) {
                    *slot = n;
                }
            }
            out
        }
        _ => default,
    }
}

#[cfg(test)]
mod audio_config_tests {
    use super::*;

    #[test]
    fn compute_audio_frames_matches_reference() {
        // round(num_frames / fps · 25). 33f@24fps: 33/24·25 = 34.375 → 34.
        assert_eq!(compute_audio_frames(33, 24.0), 34);
        assert_eq!(compute_audio_frames(9, 24.0), 9);
        assert_eq!(compute_audio_frames(1, 24.0), 1);
        // 121f@24fps: 121/24·25 = 126.04 → 126.
        assert_eq!(compute_audio_frames(121, 24.0), 126);
    }

    #[test]
    fn compute_audio_frames_rejects_non_finite_duration_mutations() {
        for fps in [0.0, f64::NAN, f64::INFINITY] {
            assert_eq!(compute_audio_frames(33, fps), 0, "fps={fps:?}");
        }
    }

    #[test]
    fn vocoder_is_bigvgan_and_48khz() {
        let v = VocoderConfig::ltx_2_3();
        assert!(v.core.is_bigvgan());
        assert!(v.bwe.as_ref().unwrap().is_bigvgan());
        assert_eq!(v.final_sample_rate(), 48000);
        assert_eq!(v.core.upsample_rates.iter().product::<i32>(), 160);
    }

    #[test]
    fn audio_vae_levels() {
        let a = AudioVaeConfig::ltx_2_3();
        assert_eq!(a.num_resolutions(), 3);
        assert!(!a.mid_block_add_attention);
        assert_eq!(a.z_channels, 8);
    }
}

#[cfg(test)]
mod caption_feature_version_tests {
    use super::*;

    // Detector collapse (sc-18757/#688, 2026-08-19 coordinator review): candle-gen-ltx no longer
    // duplicates upstream's V1/V2 detection logic — `gen_core_ltx::ltx_checkpoint::caption_feature_
    // version` (imported above) is the single shared detector both backends fold onto. These
    // tests are KEPT (per the coordinator's explicit instruction) but now call that shared
    // function directly with JSON fixtures instead of a local `KeyPresence`-array twin.

    #[test]
    fn ltx_2_3_selects_v2() {
        // Acceptance (sc-18763): the extractor version chosen for the shipped LTX-2.3 flags is V2.
        // `AvConfig::ltx_2_3()` carries the value the shipped config resolves to by construction;
        // cross-check it against the detector run on the real shipped shape directly.
        assert_eq!(
            AvConfig::ltx_2_3().caption_feature_version,
            CaptionFeatureVersion::V2
        );
        let legacy = serde_json::json!({
            "caption_projection_first_linear": false,
            "caption_projection_second_linear": false,
        });
        assert_eq!(
            caption_feature_version(&legacy).unwrap(),
            CaptionFeatureVersion::V2
        );
    }

    #[test]
    fn no_keys_present_selects_v1_not_an_error() {
        let v = caption_feature_version(&serde_json::json!({})).unwrap();
        assert_eq!(v, CaptionFeatureVersion::V1);
    }

    #[test]
    fn legacy_two_key_shape_selects_v2() {
        // The exact shape the already-hosted SceneWorks/ltx-2.3-mlx tier carries.
        let legacy = serde_json::json!({
            "caption_projection_first_linear": false,
            "caption_projection_second_linear": false,
        });
        assert_eq!(
            caption_feature_version(&legacy).unwrap(),
            CaptionFeatureVersion::V2
        );
    }

    #[test]
    fn partial_v2_key_set_errors_loudly_instead_of_falling_back_to_v1() {
        // A DIFFERENT 2-of-4 pair than the legacy shape — must not be widened into the carve-out.
        let corrupted = serde_json::json!({
            "caption_proj_before_connector": true,
            "caption_projection_first_linear": false,
        });
        let err = caption_feature_version(&corrupted).expect_err("partial V2 key set must error");
        let msg = err.to_string();
        assert!(msg.contains("partial"), "unexpected error message: {msg}");
        assert!(msg.contains("caption_proj_input_norm"));
        assert!(msg.contains("caption_projection_second_linear"));
    }

    #[test]
    fn legacy_shape_with_a_true_value_is_not_the_carve_out() {
        // Same two key names as the legacy shape, but `true` instead of `false` — exact-match, not
        // name-only.
        let corrupted = serde_json::json!({
            "caption_projection_first_linear": true,
            "caption_projection_second_linear": false,
        });
        let err = caption_feature_version(&corrupted)
            .expect_err("a wrong-valued near-miss of the legacy shape must not resolve V2");
        assert!(err.to_string().contains("partial"));
    }

    #[test]
    fn all_four_keys_present_but_wrong_value_errors_loudly() {
        // Deliberately-corrupted combo: all 4 present (not partial), but one disagrees with
        // `CAPTION_V2_EXPECTED_CONFIG` — the reference itself raises `NotImplementedError` on this
        // shape.
        let corrupted = serde_json::json!({
            "caption_proj_before_connector": false,
            "caption_projection_first_linear": false,
            "caption_proj_input_norm": false,
            "caption_projection_second_linear": false,
        });
        let err =
            caption_feature_version(&corrupted).expect_err("mismatched V2 key value must error");
        let msg = err.to_string();
        assert!(msg.contains("caption_proj_before_connector"), "{msg}");
    }

    #[test]
    fn present_non_bool_value_errors_as_unknown_config_not_silent_v1() {
        // sc-18763 coordinator review point 3: a key present with a non-bool value must count as
        // PRESENT and then fail the value comparison — errors, never silently absent/V1.
        let corrupted = serde_json::json!({
            "caption_proj_before_connector": Value::Null,
            "caption_projection_first_linear": false,
            "caption_proj_input_norm": false,
            "caption_projection_second_linear": false,
        });
        let err = caption_feature_version(&corrupted)
            .expect_err("a present non-bool value must error, not resolve V1");
        assert!(err.to_string().contains("caption_proj_before_connector"));
    }

    #[test]
    fn present_non_bool_value_in_a_partial_set_still_counts_as_present() {
        // A non-bool value at a legacy-shape key position is NOT the legacy shape (that requires
        // an exact boolean `false`), and still counts as declared (not "missing") — with only 2 of
        // 4 keys declared here, this is "partial".
        let corrupted = serde_json::json!({
            "caption_projection_first_linear": Value::Null,
            "caption_projection_second_linear": false,
        });
        let err = caption_feature_version(&corrupted)
            .expect_err("must error, not silently resolve to the legacy V2 shape");
        assert!(err.to_string().contains("partial"));
    }
}

#[cfg(test)]
mod component_config_tests {
    use super::*;

    /// An LTX-2.5-shaped `config.transformer` with values that differ from every 2.3 constant, so a
    /// field that is silently not parsed shows up as a failure rather than passing on the default.
    fn transformer_section() -> Value {
        serde_json::json!({
            "_class_name": "AVTransformer3DModel",
            "num_layers": 44,
            "num_attention_heads": 24,
            "attention_head_dim": 96,
            "norm_eps": 1e-5,
            "positional_embedding_theta": 20000.0,
            "positional_embedding_max_pos": [24, 4096, 4096],
            "timestep_scale_multiplier": 500.0,
            "audio_num_attention_heads": 16,
            "audio_attention_head_dim": 32,
            "audio_cross_attention_dim": 1024,
            "audio_positional_embedding_max_pos": [12],
            "connector_num_layers": 6,
            "connector_num_attention_heads": 20,
            "connector_attention_head_dim": 64,
            "connector_num_learnable_registers": 96,
            "connector_positional_embedding_max_pos": [2048],
            "audio_connector_num_attention_heads": 12,
            "audio_connector_attention_head_dim": 48
        })
    }

    #[test]
    fn the_transformer_section_drives_every_dit_field() {
        let cfg = AvConfig::from_transformer_config(&transformer_section())
            .expect("V1: no caption_proj* keys");
        assert_eq!(cfg.video.num_layers, 44);
        assert_eq!(cfg.video.num_heads, 24);
        assert_eq!(cfg.video.head_dim, 96);
        assert_eq!(cfg.video.inner_dim(), 24 * 96);
        assert!((cfg.video.norm_eps - 1e-5).abs() < f64::EPSILON);
        assert!((cfg.video.rope_theta - 20000.0).abs() < f64::EPSILON);
        assert_eq!(cfg.video.rope_max_pos, [24, 4096, 4096]);
        // The converter emits this as a float; a non-float-aware reader would drop it.
        assert!((cfg.video.timestep_scale_multiplier - 500.0).abs() < f64::EPSILON);
        assert_eq!(cfg.audio_heads, 16);
        assert_eq!(cfg.audio_head_dim, 32);
        assert_eq!(cfg.audio_inner(), 16 * 32);
        assert_eq!(cfg.cross_inner, 1024);
        assert_eq!(cfg.audio_max_pos, 12);
        // `cross_pe_max_pos = max(video_max_pos[0], audio_max_pos)` — derived, not declared.
        assert_eq!(cfg.cross_max_pos, 24);
    }

    /// The measured 2.3→2.5 delta, read FROM JSON rather than from a constant. Mirrors mlx's
    /// `ltx_2_5_transformer_delta_is_read_from_config`.
    ///
    /// `from_transformer_config` used to ignore all three flags and hand back the 2.3 constants, so
    /// the first real-2.5 consumer of `AvConfig::from_bundle` on candle would have built a
    /// biased-FFN, no-keyframes DiT against weights that disagree — and candle would have silently
    /// diverged from mlx, whose reader parsed them.
    #[test]
    fn the_2_5_ff_bias_and_keyframe_delta_is_read_from_config() {
        // Exactly what the real `ltx-2.5-22b-{distilled,dev}-transformer-bf16.safetensors` headers
        // stamp: `ff_bias:false` + `use_keyframes_abs_pos_embedding:true`, and NO `audio_ff_bias` /
        // `connector_ff_bias` key at all.
        let mut section = transformer_section();
        section["ff_bias"] = serde_json::json!(false);
        section["use_keyframes_abs_pos_embedding"] = serde_json::json!(true);

        let cfg = AvConfig::from_transformer_config(&section).expect("V1: no caption_proj* keys");
        assert!(!cfg.video.ff_bias);
        assert!(cfg.video.use_keyframes_abs_pos_embedding);
        // NOT part of the delta — absent from the real header, so both keep the reference `True`.
        assert!(cfg.audio_ff_bias);
        assert!(ConnectorConfig::from_transformer_config(&section).ff_bias);
        assert!(ConnectorConfig::audio_from_transformer_config(&section).ff_bias);

        // The 2.3 section (none of the three keys) reproduces the reference absent-key fallbacks,
        // and matches the hardcoded 2.3 constants.
        let base = AvConfig::from_transformer_config(&transformer_section())
            .expect("V1: no caption_proj* keys");
        assert!(base.video.ff_bias);
        assert!(!base.video.use_keyframes_abs_pos_embedding);
        assert!(base.audio_ff_bias);
        assert_eq!(base.video.ff_bias, AvConfig::ltx_2_3().video.ff_bias);
        assert_eq!(
            base.video.use_keyframes_abs_pos_embedding,
            AvConfig::ltx_2_3().video.use_keyframes_abs_pos_embedding
        );

        // Every flag is genuinely read, not inherited: flipping each away from its default lands.
        let mut flipped = transformer_section();
        flipped["audio_ff_bias"] = serde_json::json!(false);
        flipped["connector_ff_bias"] = serde_json::json!(false);
        let cfg = AvConfig::from_transformer_config(&flipped).expect("V1: no caption_proj* keys");
        assert!(!cfg.audio_ff_bias);
        assert!(!ConnectorConfig::from_transformer_config(&flipped).ff_bias);
        assert!(!ConnectorConfig::audio_from_transformer_config(&flipped).ff_bias);
    }

    #[test]
    fn an_omitted_key_keeps_its_2_3_value_but_a_missing_section_never_does() {
        // Within a present section, an omitted key falls back — that is the documented behavior.
        let cfg = AvConfig::from_transformer_config(&serde_json::json!({"num_layers": 40}))
            .expect("V1: no caption_proj* keys");
        assert_eq!(cfg.video.num_layers, 40);
        assert_eq!(cfg.video.num_heads, AvConfig::ltx_2_3().video.num_heads);
    }

    #[test]
    fn both_connectors_read_their_own_keys_off_the_transformer_section() {
        let t = transformer_section();
        let video = ConnectorConfig::from_transformer_config(&t);
        assert_eq!(video.num_layers, 6);
        assert_eq!(video.num_heads, 20);
        assert_eq!(video.head_dim, 64);
        assert_eq!(video.num_registers, 96);
        assert_eq!(video.max_pos, 2048);
        let audio = ConnectorConfig::audio_from_transformer_config(&t);
        // Shared structure…
        assert_eq!(audio.num_layers, 6);
        assert_eq!(audio.num_registers, 96);
        assert_eq!(audio.max_pos, 2048);
        // …its own head geometry.
        assert_eq!(audio.num_heads, 12);
        assert_eq!(audio.head_dim, 48);
    }

    #[test]
    fn the_audio_vae_ddconfig_drives_the_decoder_structure() {
        let cfg = AudioVaeConfig::from_ddconfig(&serde_json::json!({
            "ch": 96, "out_ch": 1, "ch_mult": [1, 2, 4, 8], "num_res_blocks": 3,
            "z_channels": 16, "mel_bins": 128, "mid_block_add_attention": true
        }));
        assert_eq!(cfg.ch, 96);
        assert_eq!(cfg.out_ch, 1);
        assert_eq!(cfg.ch_mult, vec![1, 2, 4, 8]);
        assert_eq!(cfg.num_resolutions(), 4);
        assert_eq!(cfg.num_res_blocks, 3);
        assert_eq!(cfg.z_channels, 16);
        assert_eq!(cfg.mel_bins, 128);
        assert!(cfg.mid_block_add_attention);
    }

    #[test]
    fn the_vocoder_section_drives_both_generators_and_the_sample_rates() {
        let cfg = VocoderConfig::from_vocoder_config(&serde_json::json!({
            "vocoder": {
                "resblock": "AMP1", "activation": "snakebeta",
                "upsample_rates": [5, 2, 2, 2, 2, 2], "upsample_kernel_sizes": [11, 4, 4, 4, 4, 4]
            },
            "bwe": {
                "resblock": "AMP1", "activation": "snakebeta",
                "input_sampling_rate": 16000, "output_sampling_rate": 48000,
                "hop_length": 80, "n_fft": 512
            }
        }));
        assert!(cfg.core.is_bigvgan());
        assert_eq!(cfg.core.upsample_rates.iter().product::<i32>(), 160);
        let bwe = cfg.bwe.as_ref().expect("BWE stage");
        assert!(bwe.is_bigvgan());
        // Upstream builds the BWE generator with `apply_final_activation=False`.
        assert!(!bwe.apply_final_activation);
        assert_eq!(cfg.output_sample_rate, 16000);
        assert_eq!(cfg.final_sample_rate(), 48000);
        assert_eq!(cfg.bwe_hop_length, 80);
        assert_eq!(cfg.bwe_win_length, 512);
    }

    #[test]
    fn a_vocoder_without_bwe_drops_the_stage_instead_of_defaulting_it() {
        // The pre-2.3 single-stage shape: a checkpoint with no BWE weights must not be built with a
        // randomly-initialized second generator borrowed from the 2.3 config.
        let cfg = VocoderConfig::from_vocoder_config(&serde_json::json!({
            "vocoder": {"resblock": "1", "activation": "leaky_relu", "output_sampling_rate": 24000}
        }));
        assert!(cfg.bwe.is_none());
        assert!(!cfg.core.is_bigvgan());
        assert_eq!(cfg.final_sample_rate(), 24000);
    }

    #[test]
    fn the_video_vae_declaration_distinguishes_conv_from_diffusion() {
        let conv = VideoVaeDeclaration::from_vae_config(&serde_json::json!({
            "_class_name": "CausalVideoAutoencoder", "latent_channels": 128, "patch_size": 4
        }));
        assert!(!conv.is_diffusion());
        assert_eq!(conv.latent_channels, 128);
        assert_eq!(conv.patch_size, 4);
        let diff = VideoVaeDeclaration::from_vae_config(&serde_json::json!({
            "_class_name": "CausalDiffusionVAE",
            "latent_channels": 128,
            "decoder": {"patch_size": 8, "head_dim": 64}
        }));
        assert!(diff.is_diffusion());
        // The DiffVAE nests its geometry under `decoder`.
        assert_eq!(diff.patch_size, 8);
    }
}

#[cfg(test)]
mod sc_18758_delta_tests {
    use super::*;

    /// sc-18758: 2.3's defaults reproduce the reference `ff_bias`/`audio_ff_bias` absent-key fallback
    /// (`True`) and `use_keyframes_abs_pos_embedding` absent-key fallback (`False`).
    #[test]
    fn ltx_2_3_defaults_match_the_reference_absent_key_fallback() {
        let cfg = AvConfig::ltx_2_3();
        assert!(cfg.video.ff_bias);
        assert!(cfg.audio_ff_bias);
        assert!(!cfg.video.use_keyframes_abs_pos_embedding);
        assert!(ConnectorConfig::ltx_2_3().ff_bias);
        assert!(ConnectorConfig::ltx_2_3_audio().ff_bias);
    }

    /// The 2.3→2.5 config delta, verified against the real shipped header (both distilled and dev
    /// `transformer.safetensors`): `ff_bias:false` (video only) + `use_keyframes_abs_pos_embedding:
    /// true`. `audio_ff_bias` is **not** part of the delta — the real 2.5 metadata carries no such
    /// key, so it stays the reference absent-key default (`True`) on both configs, same as 2.3.
    #[test]
    fn ltx_2_5_flips_exactly_the_measured_delta() {
        let c23 = AvConfig::ltx_2_3();
        let c25 = AvConfig::ltx_2_5();

        assert!(c23.video.ff_bias);
        assert!(!c25.video.ff_bias);
        assert!(!c23.video.use_keyframes_abs_pos_embedding);
        assert!(c25.video.use_keyframes_abs_pos_embedding);
        // audio_ff_bias is unchanged (true) on both — real header carries no `audio_ff_bias` key.
        assert!(c23.audio_ff_bias);
        assert!(c25.audio_ff_bias);

        // Not part of the delta — unaffected by the `ltx_2_5()` constructor.
        assert_eq!(c23.video.num_layers, c25.video.num_layers);
        assert_eq!(c23.video.num_heads, c25.video.num_heads);
        assert_eq!(c23.video.head_dim, c25.video.head_dim);
        assert_eq!(c23.audio_heads, c25.audio_heads);
        assert_eq!(c23.audio_head_dim, c25.audio_head_dim);
        assert_eq!(c23.cross_inner, c25.cross_inner);
        assert_eq!(c23.cross_max_pos, c25.cross_max_pos);
    }
}
