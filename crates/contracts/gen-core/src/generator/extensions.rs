//! Typed feature-parameter map ([`FeatureParams`]) and typed family extension blocks
//! ([`FamilyExtensions`], [`FamilyExtension`], [`FamilyExtensionKind`]) carried on
//! [`GenerationRequest`](super::GenerationRequest) (`REG-4`, `E3`).
//!
//! Moving family-specific knobs into typed extension blocks and feature parameters into
//! [`FeatureParams`] guarantees that the core request has zero family-specific top-level fields
//! while preserving exhaustive float-finiteness checking across every extension and feature block.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::GenerationPhase;

/// Optional cross-family PiD super-resolving decoder parameters carried in [`FeatureParams::pid`].
///
/// Presence (`Some(...)`) opts into PiD decode (`use_pid = true`); `None` is the native VAE path.
/// This makes the invalid combination (`use_pid = false` with `capture_sigma = Some(...)`)
/// unrepresentable by construction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PidParams {
    /// PiD `from_ldm` early-stop capture σ (flow-matching noise ceiling). `None` / `<= 0` runs the
    /// full denoise before PiD decode.
    pub capture_sigma: Option<f32>,
}

impl PidParams {
    /// Default PiD decode with clean σ=0 full denoise.
    pub const fn enabled() -> Self {
        Self {
            capture_sigma: None,
        }
    }

    /// PiD decode with early-stop capture σ.
    pub const fn with_capture_sigma(sigma: f32) -> Self {
        Self {
            capture_sigma: Some(sigma),
        }
    }

    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self { capture_sigma } = self;
        if let Some(sigma) = *capture_sigma {
            if !sigma.is_finite() {
                return Some(("pid_capture_sigma", sigma));
            }
        }
        None
    }
}

/// Typed cross-family feature parameters carried on [`GenerationRequest::features`](super::GenerationRequest::features)
/// (`REG-4`).
///
/// Covers shared, capability-gated features (`pag`, `phases`, `low_res_start`,
/// `chained_denoise_passes`, `pid`) plus an extensible parameter map (`extra`) keyed by
/// registered `FeatureSpec` id (e.g. `hires_fix`, `inert_phase_split`, future features).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FeatureParams {
    /// Perturbed-Attention Guidance (PAG) controls (`Capabilities::pag`).
    pub pag: Option<crate::PagConfig>,
    /// Opt-in negative-prompt guidance inside joint attention.
    pub nag: Option<crate::NagConfig>,
    /// Multi-phase denoise schedule (`Capabilities::supports_phases`).
    pub phases: Option<Vec<GenerationPhase>>,
    /// Two-phase low-resolution start recipe (`Capabilities::supports_low_res_start`).
    pub low_res_start: Option<crate::LowResStartSpec>,
    /// Finish an image edit on the region it changes (`Capabilities::supports_edit_region`).
    pub edit_region: Option<crate::EditRegionSpec>,
    /// Versioned user-configurable chained denoise passes (`SW-7045` / `FEAT-2`).
    pub chained_denoise_passes: Option<crate::ChainedDenoisePassesSpec>,
    /// Cross-family PiD super-resolving decoder opt-in (`use_pid` + optional `capture_sigma`).
    pub pid: Option<PidParams>,
    /// Extensible feature parameter map keyed by feature id for generic `FeatureSpec` invocations.
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl FeatureParams {
    pub fn is_empty(&self) -> bool {
        let Self {
            pag,
            nag,
            phases,
            low_res_start,
            edit_region,
            chained_denoise_passes,
            pid,
            extra,
        } = self;
        pag.is_none()
            && nag.is_none()
            && phases.is_none()
            && low_res_start.is_none()
            && edit_region.is_none()
            && chained_denoise_passes.is_none()
            && pid.is_none()
            && extra.is_empty()
    }

    /// Exhaustive non-finite float check across every feature parameter block.
    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self {
            pag,
            nag,
            phases,
            low_res_start,
            edit_region,
            chained_denoise_passes,
            pid,
            extra: _,
        } = self;
        if let Some(nonfinite) = nag
            .as_ref()
            .and_then(crate::NagConfig::first_nonfinite_float)
        {
            return Some(nonfinite);
        }
        if let Some(nonfinite) = pag.as_ref().and_then(|v| v.first_nonfinite_float()) {
            return Some(nonfinite);
        }
        if let Some(crate::LowResStartSpec {
            version: _,
            k: _,
            scale: Some(scale),
            estimate_source: _,
        }) = low_res_start
        {
            if !scale.is_finite() {
                return Some(("low_res_start.scale", *scale));
            }
        }
        if let Some(spec) = edit_region {
            for (name, value) in [
                ("edit_region.read_after", spec.read_after),
                ("edit_region.max_share", spec.max_share),
            ] {
                if !value.is_finite() {
                    return Some((name, value));
                }
            }
        }
        if let Some(nonfinite) = chained_denoise_passes
            .as_ref()
            .and_then(crate::ChainedDenoisePassesSpec::first_nonfinite_float)
        {
            return Some(nonfinite);
        }
        if let Some(nonfinite) = pid.as_ref().and_then(PidParams::first_nonfinite_float) {
            return Some(nonfinite);
        }
        if let Some(phases) = phases {
            for ph in phases {
                if let Some(g) = ph.guidance {
                    if !g.is_finite() {
                        return Some(("phases.guidance", g));
                    }
                }
                for pa in &ph.adapters {
                    if let Some(w) = pa.weight {
                        if !w.is_finite() {
                            return Some(("phases.adapter.weight", w));
                        }
                    }
                }
            }
        }
        None
    }
}

/// Machine-readable family-extension kind declared on [`crate::RouteStructure`] and
/// [`crate::Capabilities::supported_family_extensions`] so shared validation checks primary route
/// declarations instead of comparing model ID strings (`REG-4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FamilyExtensionKind {
    /// MOSS-Image options and native edit inputs (`MossImageExtension`).
    MossImage,
    /// FLUX 3 reference-output sizing and caption-only spatial layout controls (`Flux3Extension`).
    Flux3,
    /// Ideogram 4.6 edit compositing and logit-normal sampler controls.
    #[serde(rename = "ideogram_4_6")]
    Ideogram46,
    /// MiniMax-H3-Image explicit sampler parameters (`H3Extension::image_sampler`).
    H3ImageSampler,
    /// MiniMax-H3 learned sparse attention (`H3Extension::veda`).
    H3Veda,
    /// MiniMax-H3 reference sizing / terminal telemetry controls (`H3Extension`).
    H3Reference,
    /// MiniMax-H3 native video and audio latent continuity.
    H3Continuity,
    /// MiniMax-H3 RefMod composition (`H3Extension::refmods`, SW-6059): retention, signed axes,
    /// scramble seed and the denoising-step curve. Honoured by the H3 video routes and by
    /// MiniMax-H3-Image.
    H3RefMods,
    /// LTX-2.3 / LTX-2.5 DFR / duration-head / uncensored-enhancer controls (`LtxExtension`).
    Ltx,
    /// LTX-2.3 native, stage-specific video and audio latent continuation.
    LtxContinuity,
    /// SVD-XT micro-conditioning controls (`SvdExtension`).
    Svd,
    /// PuLID-FLUX CFG start-step scheduling (`PulidExtension`).
    Pulid,
    /// SeedVR2 pre-blur softness (`SeedVr2Extension`).
    SeedVr2,
    /// Wan leading temporal chunk trimming (`WanExtension`).
    Wan,
    /// Krea / Qwen-Image multi-tap text style gain (`KreaExtension`).
    Krea,
    /// Autoregressive vector generation controls (`VectorExtension`, e.g. StarVector).
    Vector,
}

/// MOSS-Image family extension (`REG-4`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MossImageExtension {
    /// Frozen MOSS controls (DMD acceleration, SLG, skip layers, training shift).
    pub options: Option<crate::moss_image::MossImageOptions>,
    /// Native MOSS-Image-Edit inputs executed through the unified [`crate::Generator`] contract.
    pub edit: Option<crate::moss_image_edit::MossImageEditRequest>,
}

impl MossImageExtension {
    pub fn from_options(options: crate::moss_image::MossImageOptions) -> Self {
        Self {
            options: Some(options),
            edit: None,
        }
    }

    pub fn from_edit(edit: crate::moss_image_edit::MossImageEditRequest) -> Self {
        Self {
            options: None,
            edit: Some(edit),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.options.is_none() && self.edit.is_none()
    }

    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self { options, edit } = self;
        if let Some(v) = options
            .as_ref()
            .and_then(|opts| opts.first_nonfinite_float())
        {
            return Some(v);
        }
        edit.as_ref()
            .and_then(crate::moss_image_edit::MossImageEditRequest::first_nonfinite_float)
    }
}

/// FLUX 3 family extension (`REG-4`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Flux3Extension {
    /// Optional caller framing before model-specific reference encoding.
    pub reference_fit: Option<crate::imageops::fit::FitMode>,
    /// FLUX 3 reference-output intent before API defaults are inserted.
    pub reference_output: Option<crate::flux3::references::ReferenceOutputSize>,
    /// Lossless FLUX 3 placement/edit layout document.
    pub layout: Option<crate::flux3::layouts::Layout>,
    /// Caller-resolved attachment identities and decoded geometry in conditioning order.
    pub layout_bindings: Vec<crate::flux3::layouts::ReferenceBinding>,
}

impl Flux3Extension {
    pub fn is_empty(&self) -> bool {
        self.reference_fit.is_none()
            && self.reference_output.is_none()
            && self.layout.is_none()
            && self.layout_bindings.is_empty()
    }

    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self {
            reference_fit: _,
            reference_output: _,
            layout: _,
            layout_bindings: _,
        } = self;
        None
    }
}

/// Which MiniMax-H3 **video DiT checkpoint** a request denoises on (SW-6060).
///
/// The two shipped video checkpoints — `transformer/` (text-to-video and first/last-frame) and
/// `transformer_ref/` (Ref2VA) — are structurally identical and differ only in their values, and
/// upstream applies RefMods on either. A request states which one it intends here so adding
/// RefMods, keyframes or guide clips never moves it silently; leaving it unset derives the
/// checkpoint from the conditioning (`gen_core_h3::h3_task`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum H3Checkpoint {
    /// The base checkpoint (`transformer/`): text-to-video and first/last-frame (fl2va).
    Base,
    /// The reference checkpoint (`transformer_ref/`): Ref2VA.
    Reference,
}

impl H3Checkpoint {
    /// Wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Reference => "reference",
        }
    }

    /// The snapshot subdirectory this checkpoint's DiT is read from.
    pub fn partition(self) -> &'static str {
        match self {
            Self::Base => "transformer",
            Self::Reference => "transformer_ref",
        }
    }
}

/// MiniMax-H3 / MiniMax-H3-Image family extension (`REG-4`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct H3Extension {
    /// MiniMax-H3-Image explicit sampler parameters (SW-7106).
    pub image_sampler: Option<crate::h3_image::H3ImageSampler>,
    /// MiniMax-H3 learned sparse attention request.
    pub veda: Option<crate::VedaRequest>,
    /// Operator-owned terminal H3 measurement toggle.
    pub terminal_telemetry: bool,
    /// Short edge an image reference is encoded at in pixels (ref2va).
    pub reference_image_short_edge: Option<u32>,
    /// Reference-image resize policy before encoding (ref2va).
    pub reference_image_resize_mode: Option<crate::ReferenceImageResizeMode>,
    /// Request-level RefMod composition (SW-6059): master retention, signed A/B axis values,
    /// deterministic scramble seed and the denoising-step curve. `None` = the identity
    /// composition. Per-RefMod options ride on each `Conditioning::RefModLatent`.
    pub refmods: Option<crate::refmod::RefModComposition>,
    /// The video DiT checkpoint the caller intends (SW-6060). `None` derives it from the
    /// conditioning; `Some` is honoured or refused, never silently replaced.
    pub checkpoint: Option<H3Checkpoint>,
    /// Opt-in native H3 carry input, end anchor and capture.
    pub continuity: Option<crate::h3_continuity::H3Continuity>,
    /// Opt-in scene reference, delayed anchors, tapered carry noise and attention balance.
    pub protection: Option<Box<crate::h3_protection::H3Protection>>,
}

impl H3Extension {
    pub fn is_empty(&self) -> bool {
        self.image_sampler.is_none()
            && self.veda.is_none()
            && !self.terminal_telemetry
            && self.reference_image_short_edge.is_none()
            && self.reference_image_resize_mode.is_none()
            && self.refmods.is_none()
            && self.checkpoint.is_none()
            && self.continuity.is_none()
            && self
                .protection
                .as_ref()
                .is_none_or(|protection| protection.is_identity())
    }

    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self {
            image_sampler,
            veda: _,
            terminal_telemetry: _,
            reference_image_short_edge: _,
            reference_image_resize_mode: _,
            refmods,
            checkpoint: _,
            continuity: _,
            protection,
        } = self;
        image_sampler
            .and_then(|v| v.first_nonfinite_float())
            .or_else(|| refmods.as_ref().and_then(|c| c.first_nonfinite_float()))
            .or_else(|| protection.as_ref().and_then(|p| p.first_nonfinite_float()))
    }
}

/// Codec selection for LTX's lossy single-frame conditioning preprocessing. The executable is
/// provided by the host; it is not a path taken from a model or prompt. The legacy mode exists
/// for hosts without external codec execution (iOS) or explicit compatibility requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LtxImageRecompression {
    Ffmpeg { program: std::path::PathBuf },
    LegacyJpeg,
}

/// LTX-2.3 / LTX-2.5 family extension (`REG-4`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LtxExtension {
    /// Number of extra generated keyframe slots placed at evenly spaced interior positions.
    pub num_generated_keyframes: Option<u32>,
    /// Number of DFR temporal ×2 refine rounds (`0..=2`).
    pub temporal_upsample_rounds: Option<u32>,
    /// Auto-duration opt-in range clamped by the checkpoint's duration head.
    pub auto_duration: Option<crate::duration_head::AutoDurationRange>,
    /// Use the separate uncensored 4-bit Gemma enhancer instead of the loaded text encoder.
    pub use_uncensored_enhancer: bool,
    /// Reload or capture the two native LTX-2.3 latent stages.
    pub continuity: Option<crate::ltx_continuity::LtxContinuity>,
    /// Caller-provided codec executable or explicit compatibility mode; desktop defaults to
    /// libx264-capable ffmpeg on PATH when no host executable is supplied.
    pub image_recompression: Option<LtxImageRecompression>,
}

impl LtxExtension {
    pub fn is_empty(&self) -> bool {
        self.num_generated_keyframes.is_none()
            && self.temporal_upsample_rounds.is_none()
            && self.auto_duration.is_none()
            && !self.use_uncensored_enhancer
            && self.image_recompression.is_none()
            && self
                .continuity
                .as_ref()
                .is_none_or(crate::ltx_continuity::LtxContinuity::is_empty)
    }

    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self {
            num_generated_keyframes: _,
            temporal_upsample_rounds: _,
            auto_duration: _,
            use_uncensored_enhancer: _,
            continuity,
            image_recompression: _,
        } = self;
        continuity.as_ref().and_then(|value| {
            let strength = value.scene.strength;
            (!strength.is_finite()).then_some(("ltx.continuity.scene.strength", strength))
        })
    }
}

/// SVD-XT micro-conditioning family extension (`REG-4`).
///
/// The SVD-XT providers were retired in SW-F407; the extension stays part of the wire contract
/// because request-plan keys, the Wan/Iris unsupported-control rejections and downstream clients
/// still read or populate it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SvdExtension {
    /// SVD `motion_bucket_id` micro-conditioning.
    pub motion_bucket_id: Option<f32>,
    /// SVD `noise_aug_strength` Gaussian noise added to conditioning image.
    pub noise_aug_strength: Option<f32>,
    /// Frames decoded per temporal-VAE pass (`decode_chunk_size`).
    pub decode_chunk_size: Option<u32>,
    /// SVD motion conditioning fps (`fps - 1` in `added_time_ids`), distinct from output `fps`.
    pub conditioning_fps: Option<u32>,
}

impl SvdExtension {
    pub fn is_empty(&self) -> bool {
        self.motion_bucket_id.is_none()
            && self.noise_aug_strength.is_none()
            && self.decode_chunk_size.is_none()
            && self.conditioning_fps.is_none()
    }

    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self {
            motion_bucket_id,
            noise_aug_strength,
            decode_chunk_size: _,
            conditioning_fps: _,
        } = self;
        if let Some(v) = *motion_bucket_id {
            if !v.is_finite() {
                return Some(("motion_bucket_id", v));
            }
        }
        if let Some(v) = *noise_aug_strength {
            if !v.is_finite() {
                return Some(("noise_aug_strength", v));
            }
        }
        None
    }
}

/// PuLID-FLUX family extension (`REG-4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PulidExtension {
    /// CFG-scheduling start step (`timestep_to_start_cfg`).
    pub timestep_to_start_cfg: Option<u32>,
}

impl PulidExtension {
    pub fn is_empty(&self) -> bool {
        self.timestep_to_start_cfg.is_none()
    }

    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self {
            timestep_to_start_cfg: _,
        } = self;
        None
    }
}

/// SeedVR2 super-resolution family extension (`REG-4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SeedVr2Extension {
    /// Pre-blur softness applied to bicubic-upscaled input before VAE encode.
    pub softness: Option<f32>,
}

impl SeedVr2Extension {
    pub fn is_empty(&self) -> bool {
        self.softness.is_none()
    }

    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self { softness } = self;
        if let Some(v) = *softness {
            if !v.is_finite() {
                return Some(("softness", v));
            }
        }
        None
    }
}

/// Wan video family extension (`REG-4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WanExtension {
    /// Extra leading temporal chunks generated and discarded after decode (`trim_first_frames`).
    pub trim_first_frames: Option<u32>,
}

impl WanExtension {
    pub fn is_empty(&self) -> bool {
        self.trim_first_frames.is_none()
    }

    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self {
            trim_first_frames: _,
        } = self;
        None
    }
}

/// Krea / Qwen-Image multi-tap text encoder family extension (`REG-4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KreaExtension {
    /// Krea "text style" gain reweighting the 12 stacked Qwen3-VL select-layer taps.
    pub text_style_gain: Option<f32>,
}

impl KreaExtension {
    pub fn is_empty(&self) -> bool {
        self.text_style_gain.is_none()
    }

    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self { text_style_gain } = self;
        if let Some(v) = *text_style_gain {
            if !v.is_finite() {
                return Some(("text_style_gain", v));
            }
        }
        None
    }
}

/// Autoregressive vector generation extension (`PIPE-12`, `REG-4`, e.g. StarVector).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VectorExtension {
    /// Maximum newly generated decoder tokens (`None` => provider default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<u32>,
    /// Maximum raw UTF-8 SVG source bytes accepted before stopping (`None` => sanitizer cap).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_svg_bytes: Option<usize>,
    /// Maximum wall-clock decode budget in milliseconds (`None` => provider cap).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wall_time_ms: Option<u64>,
    /// Sampling temperature (`0.0` = greedy).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Nucleus sampling mass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Top-k sampling truncation (`0` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// Repetition penalty (`1.0` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,
    /// Repetition penalty window in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_context: Option<u32>,
    /// Whether to populate `VectorOutput::preview` with a derived RGB preview image.
    #[serde(default = "default_render_preview")]
    pub render_preview: bool,
    /// Maximum edge dimension in pixels for the derived preview image (`None` => default 512).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_max_dimension: Option<u32>,
    /// When `true`, bounded limit outcomes (`token_limit`/`byte_limit`/`wall_time_limit`) return
    /// a typed `GenerationOutput::Vector` with `truncated: true`, empty `svg`, and populated
    /// terminal metadata instead of failing with `Error::Msg`.
    #[serde(default)]
    pub allow_non_publishable: bool,
    /// Optional compressed-KV-cache opt-in policy forwarded to the autoregressive vector decoder
    /// (`None` => `KvCompressionPolicy::Off`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_compression: Option<crate::core_llm::KvCompressionPolicy>,
}

const fn default_render_preview() -> bool {
    true
}

impl VectorExtension {
    pub fn is_empty(&self) -> bool {
        self.max_new_tokens.is_none()
            && self.max_svg_bytes.is_none()
            && self.max_wall_time_ms.is_none()
            && self.temperature.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.repetition_penalty.is_none()
            && self.repetition_context.is_none()
            && !self.render_preview
            && self.preview_max_dimension.is_none()
            && !self.allow_non_publishable
            && self.kv_compression.is_none()
    }

    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self {
            max_new_tokens: _,
            max_svg_bytes: _,
            max_wall_time_ms: _,
            temperature,
            top_p,
            top_k: _,
            repetition_penalty,
            repetition_context: _,
            render_preview: _,
            preview_max_dimension: _,
            allow_non_publishable: _,
            kv_compression: _,
        } = self;
        for (name, val) in [
            ("vector.temperature", *temperature),
            ("vector.top_p", *top_p),
            ("vector.repetition_penalty", *repetition_penalty),
        ] {
            if let Some(v) = val {
                if !v.is_finite() {
                    return Some((name, v));
                }
            }
        }
        None
    }
}

/// Request overrides for Ideogram 4.6 Dev. A missing field uses the published default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ideogram46Extension {
    /// Restore unchanged RGB pixels from the first reference when output sizes match (default on).
    pub snapback: Option<bool>,
    /// Logit-normal mean at 512 × 512 pixels (default 1.25).
    pub mu: Option<f32>,
    /// Logit-normal standard deviation (default 2.25).
    pub std: Option<f32>,
    /// Logit-normal resolution shift coefficient (default 0.25).
    pub alpha: Option<f32>,
}

impl Ideogram46Extension {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self {
            snapback: _,
            mu,
            std,
            alpha,
        } = *self;
        [
            ("ideogram_4_6.mu", mu),
            ("ideogram_4_6.std", std),
            ("ideogram_4_6.alpha", alpha),
        ]
        .into_iter()
        .find_map(|(field, value)| value.filter(|v| !v.is_finite()).map(|v| (field, v)))
    }
}

/// Single typed family extension block (`REG-4`).
#[derive(Clone, Debug, PartialEq)]
pub enum FamilyExtension {
    MossImage(Box<MossImageExtension>),
    Flux3(Flux3Extension),
    Ideogram46(Ideogram46Extension),
    H3(H3Extension),
    Ltx(LtxExtension),
    Svd(SvdExtension),
    Pulid(PulidExtension),
    SeedVr2(SeedVr2Extension),
    Wan(WanExtension),
    Krea(KreaExtension),
    Vector(VectorExtension),
}

/// Composable container of typed family extension blocks carried on
/// [`GenerationRequest::extensions`](super::GenerationRequest::extensions) (`REG-4`).
///
/// Using typed optional slots inside one container allows a request to carry composed extensions
/// when needed while guaranteeing zero family-specific top-level fields on `GenerationRequest`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FamilyExtensions {
    pub moss_image: Option<MossImageExtension>,
    pub flux3: Option<Flux3Extension>,
    pub ideogram_4_6: Option<Ideogram46Extension>,
    pub h3: Option<H3Extension>,
    pub ltx: Option<LtxExtension>,
    pub svd: Option<SvdExtension>,
    pub pulid: Option<PulidExtension>,
    pub seedvr2: Option<SeedVr2Extension>,
    pub wan: Option<WanExtension>,
    pub krea: Option<KreaExtension>,
    pub vector: Option<VectorExtension>,
}

impl FamilyExtensions {
    pub fn is_empty(&self) -> bool {
        let Self {
            moss_image,
            flux3,
            ideogram_4_6,
            h3,
            ltx,
            svd,
            pulid,
            seedvr2,
            wan,
            krea,
            vector,
        } = self;
        moss_image.as_ref().is_none_or(MossImageExtension::is_empty)
            && flux3.as_ref().is_none_or(Flux3Extension::is_empty)
            && ideogram_4_6
                .as_ref()
                .is_none_or(Ideogram46Extension::is_empty)
            && h3.as_ref().is_none_or(H3Extension::is_empty)
            && ltx.as_ref().is_none_or(LtxExtension::is_empty)
            && svd.as_ref().is_none_or(SvdExtension::is_empty)
            && pulid.as_ref().is_none_or(PulidExtension::is_empty)
            && seedvr2.as_ref().is_none_or(SeedVr2Extension::is_empty)
            && wan.as_ref().is_none_or(WanExtension::is_empty)
            && krea.as_ref().is_none_or(KreaExtension::is_empty)
            && vector.as_ref().is_none_or(VectorExtension::is_empty)
    }

    /// Insert or replace a single typed [`FamilyExtension`] block.
    pub fn set(&mut self, extension: FamilyExtension) {
        match extension {
            FamilyExtension::MossImage(v) => self.moss_image = Some(*v),
            FamilyExtension::Flux3(v) => self.flux3 = Some(v),
            FamilyExtension::Ideogram46(v) => self.ideogram_4_6 = Some(v),
            FamilyExtension::H3(v) => self.h3 = Some(v),
            FamilyExtension::Ltx(v) => self.ltx = Some(v),
            FamilyExtension::Svd(v) => self.svd = Some(v),
            FamilyExtension::Pulid(v) => self.pulid = Some(v),
            FamilyExtension::SeedVr2(v) => self.seedvr2 = Some(v),
            FamilyExtension::Wan(v) => self.wan = Some(v),
            FamilyExtension::Krea(v) => self.krea = Some(v),
            FamilyExtension::Vector(v) => self.vector = Some(v),
        }
    }

    /// Mutable access to the MOSS-Image extension block, initializing with defaults if absent.
    pub fn moss_image_mut(&mut self) -> &mut MossImageExtension {
        self.moss_image.get_or_insert_with(Default::default)
    }

    /// Mutable access to the FLUX.3 extension block, initializing with defaults if absent.
    pub fn flux3_mut(&mut self) -> &mut Flux3Extension {
        self.flux3.get_or_insert_with(Default::default)
    }

    /// Mutable access to the Ideogram 4.6 extension block, initializing with defaults if absent.
    pub fn ideogram_4_6_mut(&mut self) -> &mut Ideogram46Extension {
        self.ideogram_4_6.get_or_insert_with(Default::default)
    }

    /// Mutable access to the MiniMax-H3 extension block, initializing with defaults if absent.
    pub fn h3_mut(&mut self) -> &mut H3Extension {
        self.h3.get_or_insert_with(Default::default)
    }

    /// Mutable access to the LTX extension block, initializing with defaults if absent.
    pub fn ltx_mut(&mut self) -> &mut LtxExtension {
        self.ltx.get_or_insert_with(Default::default)
    }

    /// Mutable access to the SVD extension block, initializing with defaults if absent.
    pub fn svd_mut(&mut self) -> &mut SvdExtension {
        self.svd.get_or_insert_with(Default::default)
    }

    /// Mutable access to the PuLID extension block, initializing with defaults if absent.
    pub fn pulid_mut(&mut self) -> &mut PulidExtension {
        self.pulid.get_or_insert_with(Default::default)
    }

    /// Mutable access to the SeedVR2 extension block, initializing with defaults if absent.
    pub fn seedvr2_mut(&mut self) -> &mut SeedVr2Extension {
        self.seedvr2.get_or_insert_with(Default::default)
    }

    /// Mutable access to the Wan extension block, initializing with defaults if absent.
    pub fn wan_mut(&mut self) -> &mut WanExtension {
        self.wan.get_or_insert_with(Default::default)
    }

    /// Mutable access to the Krea extension block, initializing with defaults if absent.
    pub fn krea_mut(&mut self) -> &mut KreaExtension {
        self.krea.get_or_insert_with(Default::default)
    }

    /// Mutable access to the vector extension block, initializing with defaults if absent.
    pub fn vector_mut(&mut self) -> &mut VectorExtension {
        self.vector.get_or_insert_with(Default::default)
    }

    /// Exhaustive non-finite float check across every family extension slot.
    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self {
            moss_image,
            flux3,
            ideogram_4_6,
            h3,
            ltx,
            svd,
            pulid,
            seedvr2,
            wan,
            krea,
            vector,
        } = self;
        if let Some(v) = moss_image
            .as_ref()
            .and_then(MossImageExtension::first_nonfinite_float)
        {
            return Some(v);
        }
        if let Some(v) = flux3
            .as_ref()
            .and_then(Flux3Extension::first_nonfinite_float)
        {
            return Some(v);
        }
        if let Some(v) = ideogram_4_6
            .as_ref()
            .and_then(Ideogram46Extension::first_nonfinite_float)
        {
            return Some(v);
        }
        if let Some(v) = h3.as_ref().and_then(H3Extension::first_nonfinite_float) {
            return Some(v);
        }
        if let Some(v) = ltx.as_ref().and_then(LtxExtension::first_nonfinite_float) {
            return Some(v);
        }
        if let Some(v) = svd.as_ref().and_then(SvdExtension::first_nonfinite_float) {
            return Some(v);
        }
        if let Some(v) = pulid
            .as_ref()
            .and_then(PulidExtension::first_nonfinite_float)
        {
            return Some(v);
        }
        if let Some(v) = seedvr2
            .as_ref()
            .and_then(SeedVr2Extension::first_nonfinite_float)
        {
            return Some(v);
        }
        if let Some(v) = wan.as_ref().and_then(WanExtension::first_nonfinite_float) {
            return Some(v);
        }
        if let Some(v) = krea.as_ref().and_then(KreaExtension::first_nonfinite_float) {
            return Some(v);
        }
        vector
            .as_ref()
            .and_then(VectorExtension::first_nonfinite_float)
    }
}
