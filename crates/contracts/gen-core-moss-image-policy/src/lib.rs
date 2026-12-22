//! Portable MOSS-Image option resolution. This crate owns the native and browser policy rules;
//! it has no generator, tensor, filesystem, or host dependencies.

use std::borrow::Cow;

pub use gen_core_pag_policy::{
    PagCapability, PagConfig, PagExecutionReport, PagResolved, DEFAULT_PAG_MAX_SCALE,
};
use serde::{Deserialize, Serialize};

pub const MOSS_IMAGE_NUM_BLOCKS: u32 = 42;
pub const MOSS_IMAGE_DEFAULT_PAG_LAYERS: &[u32] = &[20];

/// Published MOSS-Image PAG capability (42 DiT blocks `0..42`, curated default `[20]`).
pub fn moss_image_pag_capability() -> PagCapability {
    PagCapability {
        num_blocks: MOSS_IMAGE_NUM_BLOCKS,
        block_domain: Cow::Borrowed("layers"),
        default_layers: MOSS_IMAGE_DEFAULT_PAG_LAYERS.to_vec(),
        default_start: 0.0,
        default_stop: 1.0,
        recommended_scale: 2.5,
        max_scale: DEFAULT_PAG_MAX_SCALE,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MossPolicyError(Cow<'static, str>);
impl MossPolicyError {
    pub fn message(&self) -> &str {
        &self.0
    }
}
impl std::fmt::Display for MossPolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MOSS-Image: {}", self.0)
    }
}
impl std::error::Error for MossPolicyError {}
type Result<T> = std::result::Result<T, MossPolicyError>;

fn require(condition: bool, message: &'static str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(MossPolicyError(Cow::Borrowed(message)))
    }
}

fn effective_pag_config<'a>(
    request_pag: Option<&'a PagConfig>,
    options_pag: Option<&'a PagConfig>,
) -> Result<Option<&'a PagConfig>> {
    match (request_pag, options_pag) {
        (None, None) => Ok(None),
        (Some(p), None) | (None, Some(p)) => Ok(Some(p)),
        (Some(a), Some(b)) if a == b => Ok(Some(a)),
        (Some(_), Some(_)) => Err(MossPolicyError(Cow::Borrowed(
            "conflicting top-level pag and moss_image.pag controls",
        ))),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MossImageVariant {
    Base,
    Sft,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MossDmdPrecision {
    #[default]
    UnmergedBf16,
    FullFp32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MossImageAcceleration {
    #[default]
    Off,
    Dmd(MossDmdPrecision),
    Turbo4Fp32,
    Turbo4Bf16,
    Turbo8Bf16,
    Turbo8Fp32,
    /// data-archetype's eight-step DMD2 LoRA: a clean estimate re-noised with fresh noise at every
    /// step, on its own flow shift.
    Dmd2Bf16,
}

impl MossImageAcceleration {
    /// CFG scale (`guidance`) of this mode when the request sets none: the published scale for
    /// ordinary sampling, CFG off (`1.0`) for the distilled turbo flows, and no guidance (`0.0`) for
    /// DMD's fixed step codes.
    pub const fn default_guidance(self) -> f32 {
        match self {
            Self::Off => 3.0,
            Self::Dmd(_) => 0.0,
            Self::Turbo4Fp32
            | Self::Turbo4Bf16
            | Self::Turbo8Bf16
            | Self::Turbo8Fp32
            | Self::Dmd2Bf16 => 1.0,
        }
    }

    /// Whether this mode replaces the transformer or promotes its weights to FP32. An imported
    /// transformer cannot run one: its weights would be discarded or expanded. The other modes run
    /// whatever base projections are loaded, adding any low-rank residual unmerged.
    pub const fn is_full_fp32(self) -> bool {
        matches!(
            self,
            Self::Dmd(MossDmdPrecision::FullFp32) | Self::Turbo4Fp32 | Self::Turbo8Fp32
        )
    }
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum AccelerationWire {
    Off,
    Turbo4Fp32,
    Turbo4Bf16,
    Turbo8Bf16,
    Turbo8Fp32,
    Dmd2Bf16,
    UnmergedBf16,
    FullFp32,
}
impl Serialize for MossImageAcceleration {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Off => AccelerationWire::Off,
            Self::Turbo4Fp32 => AccelerationWire::Turbo4Fp32,
            Self::Turbo4Bf16 => AccelerationWire::Turbo4Bf16,
            Self::Turbo8Bf16 => AccelerationWire::Turbo8Bf16,
            Self::Turbo8Fp32 => AccelerationWire::Turbo8Fp32,
            Self::Dmd2Bf16 => AccelerationWire::Dmd2Bf16,
            Self::Dmd(MossDmdPrecision::UnmergedBf16) => AccelerationWire::UnmergedBf16,
            Self::Dmd(MossDmdPrecision::FullFp32) => AccelerationWire::FullFp32,
        }
        .serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for MossImageAcceleration {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        Ok(match AccelerationWire::deserialize(deserializer)? {
            AccelerationWire::Off => Self::Off,
            AccelerationWire::Turbo4Fp32 => Self::Turbo4Fp32,
            AccelerationWire::Turbo4Bf16 => Self::Turbo4Bf16,
            AccelerationWire::Turbo8Bf16 => Self::Turbo8Bf16,
            AccelerationWire::Turbo8Fp32 => Self::Turbo8Fp32,
            AccelerationWire::Dmd2Bf16 => Self::Dmd2Bf16,
            AccelerationWire::UnmergedBf16 => Self::Dmd(MossDmdPrecision::UnmergedBf16),
            AccelerationWire::FullFp32 => Self::Dmd(MossDmdPrecision::FullFp32),
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MossSkipLayerGuidance {
    pub layers: Vec<u32>,
    pub scale: f32,
    pub start: f32,
    pub stop: f32,
}
impl MossSkipLayerGuidance {
    pub fn validate(&self) -> Result<()> {
        validate_layers(&self.layers)?;
        require(
            self.scale.is_finite()
                && self.scale >= 0.0
                && self.start.is_finite()
                && self.stop.is_finite()
                && 0.0 <= self.start
                && self.start <= self.stop
                && self.stop <= 1.0,
            "SLG requires nonnegative scale and 0 <= start <= stop <= 1",
        )
    }
}
impl Serialize for MossSkipLayerGuidance {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        // Preserve the native serializer's resolver order: nonfinite MOSS controls precede
        // invalid skip layers, then SLG range checks.
        MossImageResolved::resolve(
            MossImageVariant::Sft,
            &MossPolicyRequest {
                moss_image: Some(MossImageOptions {
                    slg: Some(self.clone()),
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .map_err(serde::ser::Error::custom)?;
        #[derive(Serialize)]
        struct Wire<'a> {
            layers: &'a [u32],
            scale: f32,
            start: f32,
            stop: f32,
        }
        Wire {
            layers: &self.layers,
            scale: self.scale,
            start: self.start,
            stop: self.stop,
        }
        .serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for MossSkipLayerGuidance {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            layers: Vec<u32>,
            scale: f32,
            start: f32,
            stop: f32,
        }
        let wire = Wire::deserialize(deserializer)?;
        let value = Self {
            layers: wire.layers,
            scale: wire.scale,
            start: wire.start,
            stop: wire.stop,
        };
        value
            .validate()
            .map_err(|_| serde::de::Error::custom("invalid MOSS SLG controls"))?;
        Ok(value)
    }
}

/// ComfyUI's MOSS-Image prompt-enhancer system prompt (the `Text (System prompt)` node of the
/// MOSS templates): it turns a short idea into the long finished-image captions MOSS-Image was
/// trained on.
pub const MOSS_PROMPT_ENHANCER_SYSTEM_PROMPT: &str = "You turn a user's image idea into one detailed caption for a text-to-image model. The model learned from captions that describe finished images, so write the caption as a description of the image itself, not as instructions.\n\nKeep the request\n- Keep everything the user specified: subjects, counts, actions, relationships, medium, style, mood, colors and anything they excluded. Never contradict or drop it.\n- Fill in what they left open with concrete visual choices: setting, composition and framing, viewpoint, lighting, materials and textures, color palette, and the artistic medium.\n- Describe only what can be seen. Leave out sounds, smells, backstory and intentions.\n- Do not invent real-world facts the user did not give, such as specific dates, prices, names or specifications.\n\nText in the image\n- Quote every piece of visible text exactly, in double quotes. Keep the user's wording, language, spelling, capitalization, punctuation and line breaks; never translate it.\n- If the user asks for a designed image (poster, cover, menu, label, sign, infographic) without giving its text, write short, specific copy that fits instead of placeholders.\n- Describe where each text sits and how it looks: position, reading order, alignment, line breaks, relative size, font style, color and spacing.\n- Do not mention watermarks or artist signatures.\n\nWriting\n- Write in English, in plain prose: one to three paragraphs, usually 80 to 200 words, longer only when there is a lot of text to place.\n- Open with the medium and the main subject, then the setting and composition, then lighting, colors and finer details.\n- Give positions with words such as left, right, top, bottom, foreground and background. No coordinates, lists, headings, JSON or Markdown.\n- No quality keywords such as \"masterpiece\", \"best quality\", \"8k\" or \"highly detailed\", and no negative prompt.\n\nReply with the caption only: no title, introduction, explanation or surrounding quotes.";
/// ComfyUI's MOSS template sampling (its `TextGenerate` node): temperature `0.7`, top-k `64`,
/// top-p `0.95`, min-p `0.05`, no repetition or presence penalty, a `4096`-token budget.
pub const MOSS_PROMPT_ENHANCER_TEMPERATURE: f32 = 0.7;
pub const MOSS_PROMPT_ENHANCER_TOP_K: u32 = 64;
pub const MOSS_PROMPT_ENHANCER_TOP_P: f32 = 0.95;
pub const MOSS_PROMPT_ENHANCER_MIN_P: f32 = 0.05;
pub const MOSS_PROMPT_ENHANCER_MAX_TOKENS: u32 = 4096;
/// The largest generation budget a request may ask for (ComfyUI's `max_length` range).
pub const MOSS_PROMPT_ENHANCER_MAX_TOKENS_LIMIT: u32 = 32768;

/// MOSS's own prompt-enhancer knobs. Switching it on, its temperature and its token budget are
/// the shared request fields (`enhance_prompt`, `enhance_temperature`, `enhance_max_tokens`);
/// these are the rest of ComfyUI's `TextGenerate` settings, every one editable, plus the
/// recorded captions that replay a finished render without generating again.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MossPromptEnhancer {
    /// Captions an earlier render wrote, one per prompt. When present the job encodes them as
    /// they are and generates nothing (replay); empty generates new ones.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub captions: Vec<String>,
    /// `None` is [`MOSS_PROMPT_ENHANCER_SYSTEM_PROMPT`]; an empty string sends no system turn.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// `false` decodes greedily (ComfyUI's sampling mode `off`).
    pub sampling: bool,
    /// `0` keeps every token.
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    /// `None` derives the sampling seed from the render's seed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Let the model reason in a `<think>` block first; only the text after it is the caption.
    pub thinking: bool,
}
impl Default for MossPromptEnhancer {
    fn default() -> Self {
        Self {
            captions: Vec::new(),
            system_prompt: None,
            sampling: true,
            top_k: MOSS_PROMPT_ENHANCER_TOP_K,
            top_p: MOSS_PROMPT_ENHANCER_TOP_P,
            min_p: MOSS_PROMPT_ENHANCER_MIN_P,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            seed: None,
            thinking: false,
        }
    }
}
impl MossPromptEnhancer {
    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        [
            ("moss_image.prompt_enhancer.top_p", self.top_p),
            ("moss_image.prompt_enhancer.min_p", self.min_p),
            (
                "moss_image.prompt_enhancer.repetition_penalty",
                self.repetition_penalty,
            ),
            (
                "moss_image.prompt_enhancer.presence_penalty",
                self.presence_penalty,
            ),
        ]
        .into_iter()
        .find(|(_, v)| !v.is_finite())
    }
    /// Structural limits only: a probability outside `[0, 1]` or a non-positive repetition
    /// divisor has no meaning; every value inside them is the user's to try.
    pub fn validate(&self) -> Result<()> {
        require(
            self.first_nonfinite_float().is_none(),
            "nonfinite MOSS prompt-enhancer control",
        )?;
        require(
            (0.0..=1.0).contains(&self.top_p),
            "prompt_enhancer.top_p must be in 0..=1",
        )?;
        require(
            (0.0..=1.0).contains(&self.min_p),
            "prompt_enhancer.min_p must be in 0..=1",
        )?;
        require(
            self.repetition_penalty > 0.0,
            "prompt_enhancer.repetition_penalty must be positive",
        )?;
        require(
            self.captions.iter().all(|c| !c.trim().is_empty()),
            "prompt_enhancer.captions must not be blank",
        )
    }
    /// The system turn this request sends, if any.
    pub fn effective_system_prompt(&self) -> Option<&str> {
        match self.system_prompt.as_deref() {
            None => Some(MOSS_PROMPT_ENHANCER_SYSTEM_PROMPT),
            Some("") => None,
            Some(prompt) => Some(prompt),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MossImageOptions {
    pub acceleration: MossImageAcceleration,
    pub max_sequence_length: u32,
    pub uncond_skip_layers: Option<Vec<u32>>,
    /// The fraction of the schedule (`0 <= start <= stop <= 1`) in which `uncond_skip_layers`
    /// are skipped from the unconditional CFG pass: ComfyUI's SkipLayerGuidanceDiTSimple window.
    /// Absent, the window follows `slg` (or the whole schedule), as before it existed.
    pub uncond_skip_start: Option<f32>,
    pub uncond_skip_stop: Option<f32>,
    pub slg: Option<MossSkipLayerGuidance>,
    pub pag: Option<PagConfig>,
    pub training_shift: Option<f32>,
    /// The prompt enhancer's own knobs; `None` is every default.
    pub prompt_enhancer: Option<MossPromptEnhancer>,
}
impl Default for MossImageOptions {
    fn default() -> Self {
        Self {
            acceleration: MossImageAcceleration::Off,
            max_sequence_length: 4096,
            uncond_skip_layers: None,
            uncond_skip_start: None,
            uncond_skip_stop: None,
            slg: None,
            pag: None,
            training_shift: None,
            prompt_enhancer: None,
        }
    }
}
impl MossImageOptions {
    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        if let Some(x) = self.training_shift.filter(|x| !x.is_finite()) {
            return Some(("moss_image.training_shift", x));
        }
        if let Some(x) = self.uncond_skip_start.filter(|x| !x.is_finite()) {
            return Some(("moss_image.uncond_skip_start", x));
        }
        if let Some(x) = self.uncond_skip_stop.filter(|x| !x.is_finite()) {
            return Some(("moss_image.uncond_skip_stop", x));
        }
        if let Some(slg) = &self.slg {
            for (name, value) in [
                ("moss_image.slg.scale", slg.scale),
                ("moss_image.slg.start", slg.start),
                ("moss_image.slg.stop", slg.stop),
            ] {
                if !value.is_finite() {
                    return Some((name, value));
                }
            }
        }
        if let Some(x) = self
            .prompt_enhancer
            .as_ref()
            .and_then(MossPromptEnhancer::first_nonfinite_float)
        {
            return Some(x);
        }
        if let Some(pag) = &self.pag {
            let PagConfig {
                scale,
                layers: _,
                start,
                stop,
                adaptive_scale,
            } = pag;
            if !scale.is_finite() {
                return Some(("moss_image.pag.scale", *scale));
            }
            if let Some(x) = start.filter(|x| !x.is_finite()) {
                return Some(("moss_image.pag.start", x));
            }
            if let Some(x) = stop.filter(|x| !x.is_finite()) {
                return Some(("moss_image.pag.stop", x));
            }
            if let Some(x) = adaptive_scale.filter(|x| !x.is_finite()) {
                return Some(("moss_image.pag.adaptive_scale", x));
            }
        }
        None
    }
    /// The requested unconditional-skip window; an absent bound is the schedule's edge.
    pub fn uncond_skip_window(&self) -> Option<(f32, f32)> {
        (self.uncond_skip_start.is_some() || self.uncond_skip_stop.is_some()).then(|| {
            (
                self.uncond_skip_start.unwrap_or(0.0),
                self.uncond_skip_stop.unwrap_or(1.0),
            )
        })
    }
    pub fn validate(&self) -> Result<()> {
        require(
            self.first_nonfinite_float().is_none(),
            "nonfinite MOSS control",
        )?;
        require(
            (1..=4096).contains(&self.max_sequence_length),
            "context limit must be in 1..=4096",
        )?;
        if let Some(layers) = &self.uncond_skip_layers {
            validate_layers(layers)?;
        }
        self.uncond_skip_window().map(validate_window).transpose()?;
        if let Some(slg) = &self.slg {
            slg.validate()?;
        }
        if let Some(enhancer) = &self.prompt_enhancer {
            enhancer.validate()?;
        }
        if let Some(pag) = &self.pag {
            moss_image_pag_capability()
                .resolve(Some(pag))
                .map_err(|e| MossPolicyError(Cow::Owned(e.to_string())))?;
        }
        Ok(())
    }
}
impl Serialize for MossImageOptions {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        MossImageResolved::resolve(
            MossImageVariant::Sft,
            &MossPolicyRequest {
                moss_image: Some(self.clone()),
                ..Default::default()
            },
        )
        .map_err(serde::ser::Error::custom)?;
        #[derive(Serialize)]
        struct Wire<'a> {
            acceleration: MossImageAcceleration,
            max_sequence_length: u32,
            uncond_skip_layers: &'a Option<Vec<u32>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            uncond_skip_start: Option<f32>,
            #[serde(skip_serializing_if = "Option::is_none")]
            uncond_skip_stop: Option<f32>,
            slg: &'a Option<MossSkipLayerGuidance>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pag: &'a Option<PagConfig>,
            training_shift: Option<f32>,
            #[serde(skip_serializing_if = "Option::is_none")]
            prompt_enhancer: &'a Option<MossPromptEnhancer>,
        }
        Wire {
            acceleration: self.acceleration,
            max_sequence_length: self.max_sequence_length,
            uncond_skip_layers: &self.uncond_skip_layers,
            uncond_skip_start: self.uncond_skip_start,
            uncond_skip_stop: self.uncond_skip_stop,
            slg: &self.slg,
            pag: &self.pag,
            training_shift: self.training_shift,
            prompt_enhancer: &self.prompt_enhancer,
        }
        .serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for MossImageOptions {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        fn context() -> u32 {
            4096
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            #[serde(default)]
            acceleration: MossImageAcceleration,
            #[serde(default = "context")]
            max_sequence_length: u32,
            #[serde(default)]
            uncond_skip_layers: Option<Vec<u32>>,
            #[serde(default)]
            uncond_skip_start: Option<f32>,
            #[serde(default)]
            uncond_skip_stop: Option<f32>,
            #[serde(default)]
            slg: Option<MossSkipLayerGuidance>,
            #[serde(default)]
            pag: Option<PagConfig>,
            #[serde(default)]
            training_shift: Option<f32>,
            #[serde(default)]
            prompt_enhancer: Option<MossPromptEnhancer>,
        }
        let wire = Wire::deserialize(deserializer)?;
        let value = Self {
            acceleration: wire.acceleration,
            max_sequence_length: wire.max_sequence_length,
            uncond_skip_layers: wire.uncond_skip_layers,
            uncond_skip_start: wire.uncond_skip_start,
            uncond_skip_stop: wire.uncond_skip_stop,
            slg: wire.slg,
            pag: wire.pag,
            training_shift: wire.training_shift,
            prompt_enhancer: wire.prompt_enhancer,
        };
        MossImageResolved::resolve(
            MossImageVariant::Sft,
            &MossPolicyRequest {
                moss_image: Some(value.clone()),
                ..Default::default()
            },
        )
        .map_err(serde::de::Error::custom)?;
        Ok(value)
    }
}

/// The MOSS fields of a generation request. Presence flags represent non-MOSS carriers rejected
/// by this family; a native adapter checks its full request's other float controls first.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MossPolicyRequest {
    pub width: u32,
    pub height: u32,
    pub count: u32,
    pub steps: Option<u32>,
    pub guidance: Option<f32>,
    pub scheduler_shift: Option<f32>,
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    pub guidance_method: Option<String>,
    pub guidance_eta: Option<f32>,
    pub guidance_momentum: Option<f32>,
    pub guidance_norm_threshold: Option<f32>,
    pub true_cfg: Option<f32>,
    pub timestep_to_start_cfg: Option<u32>,
    pub cfg_interval: Option<(f32, f32)>,
    pub phases_present: bool,
    pub conditioning_present: bool,
    pub negative_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pag: Option<PagConfig>,
    pub moss_image: Option<MossImageOptions>,
}
impl Default for MossPolicyRequest {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            count: 1,
            steps: None,
            guidance: None,
            scheduler_shift: None,
            sampler: None,
            scheduler: None,
            guidance_method: None,
            guidance_eta: None,
            guidance_momentum: None,
            guidance_norm_threshold: None,
            true_cfg: None,
            timestep_to_start_cfg: None,
            cfg_interval: None,
            phases_present: false,
            conditioning_present: false,
            negative_prompt: None,
            pag: None,
            moss_image: None,
        }
    }
}
impl MossPolicyRequest {
    fn has_nonfinite_float(&self) -> bool {
        [
            self.guidance,
            self.scheduler_shift,
            self.guidance_eta,
            self.guidance_momentum,
            self.guidance_norm_threshold,
            self.true_cfg,
            self.cfg_interval.map(|v| v.0),
            self.cfg_interval.map(|v| v.1),
        ]
        .into_iter()
        .flatten()
        .any(|v| !v.is_finite())
            || self
                .pag
                .as_ref()
                .and_then(PagConfig::first_nonfinite_float)
                .is_some()
    }
}

/// Flow shift the DMD2 LoRA was distilled on: `exp(1.5)`.
pub const MOSS_DMD2_SHIFT: f32 = 4.481_689;
/// The sampler the DMD2 LoRA was distilled for, and its default: jump to the clean estimate, then
/// re-noise with fresh noise.
pub const MOSS_DMD2_SAMPLER: &str = "lcm";
/// Samplers and schedulers every MOSS checkpoint offers, Base, SFT and imported fine-tunes alike.
pub const MOSS_SAMPLERS: &[&str] = &["euler", "er_sde", "lcm"];
pub const MOSS_SCHEDULERS: &[&str] = &[
    "moss_training_grid",
    "simple",
    "beta",
    "normal",
    "sgm_uniform",
];

#[derive(Clone, Debug, PartialEq)]
pub struct MossImageResolved {
    pub variant: MossImageVariant,
    pub acceleration: MossImageAcceleration,
    pub steps: u32,
    pub guidance: f32,
    pub shift: f32,
    pub training_shift: f32,
    /// Non-default sampling choices; omission preserves old receipts.
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    pub max_sequence_length: u32,
    pub uncond_skip_layers: Vec<u32>,
    /// The unconditional-skip window when one was given; omission preserves old receipts (the
    /// window then follows `slg`, or the whole schedule).
    pub uncond_skip_window: Option<(f32, f32)>,
    pub slg: Option<MossSkipLayerGuidance>,
    pub pag: Option<PagResolved>,
}
impl MossImageResolved {
    pub fn resolve(variant: MossImageVariant, request: &MossPolicyRequest) -> Result<Self> {
        let options = request.moss_image.clone().unwrap_or_default();
        require(
            options.first_nonfinite_float().is_none(),
            "nonfinite MOSS control",
        )?;
        require(!request.has_nonfinite_float(), "nonfinite request control")?;
        require(
            request.width > 0
                && request.height > 0
                && request.width.is_multiple_of(16)
                && request.height.is_multiple_of(16),
            "dimensions must be positive multiples of 16",
        )?;
        require(request.count > 0, "image count must be positive")?;
        require(
            (1..=4096).contains(&options.max_sequence_length),
            "context limit must be in 1..=4096",
        )?;
        require(
            !request.conditioning_present,
            "reference/edit/control conditioning is not supported",
        )?;
        let dmd2 = options.acceleration == MossImageAcceleration::Dmd2Bf16;
        require(
            request
                .sampler
                .as_deref()
                .is_none_or(|v| MOSS_SAMPLERS.contains(&v)),
            "unsupported MOSS sampler",
        )?;
        require(
            request
                .scheduler
                .as_deref()
                .is_none_or(|v| MOSS_SCHEDULERS.contains(&v)),
            "unsupported MOSS scheduler",
        )?;
        require(
            request.true_cfg.is_none()
                && request.timestep_to_start_cfg.is_none()
                && request.cfg_interval.is_none()
                && !request.phases_present,
            "generic CFG scheduling and phases are not MOSS controls",
        )?;
        require(
            request
                .guidance_method
                .as_deref()
                .is_none_or(|v| v == "cfg")
                && request.guidance_eta.is_none()
                && request.guidance_momentum.is_none()
                && request.guidance_norm_threshold.is_none(),
            "only published MOSS CFG/SLG guidance is supported",
        )?;
        let accelerated = matches!(options.acceleration, MossImageAcceleration::Dmd(_));
        let turbo4 = matches!(
            options.acceleration,
            MossImageAcceleration::Turbo4Bf16 | MossImageAcceleration::Turbo4Fp32
        );
        let turbo8 = matches!(
            options.acceleration,
            MossImageAcceleration::Turbo8Bf16 | MossImageAcceleration::Turbo8Fp32
        );
        let steps = request.steps.unwrap_or(if turbo4 {
            4
        } else if accelerated || turbo8 || dmd2 {
            8
        } else {
            50
        });
        let guidance = request
            .guidance
            .unwrap_or(options.acceleration.default_guidance());
        let shift = request
            .scheduler_shift
            .unwrap_or(if dmd2 { MOSS_DMD2_SHIFT } else { 5.0 });
        let training_shift = options.training_shift.unwrap_or(1.0);
        require(
            guidance.is_finite()
                && guidance >= 0.0
                && shift.is_finite()
                && shift > 0.0
                && training_shift > 0.0,
            "guidance must be nonnegative and shifts positive",
        )?;
        require(steps > 0, "steps must be positive")?;
        if let Some(layers) = &options.uncond_skip_layers {
            validate_layers(layers)?;
        }
        let uncond_skip_window = options.uncond_skip_window();
        uncond_skip_window.map(validate_window).transpose()?;
        if let Some(slg) = &options.slg {
            slg.validate()?;
        }
        if accelerated {
            require(
                (1..=8).contains(&steps),
                "DMD steps must select a trained prefix in 1..=8",
            )?;
            require(
                request.guidance.is_none_or(|g| g == 0.0)
                    && request.negative_prompt.as_deref().is_none_or(str::is_empty),
                "DMD does not support CFG or negative prompts",
            )?;
            require(
                request.sampler.is_none()
                    && request.scheduler.is_none()
                    && request.scheduler_shift.is_none()
                    && options.training_shift.is_none()
                    && options.slg.is_none()
                    && options.uncond_skip_layers.is_none()
                    && uncond_skip_window.is_none()
                    && request.guidance_method.is_none(),
                "DMD uses fixed step codes, no Euler, layer skipping or SLG",
            )?;
        }
        // The 4-step, 8-step and DMD2 LoRAs run the ordinary flow sampler. Their published
        // settings (CFG 1, their own shift, training shift 1, no SLG or skipped layers) are only
        // defaults: every control stays adjustable, so a user can try CFG, SLG, PAG or another
        // shift or step count on top of the acceleration.
        if turbo4 {
            require(
                variant == MossImageVariant::Sft,
                "four-step turbo requires the exact SFT parent",
            )?;
        }
        let pag = match effective_pag_config(request.pag.as_ref(), options.pag.as_ref())? {
            Some(cfg) => {
                let resolved = moss_image_pag_capability()
                    .resolve(Some(cfg))
                    .map_err(|e| MossPolicyError(Cow::Owned(e.to_string())))?;
                (resolved.scale > 0.0).then_some(resolved)
            }
            None => None,
        };
        Ok(Self {
            variant,
            acceleration: options.acceleration,
            steps,
            guidance,
            shift,
            training_shift,
            // DMD2's own defaults are neither Euler nor the training grid, so it records both
            // choices as given and only fills in an absent sampler.
            sampler: if dmd2 {
                request.sampler.clone().or(Some(MOSS_DMD2_SAMPLER.into()))
            } else {
                request.sampler.clone().filter(|v| v != "euler")
            },
            scheduler: request
                .scheduler
                .clone()
                .filter(|v| dmd2 || v != "moss_training_grid"),
            max_sequence_length: options.max_sequence_length,
            // Layer 22 leaves the unconditional pass by default in every flow mode. The 4-step,
            // 8-step and DMD2 modes default to CFG 1, which runs no unconditional pass, so the
            // default only takes effect once a user raises CFG (as the Serenity recipe does).
            uncond_skip_layers: if accelerated {
                vec![]
            } else {
                options.uncond_skip_layers.unwrap_or_else(|| vec![22])
            },
            uncond_skip_window,
            slg: options.slg,
            pag,
        })
    }

    pub fn validate(&self) -> Result<()> {
        // Every mode but DMD's fixed step codes samples on a flow schedule with its own shifts and
        // skipped layers, so those are replayed; DMD has none of them.
        let ordinary = !matches!(self.acceleration, MossImageAcceleration::Dmd(_));
        let expected = Self::resolve(
            self.variant,
            &MossPolicyRequest {
                steps: Some(self.steps),
                guidance: Some(self.guidance),
                scheduler_shift: ordinary.then_some(self.shift),
                sampler: self.sampler.clone(),
                scheduler: self.scheduler.clone(),
                pag: self.pag.as_ref().map(PagResolved::to_config),
                moss_image: Some(MossImageOptions {
                    acceleration: self.acceleration,
                    max_sequence_length: self.max_sequence_length,
                    uncond_skip_layers: ordinary.then(|| self.uncond_skip_layers.clone()),
                    uncond_skip_start: self.uncond_skip_window.map(|w| w.0),
                    uncond_skip_stop: self.uncond_skip_window.map(|w| w.1),
                    slg: self.slg.clone(),
                    pag: None,
                    training_shift: ordinary.then_some(self.training_shift),
                    prompt_enhancer: None,
                }),
                ..Default::default()
            },
        )?;
        require(
            *self == expected,
            "resolved controls are inconsistent with their execution mode",
        )
    }

    /// Whether SLG's skipped-layer pass runs at this step.
    pub fn skipping_active(&self, step: usize, actual_steps: usize) -> bool {
        let window = self.slg.as_ref().map(|s| (s.start, s.stop));
        in_window(window.unwrap_or((0.0, 1.0)), step, actual_steps)
    }

    /// Whether `uncond_skip_layers` leave the unconditional pass at this step: its own window,
    /// else SLG's (the coupling before the window existed), else the whole schedule.
    pub fn uncond_skipping_active(&self, step: usize, actual_steps: usize) -> bool {
        let window = self
            .uncond_skip_window
            .or_else(|| self.slg.as_ref().map(|s| (s.start, s.stop)));
        in_window(window.unwrap_or((0.0, 1.0)), step, actual_steps)
    }

    pub fn pag_step_scale(&self, step: usize, actual_steps: usize) -> f32 {
        self.pag
            .as_ref()
            .map_or(0.0, |pag| pag.step_scale(step, actual_steps))
    }
}
impl Serialize for MossImageResolved {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.validate().map_err(serde::ser::Error::custom)?;
        #[derive(Serialize)]
        struct Wire<'a> {
            variant: MossImageVariant,
            acceleration: MossImageAcceleration,
            steps: u32,
            guidance: f32,
            shift: f32,
            training_shift: f32,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            sampler: Option<String>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            scheduler: Option<String>,
            max_sequence_length: u32,
            uncond_skip_layers: &'a [u32],
            #[serde(skip_serializing_if = "Option::is_none")]
            uncond_skip_start: Option<f32>,
            #[serde(skip_serializing_if = "Option::is_none")]
            uncond_skip_stop: Option<f32>,
            slg: &'a Option<MossSkipLayerGuidance>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pag: &'a Option<PagResolved>,
        }
        Wire {
            variant: self.variant,
            acceleration: self.acceleration,
            steps: self.steps,
            guidance: self.guidance,
            shift: self.shift,
            training_shift: self.training_shift,
            sampler: self.sampler.clone(),
            scheduler: self.scheduler.clone(),
            max_sequence_length: self.max_sequence_length,
            uncond_skip_layers: &self.uncond_skip_layers,
            uncond_skip_start: self.uncond_skip_window.map(|w| w.0),
            uncond_skip_stop: self.uncond_skip_window.map(|w| w.1),
            slg: &self.slg,
            pag: &self.pag,
        }
        .serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for MossImageResolved {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            variant: MossImageVariant,
            acceleration: MossImageAcceleration,
            steps: u32,
            guidance: f32,
            shift: f32,
            training_shift: f32,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            sampler: Option<String>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            scheduler: Option<String>,
            max_sequence_length: u32,
            uncond_skip_layers: Vec<u32>,
            #[serde(default)]
            uncond_skip_start: Option<f32>,
            #[serde(default)]
            uncond_skip_stop: Option<f32>,
            slg: Option<MossSkipLayerGuidance>,
            #[serde(default)]
            pag: Option<PagResolved>,
        }
        let wire = Wire::deserialize(deserializer)?;
        let value = Self {
            variant: wire.variant,
            acceleration: wire.acceleration,
            steps: wire.steps,
            guidance: wire.guidance,
            shift: wire.shift,
            training_shift: wire.training_shift,
            sampler: wire.sampler,
            scheduler: wire.scheduler,
            max_sequence_length: wire.max_sequence_length,
            uncond_skip_layers: wire.uncond_skip_layers,
            uncond_skip_window: wire.uncond_skip_start.zip(wire.uncond_skip_stop),
            slg: wire.slg,
            pag: wire.pag,
        };
        require(
            wire.uncond_skip_start.is_some() == wire.uncond_skip_stop.is_some(),
            "a resolved unconditional-skip window records both bounds",
        )
        .map_err(serde::de::Error::custom)?;
        value.validate().map_err(serde::de::Error::custom)?;
        Ok(value)
    }
}

fn validate_window((start, stop): (f32, f32)) -> Result<()> {
    require(
        start.is_finite() && stop.is_finite() && 0.0 <= start && start <= stop && stop <= 1.0,
        "the unconditional-skip window requires 0 <= start <= stop <= 1",
    )
}

fn in_window((start, stop): (f32, f32), step: usize, actual_steps: usize) -> bool {
    if actual_steps == 0 || step >= actual_steps {
        return false;
    }
    let fraction = step as f32 / actual_steps as f32;
    start <= fraction && fraction < stop
}

fn validate_layers(layers: &[u32]) -> Result<()> {
    require(
        layers.iter().all(|i| *i < 42),
        "skip layers must be zero-based indices in 0..42",
    )
}

/// Apply the author's edit defaults to a copy of the request. Other request fields remain intact.
///
/// The author's edit settings (ordinary sampling, 30 steps, CFG 4, shift 5, Euler on the training
/// grid, every layer in the unconditional branch, no SLG) are only defaults. The edit sampler runs
/// the same flow schedule as text-to-image, so every flow control stays adjustable: the 4-step,
/// 8-step and DMD2 LoRAs (with their own step count, CFG and shift defaults), any sampler and
/// scheduler, skip-layer guidance and unconditional skipped layers.
pub fn apply_edit_defaults(input: &MossPolicyRequest) -> Result<MossPolicyRequest> {
    let mut request = input.clone();
    let options = request.moss_image.get_or_insert_with(Default::default);
    // Structural: DMD's fixed step codes sample through its latent-mix dataspace, a recurrence the
    // edit sampler has no branch for. It walks a flow schedule only.
    require(
        !matches!(options.acceleration, MossImageAcceleration::Dmd(_)),
        "MOSS edit samples a flow schedule; DMD's fixed step codes have no edit sampler",
    )?;
    require(
        !input.conditioning_present,
        "MOSS edit references must be supplied once through typed edit inputs",
    )?;
    if let Some(cfg) = effective_pag_config(input.pag.as_ref(), options.pag.as_ref())? {
        moss_image_pag_capability()
            .resolve(Some(cfg))
            .map_err(|e| MossPolicyError(Cow::Owned(e.to_string())))?;
    }
    // Edit guides with every layer unless asked otherwise, in every mode.
    options.uncond_skip_layers.get_or_insert_with(Vec::new);
    if options.acceleration == MossImageAcceleration::Off {
        request.steps.get_or_insert(30);
        request.guidance.get_or_insert(4.0);
        request.scheduler_shift.get_or_insert(5.0);
    }
    // An accelerated edit keeps its LoRA's own steps, CFG and shift when the request sets none.
    Ok(request)
}
