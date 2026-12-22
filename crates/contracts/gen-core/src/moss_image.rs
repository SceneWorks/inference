//! Frozen MOSS-Image request and execution-receipt contracts carried by
//! [`crate::GenerationRequest`] and the [`Generator`](crate::Generator) MOSS entry points. No
//! tensors, model acquisition, or backend execution. The schedule, guidance, DMD and package
//! helpers live in `gen_core_moss_image::moss_image` (sc-27316). Source authority and precision
//! policies are recorded in `docs/models/moss-image.md`.

use gen_core_moss_image_policy as policy;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

// Shared byte authority for both native backends.
pub use crate::moss_image_assets::{
    moss_image_asset, verify_moss_image_asset, MossImageAssetIdentity, MOSS_IMAGE_ASSETS,
};
use crate::{Error, GenerationRequest, Image, Result};
pub use policy::{
    moss_image_pag_capability, MossPromptEnhancer, MOSS_DMD2_SAMPLER, MOSS_DMD2_SHIFT,
    MOSS_IMAGE_DEFAULT_PAG_LAYERS, MOSS_IMAGE_NUM_BLOCKS, MOSS_PROMPT_ENHANCER_MAX_TOKENS,
    MOSS_PROMPT_ENHANCER_MAX_TOKENS_LIMIT, MOSS_PROMPT_ENHANCER_MIN_P,
    MOSS_PROMPT_ENHANCER_SYSTEM_PROMPT, MOSS_PROMPT_ENHANCER_TEMPERATURE,
    MOSS_PROMPT_ENHANCER_TOP_K, MOSS_PROMPT_ENHANCER_TOP_P, MOSS_SAMPLERS, MOSS_SCHEDULERS,
};

pub const BASE_REPO: &str = "OpenMOSS-Team/MOSS-Image-Base";
pub const BASE_REVISION: &str = "1ceede80badddd6a7812069619edaa5633587192";
pub const SFT_REPO: &str = "OpenMOSS-Team/MOSS-Image-SFT";
pub const SFT_REVISION: &str = "fc5de0d56fc910cbca6f6625a70f5f582b26deb1";
pub const DMD_REPO: &str = "lodestones/MOSS-Image-SFT-8-steps-dmd";
pub const DMD_REVISION: &str = "5ff314b4c1470876b114b810146085db8a181a6e";
/// The same eight-step data-space distillation for the Base checkpoint and its fine-tunes.
pub const BASE_DMD_REPO: &str = "lodestones/MOSS-Image-Base-8-steps-dmd";
pub const BASE_DMD_REVISION: &str = "da05cb3b52899179e2bb5f7efe1058fefcbae21b";
/// data-archetype's DMD2 LoRA, distilled on Base and published for SFT and fine-tunes as well.
pub const DMD2_REPO: &str = "data-archetype/moss_image_base_dmd2";
pub const DMD2_REVISION: &str = "f36d91fc11a3135cf499504e57f2bc9a17a0c1dc";
pub const DMD2_LORA_COMPONENT: &str = "moss-dmd2-lora";
/// The recommended v2 release in its per-projection PEFT form. The ComfyUI file packs each
/// block's q/k/v LoRAs into one larger LoRA that makes the same weight change.
pub const DMD2_LORA_FILE: &str = "transformer_v2/adapter_model.safetensors";
/// Modules outside the transformer blocks that the DMD2 LoRA also adapts.
pub const DMD2_TRUNK_MODULES: [&str; 4] = [
    "time_embedding.0",
    "time_embedding.2",
    "shared_block_modulation",
    "video_head_modulation",
];
pub const PIPELINE_SHA256: &str =
    "1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31";
pub const LICENSE: &str = "Apache-2.0";
/// Optional immutable components. Include their exact pins and acceleration policy in cache keys.
/// Exact SFT snapshot supplying shared encoder/tokenizer/VAE/scheduler for either DiT variant.
pub const MOSS_SHARED_SNAPSHOT_COMPONENT: &str = "moss-shared-snapshot";
pub const TURBO4_REPO: &str = "akhaliq/MOSS-Image-SFT-4-steps";
pub const TURBO4_REVISION: &str = "2ded95c37a029360245926fe72e475e30039bbfb";
pub const TURBO4_TRANSFORMER_COMPONENT: &str = "moss-turbo4-transformer";
pub const TURBO4_LORA_COMPONENT: &str = "moss-turbo4-lora";
/// The frozen release name. At [`TURBO4_REVISION`] the repository's moving `lora.safetensors`
/// holds the same bytes, and the pinned merged transformer is this LoRA added to the SFT weights.
pub const TURBO4_LORA_FILE: &str = "moss_image_sft_4step_v2.0.safetensors";
pub const DMD_LORA_COMPONENT: &str = "moss-dmd-lora";
pub const DMD_TIME_COMPONENT: &str = "moss-dmd-time";
pub const DMD_DATASPACE_COMPONENT: &str = "moss-dmd-dataspace";
pub const DMD_TRANSFORMER_COMPONENT: &str = "moss-dmd-transformer";
/// Optional prompt-enhancer head: the stock Qwen3.5-9B checkpoint's `lm_head.weight`. MOSS's
/// `text_encoder/` is that checkpoint's body (byte-identical, `A_log`/`dt_bias` rounded to
/// bf16) without the head; attaching it lets the loaded encoder write the caption it encodes.
pub const PROMPT_ENHANCER_HEAD_COMPONENT: &str = "moss-prompt-enhancer-head";
pub const PROMPT_ENHANCER_HEAD_REPO: &str = "Qwen/Qwen3.5-9B";
pub const PROMPT_ENHANCER_HEAD_REVISION: &str = "c202236235762e1c871ad0ccb60c8ee5ba337b9a";
/// The stock shard that holds `lm_head.weight`; only that tensor is read from it.
pub const PROMPT_ENHANCER_HEAD_FILE: &str = "model.safetensors-00001-of-00004.safetensors";
pub const PROMPT_ENHANCER_HEAD_TENSOR: &str = "lm_head.weight";
pub const DMD_PROJECTIONS: [&str; 6] = ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"];
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MossImageVariant {
    Base,
    Sft,
}
impl MossImageVariant {
    pub fn provider_id(self) -> &'static str {
        match self {
            Self::Base => "moss_image_base",
            Self::Sft => "moss_image_sft",
        }
    }
    pub fn repository(self) -> &'static str {
        match self {
            Self::Base => BASE_REPO,
            Self::Sft => SFT_REPO,
        }
    }
    pub fn revision(self) -> &'static str {
        match self {
            Self::Base => BASE_REVISION,
            Self::Sft => SFT_REVISION,
        }
    }
    /// The published data-space DMD package distilled on this checkpoint.
    pub fn dmd_source(self) -> (&'static str, &'static str) {
        match self {
            Self::Base => (BASE_DMD_REPO, BASE_DMD_REVISION),
            Self::Sft => (DMD_REPO, DMD_REVISION),
        }
    }
    pub fn from_provider_id(id: &str) -> Option<Self> {
        match id {
            "moss_image_base" => Some(Self::Base),
            "moss_image_sft" => Some(Self::Sft),
            _ => None,
        }
    }
    pub fn validate_identity(self, repo: &str, revision: &str) -> Result<()> {
        require(
            repo == self.repository() && revision == self.revision(),
            "checkpoint identity differs from the frozen Base/SFT package",
        )
    }
}
/// The two author-published DMD execution policies. Neither implies equal output to the other.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MossDmdPrecision {
    /// BF16 backbone plus unmerged FP32 low-rank residuals, time MLP, shared/head modulation.
    #[default]
    UnmergedBf16,
    /// The published merged distilled transformer loaded AND executed in FP32, without autocast.
    FullFp32,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MossImageAcceleration {
    #[default]
    Off,
    Dmd(MossDmdPrecision),
    /// The published merged four-step transformer, loaded and executed in FP32.
    Turbo4Fp32,
    /// The same four-step distillation as its published FP32 LoRA, unmerged over the BF16 SFT
    /// backbone. Never merge it into BF16 weights: most of the delta is below their rounding step.
    Turbo4Bf16,
    /// Frozen eight-step LoRA on the unchanged backbone with standard flow sampling.
    Turbo8Bf16,
    Turbo8Fp32,
    /// data-archetype's eight-step DMD2 LoRA, unmerged over the BF16 backbone, with the
    /// fresh-noise sampler and flow shift it was distilled on.
    Dmd2Bf16,
}
/// A published distillation LoRA applied unmerged to the backbone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MossUnmergedLora {
    pub component: &'static str,
    pub repository: &'static str,
    pub revision: &'static str,
    pub relative_path: &'static str,
}
impl MossImageAcceleration {
    /// The distillation LoRA this mode applies at run time to `variant`; `None` when its weights
    /// are merged.
    pub fn unmerged_lora(self, variant: MossImageVariant) -> Option<MossUnmergedLora> {
        match self {
            Self::Dmd(MossDmdPrecision::UnmergedBf16) | Self::Turbo8Bf16 | Self::Turbo8Fp32 => {
                let (repository, revision) = variant.dmd_source();
                Some(MossUnmergedLora {
                    component: DMD_LORA_COMPONENT,
                    repository,
                    revision,
                    relative_path: "lora.safetensors",
                })
            }
            Self::Dmd2Bf16 => Some(MossUnmergedLora {
                component: DMD2_LORA_COMPONENT,
                repository: DMD2_REPO,
                revision: DMD2_REVISION,
                relative_path: DMD2_LORA_FILE,
            }),
            Self::Turbo4Bf16 => Some(MossUnmergedLora {
                component: TURBO4_LORA_COMPONENT,
                repository: TURBO4_REPO,
                revision: TURBO4_REVISION,
                relative_path: TURBO4_LORA_FILE,
            }),
            Self::Off | Self::Dmd(MossDmdPrecision::FullFp32) | Self::Turbo4Fp32 => None,
        }
    }
    /// Whether this mode applies an [`Self::unmerged_lora`]; every variant agrees.
    pub fn applies_unmerged_lora(self) -> bool {
        self.unmerged_lora(MossImageVariant::Sft).is_some()
    }
    /// Modules the [`Self::unmerged_lora`] adapts: every block projection, plus the trunk for DMD2.
    pub fn unmerged_lora_targets(self) -> usize {
        let blocks = policy::MOSS_IMAGE_NUM_BLOCKS as usize * DMD_PROJECTIONS.len();
        match self {
            Self::Dmd2Bf16 => blocks + DMD2_TRUNK_MODULES.len(),
            _ if self.applies_unmerged_lora() => blocks,
            _ => 0,
        }
    }
    /// Whether the [`Self::unmerged_lora`] residual is rounded to the backbone's BF16 before it is
    /// added. The data-space recurrence degrades visibly when rounded, so it sums in FP32.
    pub fn rounds_lora_residual(self) -> bool {
        matches!(self, Self::Turbo4Bf16 | Self::Turbo8Bf16 | Self::Dmd2Bf16)
    }
    pub fn is_full_fp32(self) -> bool {
        matches!(
            self,
            Self::Dmd(MossDmdPrecision::FullFp32) | Self::Turbo4Fp32 | Self::Turbo8Fp32
        )
    }
    pub fn is_turbo8(self) -> bool {
        matches!(self, Self::Turbo8Bf16 | Self::Turbo8Fp32)
    }
    /// Published replacement checkpoint; eight-step LoRA instead retains its parent.
    pub fn uses_replacement_transformer(self) -> bool {
        matches!(
            self,
            Self::Dmd(MossDmdPrecision::FullFp32) | Self::Turbo4Fp32
        )
    }
    pub fn transformer_component(self) -> &'static str {
        if self == Self::Turbo4Fp32 {
            TURBO4_TRANSFORMER_COMPONENT
        } else {
            DMD_TRANSFORMER_COMPONENT
        }
    }
    pub fn transformer_source(self, variant: MossImageVariant) -> (&'static str, &'static str) {
        if self == Self::Turbo4Fp32 {
            (TURBO4_REPO, TURBO4_REVISION)
        } else {
            variant.dmd_source()
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MossSkipLayerGuidance {
    pub layers: Vec<u32>,
    pub scale: f32,
    pub start: f32,
    pub stop: f32,
}
/// Model-specific controls; ordinary requests remain default-OFF even when DMD assets are cached.
#[derive(Clone, Debug, PartialEq)]
pub struct MossImageOptions {
    pub acceleration: MossImageAcceleration,
    pub max_sequence_length: u32,
    /// None uses author default `[22]` in every flow mode. Some(empty) disables skipping.
    pub uncond_skip_layers: Option<Vec<u32>>,
    /// The schedule fraction in which `uncond_skip_layers` leave the unconditional pass
    /// (ComfyUI's SkipLayerGuidanceDiTSimple start/end). None follows `slg`, else the whole run.
    pub uncond_skip_start: Option<f32>,
    pub uncond_skip_stop: Option<f32>,
    pub slg: Option<MossSkipLayerGuidance>,
    pub pag: Option<crate::PagConfig>,
    /// None uses the frozen training grid shift 1.0.
    pub training_shift: Option<f32>,
    /// The prompt enhancer's own knobs beside the shared `enhance_*` request fields.
    pub prompt_enhancer: Option<MossPromptEnhancer>,
}
impl Default for MossImageOptions {
    fn default() -> Self {
        policy::MossImageOptions::default().into()
    }
}
impl MossImageOptions {
    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        policy::MossImageOptions::from(self.clone()).first_nonfinite_float()
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct MossImageResolved {
    pub variant: MossImageVariant,
    pub acceleration: MossImageAcceleration,
    pub steps: u32,
    pub guidance: f32,
    pub shift: f32,
    pub training_shift: f32,
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    pub max_sequence_length: u32,
    pub uncond_skip_layers: Vec<u32>,
    pub uncond_skip_window: Option<(f32, f32)>,
    pub slg: Option<MossSkipLayerGuidance>,
    pub pag: Option<crate::PagResolved>,
}
impl From<MossImageVariant> for policy::MossImageVariant {
    fn from(value: MossImageVariant) -> Self {
        match value {
            MossImageVariant::Base => Self::Base,
            MossImageVariant::Sft => Self::Sft,
        }
    }
}
impl From<policy::MossImageVariant> for MossImageVariant {
    fn from(value: policy::MossImageVariant) -> Self {
        match value {
            policy::MossImageVariant::Base => Self::Base,
            policy::MossImageVariant::Sft => Self::Sft,
        }
    }
}
impl From<MossImageAcceleration> for policy::MossImageAcceleration {
    fn from(value: MossImageAcceleration) -> Self {
        match value {
            MossImageAcceleration::Off => Self::Off,
            MossImageAcceleration::Turbo4Fp32 => Self::Turbo4Fp32,
            MossImageAcceleration::Turbo4Bf16 => Self::Turbo4Bf16,
            MossImageAcceleration::Turbo8Bf16 => Self::Turbo8Bf16,
            MossImageAcceleration::Turbo8Fp32 => Self::Turbo8Fp32,
            MossImageAcceleration::Dmd2Bf16 => Self::Dmd2Bf16,
            MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16) => {
                Self::Dmd(policy::MossDmdPrecision::UnmergedBf16)
            }
            MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32) => {
                Self::Dmd(policy::MossDmdPrecision::FullFp32)
            }
        }
    }
}
impl From<policy::MossImageAcceleration> for MossImageAcceleration {
    fn from(value: policy::MossImageAcceleration) -> Self {
        match value {
            policy::MossImageAcceleration::Off => Self::Off,
            policy::MossImageAcceleration::Turbo4Fp32 => Self::Turbo4Fp32,
            policy::MossImageAcceleration::Turbo4Bf16 => Self::Turbo4Bf16,
            policy::MossImageAcceleration::Turbo8Bf16 => Self::Turbo8Bf16,
            policy::MossImageAcceleration::Turbo8Fp32 => Self::Turbo8Fp32,
            policy::MossImageAcceleration::Dmd2Bf16 => Self::Dmd2Bf16,
            policy::MossImageAcceleration::Dmd(policy::MossDmdPrecision::UnmergedBf16) => {
                Self::Dmd(MossDmdPrecision::UnmergedBf16)
            }
            policy::MossImageAcceleration::Dmd(policy::MossDmdPrecision::FullFp32) => {
                Self::Dmd(MossDmdPrecision::FullFp32)
            }
        }
    }
}
impl From<MossSkipLayerGuidance> for policy::MossSkipLayerGuidance {
    fn from(value: MossSkipLayerGuidance) -> Self {
        Self {
            layers: value.layers,
            scale: value.scale,
            start: value.start,
            stop: value.stop,
        }
    }
}
impl From<policy::MossSkipLayerGuidance> for MossSkipLayerGuidance {
    fn from(value: policy::MossSkipLayerGuidance) -> Self {
        Self {
            layers: value.layers,
            scale: value.scale,
            start: value.start,
            stop: value.stop,
        }
    }
}
impl From<MossImageOptions> for policy::MossImageOptions {
    fn from(value: MossImageOptions) -> Self {
        Self {
            acceleration: value.acceleration.into(),
            max_sequence_length: value.max_sequence_length,
            uncond_skip_layers: value.uncond_skip_layers,
            uncond_skip_start: value.uncond_skip_start,
            uncond_skip_stop: value.uncond_skip_stop,
            slg: value.slg.map(Into::into),
            pag: value.pag,
            training_shift: value.training_shift,
            prompt_enhancer: value.prompt_enhancer,
        }
    }
}
impl From<policy::MossImageOptions> for MossImageOptions {
    fn from(value: policy::MossImageOptions) -> Self {
        Self {
            acceleration: value.acceleration.into(),
            max_sequence_length: value.max_sequence_length,
            uncond_skip_layers: value.uncond_skip_layers,
            uncond_skip_start: value.uncond_skip_start,
            uncond_skip_stop: value.uncond_skip_stop,
            slg: value.slg.map(Into::into),
            pag: value.pag,
            training_shift: value.training_shift,
            prompt_enhancer: value.prompt_enhancer,
        }
    }
}
impl From<MossImageResolved> for policy::MossImageResolved {
    fn from(value: MossImageResolved) -> Self {
        Self {
            variant: value.variant.into(),
            acceleration: value.acceleration.into(),
            steps: value.steps,
            guidance: value.guidance,
            shift: value.shift,
            training_shift: value.training_shift,
            sampler: value.sampler,
            scheduler: value.scheduler,
            max_sequence_length: value.max_sequence_length,
            uncond_skip_layers: value.uncond_skip_layers,
            uncond_skip_window: value.uncond_skip_window,
            slg: value.slg.map(Into::into),
            pag: value.pag,
        }
    }
}
impl From<policy::MossImageResolved> for MossImageResolved {
    fn from(value: policy::MossImageResolved) -> Self {
        Self {
            variant: value.variant.into(),
            acceleration: value.acceleration.into(),
            steps: value.steps,
            guidance: value.guidance,
            shift: value.shift,
            training_shift: value.training_shift,
            sampler: value.sampler,
            scheduler: value.scheduler,
            max_sequence_length: value.max_sequence_length,
            uncond_skip_layers: value.uncond_skip_layers,
            uncond_skip_window: value.uncond_skip_window,
            slg: value.slg.map(Into::into),
            pag: value.pag,
        }
    }
}

/// Project the native request onto the portable policy's complete MOSS control surface.
pub fn moss_policy_request(request: &GenerationRequest) -> policy::MossPolicyRequest {
    policy::MossPolicyRequest {
        width: request.width,
        height: request.height,
        count: request.count,
        steps: request.steps,
        guidance: request.guidance,
        scheduler_shift: request.scheduler_shift,
        sampler: request.sampler.as_deref().map(str::to_owned),
        scheduler: request.scheduler.as_deref().map(str::to_owned),
        guidance_method: request.guidance_method.as_deref().map(str::to_owned),
        guidance_eta: request.guidance_eta,
        guidance_momentum: request.guidance_momentum,
        guidance_norm_threshold: request.guidance_norm_threshold,
        true_cfg: request.true_cfg,
        timestep_to_start_cfg: request
            .extensions
            .pulid
            .and_then(|p| p.timestep_to_start_cfg),
        cfg_interval: request.cfg_interval,
        phases_present: request.features.phases.is_some(),
        conditioning_present: !request.conditioning.is_empty(),
        negative_prompt: request.negative_prompt.clone(),
        pag: request.features.pag.clone(),
        moss_image: request
            .extensions
            .moss_image
            .as_ref()
            .and_then(|m| m.options.clone())
            .map(Into::into),
    }
}
impl MossImageResolved {
    pub fn resolve(variant: MossImageVariant, request: &GenerationRequest) -> Result<Self> {
        // The native request also carries other families' float knobs. Keep its exhaustive
        // finiteness floor before projecting the MOSS controls into the portable owner.
        let options = request
            .extensions
            .moss_image
            .as_ref()
            .and_then(|m| m.options.clone())
            .unwrap_or_default();
        require(
            options.first_nonfinite_float().is_none(),
            "nonfinite MOSS control",
        )?;
        require(
            request.first_nonfinite_float().is_none(),
            "nonfinite request control",
        )?;
        // Enhancer knobs without enhancement would be silently ignored; refuse them on every
        // backend. A backend without the enhancer refuses `enhance_prompt` by capability.
        require(
            options.prompt_enhancer.is_none() || request.enhance_prompt,
            "moss_image.prompt_enhancer requires enhance_prompt=true",
        )?;
        policy::MossImageResolved::resolve(variant.into(), &moss_policy_request(request))
            .map(Into::into)
            .map_err(|error| Error::Unsupported(error.to_string()))
    }
    /// Resolve ordinary generation schedules through the shared flow scheduler implementations.
    pub fn sigmas(&self) -> Result<Vec<f32>> {
        if self.acceleration == MossImageAcceleration::Dmd2Bf16 && self.scheduler.is_none() {
            return moss_dmd2_schedule(self.steps, self.shift);
        }
        if self
            .scheduler
            .as_deref()
            .is_some_and(|name| !policy::MOSS_SCHEDULERS.contains(&name))
        {
            return Err(Error::Unsupported("unsupported MOSS scheduler".into()));
        }
        // The author grid already includes both shifts. Preserve its snapping exactly, and
        // let the shared resolver apply the effective generation shift to curated schedules.
        let native = moss_image_schedule(self.steps, self.shift, self.training_shift)?;
        crate::sampling::flow_schedule_with_shift(
            self.scheduler.as_deref(),
            self.shift.ln(),
            None,
            self.steps as usize,
            &native,
        )
    }

    pub fn ordinary_sampling_receipt(&self) -> Result<MossImageSamplingReceipt> {
        let sigmas = self.sigmas()?;
        Ok(match &self.sampler {
            None => MossImageSamplingReceipt::Euler { sigmas },
            Some(sampler) => MossImageSamplingReceipt::Curated {
                sampler: sampler.clone(),
                sigmas,
            },
        })
    }
    pub fn skipping_active(&self, step: usize, actual_steps: usize) -> bool {
        policy::MossImageResolved::from(self.clone()).skipping_active(step, actual_steps)
    }
    pub fn uncond_skipping_active(&self, step: usize, actual_steps: usize) -> bool {
        policy::MossImageResolved::from(self.clone()).uncond_skipping_active(step, actual_steps)
    }
    pub fn pag_step_scale(&self, step: usize, actual_steps: usize) -> f32 {
        policy::MossImageResolved::from(self.clone()).pag_step_scale(step, actual_steps)
    }
}
fn require(condition: bool, message: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::Unsupported(format!("MOSS-Image: {message}")))
    }
}
/// Checked CPU representation for native advanced entry points. Supplied embeddings remain F32
/// until transformer projection; binary masks compact each sample before the DiT forward.
#[derive(Clone, Copy, Debug)]
pub struct MossImageEmbeddings<'a> {
    pub values: &'a [f32],
    pub batch: usize,
    pub sequence: usize,
    pub mask: Option<&'a [u8]>,
}
impl MossImageEmbeddings<'_> {
    pub fn validate(&self, max_sequence_length: u32) -> Result<()> {
        let count = self
            .batch
            .checked_mul(self.sequence)
            .and_then(|n| n.checked_mul(4096));
        require(
            self.batch > 0
                && self.sequence > 0
                && self.sequence <= max_sequence_length as usize
                && count == Some(self.values.len()),
            "embeddings must be [B,S,4096] within context limit",
        )?;
        require(
            self.values.iter().all(|v| v.is_finite()),
            "nonfinite embedding",
        )?;
        if let Some(mask) = self.mask {
            require(
                mask.len() == self.batch * self.sequence && mask.iter().all(|v| *v <= 1),
                "attention mask must be binary [B,S]",
            )?;
            require(
                mask.chunks_exact(self.sequence).all(|row| row.contains(&1)),
                "each embedding row needs a valid token",
            )?;
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MossImageOutputKind {
    #[default]
    Images,
    Latents,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct MossImageAdvancedInputs<'a> {
    pub positive: Option<MossImageEmbeddings<'a>>,
    pub negative: Option<MossImageEmbeddings<'a>>,
    /// Per-prompt negative strings; replaces the generic broadcast negative prompt.
    pub negative_prompts: Option<&'a [String]>,
    /// Author NCHW [prompt_batch * image_count,128,height/16,width/16], FP32.
    pub noise: Option<&'a [f32]>,
    pub output: MossImageOutputKind,
}
impl MossImageAdvancedInputs<'_> {
    pub fn validate(
        &self,
        request: &GenerationRequest,
        resolved: &MossImageResolved,
    ) -> Result<usize> {
        let batch = if let Some(positive) = self.positive {
            require(
                request.prompt.is_empty() && request.prompt_batch.is_empty(),
                "supply prompts or positive embeddings, not both",
            )?;
            positive.validate(resolved.max_sequence_length)?;
            positive.batch
        } else {
            request.prompt_batch.len().max(1)
        };
        if let Some(negative) = self.negative {
            negative.validate(resolved.max_sequence_length)?;
            require(
                negative.batch == batch
                    && request.negative_prompt.as_deref().is_none_or(str::is_empty),
                "negative embeddings must match positive batch and replace negative text",
            )?;
            require(
                !matches!(resolved.acceleration, MossImageAcceleration::Dmd(_)),
                "DMD does not consume negative embeddings",
            )?;
        }
        if let Some(negatives) = self.negative_prompts {
            require(
                negatives.len() == batch
                    && self.negative.is_none()
                    && request.negative_prompt.is_none(),
                "negative prompt batch must match positive batch and replace other negative input",
            )?;
            require(
                !matches!(resolved.acceleration, MossImageAcceleration::Dmd(_)),
                "DMD does not consume negative prompts",
            )?;
        }
        let images = batch
            .checked_mul(request.count as usize)
            .ok_or_else(|| Error::Unsupported("MOSS batch overflow".into()))?;
        if let Some(noise) = self.noise {
            let n = images
                .checked_mul(128)
                .and_then(|n| n.checked_mul(request.height as usize / 16))
                .and_then(|n| n.checked_mul(request.width as usize / 16));
            require(
                n == Some(noise.len()) && noise.iter().all(|v| v.is_finite()),
                "supplied noise must be finite FP32 with exact NCHW shape",
            )?;
        }
        Ok(images)
    }
}
#[derive(Clone, Debug)]
pub enum MossImageAdvancedOutput {
    Images(Vec<Image>),
    Latents { values: Vec<f32>, shape: [usize; 4] },
}
impl From<MossImageAdvancedOutput> for crate::GenerationOutput {
    fn from(output: MossImageAdvancedOutput) -> Self {
        match output {
            MossImageAdvancedOutput::Images(images) => Self::Images(images),
            MossImageAdvancedOutput::Latents { values, shape } => Self::Latents { values, shape },
        }
    }
}
impl Serialize for MossImageAcceleration {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        policy::MossImageAcceleration::from(*self).serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for MossImageAcceleration {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        policy::MossImageAcceleration::deserialize(deserializer).map(Into::into)
    }
}
impl Serialize for MossSkipLayerGuidance {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        policy::MossSkipLayerGuidance::from(self.clone()).serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for MossSkipLayerGuidance {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        policy::MossSkipLayerGuidance::deserialize(deserializer).map(Into::into)
    }
}
impl Serialize for MossImageOptions {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        policy::MossImageOptions::from(self.clone()).serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for MossImageOptions {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        policy::MossImageOptions::deserialize(deserializer).map(Into::into)
    }
}
impl MossImageResolved {
    /// Validate externally decoded effective controls against the portable request resolver.
    pub fn validate(&self) -> Result<()> {
        policy::MossImageResolved::from(self.clone())
            .validate()
            .map_err(|error| Error::Unsupported(error.to_string()))
    }
}
impl Serialize for MossImageResolved {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        policy::MossImageResolved::from(self.clone()).serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for MossImageResolved {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        policy::MossImageResolved::deserialize(deserializer).map(Into::into)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MossImageAssetRole {
    Transformer,
    TextEncoder,
    Tokenizer,
    Scheduler,
    Vae,
    DmdLora,
    DmdTime,
    DmdDataspace,
    /// The Qwen3.5-9B language-model head the prompt enhancer attaches to the text encoder.
    PromptEnhancerHead,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MossImageAssetReceipt {
    pub role: MossImageAssetRole,
    pub repository: String,
    pub revision: String,
    pub relative_path: String,
    pub sha256: String,
}
/// Content-addressed caller-owned transformer identity; never a published model asset.
pub const IMPORTED_TRANSFORMER_REPOSITORY: &str = "user-checkpoint";
pub const IMPORTED_TRANSFORMER_REVISION: &str = "content-addressed-v1";
pub const IMPORTED_TRANSFORMER_PATH: &str = "transformer/imported.safetensors";

impl MossImageAssetReceipt {
    pub fn from_imported_transformer(pin: &crate::PinnedWeightsFile) -> Result<Self> {
        pin.ensure_unchanged()?;
        Ok(Self {
            role: MossImageAssetRole::Transformer,
            repository: IMPORTED_TRANSFORMER_REPOSITORY.into(),
            revision: IMPORTED_TRANSFORMER_REVISION.into(),
            relative_path: IMPORTED_TRANSFORMER_PATH.into(),
            sha256: hex_digest(pin.require_content_sha256()?),
        })
    }

    /// Construct from an approved logical asset and retained pin, independent of physical basename.
    /// Frozen repository/revision/path, size and digest must all authenticate; labels alone fail.
    pub fn from_pin(
        role: MossImageAssetRole,
        repository: &str,
        revision: &str,
        relative_path: &str,
        pin: &crate::PinnedWeightsFile,
    ) -> Result<Self> {
        // sc-26325 / F-282: explicit file components may use content-addressed filenames.
        // Bind the logical approved identity to actual bytes, never to a lexical suffix.
        verify_moss_image_asset(pin, repository, revision, relative_path)?;
        Ok(Self {
            role,
            repository: repository.into(),
            revision: revision.into(),
            relative_path: relative_path.into(),
            sha256: hex_digest(pin.require_content_sha256()?),
        })
    }
}
fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|v| format!("{v:02x}")).collect()
}
fn valid_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MossImageDtype {
    Bf16,
    F32,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MossImageSamplingReceipt {
    Euler {
        sigmas: Vec<f32>,
    },
    Curated {
        sampler: String,
        sigmas: Vec<f32>,
    },
    Dmd {
        step_codes: Vec<f32>,
        mix_matrix_sha256: String,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MossImageSampleReceipt {
    /// Actual effective engine seed. None denotes caller-supplied noise, which overrides a seed.
    pub seed: Option<u64>,
    /// FP32 little-endian NCHW bytes before upload. No accelerator readback is required.
    pub noise_sha256: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MossImageConditioningSource {
    Text,
    Embeddings,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MossImageConditioningInputReceipt {
    pub source: MossImageConditioningSource,
    /// Text input bytes, or supplied FP32 LE embedding bytes followed by mask bytes; no raw prompt.
    pub sha256: String,
    pub sequence_length: u32,
    pub valid_tokens: u32,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MossImageConditioningReceipt {
    pub positive: MossImageConditioningInputReceipt,
    pub negative: Option<MossImageConditioningInputReceipt>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MossImageExecutionDevice {
    Cpu,
    Mlx,
    Cuda,
    Metal,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MossImageSelectedStreamDevice {
    Cpu,
    Metal,
}
/// Construction data. Only `MossImageExecutionReport::new` produces a validated completed receipt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MossImageExecutionData {
    pub execution_device: MossImageExecutionDevice,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_stream_device: Option<MossImageSelectedStreamDevice>,
    pub resolved: MossImageResolved,
    pub assets: Vec<MossImageAssetReceipt>,
    pub sampling: MossImageSamplingReceipt,
    /// Ordered prompt-major, image-minor, matching output order.
    pub samples: Vec<MossImageSampleReceipt>,
    pub conditioning: Vec<MossImageConditioningReceipt>,
    pub images_per_prompt: u32,
    pub latent_shape: [usize; 4],
    pub output_kind: MossImageOutputKind,
    pub component_dtypes: BTreeMap<String, MossImageDtype>,
    #[serde(with = "adapter_receipt_wire")]
    pub adapter_reports: Vec<crate::AdapterApplyReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pag: Option<crate::PagExecutionReport>,
    /// Present when the request enabled the prompt enhancer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_enhancement: Option<MossPromptEnhancementReceipt>,
}
/// Where an enhanced request's captions came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MossPromptEnhancementSource {
    /// Written by the loaded text encoder in this job.
    Generated,
    /// Carried by the request (a replay) and encoded as given.
    Recorded,
}
/// One prompt's enhancement, in prompt order. Hashes only, like the conditioning receipt; the
/// texts travel on the request's prompt-enhancement report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MossPromptEnhancementCaptionReceipt {
    pub original_sha256: String,
    pub caption_sha256: String,
    /// Chat prompt tokens prefilled and tokens generated (`0` for a recorded caption).
    pub prompt_tokens: u32,
    pub generated_tokens: u32,
    /// `true` when generation hit the token budget before the model finished.
    pub truncated: bool,
    pub prefill_ms: u64,
    pub decode_ms: u64,
}
/// The generation settings a generated enhancement actually ran with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MossPromptEnhancementSettings {
    pub sampling: bool,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub max_new_tokens: u32,
    pub seed: u64,
    pub thinking: bool,
    /// `None` when no system turn was sent.
    pub system_prompt_sha256: Option<String>,
    /// The frozen head file the enhancer generated with.
    pub head: MossImageAssetReceipt,
    /// Time to attach the language-model head this request (`0` when it was already resident).
    pub head_attach_ms: u64,
    /// The decode engine's CUDA-graph and sampler records (`graph: ...`, `host:min_p`).
    pub cuda_graphs: String,
    pub sampler: String,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MossPromptEnhancementReceipt {
    pub source: MossPromptEnhancementSource,
    pub captions: Vec<MossPromptEnhancementCaptionReceipt>,
    /// `Some` exactly when `source` is `generated`.
    pub settings: Option<MossPromptEnhancementSettings>,
}
/// Validated actual completed execution, exposed by the additive Generator getter. The provider
/// clears this before every attempt and publishes only after final success/cancellation checks.
/// Consistency validation does not execute a model or prove that arbitrary claimed hashes are real;
/// production builders must consume retained verified pins and actual execution facts.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct MossImageExecutionReport(MossImageExecutionData);
impl MossImageExecutionReport {
    pub fn new(data: MossImageExecutionData) -> Result<Self> {
        validate_execution_receipt(&data)?;
        Ok(Self(data))
    }
    pub fn data(&self) -> &MossImageExecutionData {
        &self.0
    }
    pub fn pag(&self) -> Option<&crate::PagExecutionReport> {
        self.0.pag.as_ref()
    }
    pub fn into_data(self) -> MossImageExecutionData {
        self.0
    }
}
impl<'de> Deserialize<'de> for MossImageExecutionReport {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        Self::new(MossImageExecutionData::deserialize(deserializer)?)
            .map_err(serde::de::Error::custom)
    }
}
mod adapter_receipt_wire {
    use super::*;
    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Wire {
        adapter_path: std::path::PathBuf,
        applied: usize,
        skipped: Vec<String>,
    }
    pub fn serialize<S: serde::Serializer>(
        reports: &[crate::AdapterApplyReport],
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        reports
            .iter()
            .map(|r| Wire {
                adapter_path: r.adapter_path.clone(),
                applied: r.applied,
                skipped: r.skipped.clone(),
            })
            .collect::<Vec<_>>()
            .serialize(serializer)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Vec<crate::AdapterApplyReport>, D::Error> {
        Ok(Vec::<Wire>::deserialize(deserializer)?
            .into_iter()
            .map(|r| crate::AdapterApplyReport {
                adapter_path: r.adapter_path,
                applied: r.applied,
                skipped: r.skipped,
            })
            .collect())
    }
}
fn receipt_asset_paths(
    mode: MossImageAcceleration,
    variant: MossImageVariant,
) -> BTreeMap<(MossImageAssetRole, String), ()> {
    let mut result = BTreeMap::new();
    for path in SNAPSHOT_FILES.iter().copied().filter(|p| *p != "LICENSE") {
        let role = if path.starts_with("transformer/") {
            MossImageAssetRole::Transformer
        } else if path.starts_with("text_encoder/") {
            MossImageAssetRole::TextEncoder
        } else if path.starts_with("tokenizer/") {
            MossImageAssetRole::Tokenizer
        } else if path.starts_with("scheduler/") {
            MossImageAssetRole::Scheduler
        } else {
            MossImageAssetRole::Vae
        };
        if matches!(mode, MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32))
            && path.starts_with("transformer/diffusion_pytorch_model-000")
        {
            continue;
        }
        result.insert((role, path.into()), ());
    }
    if matches!(mode, MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32)) {
        for i in 1..=4 {
            result.insert(
                (
                    MossImageAssetRole::Transformer,
                    format!("transformer/diffusion_pytorch_model-{i:05}-of-00004.safetensors"),
                ),
                (),
            );
        }
    }
    if let Some(lora) = mode.unmerged_lora(variant) {
        result.insert((MossImageAssetRole::DmdLora, lora.relative_path.into()), ());
    }
    match mode {
        MossImageAcceleration::Off
        | MossImageAcceleration::Turbo4Bf16
        | MossImageAcceleration::Turbo4Fp32
        | MossImageAcceleration::Turbo8Bf16
        | MossImageAcceleration::Turbo8Fp32
        | MossImageAcceleration::Dmd2Bf16 => (),
        MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16) => {
            result.insert(
                (
                    MossImageAssetRole::DmdTime,
                    "time_embedding.safetensors".into(),
                ),
                (),
            );
            result.insert(
                (
                    MossImageAssetRole::DmdDataspace,
                    "dataspace.safetensors".into(),
                ),
                (),
            );
        }
        MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32) => {
            result.insert(
                (
                    MossImageAssetRole::DmdDataspace,
                    "dataspace.safetensors".into(),
                ),
                (),
            );
        }
    }
    result
}
fn validate_execution_receipt(data: &MossImageExecutionData) -> Result<()> {
    data.resolved.validate()?;
    if let Some(enhancement) = &data.prompt_enhancement {
        require(
            enhancement.captions.len() == data.conditioning.len(),
            "prompt enhancement must record one caption per prompt",
        )?;
        require(
            enhancement
                .captions
                .iter()
                .zip(&data.conditioning)
                .all(|(c, r)| {
                    r.positive.source == MossImageConditioningSource::Text
                        && r.positive.sha256 == c.caption_sha256
                }),
            "prompt enhancement captions must be the encoded positive texts",
        )?;
        require(
            enhancement.settings.is_some()
                == (enhancement.source == MossPromptEnhancementSource::Generated),
            "generated prompt enhancement records its settings; a recorded one has none",
        )?;
        if let Some(settings) = &enhancement.settings {
            let head = &settings.head;
            require(
                head.role == MossImageAssetRole::PromptEnhancerHead
                    && head.repository == PROMPT_ENHANCER_HEAD_REPO
                    && head.revision == PROMPT_ENHANCER_HEAD_REVISION
                    && head.relative_path == PROMPT_ENHANCER_HEAD_FILE,
                "prompt enhancement must name the pinned enhancer head",
            )?;
        }
    }
    require(
        data.execution_device == MossImageExecutionDevice::Mlx
            || data.selected_stream_device.is_none(),
        "selected MLX stream device cannot be attached to another backend",
    )?;
    let r = &data.resolved;
    let mut expected = receipt_asset_paths(r.acceleration, r.variant);
    let imported = data
        .assets
        .iter()
        .any(|asset| asset.repository == IMPORTED_TRANSFORMER_REPOSITORY);
    if imported {
        require(
            !r.acceleration.is_full_fp32(),
            "an FP32 acceleration mode would replace or expand the imported transformer",
        )?;
        expected.retain(|(role, path), _| {
            *role != MossImageAssetRole::Transformer || path == "transformer/config.json"
        });
        expected.insert(
            (
                MossImageAssetRole::Transformer,
                IMPORTED_TRANSFORMER_PATH.into(),
            ),
            (),
        );
    }
    let mut seen = BTreeSet::new();
    for asset in &data.assets {
        let key = (asset.role, asset.relative_path.clone());
        require(
            expected.contains_key(&key) && seen.insert(key),
            "receipt has unexpected/duplicate consumed assets",
        )?;
        if asset.repository == IMPORTED_TRANSFORMER_REPOSITORY {
            require(
                asset.role == MossImageAssetRole::Transformer
                    && asset.relative_path == IMPORTED_TRANSFORMER_PATH
                    && asset.revision == IMPORTED_TRANSFORMER_REVISION
                    && valid_digest(&asset.sha256),
                "invalid imported transformer receipt",
            )?;
            continue;
        }
        let (repo, revision) = match asset.role {
            MossImageAssetRole::Transformer if r.acceleration.uses_replacement_transformer() => {
                r.acceleration.transformer_source(r.variant)
            }
            MossImageAssetRole::Transformer => (r.variant.repository(), r.variant.revision()),
            MossImageAssetRole::DmdLora => r
                .acceleration
                .unmerged_lora(r.variant)
                .map(|lora| (lora.repository, lora.revision))
                .ok_or_else(|| {
                    Error::Unsupported("MOSS merged mode cannot consume a distillation LoRA".into())
                })?,
            MossImageAssetRole::DmdTime | MossImageAssetRole::DmdDataspace => {
                r.variant.dmd_source()
            }
            _ => (SFT_REPO, SFT_REVISION),
        };
        require(
            asset.repository == repo && asset.revision == revision && valid_digest(&asset.sha256),
            "receipt source identity/digest mismatch",
        )?;
    }
    require(
        seen.len() == expected.len(),
        "receipt omits consumed config/shard/tokenizer/auxiliary assets",
    )?;
    let actual_steps = match (&data.sampling, r.acceleration) {
        (
            MossImageSamplingReceipt::Euler { sigmas },
            MossImageAcceleration::Off
            | MossImageAcceleration::Turbo4Bf16
            | MossImageAcceleration::Turbo4Fp32
            | MossImageAcceleration::Turbo8Bf16
            | MossImageAcceleration::Turbo8Fp32,
        ) => {
            require(
                r.sampler.is_none() && *sigmas == r.sigmas()?,
                "receipt sigma schedule differs from effective controls",
            )?;
            (sigmas.len() - 1) as u32
        }
        (
            MossImageSamplingReceipt::Curated { sampler, sigmas },
            MossImageAcceleration::Off
            | MossImageAcceleration::Turbo4Bf16
            | MossImageAcceleration::Turbo4Fp32
            | MossImageAcceleration::Turbo8Bf16
            | MossImageAcceleration::Turbo8Fp32
            | MossImageAcceleration::Dmd2Bf16,
        ) => {
            require(
                r.sampler.as_ref() == Some(sampler) && *sigmas == r.sigmas()?,
                "receipt sampler/schedule differs from effective controls",
            )?;
            (sigmas.len() - 1) as u32
        }
        (
            MossImageSamplingReceipt::Dmd {
                step_codes,
                mix_matrix_sha256,
            },
            MossImageAcceleration::Dmd(_),
        ) => {
            require(
                step_codes.len() == r.steps as usize
                    && step_codes.iter().all(|v| v.is_finite())
                    && valid_digest(mix_matrix_sha256),
                "receipt DMD prefix/matrix digest is invalid",
            )?;
            step_codes.len() as u32
        }
        _ => {
            return Err(Error::Unsupported(
                "MOSS receipt sampler/mode mismatch".into(),
            ))
        }
    };
    require(
        r.pag.is_some() == data.pag.is_some(),
        "receipt PAG report disagrees with resolved PAG controls",
    )?;
    if let (Some(resolved_pag), Some(pag)) = (&r.pag, &data.pag) {
        pag.validate_with_capability(&moss_image_pag_capability())
            .map_err(|e| Error::Unsupported(format!("MOSS-Image: {e}")))?;
        require(
            pag.total_steps == actual_steps,
            "receipt PAG total_steps differs from executed step count",
        )?;
        require(
            *pag == resolved_pag.execution_report(actual_steps),
            "receipt PAG report differs from resolved PAG controls",
        )?;
    }
    let batch = data.conditioning.len();
    let count = batch.checked_mul(data.images_per_prompt as usize);
    require(
        batch > 0
            && data.images_per_prompt > 0
            && count == Some(data.samples.len())
            && data.latent_shape[0] == data.samples.len()
            && data.latent_shape[1] == 128
            && data.latent_shape[2] > 0
            && data.latent_shape[3] > 0,
        "receipt batch/output geometry mismatch",
    )?;
    require(
        data.latent_shape
            .iter()
            .try_fold(1usize, |n, v| n.checked_mul(*v))
            .is_some(),
        "receipt latent shape overflows",
    )?;
    require(
        data.samples.iter().all(|s| valid_digest(&s.noise_sha256)),
        "receipt noise digest is malformed",
    )?;
    for sample in &data.conditioning {
        for input in std::iter::once(&sample.positive).chain(sample.negative.as_ref()) {
            require(
                valid_digest(&input.sha256)
                    && input.sequence_length > 0
                    && input.sequence_length <= r.max_sequence_length
                    && input.valid_tokens > 0
                    && input.valid_tokens <= input.sequence_length,
                "receipt conditioning digest/length mismatch",
            )?;
        }
        require(
            sample.negative.is_some()
                == (!matches!(r.acceleration, MossImageAcceleration::Dmd(_)) && r.guidance != 1.0),
            "receipt negative conditioning does not match executed CFG",
        )?;
    }
    let mut expected_types: BTreeMap<String, MossImageDtype> = [
        ("transformer", MossImageDtype::Bf16),
        ("text_encoder", MossImageDtype::Bf16),
        ("vae", MossImageDtype::F32),
        ("latents", MossImageDtype::F32),
        ("time_embedding", MossImageDtype::Bf16),
        ("shared_block_modulation", MossImageDtype::Bf16),
        ("video_head_modulation", MossImageDtype::Bf16),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), v))
    .collect();
    if let MossImageAcceleration::Dmd(precision) = r.acceleration {
        for key in [
            "time_embedding",
            "shared_block_modulation",
            "video_head_modulation",
        ] {
            expected_types.insert(key.into(), MossImageDtype::F32);
        }
        if precision == MossDmdPrecision::FullFp32 {
            expected_types.insert("transformer".into(), MossImageDtype::F32);
        }
    }
    if matches!(
        r.acceleration,
        MossImageAcceleration::Turbo4Fp32 | MossImageAcceleration::Turbo8Fp32
    ) {
        for key in [
            "transformer",
            "time_embedding",
            "shared_block_modulation",
            "video_head_modulation",
        ] {
            expected_types.insert(key.into(), MossImageDtype::F32);
        }
    }
    let unmerged = r.acceleration.applies_unmerged_lora();
    if unmerged {
        expected_types.insert("lora_residual".into(), MossImageDtype::F32);
    }
    if data.execution_device == MossImageExecutionDevice::Cpu {
        expected_types.insert("text_encoder".into(), MossImageDtype::F32);
    }
    require(
        data.component_dtypes == expected_types,
        "receipt component precision differs from the published execution policy",
    )?;
    if unmerged {
        require(
            data.adapter_reports.len() == 1
                && data.adapter_reports[0].applied == r.acceleration.unmerged_lora_targets()
                && data.adapter_reports[0].skipped.is_empty()
                && !data.adapter_reports[0].adapter_path.as_os_str().is_empty(),
            "receipt must record complete unmerged adapter installation",
        )?;
    } else {
        require(
            data.adapter_reports.is_empty(),
            "ordinary/full-FP32 receipt must not claim an unmerged adapter installation",
        )?;
    }
    Ok(())
}
/// The DMD2 LoRA's schedule: evenly spaced times `1, (n-1)/n, ..., 1/n` under a flow shift, then a
/// terminal zero. The published recipe uses [`MOSS_DMD2_SHIFT`], which resolution defaults to; a
/// chosen shift moves the same schedule. Unlike [`moss_image_schedule`] it is not snapped to the
/// training grid.
/// Counts a flow sampler's model evaluations in schedule steps, so step-keyed guidance windows (SLG,
/// PAG, the unconditional skip) follow the schedule. MOSS's menu (Euler, ER-SDE, LCM) evaluates once
/// per step today; a two-evaluation solver (Heun, DPM++ SDE) added to it would otherwise run the
/// windows out early.
pub fn moss_flow_step_counter(sampler: &str, total_steps: usize) -> impl FnMut() -> usize {
    let solver = crate::sampling::canonical_solver_or_euler(Some(sampler));
    let mut evaluation = 0;
    move || {
        let step = crate::sampling::step_index_for_eval(solver, evaluation, total_steps);
        evaluation += 1;
        step
    }
}

pub fn moss_dmd2_schedule(steps: u32, shift: f32) -> Result<Vec<f32>> {
    require(
        steps > 0 && shift.is_finite() && shift > 0.0,
        "invalid schedule steps/shift",
    )?;
    let shift = f64::from(shift);
    Ok((0..steps)
        .map(|i| {
            let t = f64::from(steps - i) / f64::from(steps);
            (shift * t / (1.0 + (shift - 1.0) * t)) as f32
        })
        .chain([0.0])
        .collect())
}
/// Training V2 grid: FP32 shift, nearest training sigma (ties choose lower), unique consecutive.
/// Returns sigmas including terminal zero; transformer times are sigmas[..len-1] * 1000.
pub fn moss_image_schedule(steps: u32, shift: f32, training_shift: f32) -> Result<Vec<f32>> {
    require(
        steps > 0
            && shift.is_finite()
            && shift > 0.0
            && training_shift.is_finite()
            && training_shift > 0.0,
        "invalid schedule steps/shifts",
    )?;
    fn grid(count: usize, shift: f32) -> impl DoubleEndedIterator<Item = f32> {
        let lower = shift / (1000.0 + shift - 1.0);
        (0..count).map(move |i| {
            // sc-26322: PyTorch 2.9.1 CPU linspace computes an FP32 step, anchoring
            // the second half at the end. FP64 interpolation can change the nearest grid index.
            let step = (lower - 1.0) / (count - 1).max(1) as f32;
            let v = if count == 1 {
                1.0
            } else if i < count / 2 {
                1.0 + step * i as f32
            } else {
                lower - step * (count - i - 1) as f32
            };
            shift * v / (1.0 + (shift - 1.0) * v)
        })
    }
    let training = grid(1000, training_shift).rev().collect::<Vec<_>>();
    require(
        training
            .iter()
            .all(|v| v.is_finite() && *v > 0.0 && *v <= 1.0),
        "training shift produces a nonfinite/invalid grid",
    )?;
    let mut output = Vec::new();
    for sigma in grid(steps as usize, shift) {
        require(
            sigma.is_finite() && sigma > 0.0 && sigma <= 1.0,
            "inference shift produces a nonfinite/invalid grid",
        )?;
        let snapped = nearest_training_sigma(&training, sigma);
        if output.last() != Some(&snapped) {
            output.push(snapped);
        }
    }
    output.push(0.0);
    Ok(output)
}
/// Files whose contents the caller must pin before cache identity / provider loading. A repo/revision
/// label alone is not a content receipt. The sharded indexes must additionally bind every shard.
pub const SNAPSHOT_FILES: &[&str] = &[
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
    "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
    "text_encoder/config.json",
    "text_encoder/model.safetensors.index.json",
    "text_encoder/model-00001-of-00004.safetensors",
    "text_encoder/model-00002-of-00004.safetensors",
    "text_encoder/model-00003-of-00004.safetensors",
    "text_encoder/model-00004-of-00004.safetensors",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/chat_template.jinja",
    "scheduler/scheduler_config.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "LICENSE",
];

#[doc(hidden)]
pub fn nearest_training_sigma(training: &[f32], sigma: f32) -> f32 {
    let hi = training
        .partition_point(|value| *value < sigma)
        .min(training.len() - 1);
    let lo = hi.saturating_sub(1);
    if (sigma - training[lo]).abs() <= (training[hi] - sigma).abs() {
        training[lo]
    } else {
        training[hi]
    }
}
/// Backend providers implement this beside Generator; no placeholder executor is registered.
pub trait MossImageAdvancedGenerator {
    fn generate_moss_advanced(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        on_progress: &mut dyn FnMut(crate::Progress),
    ) -> Result<MossImageAdvancedOutput>;

    /// Return a completed output and the execution identity from the same attempt. Providers
    /// that have not adopted execution reports keep their existing output-only method.
    fn generate_moss_advanced_with_execution_report(
        &self,
        _request: &GenerationRequest,
        _inputs: MossImageAdvancedInputs<'_>,
        _on_progress: &mut dyn FnMut(crate::Progress),
    ) -> Result<crate::generator::CompletedMossImageAdvanced> {
        Err(crate::Error::Unsupported(
            "provider has no completed MOSS advanced report".into(),
        ))
    }
}

#[cfg(test)]
mod execution_receipt_tests {
    use super::*;
    use crate::Progress;
    const HASH: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    #[test]
    fn two_evaluation_samplers_keep_guidance_windows_on_schedule_steps() {
        let mut resolved =
            MossImageResolved::resolve(MossImageVariant::Sft, &GenerationRequest::default())
                .unwrap();
        resolved.uncond_skip_layers = vec![22];
        resolved.slg = None;
        let total = 4;
        // Heun over four steps: two evaluations for each of the first three, one for the last.
        let mut heun = moss_flow_step_counter("heun", total);
        let steps: Vec<usize> = (0..7).map(|_| heun()).collect();
        assert_eq!(steps, [0, 0, 1, 1, 2, 2, 3]);
        resolved.uncond_skip_window = None;
        assert!(steps
            .iter()
            .all(|&step| resolved.uncond_skipping_active(step, total)));
        resolved.uncond_skip_window = Some((0.0, 0.5));
        let active: Vec<bool> = steps
            .iter()
            .map(|&step| resolved.uncond_skipping_active(step, total))
            .collect();
        assert_eq!(active, [true, true, true, true, false, false, false]);
        let mut euler = moss_flow_step_counter("euler", total);
        assert_eq!((0..4).map(|_| euler()).collect::<Vec<_>>(), [0, 1, 2, 3]);
    }
    #[test]
    fn sampling_menus_use_shared_flow_schedules_and_preserve_the_shifted_author_grid() {
        let mut resolved =
            MossImageResolved::resolve(MossImageVariant::Sft, &GenerationRequest::default())
                .unwrap();
        resolved.shift = 7.0;
        resolved.training_shift = 1.4;
        let native =
            moss_image_schedule(resolved.steps, resolved.shift, resolved.training_shift).unwrap();
        assert_eq!(resolved.sigmas().unwrap(), native);
        for name in policy::MOSS_SCHEDULERS {
            resolved.scheduler = Some((*name).into());
            let expected = crate::sampling::flow_schedule_with_shift(
                Some(name),
                resolved.shift.ln(),
                None,
                resolved.steps as usize,
                &native,
            )
            .unwrap();
            assert_eq!(resolved.sigmas().unwrap(), expected, "{name}");
            if *name == "moss_training_grid" {
                assert_eq!(expected, native);
            }
        }
        resolved.scheduler = Some("karras".into());
        assert!(resolved.sigmas().is_err());
    }
    #[test]
    fn turbo_reports_all_supported_experimental_sampling_choices() {
        for mode in [
            MossImageAcceleration::Turbo4Bf16,
            MossImageAcceleration::Turbo4Fp32,
            MossImageAcceleration::Turbo8Bf16,
            MossImageAcceleration::Turbo8Fp32,
        ] {
            for sampler in policy::MOSS_SAMPLERS {
                for scheduler in policy::MOSS_SCHEDULERS {
                    let mut data = example(mode);
                    data.resolved.sampler = (*sampler != "euler").then(|| (*sampler).into());
                    data.resolved.scheduler =
                        (*scheduler != "moss_training_grid").then(|| (*scheduler).into());
                    data.sampling = data.resolved.ordinary_sampling_receipt().unwrap();
                    let report = MossImageExecutionReport::new(data).unwrap();
                    let wire = serde_json::to_string(&report).unwrap();
                    assert!(serde_json::from_str::<MossImageExecutionReport>(&wire).is_ok());
                }
            }
        }
    }
    #[test]
    fn only_bf16_flow_turbos_round_the_lora_residual() {
        for (mode, rounds) in [
            (MossImageAcceleration::Off, false),
            (
                MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
                false,
            ),
            (
                MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
                false,
            ),
            (MossImageAcceleration::Turbo4Fp32, false),
            (MossImageAcceleration::Turbo4Bf16, true),
            (MossImageAcceleration::Turbo8Fp32, false),
            (MossImageAcceleration::Turbo8Bf16, true),
        ] {
            assert_eq!(mode.rounds_lora_residual(), rounds, "{mode:?}");
        }
    }
    #[test]
    fn unmerged_turbo4_receipt_binds_the_sft_backbone_to_the_four_step_lora() {
        let valid = example(MossImageAcceleration::Turbo4Bf16);
        assert!(valid
            .assets
            .iter()
            .filter(|a| a.role == MossImageAssetRole::Transformer)
            .all(|a| a.repository == SFT_REPO));
        assert_eq!(
            valid
                .assets
                .iter()
                .filter(|a| a.repository == TURBO4_REPO)
                .map(|a| a.relative_path.as_str())
                .collect::<Vec<_>>(),
            [TURBO4_LORA_FILE]
        );
        MossImageExecutionReport::new(valid.clone()).unwrap();
        let reject = |change: &dyn Fn(&mut MossImageExecutionData)| {
            let mut data = valid.clone();
            change(&mut data);
            assert!(MossImageExecutionReport::new(data).is_err());
        };
        // The eight-step LoRA has the same shapes but was trained for another trajectory.
        reject(&|d| {
            let asset = d
                .assets
                .iter_mut()
                .find(|a| a.role == MossImageAssetRole::DmdLora)
                .unwrap();
            asset.repository = DMD_REPO.into();
            asset.revision = DMD_REVISION.into();
        });
        reject(&|d| d.assets.retain(|a| a.role != MossImageAssetRole::DmdLora));
        reject(&|d| d.adapter_reports.clear());
        reject(&|d| {
            d.component_dtypes.remove("lora_residual");
        });
        reject(&|d| d.resolved.acceleration = MossImageAcceleration::Turbo4Fp32);
        reject(&|d| d.resolved.acceleration = MossImageAcceleration::Turbo8Bf16);
    }
    fn example(mode: MossImageAcceleration) -> MossImageExecutionData {
        example_on(MossImageVariant::Sft, mode)
    }
    fn example_on(
        variant: MossImageVariant,
        mode: MossImageAcceleration,
    ) -> MossImageExecutionData {
        let resolved = MossImageResolved::resolve(
            variant,
            &GenerationRequest {
                extensions: crate::FamilyExtensions {
                    moss_image: Some(crate::MossImageExtension::from_options(MossImageOptions {
                        acceleration: mode,
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let assets = receipt_asset_paths(mode, resolved.variant)
            .into_keys()
            .map(|(role, path)| {
                let (repo, rev) = if role == MossImageAssetRole::Transformer
                    && mode == MossImageAcceleration::Turbo4Fp32
                {
                    (TURBO4_REPO, TURBO4_REVISION)
                } else if role == MossImageAssetRole::DmdLora {
                    let lora = mode.unmerged_lora(resolved.variant).unwrap();
                    (lora.repository, lora.revision)
                } else if matches!(
                    role,
                    MossImageAssetRole::DmdTime | MossImageAssetRole::DmdDataspace
                ) || (role == MossImageAssetRole::Transformer
                    && mode == MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32))
                {
                    variant.dmd_source()
                } else if role == MossImageAssetRole::Transformer {
                    (variant.repository(), variant.revision())
                } else {
                    (SFT_REPO, SFT_REVISION)
                };
                MossImageAssetReceipt {
                    role,
                    repository: repo.into(),
                    revision: rev.into(),
                    relative_path: path,
                    sha256: HASH.into(),
                }
            })
            .collect();
        let sampling = if !matches!(mode, MossImageAcceleration::Dmd(_)) {
            resolved.ordinary_sampling_receipt().unwrap()
        } else {
            MossImageSamplingReceipt::Dmd {
                step_codes: vec![1.; resolved.steps as usize],
                mix_matrix_sha256: HASH.into(),
            }
        };
        let input = MossImageConditioningInputReceipt {
            source: MossImageConditioningSource::Text,
            sha256: HASH.into(),
            sequence_length: 27,
            valid_tokens: 27,
        };
        let conditioning = vec![MossImageConditioningReceipt {
            positive: input.clone(),
            negative: (mode == MossImageAcceleration::Off).then_some(input),
        }];
        let mut component_dtypes: BTreeMap<String, MossImageDtype> = [
            ("transformer", MossImageDtype::Bf16),
            ("text_encoder", MossImageDtype::Bf16),
            ("vae", MossImageDtype::F32),
            ("latents", MossImageDtype::F32),
            ("time_embedding", MossImageDtype::Bf16),
            ("shared_block_modulation", MossImageDtype::Bf16),
            ("video_head_modulation", MossImageDtype::Bf16),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v))
        .collect();
        let mut adapter_reports = vec![];
        if let MossImageAcceleration::Dmd(policy) = mode {
            for key in [
                "time_embedding",
                "shared_block_modulation",
                "video_head_modulation",
            ] {
                component_dtypes.insert(key.into(), MossImageDtype::F32);
            }
            if policy == MossDmdPrecision::FullFp32 {
                component_dtypes.insert("transformer".into(), MossImageDtype::F32);
            }
        }
        if matches!(
            mode,
            MossImageAcceleration::Turbo4Fp32 | MossImageAcceleration::Turbo8Fp32
        ) {
            for key in [
                "transformer",
                "time_embedding",
                "shared_block_modulation",
                "video_head_modulation",
            ] {
                component_dtypes.insert(key.into(), MossImageDtype::F32);
            }
        }
        if mode.applies_unmerged_lora() {
            component_dtypes.insert("lora_residual".into(), MossImageDtype::F32);
            adapter_reports.push(crate::AdapterApplyReport {
                adapter_path: "/fixture/lora.safetensors".into(),
                applied: mode.unmerged_lora_targets(),
                skipped: vec![],
            });
        }
        MossImageExecutionData {
            execution_device: MossImageExecutionDevice::Cuda,
            selected_stream_device: None,
            resolved,
            assets,
            sampling,
            samples: vec![MossImageSampleReceipt {
                seed: Some(173),
                noise_sha256: HASH.into(),
            }],
            conditioning,
            images_per_prompt: 1,
            latent_shape: [1, 128, 64, 64],
            output_kind: MossImageOutputKind::Images,
            component_dtypes,
            adapter_reports,
            pag: None,
            prompt_enhancement: None,
        }
    }
    /// Base runs its own data-space package, and the DMD2 LoRA runs on either checkpoint.
    fn enhancement(source: MossPromptEnhancementSource) -> MossPromptEnhancementReceipt {
        MossPromptEnhancementReceipt {
            source,
            captions: vec![MossPromptEnhancementCaptionReceipt {
                original_sha256: "a".repeat(64),
                caption_sha256: HASH.into(),
                prompt_tokens: 300,
                generated_tokens: 180,
                truncated: false,
                prefill_ms: 40,
                decode_ms: 3000,
            }],
            settings: (source == MossPromptEnhancementSource::Generated).then(|| {
                MossPromptEnhancementSettings {
                    sampling: true,
                    temperature: 0.7,
                    top_k: 64,
                    top_p: 0.95,
                    min_p: 0.05,
                    repetition_penalty: 1.0,
                    presence_penalty: 0.0,
                    max_new_tokens: 4096,
                    seed: 7,
                    thinking: false,
                    system_prompt_sha256: Some("b".repeat(64)),
                    head: MossImageAssetReceipt {
                        role: MossImageAssetRole::PromptEnhancerHead,
                        repository: PROMPT_ENHANCER_HEAD_REPO.into(),
                        revision: PROMPT_ENHANCER_HEAD_REVISION.into(),
                        relative_path: PROMPT_ENHANCER_HEAD_FILE.into(),
                        sha256: HASH.into(),
                    },
                    head_attach_ms: 900,
                    cuda_graphs: "eager".into(),
                    sampler: "host:min_p".into(),
                }
            }),
        }
    }

    #[test]
    fn prompt_enhancement_receipt_binds_captions_to_the_encoded_text() {
        for source in [
            MossPromptEnhancementSource::Generated,
            MossPromptEnhancementSource::Recorded,
        ] {
            let mut data = example(MossImageAcceleration::Off);
            data.prompt_enhancement = Some(enhancement(source));
            let report = MossImageExecutionReport::new(data.clone()).unwrap();
            let wire = serde_json::to_value(&report).unwrap();
            let back: MossImageExecutionData = serde_json::from_value(wire).unwrap();
            assert_eq!(back, data);

            let mut wrong_caption = data.clone();
            wrong_caption.prompt_enhancement.as_mut().unwrap().captions[0].caption_sha256 =
                "c".repeat(64);
            assert!(MossImageExecutionReport::new(wrong_caption).is_err());

            let mut extra = data.clone();
            let caption = extra.prompt_enhancement.as_ref().unwrap().captions[0].clone();
            extra
                .prompt_enhancement
                .as_mut()
                .unwrap()
                .captions
                .push(caption);
            assert!(MossImageExecutionReport::new(extra).is_err());

            let mut flipped = data.clone();
            flipped.prompt_enhancement.as_mut().unwrap().source = match source {
                MossPromptEnhancementSource::Generated => MossPromptEnhancementSource::Recorded,
                MossPromptEnhancementSource::Recorded => MossPromptEnhancementSource::Generated,
            };
            assert!(MossImageExecutionReport::new(flipped).is_err());
        }
        let mut other_head = example(MossImageAcceleration::Off);
        let mut receipt = enhancement(MossPromptEnhancementSource::Generated);
        receipt.settings.as_mut().unwrap().head.revision = "main".into();
        other_head.prompt_enhancement = Some(receipt);
        assert!(MossImageExecutionReport::new(other_head).is_err());
        // Receipts without enhancement keep their wire shape, and older receipts still read.
        let plain = serde_json::to_value(
            MossImageExecutionReport::new(example(MossImageAcceleration::Off)).unwrap(),
        )
        .unwrap();
        assert!(!plain.to_string().contains("prompt_enhancement"));
        serde_json::from_value::<MossImageExecutionData>(plain).unwrap();
    }

    #[test]
    fn prompt_enhancer_knobs_require_enhancement() {
        let request = |enhance_prompt| GenerationRequest {
            enhance_prompt,
            extensions: crate::FamilyExtensions {
                moss_image: Some(crate::MossImageExtension::from_options(MossImageOptions {
                    prompt_enhancer: Some(MossPromptEnhancer::default()),
                    ..Default::default()
                })),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(MossImageResolved::resolve(MossImageVariant::Sft, &request(false)).is_err());
        MossImageResolved::resolve(MossImageVariant::Sft, &request(true)).unwrap();
    }

    #[test]
    fn base_acceleration_receipts_name_the_package_distilled_on_base() {
        for mode in [
            MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
            MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
            MossImageAcceleration::Turbo8Bf16,
            MossImageAcceleration::Turbo8Fp32,
            MossImageAcceleration::Dmd2Bf16,
        ] {
            for variant in [MossImageVariant::Base, MossImageVariant::Sft] {
                let data = example_on(variant, mode);
                MossImageExecutionReport::new(data.clone()).unwrap();
                let other = match variant {
                    MossImageVariant::Base => MossImageVariant::Sft,
                    MossImageVariant::Sft => MossImageVariant::Base,
                };
                let mut crossed = data;
                for asset in &mut crossed.assets {
                    if asset.repository == variant.dmd_source().0 {
                        asset.repository = other.dmd_source().0.into();
                        asset.revision = other.dmd_source().1.into();
                    }
                }
                assert_eq!(
                    MossImageExecutionReport::new(crossed).is_ok(),
                    mode == MossImageAcceleration::Dmd2Bf16,
                    "{variant:?} {mode:?}"
                );
            }
        }
    }
    /// The published recipe: shift exp(1.5) over evenly spaced times, then zero.
    #[test]
    fn dmd2_schedule_matches_the_published_recipe() {
        let got = moss_dmd2_schedule(8, MOSS_DMD2_SHIFT).unwrap();
        assert_eq!(got.len(), 9);
        let shift = 1.5_f64.exp();
        for (i, sigma) in got[..8].iter().enumerate() {
            let t = 1.0 - i as f64 / 8.0;
            let want = shift * t / (1.0 + (shift - 1.0) * t);
            assert!((f64::from(*sigma) - want).abs() < 1e-6, "step {i}");
        }
        assert_eq!((got[0], got[8]), (1.0, 0.0));
        assert!(moss_dmd2_schedule(0, MOSS_DMD2_SHIFT).is_err());
        assert!(moss_dmd2_schedule(8, 0.0).is_err());
        assert!(moss_dmd2_schedule(8, f32::NAN).is_err());
    }
    /// A DMD2 request without a scheduler keeps the published schedule at the default shift, and a
    /// chosen shift moves the sigmas it runs (not only the receipt).
    #[test]
    fn dmd2_default_schedule_follows_the_requested_shift() {
        let resolve = |scheduler_shift: Option<f32>| -> MossImageResolved {
            policy::MossImageResolved::resolve(
                policy::MossImageVariant::Base,
                &policy::MossPolicyRequest {
                    steps: Some(8),
                    scheduler_shift,
                    moss_image: Some(policy::MossImageOptions {
                        acceleration: policy::MossImageAcceleration::Dmd2Bf16,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )
            .unwrap()
            .into()
        };
        let default = resolve(None);
        assert_eq!(default.scheduler, None);
        assert_eq!(
            default.sigmas().unwrap(),
            moss_dmd2_schedule(8, MOSS_DMD2_SHIFT).unwrap()
        );
        let shifted = resolve(Some(2.0));
        assert_eq!(shifted.scheduler, None);
        let sigmas = shifted.sigmas().unwrap();
        assert_eq!(sigmas, moss_dmd2_schedule(8, 2.0).unwrap());
        assert_ne!(sigmas, default.sigmas().unwrap());
    }
    #[test]
    fn author_fp32_nondefault_schedules_and_nearest_indices() {
        let f: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/moss_image/nondefault_schedules.json"
        ))
        .unwrap();
        for c in f["cases"].as_array().unwrap() {
            let got = moss_image_schedule(
                c["steps"].as_u64().unwrap() as u32,
                c["shift"].as_f64().unwrap() as f32,
                c["training_shift"].as_f64().unwrap() as f32,
            )
            .unwrap();
            let expected = c["sigmas"].as_array().unwrap();
            assert_eq!(got.len(), expected.len());
            for (i, (a, b)) in got.iter().zip(expected).enumerate() {
                let b = b.as_f64().unwrap() as f32;
                assert!((*a - b).abs() < 1.3e-7, "case={c}, step={i}, {a} != {b}");
            }
            // A whole training-grid point is ~1e-3, far outside the one-ULP scalar tolerance.
            if c["training_shift"] == 1.0 && c["steps"] == 7 {
                let training = moss_image_schedule(1000, 1.0, 1.0).unwrap();
                let mut sorted = training[..training.len() - 1].to_vec();
                sorted.reverse();
                let indices = got[..got.len() - 1]
                    .iter()
                    .map(|v| sorted.iter().position(|x| x == v).unwrap())
                    .collect::<Vec<_>>();
                assert_eq!(indices, [999, 833, 666, 500, 333, 166, 0]);
                assert_eq!(got[5], 0.167_000_01_f32);
            }
            assert_eq!(got[0], 1.0);
            assert_eq!(*got.last().unwrap(), 0.0);
        }
    }
    #[test]
    fn canonical_options_wire_is_strict_and_preserves_null_vs_empty_skips() {
        let defaults: MossImageOptions = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(defaults, MossImageOptions::default());
        let none: MossImageOptions =
            serde_json::from_value(serde_json::json!({"uncond_skip_layers":null})).unwrap();
        let empty: MossImageOptions =
            serde_json::from_value(serde_json::json!({"uncond_skip_layers":[]})).unwrap();
        assert_eq!(none.uncond_skip_layers, None);
        assert_eq!(empty.uncond_skip_layers, Some(vec![]));
        for (wire, mode) in [
            ("off", MossImageAcceleration::Off),
            (
                "unmerged_bf16",
                MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
            ),
            (
                "full_fp32",
                MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
            ),
        ] {
            let options: MossImageOptions =
                serde_json::from_value(serde_json::json!({"acceleration":wire})).unwrap();
            assert_eq!(options.acceleration, mode);
            assert_eq!(
                serde_json::to_value(&options).unwrap()["acceleration"],
                wire
            );
            assert_eq!(
                serde_json::from_value::<MossImageOptions>(serde_json::to_value(&options).unwrap())
                    .unwrap(),
                options
            );
        }
        for bad in [
            serde_json::json!({"acceleration":true}),
            serde_json::json!({"acceleration":"dmd"}),
            serde_json::json!({"max_sequence_length":0}),
            serde_json::json!({"uncond_skip_layers":[42]}),
            serde_json::json!({"unknown":false}),
            serde_json::json!({"training_shift":-1}),
            serde_json::json!({"acceleration":"unmerged_bf16","training_shift":1}),
            serde_json::json!({"slg":{"layers":[1],"scale":3,"start":0,"stop":1,"unknown":0}}),
        ] {
            assert!(serde_json::from_value::<MossImageOptions>(bad).is_err());
        }
        let nonfinite = MossImageOptions {
            training_shift: Some(f32::NAN),
            ..Default::default()
        };
        assert!(serde_json::to_value(nonfinite).is_err());
    }
    #[test]
    fn slg_serde_retains_frozen_invalid_text_and_serializer_order() {
        for invalid in [
            serde_json::json!({"layers":[42],"scale":1,"start":0,"stop":1}),
            serde_json::json!({"layers":[1],"scale":-1,"start":0,"stop":1}),
            serde_json::json!({"layers":[1],"scale":1,"start":0.8,"stop":0.2}),
        ] {
            let error = serde_json::from_value::<MossSkipLayerGuidance>(invalid).unwrap_err();
            assert_eq!(error.to_string(), "invalid MOSS SLG controls");
        }
        let slg = MossSkipLayerGuidance {
            layers: vec![42],
            scale: f32::NAN,
            start: 0.0,
            stop: 1.0,
        };
        assert_eq!(
            serde_json::to_value(&slg).unwrap_err().to_string(),
            "MOSS-Image: nonfinite MOSS control"
        );
        let slg = MossSkipLayerGuidance { scale: -1.0, ..slg };
        assert_eq!(
            serde_json::to_value(slg).unwrap_err().to_string(),
            "MOSS-Image: skip layers must be zero-based indices in 0..42"
        );
    }
    #[test]
    fn imported_transformer_receipt_replaces_only_weights_and_never_claims_publisher_identity() {
        let imported = |mode| {
            let mut data = example(mode);
            data.assets.retain(|asset| {
                asset.role != MossImageAssetRole::Transformer
                    || asset.relative_path == "transformer/config.json"
            });
            data.assets.push(MossImageAssetReceipt {
                role: MossImageAssetRole::Transformer,
                repository: IMPORTED_TRANSFORMER_REPOSITORY.into(),
                revision: IMPORTED_TRANSFORMER_REVISION.into(),
                relative_path: IMPORTED_TRANSFORMER_PATH.into(),
                sha256: HASH.into(),
            });
            data
        };
        for mode in [
            MossImageAcceleration::Off,
            MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
            MossImageAcceleration::Turbo4Bf16,
            MossImageAcceleration::Turbo8Bf16,
        ] {
            let report = MossImageExecutionReport::new(imported(mode)).unwrap();
            let wire = serde_json::to_value(report).unwrap();
            assert!(serde_json::from_value::<MossImageExecutionReport>(wire).is_ok());
        }
        let mut data = imported(MossImageAcceleration::Off);
        let mut bad = data.clone();
        bad.assets.last_mut().unwrap().relative_path = "transformer/config.json".into();
        assert!(MossImageExecutionReport::new(bad).is_err());
        let mut omitted = data.clone();
        omitted
            .assets
            .retain(|asset| asset.role != MossImageAssetRole::Vae);
        assert!(MossImageExecutionReport::new(omitted).is_err());
        let accelerated = example(MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32));
        data.resolved = accelerated.resolved;
        data.sampling = accelerated.sampling;
        assert!(MossImageExecutionReport::new(data).is_err());
    }

    #[test]
    fn receipt_round_trips_all_policies_and_refuses_crossed_execution_facts() {
        for mode in [
            MossImageAcceleration::Off,
            MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
            MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
        ] {
            let data = example(mode);
            let report = MossImageExecutionReport::new(data.clone()).unwrap();
            let json = serde_json::to_value(&report).unwrap();
            assert_eq!(
                serde_json::from_value::<MossImageExecutionReport>(json.clone()).unwrap(),
                report
            );
            let mut bad = json;
            bad["not_a_real_field"] = true.into();
            assert!(serde_json::from_value::<MossImageExecutionReport>(bad).is_err());
            let mutations: &[fn(&mut MossImageExecutionData)] = &[
                |d| {
                    d.assets.pop();
                },
                |d| {
                    d.assets[0].revision = "wrong".into();
                },
                |d| {
                    d.assets[0].sha256 = "bad".into();
                },
                |d| {
                    d.latent_shape[0] = 2;
                },
                |d| {
                    d.samples.clear();
                },
                |d| {
                    d.conditioning[0].positive.valid_tokens = 0;
                },
                |d| {
                    d.component_dtypes
                        .insert("vae".into(), MossImageDtype::Bf16);
                },
                |d| {
                    d.resolved.variant = MossImageVariant::Base;
                },
            ];
            for mutate in mutations {
                let mut d = data.clone();
                mutate(&mut d);
                assert!(MossImageExecutionReport::new(d).is_err());
            }
            let mut crossed = data.clone();
            crossed.sampling = match crossed.sampling {
                MossImageSamplingReceipt::Euler { .. } => MossImageSamplingReceipt::Dmd {
                    step_codes: vec![1.; 8],
                    mix_matrix_sha256: HASH.into(),
                },
                _ => MossImageSamplingReceipt::Euler {
                    sigmas: vec![1., 0.],
                },
            };
            assert!(MossImageExecutionReport::new(crossed).is_err());
        }
        let mut cpu = example(MossImageAcceleration::Off);
        cpu.execution_device = MossImageExecutionDevice::Cpu;
        assert!(MossImageExecutionReport::new(cpu.clone()).is_err());
        cpu.component_dtypes
            .insert("text_encoder".into(), MossImageDtype::F32);
        MossImageExecutionReport::new(cpu).unwrap();
        let mut mixed = example(MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16));
        mixed.adapter_reports[0]
            .skipped
            .push("layers.2.proj.q".into());
        assert!(MossImageExecutionReport::new(mixed).is_err());
        let mut bad = example(MossImageAcceleration::Off);
        if let MossImageSamplingReceipt::Euler { sigmas } = &mut bad.sampling {
            sigmas[1] = 0.5;
        }
        assert!(MossImageExecutionReport::new(bad).is_err());
    }
    #[test]
    fn noop_pag_produces_none_and_zero_scale_pag_receipt_is_rejected() {
        for noop_req in [
            GenerationRequest::default(),
            GenerationRequest {
                features: crate::FeatureParams {
                    pag: Some(crate::PagConfig {
                        scale: 0.0,
                        layers: Some(vec![20]),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..Default::default()
            },
            GenerationRequest {
                extensions: crate::FamilyExtensions {
                    moss_image: Some(crate::MossImageExtension::from_options(MossImageOptions {
                        pag: Some(crate::PagConfig {
                            scale: 0.0,
                            layers: Some(vec![0, 41]),
                            ..Default::default()
                        }),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                ..Default::default()
            },
        ] {
            let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &noop_req).unwrap();
            assert_eq!(resolved.pag, None);
            let mut data = example(MossImageAcceleration::Off);
            data.resolved = resolved;
            let report = MossImageExecutionReport::new(data.clone()).unwrap();
            assert_eq!(report.pag(), None);
            assert!(serde_json::to_value(&report).unwrap().get("pag").is_none());

            let zero_pag = crate::PagExecutionReport {
                layers: vec![20],
                active_steps: 0,
                total_steps: 50,
                scale: 0.0,
                adaptive_scale: 0.0,
                start: 0.0,
                stop: 1.0,
            };
            assert!(zero_pag
                .validate_with_capability(&moss_image_pag_capability())
                .is_err());

            let mut polluted = data;
            polluted.pag = Some(zero_pag.clone());
            assert!(MossImageExecutionReport::new(polluted).is_err());

            let mut wire = serde_json::to_value(&report).unwrap();
            wire["pag"] = serde_json::to_value(&zero_pag).unwrap();
            assert!(serde_json::from_value::<MossImageExecutionReport>(wire).is_err());
        }
    }
    #[test]
    fn asset_receipt_uses_approved_logical_identity_for_renamed_file_sc26325() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("content-addressed-cache.safetensors");
        std::fs::write(
            &file,
            include_bytes!("../tests/fixtures/moss_image/transformer_config.json"),
        )
        .unwrap();
        let pin = crate::PinnedWeightsFile::pin(&file).unwrap();
        let receipt = MossImageAssetReceipt::from_pin(
            MossImageAssetRole::Transformer,
            SFT_REPO,
            SFT_REVISION,
            "transformer/config.json",
            &pin,
        )
        .unwrap();
        assert_eq!(receipt.relative_path, "transformer/config.json");
        assert_eq!(
            receipt.sha256,
            hex_digest(pin.require_content_sha256().unwrap())
        );
        assert!(!pin.loader_path().ends_with("transformer/config.json"));
        for (repo, rev, path) in [
            (SFT_REPO, "main", "transformer/config.json"),
            (SFT_REPO, DMD_REVISION, "transformer/config.json"),
            (DMD_REPO, DMD_REVISION, "dataspace.safetensors"),
        ] {
            assert!(MossImageAssetReceipt::from_pin(
                MossImageAssetRole::Transformer,
                repo,
                rev,
                path,
                &pin
            )
            .is_err());
        }
        let mut foreign =
            include_bytes!("../tests/fixtures/moss_image/transformer_config.json").to_vec();
        foreign[0] = b'X'; // Same size forces digest validation rather than a size-only rejection.
        std::fs::write(&file, &foreign).unwrap();
        assert!(MossImageAssetReceipt::from_pin(
            MossImageAssetRole::Transformer,
            SFT_REPO,
            SFT_REVISION,
            "transformer/config.json",
            &pin
        )
        .is_err());
        let bad = crate::PinnedWeightsFile::pin(&file).unwrap();
        assert!(MossImageAssetReceipt::from_pin(
            MossImageAssetRole::Transformer,
            SFT_REPO,
            SFT_REVISION,
            "transformer/config.json",
            &bad
        )
        .is_err());
    }
    #[test]
    fn advanced_dyn_entry_point_forwards_progress_and_typed_cancel() {
        struct Fake;
        impl MossImageAdvancedGenerator for Fake {
            fn generate_moss_advanced(
                &self,
                req: &GenerationRequest,
                inputs: MossImageAdvancedInputs<'_>,
                progress: &mut dyn FnMut(Progress),
            ) -> Result<MossImageAdvancedOutput> {
                let resolved = MossImageResolved::resolve(MossImageVariant::Sft, req)?;
                inputs.validate(req, &resolved)?;
                if req.cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                progress(Progress::Step {
                    current: 1,
                    total: 1,
                });
                Ok(MossImageAdvancedOutput::Latents {
                    values: vec![0.; 128],
                    shape: [1, 128, 1, 1],
                })
            }
        }
        let fake: &dyn MossImageAdvancedGenerator = &Fake;
        let request = GenerationRequest {
            width: 16,
            height: 16,
            ..Default::default()
        };
        let mut steps = vec![];
        fake.generate_moss_advanced(
            &request,
            MossImageAdvancedInputs {
                output: MossImageOutputKind::Latents,
                ..Default::default()
            },
            &mut |p| {
                if let Progress::Step { current, total } = p {
                    steps.push((current, total))
                }
            },
        )
        .unwrap();
        assert_eq!(steps, [(1, 1)]);
        assert!(matches!(
            fake.generate_moss_advanced_with_execution_report(
                &request,
                MossImageAdvancedInputs::default(),
                &mut |_| {},
            ),
            Err(Error::Unsupported(_))
        ));
        request.cancel.cancel();
        assert!(matches!(
            fake.generate_moss_advanced(
                &request,
                MossImageAdvancedInputs::default(),
                &mut |_| panic!("cancelled callback")
            ),
            Err(Error::Canceled)
        ));
    }

    #[test]
    fn advanced_completed_report_is_attempt_local_for_images_latents_retry_and_cancel() {
        use std::cell::Cell;

        use crate::generator::{
            CompletedMossImageAdvanced, ExecutionIdentity, ExecutionUnavailable,
        };
        use crate::{Capabilities, Image, Modality, ModelDescriptor};

        struct Fake {
            attempts: Cell<usize>,
            descriptor: ModelDescriptor,
        }
        impl MossImageAdvancedGenerator for Fake {
            fn generate_moss_advanced(
                &self,
                request: &GenerationRequest,
                inputs: MossImageAdvancedInputs<'_>,
                progress: &mut dyn FnMut(Progress),
            ) -> Result<MossImageAdvancedOutput> {
                self.generate_moss_advanced_with_execution_report(request, inputs, progress)
                    .map(|completed| completed.output)
            }

            fn generate_moss_advanced_with_execution_report(
                &self,
                request: &GenerationRequest,
                inputs: MossImageAdvancedInputs<'_>,
                progress: &mut dyn FnMut(Progress),
            ) -> Result<CompletedMossImageAdvanced> {
                let attempt = self.attempts.get() + 1;
                self.attempts.set(attempt);
                if request.cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                if attempt == 1 {
                    return Err(Error::Msg("first attempt failed".into()));
                }
                progress(Progress::Step {
                    current: 1,
                    total: 1,
                });
                if request.cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                let output = match inputs.output {
                    MossImageOutputKind::Images => MossImageAdvancedOutput::Images(vec![Image {
                        width: 1,
                        height: 1,
                        pixels: vec![0; 3],
                    }]),
                    MossImageOutputKind::Latents => MossImageAdvancedOutput::Latents {
                        values: vec![0.0; 128],
                        shape: [1, 128, 1, 1],
                    },
                };
                CompletedMossImageAdvanced::new(
                    output,
                    ExecutionIdentity::unavailable(ExecutionUnavailable {
                        code: "synthetic_attempt".into(),
                        detail: format!("attempt {attempt}"),
                        missing_facts: vec!["test_provider".into()],
                    }),
                    &self.descriptor,
                )
            }
        }

        let fake = Fake {
            attempts: Cell::new(0),
            descriptor: ModelDescriptor {
                id: "moss-test",
                family: "moss_image",
                backend: "candle",
                modality: Modality::Image,
                capabilities: Capabilities::default(),
                encoder_contract: None,
                denoiser_output_latent_space: None,
                control_kinds: None,
                required_components: &[],
            },
        };
        let generator: &dyn MossImageAdvancedGenerator = &fake;
        let request = GenerationRequest::default();
        let run = |output, request: &GenerationRequest| {
            generator.generate_moss_advanced_with_execution_report(
                request,
                MossImageAdvancedInputs {
                    output,
                    ..Default::default()
                },
                &mut |_| {},
            )
        };
        assert!(run(MossImageOutputKind::Images, &request).is_err());
        let images = run(MossImageOutputKind::Images, &request).unwrap();
        assert!(matches!(images.output, MossImageAdvancedOutput::Images(_)));
        let latents = run(MossImageOutputKind::Latents, &request).unwrap();
        assert!(matches!(
            latents.output,
            MossImageAdvancedOutput::Latents { .. }
        ));
        let cancelled = GenerationRequest::default();
        cancelled.cancel.cancel();
        assert!(matches!(
            run(MossImageOutputKind::Images, &cancelled),
            Err(Error::Canceled)
        ));
        let retried = run(MossImageOutputKind::Images, &request).unwrap();
        let detail = |identity: ExecutionIdentity| match identity {
            ExecutionIdentity::Unavailable { reason } => reason.detail,
            ExecutionIdentity::Resolved { .. } => panic!("fake uses unavailable identity"),
        };
        assert_eq!(detail(images.execution), "attempt 2");
        assert_eq!(detail(latents.execution), "attempt 3");
        assert_eq!(detail(retried.execution), "attempt 5");
        let in_flight = GenerationRequest::default();
        assert!(matches!(
            generator.generate_moss_advanced_with_execution_report(
                &in_flight,
                MossImageAdvancedInputs::default(),
                &mut |_| in_flight.cancel.cancel(),
            ),
            Err(Error::Canceled)
        ));
    }
}
