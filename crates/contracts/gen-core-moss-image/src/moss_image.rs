//! Frozen MOSS-Image contracts. No tensors, model acquisition, or backend execution.
//!
//! Source authority and precision policies are recorded in `docs/models/moss-image.md`.
use std::collections::{BTreeMap, BTreeSet};

use gen_core::{
    weightsmeta::{Dtype, TensorView},
    Error, Result,
};

// Shared byte authority for both native backends.
pub use gen_core::moss_image::MossImageAdvancedGenerator;
pub use gen_core::moss_image::{
    moss_dmd2_schedule, moss_image_schedule, MossUnmergedLora, BASE_DMD_REPO, BASE_DMD_REVISION,
    DMD2_LORA_COMPONENT, DMD2_LORA_FILE, DMD2_REPO, DMD2_REVISION, DMD2_TRUNK_MODULES,
    MOSS_DMD2_SAMPLER, MOSS_DMD2_SHIFT, MOSS_SAMPLERS, MOSS_SCHEDULERS, SNAPSHOT_FILES,
    TURBO4_LORA_COMPONENT, TURBO4_LORA_FILE, TURBO4_REPO, TURBO4_REVISION,
    TURBO4_TRANSFORMER_COMPONENT,
};
pub use gen_core::moss_image::{
    moss_image_asset, verify_moss_image_asset, MossImageAssetIdentity, MOSS_IMAGE_ASSETS,
};
pub use gen_core::moss_image::{
    moss_image_pag_capability, MOSS_IMAGE_DEFAULT_PAG_LAYERS, MOSS_IMAGE_NUM_BLOCKS,
};
pub use gen_core::moss_image::{
    MossDmdPrecision, MossImageAcceleration, MossImageAdvancedInputs, MossImageAdvancedOutput,
    MossImageAssetReceipt, MossImageAssetRole, MossImageConditioningInputReceipt,
    MossImageConditioningReceipt, MossImageConditioningSource, MossImageDtype, MossImageEmbeddings,
    MossImageExecutionData, MossImageExecutionDevice, MossImageExecutionReport, MossImageOptions,
    MossImageOutputKind, MossImageResolved, MossImageSampleReceipt, MossImageSamplingReceipt,
    MossImageSelectedStreamDevice, MossImageVariant, MossSkipLayerGuidance, BASE_REPO,
    BASE_REVISION, DMD_DATASPACE_COMPONENT, DMD_LORA_COMPONENT, DMD_PROJECTIONS, DMD_REPO,
    DMD_REVISION, DMD_TIME_COMPONENT, DMD_TRANSFORMER_COMPONENT, IMPORTED_TRANSFORMER_PATH,
    IMPORTED_TRANSFORMER_REPOSITORY, IMPORTED_TRANSFORMER_REVISION, LICENSE,
    MOSS_SHARED_SNAPSHOT_COMPONENT, PIPELINE_SHA256, SFT_REPO, SFT_REVISION,
};
pub use gen_core::moss_image::{
    MossPromptEnhancementCaptionReceipt, MossPromptEnhancementReceipt,
    MossPromptEnhancementSettings, MossPromptEnhancementSource, MossPromptEnhancer,
    MOSS_PROMPT_ENHANCER_MAX_TOKENS, MOSS_PROMPT_ENHANCER_MAX_TOKENS_LIMIT,
    MOSS_PROMPT_ENHANCER_MIN_P, MOSS_PROMPT_ENHANCER_SYSTEM_PROMPT,
    MOSS_PROMPT_ENHANCER_TEMPERATURE, MOSS_PROMPT_ENHANCER_TOP_K, MOSS_PROMPT_ENHANCER_TOP_P,
    PROMPT_ENHANCER_HEAD_COMPONENT, PROMPT_ENHANCER_HEAD_FILE, PROMPT_ENHANCER_HEAD_REPO,
    PROMPT_ENHANCER_HEAD_REVISION, PROMPT_ENHANCER_HEAD_TENSOR,
};

fn require(condition: bool, message: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::Unsupported(format!("MOSS-Image: {message}")))
    }
}

/// Finalized dense DiT configuration shared by Base and SFT; reject other model architectures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MossImageConfig {
    pub dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub text_dim: usize,
    pub freq_dim: usize,
    pub latent_channels: usize,
}
impl Default for MossImageConfig {
    fn default() -> Self {
        Self {
            dim: 3072,
            ffn_dim: 8192,
            num_heads: 24,
            num_layers: 42,
            text_dim: 4096,
            freq_dim: 256,
            latent_channels: 128,
        }
    }
}
impl MossImageConfig {
    pub fn from_json(value: &serde_json::Value) -> Result<Self> {
        let expected = Self::default();
        for (key, number) in [
            ("dim", expected.dim),
            ("ffn_dim", expected.ffn_dim),
            ("num_heads", expected.num_heads),
            ("num_layers", expected.num_layers),
            ("text_dim", expected.text_dim),
            ("freq_dim", expected.freq_dim),
            ("latent_channels", expected.latent_channels),
        ] {
            require(
                value[key].as_u64() == Some(number as u64),
                &format!("unexpected transformer {key}"),
            )?;
        }
        require(
            value["rope_base"].as_f64() == Some(10000.0),
            "unexpected RoPE base",
        )?;
        Ok(expected)
    }
}

/// Author time features: FP64 frequencies/phase, cosine half then sine half, cast once to FP32.
pub fn moss_time_features(timestep: f32) -> Result<[f32; 256]> {
    require(timestep.is_finite(), "nonfinite timestep")?;
    let mut values = [0.0; 256];
    for i in 0..128 {
        let phase = timestep as f64 * 10000_f64.powf(-(i as f64) / 128.0);
        values[i] = phase.cos() as f32;
        values[i + 128] = phase.sin() as f32;
    }
    Ok(values)
}
/// FP32 guidance, including the author CFG=1 SLG special case. Inputs must have equal lengths.
pub fn moss_guidance(
    conditional: &[f32],
    unconditional: Option<&[f32]>,
    skipped: Option<&[f32]>,
    cfg: f32,
    slg_scale: f32,
) -> Result<Vec<f32>> {
    require(
        cfg.is_finite() && cfg >= 0.0 && slg_scale.is_finite() && slg_scale >= 0.0,
        "invalid guidance",
    )?;
    if cfg != 1.0 {
        require(
            unconditional.is_some(),
            "CFG requires a negative prediction",
        )?;
    }
    for branch in [unconditional, skipped].into_iter().flatten() {
        require(
            branch.len() == conditional.len() && branch.iter().all(|v| v.is_finite()),
            "invalid prediction branch",
        )?;
    }
    require(
        conditional.iter().all(|v| v.is_finite()),
        "nonfinite prediction",
    )?;
    let output: Vec<f32> = conditional
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let base = if cfg != 1.0 {
                let u = unconditional.unwrap()[i];
                u + cfg * (c - u)
            } else if slg_scale > 0.0 {
                skipped.map_or(c, |s| s[i])
            } else {
                c
            };
            base + skipped.map_or(0.0, |s| slg_scale * (c - s[i]))
        })
        .collect();
    require(
        output.iter().all(|v| v.is_finite()),
        "nonfinite guided prediction",
    )?;
    Ok(output)
}

/// FP32 guidance combining MOSS CFG + optional SLG with Perturbed-Attention Guidance (PAG):
/// `eps_base + pag_scale * (eps_cond - eps_perturbed)`.
///
/// When `pag_scale == 0.0`, returns `moss_guidance(...)` bit-for-bit without requiring a
/// perturbed branch (while still validating any supplied `perturbed` slice).
pub fn moss_guidance_with_pag(
    conditional: &[f32],
    unconditional: Option<&[f32]>,
    skipped: Option<&[f32]>,
    perturbed: Option<&[f32]>,
    cfg: f32,
    slg_scale: f32,
    pag_scale: f32,
) -> Result<Vec<f32>> {
    require(
        pag_scale.is_finite() && pag_scale >= 0.0,
        "invalid PAG guidance",
    )?;
    let base = moss_guidance(conditional, unconditional, skipped, cfg, slg_scale)?;
    if let Some(p) = perturbed {
        require(
            p.len() == conditional.len() && p.iter().all(|v| v.is_finite()),
            "invalid prediction branch",
        )?;
    }
    if pag_scale == 0.0 {
        return Ok(base);
    }
    let perturbed = perturbed.ok_or_else(|| {
        Error::Unsupported("MOSS-Image: PAG requires a perturbed prediction".into())
    })?;
    let output: Vec<f32> = base
        .iter()
        .zip(conditional)
        .zip(perturbed)
        .map(|((&b, &c), &p)| b + pag_scale * (c - p))
        .collect();
    require(
        output.iter().all(|v| v.is_finite()),
        "nonfinite guided prediction",
    )?;
    Ok(output)
}

/// FP32 8-step DMD velocity with optional Perturbed-Attention Guidance (PAG):
/// `v_cond + pag_scale * (v_cond - v_perturbed)`.
///
/// When `pag_scale == 0.0`, returns `conditional` unchanged without requiring `perturbed`.
pub fn moss_dmd_velocity_with_pag(
    conditional: &[f32],
    perturbed: Option<&[f32]>,
    pag_scale: f32,
) -> Result<Vec<f32>> {
    require(
        pag_scale.is_finite() && pag_scale >= 0.0,
        "invalid PAG guidance",
    )?;
    require(
        conditional.iter().all(|v| v.is_finite()),
        "nonfinite prediction",
    )?;
    if let Some(p) = perturbed {
        require(
            p.len() == conditional.len() && p.iter().all(|v| v.is_finite()),
            "invalid prediction branch",
        )?;
    }
    if pag_scale == 0.0 {
        return Ok(conditional.to_vec());
    }
    let perturbed = perturbed.ok_or_else(|| {
        Error::Unsupported("MOSS-Image: PAG requires a perturbed prediction".into())
    })?;
    let output: Vec<f32> = conditional
        .iter()
        .zip(perturbed)
        .map(|(&c, &p)| c + pag_scale * (c - p))
        .collect();
    require(
        output.iter().all(|v| v.is_finite()),
        "nonfinite guided prediction",
    )?;
    Ok(output)
}

/// Exact frozen DMD tensor coverage. Views retain caller-owned payloads; validation never merges.
pub fn dmd_lora_shapes() -> BTreeMap<String, Vec<usize>> {
    let mut expected = BTreeMap::new();
    for index in 0..42 {
        for name in DMD_PROJECTIONS {
            let input = if name == "ffn_down" { 8192 } else { 3072 };
            let output = if name == "ffn_up_gate" { 16384 } else { 3072 };
            let prefix = format!("diffusion_model.layers.{index}.proj.{name}");
            expected.insert(format!("{prefix}.lora_down.weight"), vec![128, input]);
            expected.insert(format!("{prefix}.lora_up.weight"), vec![output, 128]);
            expected.insert(format!("{prefix}.alpha"), vec![]);
        }
    }
    expected
}
/// Exact tensor coverage of the DMD2 LoRA: PEFT keys, rank 256 (512 on `ffn_up_gate`), no alpha
/// tensors because its alpha equals its rank.
pub fn dmd2_lora_shapes() -> BTreeMap<String, Vec<usize>> {
    let blocks = (0..42).flat_map(|index| {
        DMD_PROJECTIONS.map(|name| {
            let (input, output, rank) = match name {
                "ffn_down" => (8192, 3072, 256),
                "ffn_up_gate" => (3072, 16384, 512),
                _ => (3072, 3072, 256),
            };
            (format!("layers.{index}.proj.{name}"), input, output, rank)
        })
    });
    let trunk = DMD2_TRUNK_MODULES
        .into_iter()
        .zip([(256, 3072), (3072, 3072), (3072, 18432), (3072, 6144)])
        .map(|(name, (input, output))| (name.to_owned(), input, output, 256));
    blocks
        .chain(trunk)
        .flat_map(|(path, input, output, rank)| {
            let prefix = format!("{PEFT_KEY_PREFIX}{path}");
            [
                (format!("{prefix}.lora_A.weight"), vec![rank, input]),
                (format!("{prefix}.lora_B.weight"), vec![output, rank]),
            ]
        })
        .collect()
}
/// Key prefix of a PEFT-format adapter file.
pub const PEFT_KEY_PREFIX: &str = "base_model.model.";
/// Exact tensor coverage of the distillation LoRA `acceleration` applies unmerged.
pub fn unmerged_lora_shapes(acceleration: MossImageAcceleration) -> BTreeMap<String, Vec<usize>> {
    if acceleration == MossImageAcceleration::Dmd2Bf16 {
        dmd2_lora_shapes()
    } else {
        dmd_lora_shapes()
    }
}
pub fn dmd_replacement_shapes() -> BTreeMap<String, Vec<usize>> {
    [
        ("time_embedding.0.weight", vec![3072, 256]),
        ("time_embedding.0.bias", vec![3072]),
        ("time_embedding.2.weight", vec![3072, 3072]),
        ("time_embedding.2.bias", vec![3072]),
        ("shared_block_modulation.bias", vec![18432]),
        ("video_head_modulation.bias", vec![6144]),
    ]
    .into_iter()
    .map(|(k, s)| (k.into(), s))
    .collect()
}
pub fn validate_dmd_tensors(
    tensors: &BTreeMap<String, TensorView<'_>>,
    expected: &BTreeMap<String, Vec<usize>>,
) -> Result<()> {
    require(
        tensors.keys().collect::<BTreeSet<_>>() == expected.keys().collect::<BTreeSet<_>>(),
        "DMD tensor keys must be consumed exactly",
    )?;
    for (name, shape) in expected {
        let view = &tensors[name];
        let elements = shape.iter().try_fold(1usize, |n, v| n.checked_mul(*v));
        // The PEFT DMD2 LoRA is published in BF16; every other distillation tensor is FP32.
        let (dtype, width) = if name.starts_with(PEFT_KEY_PREFIX) {
            (Dtype::BF16, 2)
        } else {
            (Dtype::F32, 4)
        };
        require(
            view.dtype == dtype
                && (view.shape == shape
                    || (name.ends_with(".alpha")
                        && view.shape.iter().try_fold(1usize, |n, v| n.checked_mul(*v))
                            == Some(1)))
                && elements.and_then(|n| n.checked_mul(width)) == Some(view.data.len()),
            &format!("DMD tensor shape/dtype mismatch: {name}"),
        )?;
        for bytes in view.data.chunks_exact(width) {
            // BF16 is the upper half of an FP32.
            let mut wide = [0; 4];
            wide[4 - width..].copy_from_slice(bytes);
            let v = f32::from_le_bytes(wide);
            if !v.is_finite() || (name.ends_with(".alpha") && v != 128.0) {
                return Err(Error::Unsupported(format!(
                    "MOSS-Image: DMD tensor must be finite (alpha=128): {name}"
                )));
            }
        }
    }
    Ok(())
}
/// Validate all three unmerged files together, bound to one parent checkpoint and the
/// adapter package distilled on it.
pub fn validate_dmd_package(
    parent_repo: &str,
    parent_revision: &str,
    package_repo: &str,
    package_revision: &str,
    lora: &BTreeMap<String, TensorView<'_>>,
    replacements: &BTreeMap<String, TensorView<'_>>,
    dataspace: &BTreeMap<String, TensorView<'_>>,
) -> Result<()> {
    let parent = [MossImageVariant::Base, MossImageVariant::Sft]
        .into_iter()
        .find(|v| v.repository() == parent_repo)
        .unwrap_or(MossImageVariant::Sft);
    parent.validate_identity(parent_repo, parent_revision)?;
    require(
        (package_repo, package_revision) == parent.dmd_source(),
        "DMD package identity mismatch",
    )?;
    validate_dmd_tensors(lora, &dmd_lora_shapes())?;
    validate_dmd_tensors(replacements, &dmd_replacement_shapes())?;
    validate_dmd_tensors(
        dataspace,
        &[
            ("latent_mix.Q".into(), vec![128, 128]),
            ("step_codes".into(), vec![8]),
        ]
        .into_iter()
        .collect(),
    )
}
/// Fixed-noise DMD input x=z+Q*x0. NCHW, Q indexed `[output,input]`, all arithmetic FP32.
pub fn moss_dmd_input(
    noise: &[f32],
    clean: &[f32],
    q: &[f32],
    batch: usize,
    spatial: usize,
) -> Result<Vec<f32>> {
    let size = batch.checked_mul(128).and_then(|n| n.checked_mul(spatial));
    require(
        batch > 0
            && spatial > 0
            && size == Some(noise.len())
            && clean.len() == noise.len()
            && q.len() == 128 * 128,
        "DMD shape mismatch",
    )?;
    require(
        noise.iter().chain(clean).chain(q).all(|v| v.is_finite()),
        "DMD input must be finite FP32",
    )?;
    let mut input = noise.to_vec();
    for b in 0..batch {
        for out in 0..128 {
            for p in 0..spatial {
                let mut mixed = 0.0f32;
                for channel in 0..128 {
                    mixed += q[out * 128 + channel] * clean[(b * 128 + channel) * spatial + p];
                }
                input[(b * 128 + out) * spatial + p] += mixed;
            }
        }
    }
    require(
        input.iter().all(|v| v.is_finite()),
        "nonfinite DMD mixed input",
    )?;
    Ok(input)
}
/// Fixed-noise clean update x0=z-v; deliberately independent of the previous x0 and step size.
pub fn moss_dmd_update(noise: &[f32], velocity: &[f32]) -> Result<Vec<f32>> {
    require(
        noise.len() == velocity.len(),
        "DMD prediction shape mismatch",
    )?;
    let output: Vec<f32> = noise.iter().zip(velocity).map(|(z, v)| z - v).collect();
    require(
        noise
            .iter()
            .chain(velocity)
            .chain(&output)
            .all(|v| v.is_finite()),
        "nonfinite DMD update",
    )?;
    Ok(output)
}

/// MOSS-Image's published CFG scale, which NAG requires switched off (`1.0`).
pub const MOSS_IMAGE_DEFAULT_GUIDANCE: f32 =
    gen_core_moss_image_policy::MossImageAcceleration::Off.default_guidance();

/// Extra activation geometry of one NAG denoise: the 3072-wide single-stream DiT (8192-wide SwiGLU)
/// over 4096-wide Qwen3.5 caption rows of at most `max_sequence_length` (4096) tokens, activations
/// in f32. Edit captions carry no image tokens, so they share the text bound.
pub const MOSS_IMAGE_NAG_WORKSPACE: gen_core::NagWorkspace = gen_core::NagWorkspace {
    hidden_size: 3072,
    intermediate_size: 8192,
    text_embedding_width: 4096,
    max_text_tokens: 4096,
    max_edit_text_tokens: 4096,
    activation_element_bytes: 4,
    image_patch_edge: 16,
};

/// NAG on MOSS-Image text-to-image and edit: CFG (`guidance`) must be `1.0`, and the
/// skip-layer/PAG guidance stay off.
pub fn moss_image_nag_capability() -> gen_core::NagCapability {
    gen_core::NagCapability::new(MOSS_IMAGE_DEFAULT_GUIDANCE, 1.0)
        .with_workspace(MOSS_IMAGE_NAG_WORKSPACE)
}

/// The request's CFG default under its selected acceleration, from the same resolution MOSS
/// sampling uses: the turbo flows default to CFG off (`1.0`), so NAG on them needs no `guidance`.
pub fn moss_image_nag_selected_default(request: &gen_core::GenerationRequest) -> Option<f32> {
    let acceleration = request
        .extensions
        .moss_image
        .as_ref()
        .and_then(|moss| moss.options.as_ref())
        .map(|options| options.acceleration)
        .unwrap_or_default();
    Some(gen_core_moss_image_policy::MossImageAcceleration::from(acceleration).default_guidance())
}

/// Declare beside [`moss_image_nag_capability`] on every MOSS route, on both backends.
pub const MOSS_IMAGE_NAG_SELECTED_DEFAULT: gen_core::nag::NagSelectedDefault =
    gen_core::nag::NagSelectedDefault::new(moss_image_nag_selected_default);

pub const MOSS_VAE_DECODER_CHANNELS: [usize; 4] = [96, 192, 384, 384];
pub const MOSS_TEXT_ENCODER_PREFIX: &str = "language_model";
/// Optional package components required by this exact load mode. These must be included in ordinary
/// LoadSpec prepared identities; switching the mode requires a distinct load/cache entry.
pub fn moss_dmd_components(acceleration: MossImageAcceleration) -> &'static [&'static str] {
    match acceleration {
        MossImageAcceleration::Off => &[],
        MossImageAcceleration::Turbo4Fp32 => &[TURBO4_TRANSFORMER_COMPONENT],
        MossImageAcceleration::Turbo4Bf16 => &[TURBO4_LORA_COMPONENT],
        MossImageAcceleration::Turbo8Bf16 | MossImageAcceleration::Turbo8Fp32 => {
            &[DMD_LORA_COMPONENT]
        }
        MossImageAcceleration::Dmd2Bf16 => &[DMD2_LORA_COMPONENT],
        MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16) => &[
            DMD_LORA_COMPONENT,
            DMD_TIME_COMPONENT,
            DMD_DATASPACE_COMPONENT,
        ],
        MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32) => {
            &[DMD_TRANSFORMER_COMPONENT, DMD_DATASPACE_COMPONENT]
        }
    }
}

/// Native scheduler configuration; incompatible diffusion schedules never fall back silently.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MossImageSchedulerConfig {
    pub shift: f32,
    pub training_shift: f32,
}
impl Default for MossImageSchedulerConfig {
    fn default() -> Self {
        Self {
            shift: 5.0,
            training_shift: 1.0,
        }
    }
}
impl MossImageSchedulerConfig {
    pub fn from_json(value: &serde_json::Value) -> Result<Self> {
        require(
            value["_class_name"] == "MOSSImageScheduler"
                && value["num_train_timesteps"].as_u64() == Some(1000),
            "expected the MOSS 1000-step training scheduler",
        )?;
        for flag in [
            "invert_sigmas",
            "stochastic_sampling",
            "use_dynamic_shifting",
            "use_karras_sigmas",
            "use_exponential_sigmas",
            "use_beta_sigmas",
        ] {
            require(
                value.get(flag).is_none_or(|v| v.as_bool() == Some(false)),
                "alternate scheduler flags are unsupported",
            )?;
        }
        let shift = value["shift"]
            .as_f64()
            .map(|v| v as f32)
            .ok_or_else(|| Error::Unsupported("MOSS scheduler shift missing".into()))?;
        let training_shift = value["training_shift"]
            .as_f64()
            .map(|v| v as f32)
            .ok_or_else(|| Error::Unsupported("MOSS training shift missing".into()))?;
        moss_image_schedule(1, shift, training_shift)?;
        Ok(Self {
            shift,
            training_shift,
        })
    }
}
pub fn moss_dmd_step_codes(codes: &[f32], steps: u32) -> Result<&[f32]> {
    require(
        codes.len() == 8 && codes.iter().all(|v| v.is_finite()) && (1..=8).contains(&steps),
        "DMD requires eight finite codes and a trained prefix in 1..=8",
    )?;
    Ok(&codes[..steps as usize])
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::moss_image::nearest_training_sigma;
    use gen_core::GenerationRequest;
    fn fixture() -> serde_json::Value {
        serde_json::from_str(include_str!(
            "../../gen-core/tests/fixtures/moss_image/goldens.json"
        ))
        .unwrap()
    }
    fn dmd_request() -> GenerationRequest {
        GenerationRequest {
            extensions: gen_core::FamilyExtensions {
                moss_image: Some(gen_core::MossImageExtension::from_options(
                    MossImageOptions {
                        acceleration: MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
                        ..Default::default()
                    },
                )),
                ..Default::default()
            },
            ..Default::default()
        }
    }
    #[test]
    fn nag_selected_default_is_the_resolved_sampling_default() {
        for acceleration in [
            MossImageAcceleration::Off,
            MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
            MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
            MossImageAcceleration::Turbo4Fp32,
            MossImageAcceleration::Turbo4Bf16,
            MossImageAcceleration::Turbo8Bf16,
            MossImageAcceleration::Turbo8Fp32,
            MossImageAcceleration::Dmd2Bf16,
        ] {
            let request = GenerationRequest {
                extensions: gen_core::FamilyExtensions {
                    moss_image: Some(gen_core::MossImageExtension::from_options(
                        MossImageOptions {
                            acceleration,
                            ..Default::default()
                        },
                    )),
                    ..Default::default()
                },
                ..Default::default()
            };
            let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
            assert_eq!(
                MOSS_IMAGE_NAG_SELECTED_DEFAULT.resolve(&request),
                Some(resolved.guidance),
                "{acceleration:?}"
            );
        }
        // No MOSS options is ordinary sampling at the route default.
        assert_eq!(
            moss_image_nag_selected_default(&GenerationRequest::default()),
            Some(MOSS_IMAGE_DEFAULT_GUIDANCE)
        );
        assert_eq!(
            moss_image_nag_capability().default_guidance,
            MOSS_IMAGE_DEFAULT_GUIDANCE
        );
    }
    #[test]
    fn defaults_are_ordinary_for_both_models_and_mode_transitions() {
        for variant in [MossImageVariant::Base, MossImageVariant::Sft] {
            let r = MossImageResolved::resolve(variant, &GenerationRequest::default()).unwrap();
            assert_eq!(r.acceleration, MossImageAcceleration::Off);
            assert_eq!(
                (r.steps, r.guidance, r.shift, r.training_shift),
                (50, 3.0, 5.0, 1.0)
            );
            assert_eq!(r.uncond_skip_layers, [22]);
        }
        let mut req = dmd_request();
        assert_eq!(
            MossImageResolved::resolve(MossImageVariant::Sft, &req)
                .unwrap()
                .steps,
            8
        );
        req.extensions.moss_image = None;
        assert_eq!(
            MossImageResolved::resolve(MossImageVariant::Sft, &req)
                .unwrap()
                .steps,
            50
        );
        assert!(moss_dmd_components(MossImageAcceleration::Off).is_empty());
    }
    #[test]
    fn dmd_rejects_every_incompatible_control_and_accepts_both_published_policies() {
        assert!(MossImageResolved::resolve(MossImageVariant::Base, &dmd_request()).is_ok());
        for policy in [MossDmdPrecision::UnmergedBf16, MossDmdPrecision::FullFp32] {
            for steps in 1..=8 {
                let mut req = dmd_request();
                req.steps = Some(steps);
                req.extensions
                    .moss_image
                    .as_mut()
                    .unwrap()
                    .options
                    .as_mut()
                    .unwrap()
                    .acceleration = MossImageAcceleration::Dmd(policy);
                assert!(MossImageResolved::resolve(MossImageVariant::Sft, &req).is_ok());
            }
        }
        let mutations: &[fn(&mut GenerationRequest)] = &[
            |r| r.steps = Some(0),
            |r| r.steps = Some(9),
            |r| r.guidance = Some(1.0),
            |r| r.negative_prompt = Some("bad".into()),
            |r| r.sampler = Some("euler".into()),
            |r| r.scheduler = Some("moss_training_grid".into()),
            |r| r.scheduler_shift = Some(5.0),
            |r| r.true_cfg = Some(3.0),
            |r| r.guidance_method = Some("cfg".into()),
            |r| {
                r.extensions
                    .moss_image
                    .as_mut()
                    .unwrap()
                    .options
                    .as_mut()
                    .unwrap()
                    .training_shift = Some(1.0)
            },
            |r| {
                r.extensions
                    .moss_image
                    .as_mut()
                    .unwrap()
                    .options
                    .as_mut()
                    .unwrap()
                    .uncond_skip_layers = Some(vec![])
            },
            |r| {
                r.extensions
                    .moss_image
                    .as_mut()
                    .unwrap()
                    .options
                    .as_mut()
                    .unwrap()
                    .slg = Some(MossSkipLayerGuidance {
                    layers: vec![24],
                    scale: 3.0,
                    start: 0.0,
                    stop: 1.0,
                })
            },
        ];
        for mutate in mutations {
            let mut r = dmd_request();
            mutate(&mut r);
            assert!(
                MossImageResolved::resolve(MossImageVariant::Sft, &r).is_err(),
                "{r:?}"
            );
        }
    }
    #[test]
    fn ordinary_controls_validate_boundaries_and_nonfinite_floor() {
        let mut r = GenerationRequest {
            width: 1280,
            height: 768,
            guidance: Some(1.0),
            extensions: gen_core::FamilyExtensions {
                moss_image: Some(gen_core::MossImageExtension::from_options(
                    MossImageOptions {
                        max_sequence_length: 1,
                        uncond_skip_layers: Some(vec![]),
                        slg: Some(MossSkipLayerGuidance {
                            layers: vec![0, 41],
                            scale: 3.0,
                            start: 0.25,
                            stop: 0.75,
                        }),
                        ..Default::default()
                    },
                )),
                ..Default::default()
            },
            ..Default::default()
        };
        let resolved = MossImageResolved::resolve(MossImageVariant::Base, &r).unwrap();
        assert!(!resolved.skipping_active(0, 4));
        assert!(resolved.skipping_active(1, 4));
        assert!(!resolved.skipping_active(3, 4));
        r.extensions
            .moss_image
            .as_mut()
            .unwrap()
            .options
            .as_mut()
            .unwrap()
            .slg
            .as_mut()
            .unwrap()
            .scale = f32::NAN;
        assert_eq!(r.first_nonfinite_float().unwrap().0, "moss_image.slg.scale");
        assert!(MossImageResolved::resolve(MossImageVariant::Base, &r).is_err());
        r.extensions.moss_image = None;
        r.width = 1023;
        assert!(MossImageResolved::resolve(MossImageVariant::Base, &r).is_err());
        r.width = 1024;
        r.scheduler = Some("flux2".into());
        assert!(MossImageResolved::resolve(MossImageVariant::Base, &r).is_err());
    }
    #[test]
    fn frozen_config_and_asset_identities_cannot_select_a_sibling() {
        let config: serde_json::Value = serde_json::from_str(include_str!(
            "../../gen-core/tests/fixtures/moss_image/transformer_config.json"
        ))
        .unwrap();
        assert_eq!(
            MossImageConfig::from_json(&config).unwrap(),
            MossImageConfig::default()
        );
        let mut changed = config;
        changed["num_layers"] = 41.into();
        assert!(MossImageConfig::from_json(&changed).is_err());
        assert!(MossImageVariant::Sft
            .validate_identity(BASE_REPO, BASE_REVISION)
            .is_err());
        assert!(MossImageVariant::Sft
            .validate_identity(SFT_REPO, SFT_REVISION)
            .is_ok());
        let vae: serde_json::Value = serde_json::from_str(include_str!(
            "../../gen-core/tests/fixtures/moss_image/vae_config.json"
        ))
        .unwrap();
        assert_eq!(
            vae["decoder_block_out_channels"],
            serde_json::json!(MOSS_VAE_DECODER_CHANNELS)
        );
        let encoder: serde_json::Value = serde_json::from_str(include_str!(
            "../../gen-core/tests/fixtures/moss_image/text_encoder_config.json"
        ))
        .unwrap();
        assert_eq!(encoder["architectures"][0], "Qwen3_5Model");
        assert_eq!(encoder["text_config"]["hidden_size"], 4096);
    }
    #[test]
    fn author_schedule_and_f64_time_goldens() {
        let fixture = fixture();
        let expected = fixture["author_schedule_50"]["sigmas"].as_array().unwrap();
        let actual = moss_image_schedule(50, 5.0, 1.0).unwrap();
        assert_eq!(actual.len(), expected.len());
        // The recorded torch float32 linspace backend can vary by one ULP; snap indices cannot.
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (*a - e.as_f64().unwrap() as f32).abs() < 1.3e-7,
                "{a} != {e}"
            );
        }
        assert_eq!(nearest_training_sigma(&[0.0, 0.5, 1.0], 0.25), 0.0);
        assert_eq!(nearest_training_sigma(&[0.0, 0.5, 1.0], 0.75), 0.5);
        assert_eq!(moss_image_schedule(1, 5.0, 1.0).unwrap(), [1.0, 0.0]);
        let many = moss_image_schedule(2000, 5.0, 1.0).unwrap();
        assert!(many.len() <= 1001 && many.windows(2).all(|p| p[0] > p[1]));
        for args in [
            (0, 5., 1.),
            (50, 0., 1.),
            (50, f32::NAN, 1.),
            (50, 5., f32::INFINITY),
        ] {
            assert!(moss_image_schedule(args.0, args.1, args.2).is_err());
        }
        let actual = moss_time_features(987.0).unwrap();
        for (a, e) in actual
            .iter()
            .zip(fixture["time_features"]["values"].as_array().unwrap())
        {
            assert!((*a - e.as_f64().unwrap() as f32).abs() < 2e-7);
        }
        assert!(moss_time_features(f32::NAN).is_err());
    }
    #[test]
    fn guidance_pins_cfg_one_slg_and_normal_cfg() {
        assert_eq!(
            moss_guidance(&[4.], Some(&[1.]), Some(&[2.]), 3., 2.).unwrap(),
            [14.]
        );
        assert_eq!(
            moss_guidance(&[4.], None, Some(&[2.]), 1., 3.).unwrap(),
            [8.]
        );
        assert_eq!(moss_guidance(&[4.], None, None, 1., 0.).unwrap(), [4.]);
        assert!(moss_guidance(&[4.], None, None, 3., 0.).is_err());
        assert!(moss_guidance(&[f32::NAN], None, None, 1., 0.).is_err());
    }
    #[test]
    fn guidance_with_pag_combines_cfg_slg_dmd_and_preserves_scale_zero_identity() {
        use gen_core::PagConfig;

        let cond = [-0.0_f32, 4.0, -2.5, 1.25];
        let uncond = [0.0_f32, 1.0, -0.5, 0.25];
        let skipped = [0.0_f32, 2.0, -1.5, 0.75];
        let perturbed = [0.0_f32, 1.5, -1.0, 2.25];

        // Scale 0.0 is strictly bit-identical to baseline moss_guidance without needing perturbed.
        for (u, s, cfg, slg) in [
            (Some(uncond.as_slice()), None, 3.0_f32, 0.0_f32),
            (Some(uncond.as_slice()), Some(skipped.as_slice()), 3.0, 2.0),
            (None, Some(skipped.as_slice()), 1.0, 3.0),
            (None, None, 1.0, 0.0),
        ] {
            let baseline = moss_guidance(&cond, u, s, cfg, slg).unwrap();
            let zero_pag = moss_guidance_with_pag(&cond, u, s, None, cfg, slg, 0.0).unwrap();
            let zero_pag_with_pert =
                moss_guidance_with_pag(&cond, u, s, Some(&perturbed), cfg, slg, 0.0).unwrap();
            assert_eq!(
                baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                zero_pag.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                zero_pag_with_pert
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }

        // Ordinary CFG + SLG + PAG: base = 1 + 3*(4-1) + 2*(4-2) = 14; + 2.5*(4 - 1.5) = 20.25.
        let combined = moss_guidance_with_pag(
            &[4.0],
            Some(&[1.0]),
            Some(&[2.0]),
            Some(&[1.5]),
            3.0,
            2.0,
            2.5,
        )
        .unwrap();
        assert_eq!(combined, [20.25]);

        // CFG == 1.0 (uncond omitted) + PAG: 4 + 2.0*(4 - 1.5) = 9.0.
        assert_eq!(
            moss_guidance_with_pag(&[4.0], None, None, Some(&[1.5]), 1.0, 0.0, 2.0).unwrap(),
            [9.0]
        );

        // 8-step DMD + PAG: velocity = v_cond + pag_scale * (v_cond - v_perturbed), x0 = z - v.
        assert_eq!(
            moss_dmd_velocity_with_pag(&cond, None, 0.0)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            cond.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let v_dmd = moss_dmd_velocity_with_pag(&[3.0, -1.0], Some(&[1.0, 0.5]), 2.0).unwrap();
        assert_eq!(v_dmd, [7.0, -4.0]);
        assert_eq!(moss_dmd_update(&[10.0, -2.0], &v_dmd).unwrap(), [3.0, 2.0]);

        // Resolved PAG coexists with uncond_skip_layers + SLG and with 8-step DMD.
        let ordinary_pag_req = GenerationRequest {
            steps: Some(10),
            guidance: Some(3.5),
            features: gen_core::FeatureParams {
                pag: Some(PagConfig {
                    scale: 2.5,
                    layers: None,
                    start: Some(0.2),
                    stop: Some(0.8),
                    adaptive_scale: Some(1.0),
                }),
                ..Default::default()
            },
            extensions: gen_core::FamilyExtensions {
                moss_image: Some(gen_core::MossImageExtension::from_options(
                    MossImageOptions {
                        uncond_skip_layers: Some(vec![22]),
                        slg: Some(MossSkipLayerGuidance {
                            layers: vec![24],
                            scale: 1.5,
                            start: 0.1,
                            stop: 0.9,
                        }),
                        ..Default::default()
                    },
                )),
                ..Default::default()
            },
            ..Default::default()
        };
        for variant in [MossImageVariant::Base, MossImageVariant::Sft] {
            let resolved = MossImageResolved::resolve(variant, &ordinary_pag_req).unwrap();
            let pag = resolved.pag.as_ref().expect("active PAG");
            assert_eq!(pag.layers, [20]);
            assert_eq!(resolved.pag_step_scale(0, 10), 0.0);
            assert!((resolved.pag_step_scale(2, 10) - 2.3).abs() < 1e-6);
            assert_eq!(resolved.pag_step_scale(8, 10), 0.0);
            assert_eq!(pag.execution_report(10).active_steps, 6);
        }

        let mut dmd_pag_req = dmd_request();
        dmd_pag_req.features.pag = Some(PagConfig {
            scale: 2.0,
            layers: Some(vec![41, 0, 20]),
            start: Some(0.0),
            stop: Some(0.5),
            adaptive_scale: None,
        });
        let resolved_dmd = MossImageResolved::resolve(MossImageVariant::Sft, &dmd_pag_req).unwrap();
        let dmd_pag = resolved_dmd.pag.as_ref().expect("DMD PAG");
        assert_eq!(dmd_pag.layers, [0, 20, 41]);
        assert_eq!(dmd_pag.execution_report(8).active_steps, 4);

        // Reject missing perturbed branch, mismatched lengths, negative/non-finite PAG scale.
        assert!(moss_guidance_with_pag(&[4.0], None, None, None, 1.0, 0.0, 1.0).is_err());
        assert!(
            moss_guidance_with_pag(&[4.0, 2.0], None, None, Some(&[1.0]), 1.0, 0.0, 1.0).is_err()
        );
        assert!(moss_guidance_with_pag(&[4.0], None, None, Some(&[1.0]), 1.0, 0.0, -0.1).is_err());
        assert!(
            moss_guidance_with_pag(&[4.0], None, None, Some(&[f32::NAN]), 1.0, 0.0, 0.0).is_err()
        );
        assert!(moss_dmd_velocity_with_pag(&[4.0], None, 1.0).is_err());
        assert!(moss_dmd_velocity_with_pag(&[4.0], Some(&[1.0, 2.0]), 1.0).is_err());
        assert!(moss_dmd_velocity_with_pag(&[4.0], Some(&[1.0]), f32::NAN).is_err());
    }
    #[test]
    fn nonsymmetric_mix_and_fixed_noise_recurrence_match_hand_fixture() {
        let f = fixture();
        let mut z = vec![0.; 256];
        z[0] = 2.;
        z[2] = -1.; // spatial=2, channel offsets 0 and2
        let mut q = vec![0.; 128 * 128];
        q[0] = 0.5;
        q[1] = 2.;
        q[128] = -1.;
        q[129] = 0.25;
        let mut clean = vec![0.; 256];
        for (i, code) in [0.125, 0.75].into_iter().enumerate() {
            let x = moss_dmd_input(&z, &clean, &q, 1, 2).unwrap();
            assert_eq!(x[0], f["dmd"]["inputs"][i][0].as_f64().unwrap() as f32);
            assert_eq!(x[2], f["dmd"]["inputs"][i][1].as_f64().unwrap() as f32);
            let v = x.iter().map(|x| x * code).collect::<Vec<_>>();
            clean = moss_dmd_update(&z, &v).unwrap();
            assert_eq!(clean[0], f["dmd"]["clean"][i][0].as_f64().unwrap() as f32);
            assert_eq!(clean[2], f["dmd"]["clean"][i][1].as_f64().unwrap() as f32);
        }
        assert!(moss_dmd_input(&z, &clean, &q, 2, 2).is_err());
        q[0] = f32::NAN;
        assert!(moss_dmd_input(&z, &clean, &q, 1, 2).is_err());
        assert!(moss_dmd_update(&[f32::INFINITY], &[1.]).is_err());
    }
    #[test]
    fn strict_dmd_tensor_coverage_shapes_values_and_replacements() {
        let shapes = dmd_lora_shapes();
        assert_eq!(shapes.len(), 42 * 6 * 3);
        assert_eq!(
            shapes["diffusion_model.layers.41.proj.ffn_up_gate.lora_up.weight"],
            [16384, 128]
        );
        assert_eq!(
            shapes["diffusion_model.layers.41.proj.ffn_down.lora_down.weight"],
            [128, 8192]
        );
        let replacements = dmd_replacement_shapes();
        assert_eq!(replacements.len(), 6);
        assert_eq!(replacements["shared_block_modulation.bias"], [18432]);
        assert_eq!(replacements["video_head_modulation.bias"], [6144]);
        let bytes = 128f32.to_le_bytes();
        let expected = [("x.alpha".into(), vec![])].into_iter().collect();
        let mut views = BTreeMap::new();
        views.insert(
            "x.alpha".into(),
            TensorView {
                dtype: Dtype::F32,
                shape: &[],
                data: &bytes,
            },
        );
        validate_dmd_tensors(&views, &expected).unwrap();
        views.insert(
            "extra".into(),
            TensorView {
                dtype: Dtype::F32,
                shape: &[],
                data: &bytes,
            },
        );
        assert!(validate_dmd_tensors(&views, &expected).is_err());
        views.remove("extra");
        let nan = f32::NAN.to_le_bytes();
        views.insert(
            "x.alpha".into(),
            TensorView {
                dtype: Dtype::F32,
                shape: &[],
                data: &nan,
            },
        );
        assert!(validate_dmd_tensors(&views, &expected).is_err());
        views.insert(
            "x.alpha".into(),
            TensorView {
                dtype: Dtype::BF16,
                shape: &[],
                data: &bytes,
            },
        );
        assert!(validate_dmd_tensors(&views, &expected).is_err());
        assert!(validate_dmd_package(
            BASE_REPO,
            BASE_REVISION,
            DMD_REPO,
            DMD_REVISION,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new()
        )
        .is_err());
    }
    #[test]
    fn advanced_embeddings_masks_batch_supplied_noise_and_latent_output() {
        let values = vec![0.; 2 * 3 * 4096];
        let mask = [1, 1, 0, 1, 0, 0];
        let mut r = GenerationRequest {
            count: 2,
            width: 16,
            height: 32,
            ..Default::default()
        };
        let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &r).unwrap();
        let noise = vec![0.; 4 * 128 * 2];
        let mut inputs = MossImageAdvancedInputs {
            positive: Some(MossImageEmbeddings {
                values: &values,
                batch: 2,
                sequence: 3,
                mask: Some(&mask),
            }),
            noise: Some(&noise),
            output: MossImageOutputKind::Latents,
            ..Default::default()
        };
        assert_eq!(inputs.validate(&r, &resolved).unwrap(), 4);
        let bad_mask = [1, 1, 0, 0, 0, 0];
        inputs.positive.as_mut().unwrap().mask = Some(&bad_mask);
        assert!(inputs.validate(&r, &resolved).is_err());
        let bad_mask = [1, 2, 0, 1, 0, 0];
        inputs.positive.as_mut().unwrap().mask = Some(&bad_mask);
        assert!(inputs.validate(&r, &resolved).is_err());
        inputs.positive.as_mut().unwrap().mask = Some(&mask);
        r.prompt = "text conflicts".into();
        assert!(inputs.validate(&r, &resolved).is_err());
        r.prompt.clear();
        inputs.noise = Some(&noise[..noise.len() - 1]);
        assert!(inputs.validate(&r, &resolved).is_err());
    }
}

#[cfg(test)]
mod package_tests {
    use super::*;
    use gen_core::GenerationRequest;
    #[test]
    fn source_fixture_hashes_scheduler_and_step_codes_are_pinned() {
        use sha2::{Digest, Sha256};
        let gold: serde_json::Value = serde_json::from_str(include_str!(
            "../../gen-core/tests/fixtures/moss_image/goldens.json"
        ))
        .unwrap();
        for (path, bytes) in [
            (
                "transformer/config.json",
                include_bytes!("../../gen-core/tests/fixtures/moss_image/transformer_config.json")
                    .as_slice(),
            ),
            (
                "scheduler/scheduler_config.json",
                include_bytes!(
                    "../../gen-core/tests/fixtures/moss_image/scheduler_scheduler_config.json"
                )
                .as_slice(),
            ),
            (
                "text_encoder/config.json",
                include_bytes!("../../gen-core/tests/fixtures/moss_image/text_encoder_config.json")
                    .as_slice(),
            ),
            (
                "vae/config.json",
                include_bytes!("../../gen-core/tests/fixtures/moss_image/vae_config.json")
                    .as_slice(),
            ),
        ] {
            assert_eq!(
                format!("{:x}", Sha256::digest(bytes)),
                gold["source"]["small_file_sha256"][path].as_str().unwrap()
            );
        }
        let mut config: serde_json::Value = serde_json::from_str(include_str!(
            "../../gen-core/tests/fixtures/moss_image/scheduler_scheduler_config.json"
        ))
        .unwrap();
        assert_eq!(
            MossImageSchedulerConfig::from_json(&config).unwrap(),
            MossImageSchedulerConfig::default()
        );
        config["use_dynamic_shifting"] = true.into();
        assert!(MossImageSchedulerConfig::from_json(&config).is_err());
        assert_eq!(
            moss_dmd_step_codes(&[0., 1., 2., 3., 4., 5., 6., 7.], 3).unwrap(),
            [0., 1., 2.]
        );
        assert!(moss_dmd_step_codes(&[0.; 7], 3).is_err());
        assert!(moss_dmd_step_codes(&[f32::NAN; 8], 3).is_err());
        assert!(moss_dmd_step_codes(&[0.; 8], 9).is_err());
    }
    #[test]
    fn entire_unmerged_package_accepts_exact_coverage_and_detects_missing_bias() {
        let lora_shapes = dmd_lora_shapes();
        let replacement_shapes = dmd_replacement_shapes();
        let dataspace_shapes: BTreeMap<String, Vec<usize>> = [
            ("latent_mix.Q".into(), vec![128, 128]),
            ("step_codes".into(), vec![8]),
        ]
        .into_iter()
        .collect();
        // Reuse one zero payload across independent views rather than allocating model weights.
        let zeros = vec![0u8; 3072 * 3072 * 4];
        let alpha = 128f32.to_le_bytes();
        fn views<'a>(
            shapes: &'a BTreeMap<String, Vec<usize>>,
            zeros: &'a [u8],
            alpha: &'a [u8],
        ) -> BTreeMap<String, TensorView<'a>> {
            shapes
                .iter()
                .map(|(key, shape)| {
                    let bytes = shape.iter().product::<usize>() * 4;
                    (
                        key.clone(),
                        TensorView {
                            dtype: Dtype::F32,
                            shape: shape.as_slice(),
                            data: if key.ends_with(".alpha") {
                                alpha
                            } else {
                                &zeros[..bytes]
                            },
                        },
                    )
                })
                .collect()
        }
        let lora = views(&lora_shapes, &zeros, &alpha);
        let mut replacements = views(&replacement_shapes, &zeros, &alpha);
        let ds = views(&dataspace_shapes, &zeros, &alpha);
        validate_dmd_package(
            SFT_REPO,
            SFT_REVISION,
            DMD_REPO,
            DMD_REVISION,
            &lora,
            &replacements,
            &ds,
        )
        .unwrap();
        replacements.remove("video_head_modulation.bias");
        assert!(validate_dmd_package(
            SFT_REPO,
            SFT_REVISION,
            DMD_REPO,
            DMD_REVISION,
            &lora,
            &replacements,
            &ds
        )
        .is_err());
        assert!(validate_dmd_package(
            SFT_REPO,
            SFT_REVISION,
            DMD_REPO,
            "wrong-revision",
            &lora,
            &replacements,
            &ds
        )
        .is_err());
    }
    #[test]
    fn controls_are_refused_by_other_provider_routes_on_shared_floor() {
        let caps = gen_core::Capabilities {
            max_count: 8,
            max_size: 2048,
            ..Default::default()
        };
        let request = GenerationRequest {
            extensions: gen_core::FamilyExtensions {
                moss_image: Some(gen_core::MossImageExtension::from_options(
                    MossImageOptions::default(),
                )),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(caps
            .validate_request("flux2_klein_4b", &request)
            .unwrap_err()
            .to_string()
            .contains("MOSS controls"));
    }
}
