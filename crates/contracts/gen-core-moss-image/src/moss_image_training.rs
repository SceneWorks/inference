//! Portable MOSS adapter contract shared by native backends. The named sampler adapts the
//! published *pretraining* final Stage3 recipe (arXiv:2610.23374v1, Appendix A.2 Eq4), not an
//! unpublished official LoRA/SFT recipe. Posterior-mean caching is a SceneWorks choice.
pub mod admission;
pub mod recovery;

use crate::moss_image::MossImageVariant;
use gen_core::{Error, Result};
use std::collections::BTreeMap;

pub const FORMAT: &str = "moss_transformer_adapter_v1";
pub const SAMPLER: &str = "moss_stage3_v1";
pub const POSTERIOR: &str = "posterior_mean_v1";
/// Caption dropout is explicit and absent on archived native plans.
pub fn caption_dropout(c: &gen_core::TrainingConfig) -> Result<f64> {
    match c.model_options.get("caption_dropout_rate") {
        None => Ok(0.0),
        Some(value) => value
            .as_f64()
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
            .ok_or_else(|| {
                Error::Unsupported(
                    "MOSS caption_dropout_rate must be a finite number from 0 to 1".into(),
                )
            }),
    }
}
/// Stateless, domain-separated by absolute draw index; retries never reroll caption dropout.
pub fn drop_caption(c: &gen_core::TrainingConfig, draw: u64) -> Result<bool> {
    Ok(
        unit_draw(c.seed ^ draw.wrapping_mul(0x9e3779b97f4a7c15) ^ 0x43415054494f4e44)
            < caption_dropout(c)?,
    )
}
/// Eight-step SFT training previews use the published DMD closure, never short ordinary Euler.
pub fn preview_acceleration(
    variant: MossImageVariant,
    c: &gen_core::TrainingConfig,
) -> Result<crate::moss_image::MossImageAcceleration> {
    use crate::moss_image::{MossDmdPrecision, MossImageAcceleration};
    if variant == MossImageVariant::Sft
        && c.sample_every > 0
        && !c.sample_prompts.is_empty()
        && c.sample_steps == 8
    {
        if !matches!(
            c.train_dtype.to_ascii_lowercase().as_str(),
            "bf16" | "bfloat16"
        ) {
            return Err(Error::Unsupported("Eight-step MOSS DMD previews require bf16 training; select ordinary 30/50-step previews for f32 training.".into()));
        }
        if c.sample_guidance_scale != 1.0 {
            return Err(Error::Unsupported(
                "Eight-step MOSS DMD previews require sample guidance 1 (no CFG).".into(),
            ));
        }
        Ok(MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16))
    } else {
        Ok(MossImageAcceleration::Off)
    }
}
/// Lower training's guidance-1/no-CFG convention into the generation request contract.
/// DMD accepts absent/zero raw guidance and no explicit layer-skipping option; ordinary
/// previews keep their configured CFG and the trained-module-aware skip selection.
pub fn preview_request(
    variant: MossImageVariant,
    config: &gen_core::TrainingConfig,
    prompt: &str,
    (width, height): (u32, u32),
    seed: u64,
    cancel: &gen_core::CancelFlag,
) -> Result<(
    gen_core::GenerationRequest,
    crate::moss_image::MossImageResolved,
)> {
    use crate::moss_image::{MossImageAcceleration, MossImageOptions, MossImageResolved};
    let acceleration = preview_acceleration(variant, config)?;
    let ordinary = acceleration == MossImageAcceleration::Off;
    let mut request = gen_core::GenerationRequest {
        prompt: prompt.into(),
        negative_prompt: None,
        width,
        height,
        steps: Some(config.sample_steps),
        guidance: ordinary.then_some(config.sample_guidance_scale),
        seed: Some(seed),
        cancel: cancel.clone(),
        ..Default::default()
    };
    request.extensions.moss_image_mut().options = Some(MossImageOptions {
        acceleration,
        uncond_skip_layers: if ordinary {
            Some(preview_skip_layers(config)?)
        } else {
            None
        },
        ..Default::default()
    });
    let resolved = MossImageResolved::resolve(variant, &request)?;
    Ok((request, resolved))
}

/// Shift-5 uniform flow-matching timesteps used by the AI Toolkit MOSS preset.
pub fn shifted_sigma(unit: f64) -> Result<f32> {
    if !unit.is_finite() || !(0.0..1.0).contains(&unit) {
        return Err(Error::Unsupported(
            "MOSS timestep draw must lie in [0,1)".into(),
        ));
    }
    Ok((5.0 * unit / (1.0 + 4.0 * unit)) as f32)
}
/// Preserve the publisher's negative-branch layer 22 only when that layer is unadapted.
pub fn preview_skip_layers(c: &gen_core::TrainingConfig) -> Result<Vec<u32>> {
    Ok(
        if target_paths(42, &c.lora_target_modules)?
            .iter()
            .any(|p| p.starts_with("layers.22."))
        {
            Vec::new()
        } else {
            vec![22]
        },
    )
}
pub const PROJECTIONS: [&str; 6] = ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"];

pub fn target_paths(layers: usize, suffixes: &[String]) -> Result<Vec<String>> {
    let all: Vec<_> = (0..layers)
        .flat_map(|i| {
            PROJECTIONS
                .into_iter()
                .map(move |p| format!("layers.{i}.proj.{p}"))
        })
        .collect();
    for suffix in suffixes {
        if !all
            .iter()
            .any(|p| p == suffix || p.ends_with(&format!(".{suffix}")))
        {
            return Err(Error::Unsupported(format!(
                "MOSS target {suffix:?} matches no transformer projection"
            )));
        }
    }
    Ok(all
        .into_iter()
        .filter(|p| {
            suffixes.is_empty()
                || suffixes
                    .iter()
                    .any(|s| p == s || p.ends_with(&format!(".{s}")))
        })
        .collect())
}

pub fn metadata(variant: MossImageVariant, sampler: &str) -> BTreeMap<String, String> {
    [
        ("sceneworks_adapter_format", FORMAT),
        ("model_family", "moss_image"),
        ("family", "moss-image"),
        ("baseModel", variant.provider_id()),
        ("base_model", variant.provider_id()),
        ("base_repository", variant.repository()),
        ("base_revision", variant.revision()),
        ("shared_revision", crate::moss_image::SFT_REVISION),
        ("vae_posterior", POSTERIOR),
        ("training_sampler", sampler),
        ("training_objective", "unweighted_flow_velocity_v1"),
        ("adapter_compute", "fp32_residual_v1"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

/// Validates a native adapter's stamp set and returns the parent checkpoint it names.
///
/// Base and SFT share one transformer architecture, so an adapter trained on either parent loads
/// on both checkpoints (2026-10-29 product decision; loaders accept the returned parent either
/// way, while a native EXPORT must still name its actual trained parent — the testkit asserts
/// that separately). The stamps must still name ONE parent consistently: a repository or revision
/// that contradicts the named parent is a provenance defect, not a cross-checkpoint application.
pub fn validate_metadata(meta: &BTreeMap<String, String>) -> Result<MossImageVariant> {
    let parent = meta
        .get("baseModel")
        .and_then(|id| MossImageVariant::from_provider_id(id))
        .ok_or_else(|| {
            Error::Unsupported(
                "MOSS adapter baseModel must name moss_image_base or moss_image_sft".into(),
            )
        })?;
    for (key, expected) in metadata(parent, "") {
        if key == "training_sampler" {
            continue;
        }
        if meta.get(&key) != Some(&expected) {
            return Err(Error::Unsupported(format!("MOSS adapter {key} must be {expected:?}; use an adapter trained for the MOSS Base/SFT checkpoint pair")));
        }
    }
    if meta.get("training_sampler").is_none_or(|s| s.is_empty()) {
        return Err(Error::Unsupported(
            "MOSS adapter has no sampler provenance".into(),
        ));
    }
    Ok(parent)
}

/// Key prefix external MOSS trainers (the maltrainer / ComfyUI convention) put on transformer
/// targets. Loaders strip it per key; the native format stores unprefixed `layers.*` paths.
pub const EXTERNAL_KEY_PREFIX: &str = "diffusion_model.";

/// Whether the adapter declares the native SceneWorks format. No format stamp at all means an
/// external adapter, admitted on tensor evidence (key namespace, geometry, finite factors)
/// alone; any OTHER declared format is refused rather than guessed at.
pub fn is_native_format(meta: &BTreeMap<String, String>) -> Result<bool> {
    match meta.get("sceneworks_adapter_format").map(String::as_str) {
        None => Ok(false),
        Some(value) if value == FORMAT => Ok(true),
        Some(other) => Err(Error::Unsupported(format!(
            "unsupported MOSS adapter format {other:?}; expected {FORMAT:?} or an unstamped external PEFT LoRA"
        ))),
    }
}

/// The global LoRA alpha an external adapter declares (`alpha`, or kohya's `ss_network_alpha`),
/// used only for targets that carry no per-module alpha scalar. `None` when neither stamp exists;
/// a stamp that is present but malformed or non-finite is an error, never a silent fallback.
pub fn external_global_alpha(meta: &BTreeMap<String, String>) -> Result<Option<f32>> {
    for key in ["alpha", "ss_network_alpha"] {
        let Some(raw) = meta.get(key) else { continue };
        let alpha = raw.parse::<f32>().map_err(|_| {
            Error::Unsupported(format!("external MOSS adapter {key} must be a number"))
        })?;
        if !alpha.is_finite() {
            return Err(Error::Unsupported(format!(
                "external MOSS adapter {key} must be finite"
            )));
        }
        return Ok(Some(alpha));
    }
    Ok(None)
}

/// Resolve external PEFT scaling per projection. Omitted alpha means an unscaled residual
/// (alpha = that projection's rank); SVD exports may use different ranks in one file.
/// A supplied tensor alpha wins over file metadata. Native adapters still require their stamps.
pub fn external_lora_alpha(
    tensor_alpha: Option<f32>,
    global_alpha: Option<f32>,
    rank: f32,
) -> Result<f32> {
    let alpha = tensor_alpha.or(global_alpha).unwrap_or(rank);
    if !rank.is_finite() || rank <= 0.0 || !alpha.is_finite() {
        return Err(Error::Unsupported(
            "external MOSS LoRA rank must be positive and alpha finite".into(),
        ));
    }
    Ok(alpha)
}

// Abramowitz-Stegun normal CDF (absolute error < 8e-8). The table is normalized at a=.95,
// rescaled to all 1000 bins, then mixed with rho=.01 uniform mass; never clip a draw at .95.
fn normal_cdf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.2316419 * x.abs());
    let d = 0.3989422804014327 * (-0.5 * x * x).exp();
    let tail = d
        * t
        * (0.319381530
            + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    if x >= 0.0 {
        1.0 - tail
    } else {
        tail
    }
}
fn stage3_cdf(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    1.0 - normal_cdf((((1.0 - x) / x).ln() - (-1.09)) / 0.95)
}
/// Inverse CDF for sigma_j=j/1000, j=1..1000. `unit` is a uniform draw in [0,1).
pub fn stage3_sigma(unit: f64) -> Result<f32> {
    if !unit.is_finite() || !(0.0..1.0).contains(&unit) {
        return Err(Error::Unsupported(
            "MOSS sampler draw must lie in [0,1)".into(),
        ));
    }
    let denominator = stage3_cdf(0.95);
    for j in 1..=1000 {
        let cumulative =
            0.99 * stage3_cdf(0.95 * j as f64 / 1000.0) / denominator + 0.01 * j as f64 / 1000.0;
        if unit < cumulative || j == 1000 {
            return Ok(j as f32 / 1000.0);
        }
    }
    unreachable!()
}
/// Host-only SplitMix draw, identical across backend/device and independent of other RNG use.
pub fn unit_draw(seed: u64) -> f64 {
    let mut x = seed.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    ((x >> 11) as f64) / 9007199254740992.0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn caption_dropout_is_cursor_stable_and_optional_for_archived_plans() {
        let mut c = gen_core::TrainingConfig::default();
        assert_eq!(caption_dropout(&c).unwrap(), 0.0);
        assert!((0..100).all(|i| !drop_caption(&c, i).unwrap()));
        c.model_options
            .insert("caption_dropout_rate".into(), serde_json::json!(0.05));
        let uninterrupted: Vec<_> = (0..1000).map(|i| drop_caption(&c, i).unwrap()).collect();
        let resumed: Vec<_> = (0..400)
            .chain(400..1000)
            .map(|i| drop_caption(&c, i).unwrap())
            .collect();
        assert_eq!(uninterrupted, resumed);
        assert!(uninterrupted.iter().any(|value| *value));
        assert!(uninterrupted.iter().any(|value| !*value));
        c.model_options
            .insert("caption_dropout_rate".into(), serde_json::json!(1.0));
        assert!((0..100).all(|i| drop_caption(&c, i).unwrap()));
        for value in [
            serde_json::json!(-0.1),
            serde_json::json!(1.01),
            serde_json::json!("0.05"),
        ] {
            c.model_options.insert("caption_dropout_rate".into(), value);
            assert!(caption_dropout(&c).is_err());
        }
    }
    #[test]
    fn accelerated_previews_and_shifted_training_are_explicit() {
        use crate::moss_image::MossImageAcceleration;
        let mut c = gen_core::TrainingConfig {
            sample_every: 500,
            sample_steps: 8,
            sample_guidance_scale: 1.0,
            train_dtype: "bf16".into(),
            sample_prompts: vec!["subject".into()],
            ..Default::default()
        };
        assert_ne!(
            preview_acceleration(MossImageVariant::Sft, &c).unwrap(),
            MossImageAcceleration::Off
        );
        assert_eq!(
            preview_acceleration(MossImageVariant::Base, &c).unwrap(),
            MossImageAcceleration::Off
        );
        c.sample_every = 0;
        assert_eq!(
            preview_acceleration(MossImageVariant::Sft, &c).unwrap(),
            MossImageAcceleration::Off
        );
        c.sample_every = 500;
        c.train_dtype = "f32".into();
        assert!(preview_acceleration(MossImageVariant::Sft, &c).is_err());
        c.sample_steps = 30;
        assert_eq!(
            preview_acceleration(MossImageVariant::Sft, &c).unwrap(),
            MossImageAcceleration::Off
        );
        assert_eq!(shifted_sigma(0.0).unwrap(), 0.0);
        assert!((shifted_sigma(0.5).unwrap() - 5.0 / 6.0).abs() < 1e-6);
        assert!(shifted_sigma(1.0).is_err());
        assert!(preview_skip_layers(&c).unwrap().is_empty());
        c.lora_target_modules = target_paths(42, &[])
            .unwrap()
            .into_iter()
            .filter(|p| !p.starts_with("layers.22."))
            .collect();
        assert_eq!(preview_skip_layers(&c).unwrap(), vec![22]);
    }
    #[test]
    fn dmd_preview_request_obeys_the_production_generation_contract() {
        use crate::moss_image::{MossImageAcceleration, MossImageResolved};
        let mut config = gen_core::TrainingConfig {
            sample_every: 500,
            sample_steps: 8,
            sample_guidance_scale: 1.0,
            sample_prompts: vec!["subject portrait".into()],
            train_dtype: "bf16".into(),
            ..Default::default()
        };
        let cancel = gen_core::CancelFlag::new();
        let (request, resolved) = preview_request(
            MossImageVariant::Sft,
            &config,
            "subject portrait",
            (512, 768),
            42,
            &cancel,
        )
        .unwrap();
        assert_ne!(resolved.acceleration, MossImageAcceleration::Off);
        assert_eq!((resolved.steps, resolved.guidance), (8, 0.0));
        assert_eq!(
            (request.width, request.height, request.seed),
            (512, 768, Some(42))
        );
        assert!(request.guidance.is_none());
        assert!(request.negative_prompt.is_none());
        assert!(request
            .extensions
            .moss_image
            .as_ref()
            .unwrap()
            .options
            .as_ref()
            .unwrap()
            .uncond_skip_layers
            .is_none());
        let mut old_guidance = request.clone();
        old_guidance.guidance = Some(1.0);
        assert!(MossImageResolved::resolve(MossImageVariant::Sft, &old_guidance).is_err());
        let mut old_skipping = request;
        old_skipping
            .extensions
            .moss_image_mut()
            .options
            .as_mut()
            .unwrap()
            .uncond_skip_layers = Some(vec![]);
        assert!(MossImageResolved::resolve(MossImageVariant::Sft, &old_skipping).is_err());
        config.sample_guidance_scale = 3.0;
        assert!(preview_acceleration(MossImageVariant::Sft, &config).is_err());
    }

    #[test]
    fn ordinary_preview_request_keeps_cfg_and_trained_module_aware_skipping() {
        use crate::moss_image::MossImageAcceleration;
        let mut config = gen_core::TrainingConfig {
            sample_every: 500,
            sample_steps: 30,
            sample_guidance_scale: 3.0,
            sample_prompts: vec!["subject".into()],
            train_dtype: "f32".into(),
            ..Default::default()
        };
        config.lora_target_modules = target_paths(42, &[])
            .unwrap()
            .into_iter()
            .filter(|p| !p.starts_with("layers.22."))
            .collect();
        let (request, resolved) = preview_request(
            MossImageVariant::Sft,
            &config,
            "subject",
            (512, 512),
            7,
            &gen_core::CancelFlag::new(),
        )
        .unwrap();
        assert_eq!(resolved.acceleration, MossImageAcceleration::Off);
        assert_eq!(request.guidance, Some(3.0));
        assert_eq!(resolved.uncond_skip_layers, [22]);
        config.lora_target_modules.clear();
        let (_, resolved) = preview_request(
            MossImageVariant::Sft,
            &config,
            "subject",
            (512, 512),
            7,
            &gen_core::CancelFlag::new(),
        )
        .unwrap();
        assert!(resolved.uncond_skip_layers.is_empty());
    }

    #[test]
    fn exact_parent_and_transformer_only_selection() {
        let paths = target_paths(42, &[]).unwrap();
        assert_eq!(paths.len(), 252);
        assert_eq!(target_paths(42, &["ffn_up_gate".into()]).unwrap().len(), 42);
        assert!(target_paths(42, &["text_encoder.q_proj".into()]).is_err());
        assert!(target_paths(42, &["q".into(), "typo".into()]).is_err());
        let meta = metadata(MossImageVariant::Base, SAMPLER);
        // The stamp set names its parent; both checkpoints accept it (Base-trained loads on SFT).
        assert_eq!(validate_metadata(&meta).unwrap(), MossImageVariant::Base);
        assert_eq!(
            validate_metadata(&metadata(MossImageVariant::Sft, SAMPLER)).unwrap(),
            MossImageVariant::Sft
        );
        // Internal consistency is still required: stamps contradicting the named parent fail.
        let mut bad = meta.clone();
        bad.insert("base_revision".into(), "wrong".into());
        assert!(validate_metadata(&bad).is_err());
        let mut crossed = meta.clone();
        crossed.insert("baseModel".into(), "moss_image_sft".into());
        assert!(validate_metadata(&crossed).is_err());
        let mut unnamed = meta.clone();
        unnamed.insert("baseModel".into(), "sdxl".into());
        assert!(validate_metadata(&unnamed).is_err());
    }

    #[test]
    fn external_format_and_alpha_admission() {
        let native = metadata(MossImageVariant::Base, SAMPLER);
        assert!(is_native_format(&native).unwrap());
        let mut meta = BTreeMap::new();
        assert!(!is_native_format(&meta).unwrap());
        assert_eq!(external_global_alpha(&meta).unwrap(), None);
        meta.insert("ss_network_alpha".into(), "8".into());
        assert_eq!(external_global_alpha(&meta).unwrap(), Some(8.0));
        // `alpha` wins over the kohya stamp, and malformed/non-finite stamps are errors.
        meta.insert("alpha".into(), "2.5".into());
        assert_eq!(external_global_alpha(&meta).unwrap(), Some(2.5));
        meta.insert("alpha".into(), "NaN".into());
        assert!(external_global_alpha(&meta).is_err());
        meta.insert("alpha".into(), "oops".into());
        assert!(external_global_alpha(&meta).is_err());
        meta.insert(
            "sceneworks_adapter_format".into(),
            "somebody_elses_v2".into(),
        );
        assert!(is_native_format(&meta).is_err());
    }
    #[test]
    fn external_alpha_defaults_to_each_targets_rank_and_preserves_overrides() {
        for rank in [2., 3., 32.] {
            assert_eq!(external_lora_alpha(None, None, rank).unwrap() / rank, 1.);
            assert_eq!(external_lora_alpha(None, Some(8.), rank).unwrap(), 8.);
            assert_eq!(external_lora_alpha(Some(0.), Some(8.), rank).unwrap(), 0.);
        }
        assert!(external_lora_alpha(Some(f32::NAN), Some(8.), 32.).is_err());
        assert!(external_lora_alpha(None, Some(f32::INFINITY), 32.).is_err());
        assert!(external_lora_alpha(None, None, 0.).is_err());
    }
    #[test]
    fn stage3_is_discrete_rescaled_truncated_mixture_not_generic_logit_normal() {
        assert_eq!(stage3_sigma(0.0).unwrap(), 0.001);
        assert_eq!(stage3_sigma(1.0 - f64::EPSILON).unwrap(), 1.0);
        assert!(stage3_sigma(1.0).is_err());
        assert!(stage3_sigma(f64::NAN).is_err());
        // Independent Eq4 cumulative probability at bin750, using high-precision CDF values.
        // F(.7125)=.433197471807974, F(.95)=.974535402131586.
        let boundary = 0.99 * 0.42385339658609217 / 0.9745333332861987 + 0.0075;
        assert_eq!(stage3_sigma(boundary - 1e-5).unwrap(), 0.750);
        assert_eq!(stage3_sigma(boundary + 1e-5).unwrap(), 0.751);
        let a = stage3_sigma(unit_draw(17)).unwrap();
        assert_eq!(a, stage3_sigma(unit_draw(17)).unwrap());
        assert_ne!(a, stage3_sigma(unit_draw(18)).unwrap());
        assert!((a * 1000.0 - (a * 1000.0).round()).abs() < 0.0001);
    }
}

/// Required portable LoKr scaling metadata. Unlike permissive third-party parsing, an invalid
/// rank/alpha cannot silently change the strength of a SceneWorks-native adapter.
pub fn lokr_scaling(meta: &BTreeMap<String, String>) -> Result<(f32, f32)> {
    let rank = meta
        .get("rank")
        .ok_or_else(|| Error::Unsupported("MOSS LoKr metadata is missing rank".into()))?
        .parse::<u32>()
        .map_err(|_| Error::Unsupported("MOSS LoKr rank must be a positive integer".into()))?;
    let alpha = meta
        .get("alpha")
        .ok_or_else(|| Error::Unsupported("MOSS LoKr metadata is missing alpha".into()))?
        .parse::<f32>()
        .map_err(|_| Error::Unsupported("MOSS LoKr alpha must be finite".into()))?;
    if rank == 0 || !alpha.is_finite() {
        return Err(Error::Unsupported(
            "MOSS LoKr requires positive rank and finite alpha".into(),
        ));
    }
    Ok((rank as f32, alpha))
}

/// Logical dimensions of one Kronecker factor; decomposed factors preserve both raw matrices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LokrFactorShape {
    pub rows: usize,
    pub cols: usize,
    pub inner: Option<usize>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LokrLayout {
    pub first: LokrFactorShape,
    pub second: LokrFactorShape,
}
/// Exactly one complete representation per factor, with explicit row AND column compatibility.
/// Equal element counts never justify reshaping a crossed Kronecker geometry.
pub fn lokr_layout(
    factors: &BTreeMap<String, Vec<usize>>,
    output: usize,
    input: usize,
) -> Result<LokrLayout> {
    if factors.keys().any(|k| {
        ![
            "lokr_w1",
            "lokr_w1_a",
            "lokr_w1_b",
            "lokr_w2",
            "lokr_w2_a",
            "lokr_w2_b",
        ]
        .contains(&k.as_str())
    }) {
        return Err(Error::Unsupported(
            "MOSS LoKr has an unconsumed factor".into(),
        ));
    }
    let factor = |prefix: &str| -> Result<LokrFactorShape> {
        let full = factors.get(prefix);
        let a = factors.get(&format!("{prefix}_a"));
        let b = factors.get(&format!("{prefix}_b"));
        let matrix = |shape: &Vec<usize>| shape.len() == 2 && shape.iter().all(|d| *d > 0);
        match (full,a,b) {
            (Some(w),None,None) if matrix(w)=>Ok(LokrFactorShape{rows:w[0],cols:w[1],inner:None}),
            (None,Some(a),Some(b)) if matrix(a)&&matrix(b)&&a[1]==b[0]=>Ok(LokrFactorShape{rows:a[0],cols:b[1],inner:Some(a[1])}),
            _=>Err(Error::Unsupported(format!("MOSS {prefix} requires exactly full OR a complete shape-compatible a/b pair; orphan/mixed factors are not applied"))),
        }
    };
    let first = factor("lokr_w1")?;
    let second = factor("lokr_w2")?;
    if first.rows.checked_mul(second.rows) != Some(output)
        || first.cols.checked_mul(second.cols) != Some(input)
    {
        return Err(Error::Unsupported(format!(
            "MOSS LoKr reconstructed axes do not match [{output},{input}]"
        )));
    }
    Ok(LokrLayout { first, second })
}

#[cfg(test)]
mod review_validation_tests {
    use super::*;
    fn valid() -> BTreeMap<String, Vec<usize>> {
        [
            ("lokr_w1".into(), vec![2, 2]),
            ("lokr_w2".into(), vec![1536, 1536]),
        ]
        .into_iter()
        .collect()
    }
    #[test]
    fn lokr_validates_both_axes_not_equal_element_count() {
        lokr_layout(&valid(), 3072, 3072).unwrap();
        let mut crossed = valid();
        crossed.insert("lokr_w2".into(), vec![768, 3072]);
        assert!(lokr_layout(&crossed, 3072, 3072).is_err());
    }
    #[test]
    fn every_kronecker_factor_has_exactly_one_complete_representation() {
        for factor in ["lokr_w1", "lokr_w2"] {
            let mut mixed = valid();
            let shape = mixed[factor].clone();
            mixed.insert(format!("{factor}_a"), vec![shape[0], 1]);
            assert!(
                lokr_layout(&mixed, 3072, 3072).is_err(),
                "orphan {factor}_a"
            );
            mixed.insert(format!("{factor}_b"), vec![1, shape[1]]);
            assert!(
                lokr_layout(&mixed, 3072, 3072).is_err(),
                "competing full and decomposed {factor}"
            );
            mixed.remove(factor);
            lokr_layout(&mixed, 3072, 3072).unwrap();
            mixed.remove(&format!("{factor}_a"));
            assert!(
                lokr_layout(&mixed, 3072, 3072).is_err(),
                "orphan {factor}_b"
            );
        }
    }
    #[test]
    fn portable_lokr_scaling_never_defaults_bad_metadata() {
        let mut meta = BTreeMap::from([("rank".into(), "4".into()), ("alpha".into(), "6".into())]);
        assert_eq!(lokr_scaling(&meta).unwrap(), (4., 6.));
        for rank in ["0", "-1", "oops", "NaN", "inf", "4.5"] {
            meta.insert("rank".into(), rank.into());
            assert!(lokr_scaling(&meta).is_err(), "rank {rank}");
        }
        meta.insert("rank".into(), "4".into());
        for alpha in ["oops", "NaN", "inf", "1e999"] {
            meta.insert("alpha".into(), alpha.into());
            assert!(lokr_scaling(&meta).is_err(), "alpha {alpha}");
        }
        meta.remove("alpha");
        assert!(lokr_scaling(&meta).is_err());
        meta.insert("alpha".into(), "6".into());
        meta.remove("rank");
        assert!(lokr_scaling(&meta).is_err());
    }
}
