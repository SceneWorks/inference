//! Shared explicit-opt-in helpers for OPT-9 (`SW-7436`):
//!
//! 1. **QLoRA quantized frozen base** (`qlora_quantized_base` / `LoadSpec::allow_quantized_base`):
//!    default `false` (dense BF16/FP32 base required; existing packed-tier refusals stay intact).
//! 2. **8-bit AdamW optimizer precision** (`optimizer_precision`): default
//!    [`OptimizerPrecision::Fp32`]; [`OptimizerPrecision::Int8`] is strictly explicit user opt-in.
//!
//! Admission and `optimized_composition` MUST NEVER auto-enable either option.

use gen_core::train::{OptimizerPrecision, TrainingConfig};
use gen_core::{Error, LoadSpec, Quant, Result};

/// Optional `TrainingConfig::model_options` boolean key enabling QLoRA training over a packed
/// Q4/Q8 frozen base (`SW-7436` / OPT-9).
pub const MODEL_OPTION_QLORA_QUANTIZED_BASE: &str = "qlora_quantized_base";

/// Optional `TrainingConfig::model_options` string key selecting optimizer state precision
/// (`"fp32"` or `"int8"`, `SW-7436` / OPT-9).
pub const MODEL_OPTION_OPTIMIZER_PRECISION: &str = "optimizer_precision";

/// Resolve whether `cfg` explicitly opts into QLoRA training over a packed Q4/Q8 frozen base.
///
/// Honors `cfg.qlora_quantized_base` and `cfg.model_options["qlora_quantized_base"]`, refusing
/// non-boolean values or explicit contradictions (`qlora_quantized_base = true` alongside
/// `model_options.qlora_quantized_base = false`). Never reads `optimized_composition`.
pub fn qlora_quantized_base_from_config(cfg: &TrainingConfig) -> Result<bool> {
    let from_opt = match cfg.model_options.get(MODEL_OPTION_QLORA_QUANTIZED_BASE) {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Bool(flag)) => Some(*flag),
        Some(other) => {
            return Err(Error::Unsupported(format!(
                "training config: model_options.{MODEL_OPTION_QLORA_QUANTIZED_BASE} must be a \
                 boolean, got {other}"
            )));
        }
    };
    if cfg.qlora_quantized_base && from_opt == Some(false) {
        return Err(Error::Unsupported(format!(
            "training config: qlora_quantized_base = true contradicts \
             model_options.{MODEL_OPTION_QLORA_QUANTIZED_BASE} = false"
        )));
    }
    Ok(cfg.qlora_quantized_base || from_opt.unwrap_or(false))
}

/// Resolve the effective [`OptimizerPrecision`] requested by `cfg`.
///
/// Honors `cfg.optimizer_precision` and `cfg.model_options["optimizer_precision"]`, refusing
/// invalid strings/types or explicit contradictions (`optimizer_precision = Int8` alongside
/// `model_options.optimizer_precision = "fp32"`). Defaults to [`OptimizerPrecision::Fp32`] and
/// never reads `optimized_composition`.
pub fn optimizer_precision_from_config(cfg: &TrainingConfig) -> Result<OptimizerPrecision> {
    let from_opt = match cfg.model_options.get(MODEL_OPTION_OPTIMIZER_PRECISION) {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(raw)) => {
            let parsed = OptimizerPrecision::parse(raw).ok_or_else(|| {
                Error::Unsupported(format!(
                    "training config: unsupported model_options.{MODEL_OPTION_OPTIMIZER_PRECISION} \
                     '{raw}'; expected one of fp32, int8"
                ))
            })?;
            Some(parsed)
        }
        Some(other) => {
            return Err(Error::Unsupported(format!(
                "training config: model_options.{MODEL_OPTION_OPTIMIZER_PRECISION} must be a \
                 string, got {other}"
            )));
        }
    };
    if cfg.optimizer_precision != OptimizerPrecision::Fp32
        && from_opt.is_some_and(|opt| opt != cfg.optimizer_precision)
    {
        return Err(Error::Unsupported(format!(
            "training config: optimizer_precision = {} contradicts \
             model_options.{MODEL_OPTION_OPTIMIZER_PRECISION} = {}",
            cfg.optimizer_precision.as_str(),
            from_opt.unwrap().as_str()
        )));
    }
    Ok(if cfg.optimizer_precision != OptimizerPrecision::Fp32 {
        cfg.optimizer_precision
    } else {
        from_opt.unwrap_or(OptimizerPrecision::Fp32)
    })
}

/// Validate a trainer request's QLoRA opt-in against whether the loaded/resolved base is packed.
///
/// Returns `Ok(qlora_enabled)` when admitted:
/// - `qlora_quantized_base = true` with `full_finetune = true` is always refused (QLoRA trains
///   adapters over a frozen quantized base, never full fine-tune).
/// - A packed base with `qlora_quantized_base = false` is refused (default stays dense BF16).
pub fn validate_qlora_request(
    trainer_id: &str,
    base_is_packed: bool,
    cfg: &TrainingConfig,
) -> Result<bool> {
    let opt_in = qlora_quantized_base_from_config(cfg)?;
    if opt_in && cfg.full_finetune {
        return Err(Error::Unsupported(format!(
            "{trainer_id} trainer: qlora_quantized_base cannot be combined with full_finetune; \
             QLoRA trains LoRA/LoKr adapters over a frozen packed Q4/Q8 base"
        )));
    }
    if base_is_packed && !opt_in {
        return Err(Error::Unsupported(format!(
            "{trainer_id} trainer: packed/quantized base requires explicit \
             qlora_quantized_base = true opt-in (default training requires a dense BF16 base)"
        )));
    }
    Ok(opt_in)
}

/// Validate `spec.quantize` at `load_trainer(spec)` time under QLoRA opt-in rules.
///
/// - When `spec.allow_quantized_base` is `false` (default), any `spec.quantize` is refused.
/// - When `spec.allow_quantized_base` is `true`, `None`, `Some(Quant::Q4)`, and `Some(Quant::Q8)`
///   are accepted; other quantization formats (e.g. `Nvfp4`, `Fp8`) are refused with a clear
///   typed error.
pub fn validate_qlora_load_quant(trainer_id: &str, spec: &LoadSpec) -> Result<()> {
    match (spec.allow_quantized_base, spec.quantize) {
        (_, None) => Ok(()),
        (true, Some(Quant::Q4 | Quant::Q8)) => Ok(()),
        (true, Some(other)) => Err(Error::Unsupported(format!(
            "{trainer_id} trainer: qlora_quantized_base supports packed Q4/Q8 bases only, \
             got {other:?}"
        ))),
        (false, Some(quant)) => Err(Error::Unsupported(format!(
            "{trainer_id} trainer: dense training base required by default; {quant:?} load \
             refused (opt in explicitly with LoadSpec::allow_quantized_base + \
             TrainingConfig::qlora_quantized_base)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_residency::MODEL_OPTION_OPTIMIZED_COMPOSITION;
    use crate::resume::training_config_fingerprint;
    use gen_core::WeightsSource;
    use serde_json::json;

    #[test]
    fn defaults_keep_qlora_off_and_optimizer_precision_fp32() {
        let cfg = TrainingConfig::default();
        assert!(!cfg.qlora_quantized_base);
        assert_eq!(cfg.optimizer_precision, OptimizerPrecision::Fp32);
        assert!(!qlora_quantized_base_from_config(&cfg).unwrap());
        assert_eq!(
            optimizer_precision_from_config(&cfg).unwrap(),
            OptimizerPrecision::Fp32
        );

        let spec = LoadSpec::new(WeightsSource::Dir("/tmp/model".into()));
        assert!(!spec.allow_quantized_base);
    }

    #[test]
    fn optimized_composition_never_auto_enables_qlora_or_int8_optimizer() {
        let mut cfg = TrainingConfig::default();
        cfg.model_options
            .insert(MODEL_OPTION_OPTIMIZED_COMPOSITION.into(), json!(true));
        assert!(crate::optimized_composition_from_config(&cfg).unwrap());
        assert!(!qlora_quantized_base_from_config(&cfg).unwrap());
        assert_eq!(
            optimizer_precision_from_config(&cfg).unwrap(),
            OptimizerPrecision::Fp32
        );
        // Packed base is still refused even under optimized_composition = true.
        let err = validate_qlora_request("qwen_image_2_1", true, &cfg).unwrap_err();
        assert!(err.to_string().contains("qlora_quantized_base"), "{err}");
    }

    #[test]
    fn qlora_opt_in_via_field_or_model_options_and_contradiction_refusal() {
        let mut by_field = TrainingConfig {
            qlora_quantized_base: true,
            ..Default::default()
        };
        assert!(validate_qlora_request("wan", true, &by_field).unwrap());

        by_field
            .model_options
            .insert(MODEL_OPTION_QLORA_QUANTIZED_BASE.into(), json!(false));
        assert!(qlora_quantized_base_from_config(&by_field).is_err());

        let mut by_opt = TrainingConfig::default();
        by_opt
            .model_options
            .insert(MODEL_OPTION_QLORA_QUANTIZED_BASE.into(), json!(true));
        assert!(validate_qlora_request("sd3", true, &by_opt).unwrap());

        by_opt.full_finetune = true;
        let err = validate_qlora_request("sd3", true, &by_opt).unwrap_err();
        assert!(err.to_string().contains("full_finetune"), "{err}");
    }

    #[test]
    fn optimizer_precision_serde_and_config_resolution() {
        assert_eq!(
            serde_json::to_string(&OptimizerPrecision::Fp32).unwrap(),
            "\"fp32\""
        );
        assert_eq!(
            serde_json::to_string(&OptimizerPrecision::Int8).unwrap(),
            "\"int8\""
        );
        assert_eq!(
            serde_json::from_str::<OptimizerPrecision>("\"fp32\"").unwrap(),
            OptimizerPrecision::Fp32
        );
        assert_eq!(
            serde_json::from_str::<OptimizerPrecision>("\"int8\"").unwrap(),
            OptimizerPrecision::Int8
        );

        let mut by_opt = TrainingConfig::default();
        by_opt
            .model_options
            .insert(MODEL_OPTION_OPTIMIZER_PRECISION.into(), json!("int8"));
        assert_eq!(
            optimizer_precision_from_config(&by_opt).unwrap(),
            OptimizerPrecision::Int8
        );

        let mut contradiction = TrainingConfig {
            optimizer_precision: OptimizerPrecision::Int8,
            ..Default::default()
        };
        contradiction
            .model_options
            .insert(MODEL_OPTION_OPTIMIZER_PRECISION.into(), json!("fp32"));
        assert!(optimizer_precision_from_config(&contradiction).is_err());
    }

    #[test]
    fn load_quant_validation_respects_allow_quantized_base() {
        let base = LoadSpec::new(WeightsSource::Dir("/snap".into()));
        assert!(validate_qlora_load_quant("wan", &base).is_ok());

        let q4_denied = base.clone().with_quant(Quant::Q4);
        assert!(validate_qlora_load_quant("wan", &q4_denied).is_err());

        let q4_allowed = base
            .clone()
            .with_allow_quantized_base(true)
            .with_quant(Quant::Q4);
        assert!(validate_qlora_load_quant("wan", &q4_allowed).is_ok());

        let q8_allowed = base
            .clone()
            .with_allow_quantized_base(true)
            .with_quant(Quant::Q8);
        assert!(validate_qlora_load_quant("wan", &q8_allowed).is_ok());

        let nvfp4_refused = base
            .clone()
            .with_allow_quantized_base(true)
            .with_quant(Quant::Nvfp4);
        assert!(validate_qlora_load_quant("wan", &nvfp4_refused).is_err());
    }

    #[test]
    fn resume_fingerprint_unchanged_for_defaults_and_distinct_for_opt_in() {
        let default_cfg = TrainingConfig::default();
        let fp_default = training_config_fingerprint(&default_cfg);
        assert!(!fp_default.contains("qlora_quantized_base"));
        assert!(!fp_default.contains("optimizer_precision"));

        let qlora_cfg = TrainingConfig {
            qlora_quantized_base: true,
            ..Default::default()
        };
        let fp_qlora = training_config_fingerprint(&qlora_cfg);
        assert_ne!(fp_qlora, fp_default);
        assert!(fp_qlora.contains(";qlora_quantized_base=true"));

        let int8_cfg = TrainingConfig {
            optimizer_precision: OptimizerPrecision::Int8,
            ..Default::default()
        };
        let fp_int8 = training_config_fingerprint(&int8_cfg);
        assert_ne!(fp_int8, fp_default);
        assert!(fp_int8.contains(";optimizer_precision=int8"));
    }
}
