//! Prodigy's `d_coef` (`SW-7507`): the client option that scales Prodigy's adapted step size.
//!
//! Prodigy estimates its step size `d` from the run itself; `d_coef` multiplies every new
//! estimate (`d_hat = d_coef · numerator / denominator`), so values below 1 train more cautiously
//! and values above 1 more aggressively. Both the Candle and the MLX Prodigy default to 1.

use gen_core::train::TrainingConfig;
use gen_core::{Error, Result};

/// Optional `TrainingConfig::model_options` number key setting Prodigy's `d_coef`. The camelCase
/// spelling is the SceneWorks wire name (`advanced.optimizerDCoef`), which reaches
/// `model_options` unchanged.
pub const MODEL_OPTION_PRODIGY_D_COEF: &str = "optimizerDCoef";

/// Prodigy's `d_coef` when the request does not set one.
pub const DEFAULT_PRODIGY_D_COEF: f32 = 1.0;

/// Whether `optimizer` names Prodigy (`prodigy` / `prodigyopt`, any case or separators).
fn is_prodigy(optimizer: &str) -> bool {
    let name: String = optimizer
        .to_ascii_lowercase()
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect();
    matches!(name.as_str(), "prodigy" | "prodigyopt")
}

/// Resolve the Prodigy `d_coef` `cfg` requests through
/// `model_options["optimizerDCoef"]`: `None` when absent or `null`, else the value.
///
/// Refuses a value that is not a finite number greater than 0 (as an `f32`), and refuses the key
/// on any optimizer other than Prodigy, where it would have no effect.
pub fn prodigy_d_coef_from_config(cfg: &TrainingConfig) -> Result<Option<f32>> {
    let value = match cfg.model_options.get(MODEL_OPTION_PRODIGY_D_COEF) {
        None | Some(serde_json::Value::Null) => return Ok(None),
        Some(serde_json::Value::Number(number)) => number.as_f64().map(|value| value as f32),
        Some(_) => None,
    };
    let d_coef = value
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or_else(|| {
            Error::Unsupported(format!(
                "training config: model_options.{MODEL_OPTION_PRODIGY_D_COEF} must be a finite \
                 number greater than 0, got {}",
                cfg.model_options[MODEL_OPTION_PRODIGY_D_COEF]
            ))
        })?;
    if !is_prodigy(&cfg.optimizer) {
        return Err(Error::Unsupported(format!(
            "training config: model_options.{MODEL_OPTION_PRODIGY_D_COEF} sets Prodigy's d_coef, \
             but the optimizer is '{}'",
            cfg.optimizer
        )));
    }
    Ok(Some(d_coef))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn prodigy(d_coef: serde_json::Value) -> TrainingConfig {
        let mut cfg = TrainingConfig {
            optimizer: "prodigyopt".into(),
            ..Default::default()
        };
        cfg.model_options
            .insert(MODEL_OPTION_PRODIGY_D_COEF.into(), d_coef);
        cfg
    }

    #[test]
    fn absent_or_null_is_the_default() {
        let cfg = TrainingConfig {
            optimizer: "prodigy".into(),
            ..Default::default()
        };
        assert_eq!(prodigy_d_coef_from_config(&cfg).unwrap(), None);
        assert_eq!(
            prodigy_d_coef_from_config(&prodigy(serde_json::Value::Null)).unwrap(),
            None
        );
    }

    #[test]
    fn a_positive_value_is_returned_for_every_prodigy_spelling() {
        for name in ["prodigy", "prodigyopt", "Prodigy-Opt", "prodigy_opt"] {
            let mut cfg = prodigy(json!(0.5));
            cfg.optimizer = name.into();
            assert_eq!(
                prodigy_d_coef_from_config(&cfg).unwrap(),
                Some(0.5),
                "{name}"
            );
        }
    }

    #[test]
    fn a_value_outside_the_domain_is_refused() {
        for bad in [
            json!(0),
            json!(-1.0),
            json!("0.5"),
            json!(true),
            json!(1e300),
        ] {
            let err = prodigy_d_coef_from_config(&prodigy(bad.clone())).unwrap_err();
            assert!(err.to_string().contains("optimizerDCoef"), "{bad}: {err}");
        }
    }

    #[test]
    fn the_key_is_refused_on_any_other_optimizer() {
        for name in ["adamw", "adamw8bit", "rose", "adam"] {
            let mut cfg = prodigy(json!(1.0));
            cfg.optimizer = name.into();
            let err = prodigy_d_coef_from_config(&cfg).unwrap_err();
            assert!(err.to_string().contains(name), "{name}: {err}");
        }
    }
}
