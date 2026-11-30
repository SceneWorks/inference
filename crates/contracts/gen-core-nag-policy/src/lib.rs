//! Portable validation for Normalized Attention Guidance on a shared image stream.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NagConfig {
    pub negative_prompt: String,
    pub phi: f32,
    pub tau: f32,
    pub alpha: f32,
}

impl Default for NagConfig {
    fn default() -> Self {
        Self {
            negative_prompt: String::new(),
            phi: 4.0,
            tau: 2.5,
            alpha: 0.25,
        }
    }
}

impl NagConfig {
    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        [
            ("nag.phi", self.phi),
            ("nag.tau", self.tau),
            ("nag.alpha", self.alpha),
        ]
        .into_iter()
        .find(|(_, value)| !value.is_finite())
    }

    /// Validate before the zero-cost bypass, so a disabled control cannot conceal invalid numbers.
    pub fn validate(&self) -> Result<(), NagPolicyError> {
        if !(0.0..=20.0).contains(&self.phi) {
            return Err(NagPolicyError::Invalid(
                "nag.phi must be finite and in [0,20]",
            ));
        }
        if !(0.01..=20.0).contains(&self.tau) {
            return Err(NagPolicyError::Invalid(
                "nag.tau must be finite and in [0.01,20]",
            ));
        }
        if !(0.0..=1.0).contains(&self.alpha) {
            return Err(NagPolicyError::Invalid(
                "nag.alpha must be finite and in [0,1]",
            ));
        }
        if self.is_active() && self.negative_prompt.trim().is_empty() {
            return Err(NagPolicyError::Invalid(
                "active NAG requires a nonblank negative prompt",
            ));
        }
        Ok(())
    }

    pub fn is_active(&self) -> bool {
        self.phi != 0.0 && self.alpha != 0.0
    }

    pub fn execution_report(&self, active_steps: u32) -> NagExecutionReport {
        NagExecutionReport {
            phi: self.phi,
            tau: self.tau,
            alpha: self.alpha,
            active_steps,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NagCapability {
    pub default_guidance: f32,
    pub cfg_off_guidance: f32,
}

impl NagCapability {
    pub const fn new(default_guidance: f32, cfg_off_guidance: f32) -> Self {
        Self {
            default_guidance,
            cfg_off_guidance,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NagExecutionReport {
    pub phi: f32,
    pub tau: f32,
    pub alpha: f32,
    pub active_steps: u32,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum NagPolicyError {
    Unsupported,
    Invalid(&'static str),
}

impl std::fmt::Display for NagPolicyError {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fmt.write_str(match self {
            Self::Unsupported => "Normalized Attention Guidance (NAG) is unsupported on this route",
            Self::Invalid(message) => message,
        })
    }
}
impl std::error::Error for NagPolicyError {}

/// Resolve CFG using the actual per-phase inherited guidance, including a Raw model's nonzero default.
pub fn resolve_nag<'a>(
    capability: Option<&NagCapability>,
    config: Option<&'a NagConfig>,
    guidance: Option<f32>,
    phase_guidance: &[Option<f32>],
    pag_active: bool,
) -> Result<Option<&'a NagConfig>, NagPolicyError> {
    let Some(config) = config else {
        return Ok(None);
    };
    config.validate()?;
    if !config.is_active() {
        return Ok(None);
    }
    let capability = capability.ok_or(NagPolicyError::Unsupported)?;
    let guidance = guidance.unwrap_or(capability.default_guidance);
    let cfg_active = if phase_guidance.is_empty() {
        guidance != capability.cfg_off_guidance
    } else {
        phase_guidance
            .iter()
            .any(|phase| phase.unwrap_or(guidance) != capability.cfg_off_guidance)
    };
    if cfg_active {
        return Err(NagPolicyError::Invalid(
            "NAG requires CFG off throughout the denoise trajectory",
        ));
    }
    if pag_active {
        return Err(NagPolicyError::Invalid(
            "NAG cannot be combined with active PAG",
        ));
    }
    Ok(Some(config))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_defaults_phases_and_inactive_bypass() {
        let raw = NagCapability::new(3.5, 0.0);
        let mut config = NagConfig {
            negative_prompt: "blur".into(),
            ..Default::default()
        };
        assert!(resolve_nag(Some(&raw), Some(&config), None, &[], false).is_err());
        assert!(resolve_nag(Some(&raw), Some(&config), None, &[Some(0.0), None], false).is_err());
        assert_eq!(
            resolve_nag(Some(&raw), Some(&config), None, &[Some(0.0)], false),
            Ok(Some(&config))
        );
        assert!(resolve_nag(Some(&raw), Some(&config), Some(0.0), &[], true).is_err());
        assert_eq!(
            resolve_nag(None, Some(&config), None, &[], false),
            Err(NagPolicyError::Unsupported)
        );
        config.negative_prompt.clear();
        assert!(config.validate().is_err());
        config.alpha = 0.0;
        assert_eq!(resolve_nag(None, Some(&config), None, &[], true), Ok(None));
        config.tau = f32::NAN;
        assert!(config.validate().is_err());
    }

    #[test]
    fn serde_defaults_and_capability_wire() {
        let config: NagConfig = serde_json::from_str(r#"{"negative_prompt":"blur"}"#).unwrap();
        assert_eq!((config.phi, config.tau, config.alpha), (4.0, 2.5, 0.25));
        assert_eq!(
            serde_json::to_value(NagCapability::new(3.5, 0.0)).unwrap(),
            serde_json::json!({"defaultGuidance":3.5,"cfgOffGuidance":0.0})
        );
    }
}
