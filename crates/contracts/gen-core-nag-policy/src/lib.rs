//! Portable validation for Normalized Attention Guidance on a shared image stream.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "AuthoredNagConfig")]
pub struct NagConfig {
    pub negative_prompt: String,
    pub phi: f32,
    pub tau: f32,
    pub alpha: f32,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct AuthoredNagConfig {
    negative_prompt: String,
    phi: f64,
    tau: f64,
    alpha: f64,
}

impl Default for AuthoredNagConfig {
    fn default() -> Self {
        let defaults = NagConfig::default();
        Self {
            negative_prompt: defaults.negative_prompt,
            phi: defaults.phi.into(),
            tau: defaults.tau.into(),
            alpha: defaults.alpha.into(),
        }
    }
}

impl TryFrom<AuthoredNagConfig> for NagConfig {
    type Error = NagPolicyError;
    fn try_from(value: AuthoredNagConfig) -> Result<Self, Self::Error> {
        Self::from_authored(value.negative_prompt, value.phi, value.tau, value.alpha)
    }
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
    /// Check the authored JSON numbers before converting them to the engine's float32 dtype.
    pub fn from_authored(
        negative_prompt: String,
        phi: f64,
        tau: f64,
        alpha: f64,
    ) -> Result<Self, NagPolicyError> {
        Self::validate_ranges(phi, tau, alpha, 0.01)?;
        if (phi != 0.0 && phi as f32 == 0.0) || (alpha != 0.0 && alpha as f32 == 0.0) {
            return Err(NagPolicyError::Invalid(
                "nonzero NAG strength must be representable in float32",
            ));
        }
        let config = Self {
            negative_prompt,
            phi: phi as f32,
            tau: tau as f32,
            alpha: alpha as f32,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate_ranges(
        phi: f64,
        tau: f64,
        alpha: f64,
        tau_floor: f64,
    ) -> Result<(), NagPolicyError> {
        if !(0.0..=20.0).contains(&phi) {
            return Err(NagPolicyError::Invalid(
                "nag.phi must be finite and in [0,20]",
            ));
        }
        if !(tau_floor..=20.0).contains(&tau) {
            return Err(NagPolicyError::Invalid(
                "nag.tau must be finite and in [0.01,20]",
            ));
        }
        if !(0.0..=1.0).contains(&alpha) {
            return Err(NagPolicyError::Invalid(
                "nag.alpha must be finite and in [0,1]",
            ));
        }
        Ok(())
    }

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
        Self::validate_ranges(
            f64::from(self.phi),
            f64::from(self.tau),
            f64::from(self.alpha),
            f64::from(0.01_f32),
        )?;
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

/// Per-provider geometry for reserving the extra activation memory of one shared-image NAG
/// denoiser. The request supplies upper bounds on caption rows and total reference image rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NagWorkspace {
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub text_embedding_width: u32,
    pub max_text_tokens: u32,
    pub max_edit_text_tokens: u32,
    pub activation_element_bytes: u32,
    pub image_patch_edge: u32,
}

impl NagWorkspace {
    pub const fn is_valid(&self) -> bool {
        self.hidden_size > 0
            && self.intermediate_size > 0
            && self.text_embedding_width > 0
            && self.max_text_tokens > 0
            && self.max_edit_text_tokens >= self.max_text_tokens
            && self.activation_element_bytes >= 2
            && self.image_patch_edge > 0
    }

    /// Additional live bytes, excluding already resident weights and the existing attention score
    /// budget. Both score passes execute serially. The six packed buffers cover both retained
    /// attention outputs and branch assembly even on the image-first backend.
    pub fn incremental_workspace_bytes(
        &self,
        width: u32,
        height: u32,
        batch: u32,
        positive_tokens: u64,
        negative_tokens: u64,
        reference_tokens: u64,
    ) -> u64 {
        if !self.is_valid() {
            return u64::MAX;
        }
        let hidden = u64::from(self.hidden_size);
        let bytes = u64::from(self.activation_element_bytes);
        let target = u64::from(width.max(1).div_ceil(self.image_patch_edge))
            * u64::from(height.max(1).div_ceil(self.image_patch_edge));
        let joint = target
            .saturating_add(reference_tokens)
            .saturating_add(positive_tokens)
            .saturating_add(negative_tokens);
        let packed = joint
            .saturating_mul(6)
            .saturating_mul(hidden)
            .saturating_mul(bytes);
        let text_width = 12 * hidden
            + 3 * u64::from(self.intermediate_size)
            + u64::from(self.text_embedding_width);
        let text = negative_tokens
            .saturating_mul(text_width)
            .saturating_mul(bytes);
        let reducer = target.min(128) * hidden * 8 * 4;
        packed
            .saturating_add(text)
            .saturating_add(reducer)
            .saturating_mul(u64::from(batch.max(1)))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NagCapability {
    pub default_guidance: f32,
    pub cfg_off_guidance: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace: Option<NagWorkspace>,
}

impl NagCapability {
    pub const fn new(default_guidance: f32, cfg_off_guidance: f32) -> Self {
        Self {
            default_guidance,
            cfg_off_guidance,
            workspace: None,
        }
    }
    pub const fn with_workspace(mut self, workspace: NagWorkspace) -> Self {
        self.workspace = Some(workspace);
        self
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
    fn authored_values_cannot_round_away_refusals() {
        for request in [
            r#"{"negative_prompt":"blur","phi":20.0000001}"#,
            r#"{"negative_prompt":"blur","phi":-1e-50}"#,
            r#"{"negative_prompt":"blur","phi":1e-50}"#,
            r#"{"negative_prompt":"blur","alpha":1.000000001}"#,
            r#"{"negative_prompt":"blur","tau":0.00999999999}"#,
        ] {
            assert!(
                serde_json::from_str::<NagConfig>(request).is_err(),
                "{request}"
            );
        }
        assert!(
            serde_json::from_str::<NagConfig>(r#"{"negative_prompt":"blur","tau":0.01}"#).is_ok()
        );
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
