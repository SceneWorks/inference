//! Portable validation for Normalized Attention Guidance on a shared image stream.

use serde::{Deserialize, Serialize};

/// Target rows combined at once in float32, on both backends.
///
/// The strip bounds the scratch memory of the reduction and gives a cancellation point. 128 is fixed
/// for the routes whose earlier output must be reproduced (Krea, Z-Image); it is not tuned for
/// video. On Candle the strip bounds only the reduction, because attention runs whole. On MLX each
/// strip costs two attention calls and one synchronous `eval`, so a 32,760-row video target means
/// 256 evals per layer per step.
pub const NAG_COMBINE_ROWS: usize = 128;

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
    pub const PHI_MAX: f32 = 20.0;
    pub const TAU_MIN: f32 = 0.01;
    pub const TAU_MAX: f32 = 20.0;
    pub const ALPHA_MAX: f32 = 1.0;

    /// Check the authored JSON numbers before converting them to the engine's float32 dtype, by the
    /// rule of [`Self::validate`]. An active config is checked at the authored precision, so
    /// rounding can neither move a refused number into range nor turn a nonzero strength into the
    /// bypass. An inactive one only has to stay finite in float32.
    pub fn from_authored(
        negative_prompt: String,
        phi: f64,
        tau: f64,
        alpha: f64,
    ) -> Result<Self, NagPolicyError> {
        Self::refuse_nonfinite(phi, tau, alpha)?;
        if phi != 0.0 && alpha != 0.0 {
            Self::validate_ranges(phi, tau, alpha, 0.01)?;
            if phi as f32 == 0.0 || alpha as f32 == 0.0 {
                return Err(NagPolicyError::Invalid(
                    "nonzero NAG strength must be representable in float32",
                ));
            }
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

    /// A NaN or infinite number is malformed whether or not NAG is active: NaN is not 0, so it is
    /// never the bypass. The messages are those of the range checks.
    fn refuse_nonfinite(phi: f64, tau: f64, alpha: f64) -> Result<(), NagPolicyError> {
        if !phi.is_finite() {
            return Err(NagPolicyError::Invalid(
                "nag.phi must be finite and in [0,20]",
            ));
        }
        if !tau.is_finite() {
            return Err(NagPolicyError::Invalid(
                "nag.tau must be finite and in [0.01,20]",
            ));
        }
        if !alpha.is_finite() {
            return Err(NagPolicyError::Invalid(
                "nag.alpha must be finite and in [0,1]",
            ));
        }
        Ok(())
    }

    fn validate_ranges(
        phi: f64,
        tau: f64,
        alpha: f64,
        tau_floor: f64,
    ) -> Result<(), NagPolicyError> {
        if !(0.0..=f64::from(Self::PHI_MAX)).contains(&phi) {
            return Err(NagPolicyError::Invalid(
                "nag.phi must be finite and in [0,20]",
            ));
        }
        if !(tau_floor..=f64::from(Self::TAU_MAX)).contains(&tau) {
            return Err(NagPolicyError::Invalid(
                "nag.tau must be finite and in [0.01,20]",
            ));
        }
        if !(0.0..=f64::from(Self::ALPHA_MAX)).contains(&alpha) {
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

    /// Refuse a non-finite number, then accept an inactive config as NAG off (SW-F405 E2):
    /// `phi = 0` or `alpha = 0` is an exact bypass that reads no other field, so a blank negative
    /// prompt or an out-of-range `tau` beside it is not an error. An active config must be in range
    /// and have a nonblank negative prompt.
    ///
    /// [`resolve_nag_guided`], `GenerationRequest::active_nag` and admission pricing (both through
    /// [`Self::is_active`]) and the attention ops' refusal of an inactive config follow this rule.
    pub fn validate(&self) -> Result<(), NagPolicyError> {
        let (phi, tau, alpha) = (
            f64::from(self.phi),
            f64::from(self.tau),
            f64::from(self.alpha),
        );
        Self::refuse_nonfinite(phi, tau, alpha)?;
        if !self.is_active() {
            return Ok(());
        }
        Self::validate_ranges(phi, tau, alpha, f64::from(Self::TAU_MIN))?;
        if self.negative_prompt.trim().is_empty() {
            return Err(NagPolicyError::Invalid(
                "active NAG requires a nonblank negative prompt",
            ));
        }
        Ok(())
    }

    /// Whether NAG changes the output: both strengths nonzero. A NaN strength counts as active, and
    /// [`Self::validate`] refuses it.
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

    /// Target rows of one `width` x `height` frame: one row per `image_patch_edge` square.
    pub fn frame_target_rows(&self, width: u32, height: u32) -> u64 {
        if self.image_patch_edge == 0 {
            return u64::MAX;
        }
        u64::from(width.max(1).div_ceil(self.image_patch_edge))
            .saturating_mul(u64::from(height.max(1).div_ceil(self.image_patch_edge)))
    }

    /// Additional live bytes, excluding already resident weights and the existing attention score
    /// budget. Both score passes execute serially. The six packed buffers cover both retained
    /// attention outputs and branch assembly even on the image-first backend.
    ///
    /// This is the image law: one frame of target rows. A video route prices through
    /// [`Self::incremental_video_workspace_bytes`].
    pub fn incremental_workspace_bytes(
        &self,
        width: u32,
        height: u32,
        batch: u32,
        positive_tokens: u64,
        negative_tokens: u64,
        reference_tokens: u64,
    ) -> u64 {
        self.incremental_target_workspace_bytes(
            self.frame_target_rows(width, height),
            batch,
            positive_tokens,
            negative_tokens,
            reference_tokens,
        )
    }

    /// The video law: one forward guides `target rows of one frame` x the token frames `video`
    /// declares for a clip of `frames` output frames.
    #[allow(clippy::too_many_arguments)]
    pub fn incremental_video_workspace_bytes(
        &self,
        video: NagVideoRows,
        width: u32,
        height: u32,
        frames: u32,
        batch: u32,
        positive_tokens: u64,
        negative_tokens: u64,
        reference_tokens: u64,
    ) -> u64 {
        if !video.is_valid() {
            return u64::MAX;
        }
        self.incremental_target_workspace_bytes(
            self.frame_target_rows(width, height)
                .saturating_mul(video.guided_token_frames(frames)),
            batch,
            positive_tokens,
            negative_tokens,
            reference_tokens,
        )
    }

    /// The law over an explicit count of guided `target_rows`, for a route that counts its own
    /// packed rows (the image and video laws above are this with their target rows).
    pub fn incremental_target_workspace_bytes(
        &self,
        target_rows: u64,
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
        let target = target_rows;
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
        let reducer = target.min(NAG_COMBINE_ROWS as u64) * hidden * 8 * 4;
        packed
            .saturating_add(text)
            .saturating_add(reducer)
            .saturating_mul(u64::from(batch.max(1)))
    }
}

/// How the guided rows of a video route grow with the clip (SW-7522). [`NagWorkspace`] prices one
/// frame of target rows; a video forward guides that many rows in every token frame it carries.
/// Conditioning frames a route leaves unguided are still counted, so the bound never falls short.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NagVideoRows {
    /// Output frames per latent frame after the first, which a causal video VAE encodes alone.
    pub frame_stride: u32,
    /// Latent frames per DiT token frame (the temporal patch).
    pub temporal_patch: u32,
    /// The most token frames one forward guides, for a sampler that generates the clip in causal
    /// chunks; `0` when every forward carries the whole clip.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub max_guided_frames: u32,
}

const fn is_zero(value: &u32) -> bool {
    *value == 0
}

impl NagVideoRows {
    /// A route whose every forward carries the whole clip.
    pub const fn new(frame_stride: u32, temporal_patch: u32) -> Self {
        Self {
            frame_stride,
            temporal_patch,
            max_guided_frames: 0,
        }
    }

    /// A causal chunked sampler: one forward guides at most `frames` token frames.
    pub const fn with_max_guided_frames(mut self, frames: u32) -> Self {
        self.max_guided_frames = frames;
        self
    }

    pub const fn is_valid(&self) -> bool {
        self.frame_stride > 0 && self.temporal_patch > 0
    }

    /// Token frames one forward guides for a clip of `frames` output frames.
    pub fn guided_token_frames(&self, frames: u32) -> u64 {
        if !self.is_valid() {
            return u64::MAX;
        }
        let latent = (frames.max(1) - 1) / self.frame_stride + 1;
        let tokens = u64::from(latent.div_ceil(self.temporal_patch));
        match self.max_guided_frames {
            0 => tokens,
            chunk => tokens.min(u64::from(chunk)),
        }
    }
}

/// What the request's `guidance` number means on a route.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum NagGuidance {
    /// `guidance` is classifier-free guidance, and so is `true_cfg` where the route reads it.
    #[default]
    Cfg,
    /// `guidance` is a distilled embedding, a network input. Only `true_cfg` is classifier-free
    /// guidance.
    Embedded,
}

impl NagGuidance {
    /// Whether this is [`NagGuidance::Cfg`], which is left out of the serialized capability.
    pub const fn is_cfg(&self) -> bool {
        matches!(self, Self::Cfg)
    }
}

/// NAG support of one route.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NagCapability {
    /// Classifier-free guidance when the request sets none: the route's default `guidance`, or its
    /// default `true_cfg` with [`NagGuidance::Embedded`]. A sampler or variant with its own default
    /// replaces it per request through [`Self::with_selected_default`].
    pub default_guidance: f32,
    /// The value that turns classifier-free guidance off.
    pub cfg_off_guidance: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace: Option<NagWorkspace>,
    /// Which request numbers are classifier-free guidance.
    #[serde(default, skip_serializing_if = "NagGuidance::is_cfg")]
    pub guidance: NagGuidance,
    /// The temporal row law of a video route; `None` on an image route, whose
    /// [`Self::workspace`] prices one frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<NagVideoRows>,
}

impl NagCapability {
    pub const fn new(default_guidance: f32, cfg_off_guidance: f32) -> Self {
        Self {
            default_guidance,
            cfg_off_guidance,
            workspace: None,
            guidance: NagGuidance::Cfg,
            video: None,
        }
    }
    pub const fn with_workspace(mut self, workspace: NagWorkspace) -> Self {
        self.workspace = Some(workspace);
        self
    }
    /// Declare a video route: its workspace counts the guided rows of every token frame
    /// `video` gives one forward.
    pub const fn with_video_rows(mut self, video: NagVideoRows) -> Self {
        self.video = Some(video);
        self
    }

    /// The extra bytes NAG needs for a request of `width` x `height`, and `frames` output frames on
    /// a video route, from the declared workspace (`None` when the route declares none). An image
    /// route ignores `frames`; a video route without `frames` prices a one-frame clip.
    #[allow(clippy::too_many_arguments)]
    pub fn incremental_workspace_bytes(
        &self,
        width: u32,
        height: u32,
        frames: Option<u32>,
        batch: u32,
        positive_tokens: u64,
        negative_tokens: u64,
        reference_tokens: u64,
    ) -> Option<u64> {
        let workspace = self.workspace?;
        Some(match self.video {
            Some(video) => workspace.incremental_video_workspace_bytes(
                video,
                width,
                height,
                frames.unwrap_or(1),
                batch,
                positive_tokens,
                negative_tokens,
                reference_tokens,
            ),
            None => workspace.incremental_workspace_bytes(
                width,
                height,
                batch,
                positive_tokens,
                negative_tokens,
                reference_tokens,
            ),
        })
    }
    /// Declare that `guidance` is a distilled embedding. Both numbers given to [`Self::new`] then
    /// describe `true_cfg`.
    pub const fn with_embedded_guidance(mut self) -> Self {
        self.guidance = NagGuidance::Embedded;
        self
    }

    /// This route's capability for a request whose sampler or variant resolves its own default
    /// classifier-free guidance, such as a few-step distilled sampler whose default is CFG off.
    ///
    /// The provider supplies `selected_default` from the same resolution its sampler uses; `None`
    /// keeps the route's [`Self::default_guidance`]. Only the default moves: a value the request
    /// supplies is still compared with [`Self::cfg_off_guidance`].
    pub const fn with_selected_default(mut self, selected_default: Option<f32>) -> Self {
        if let Some(default_guidance) = selected_default {
            self.default_guidance = default_guidance;
        }
        self
    }

    /// Whether these request values leave classifier-free guidance off. This is the only such test.
    ///
    /// Every supplied value that is classifier-free guidance must be off: two different values are
    /// refused instead of guessing which one the route reads. If the request supplies none, the
    /// route's default decides.
    pub fn cfg_is_off(&self, guidance: Option<f32>, true_cfg: Option<f32>) -> bool {
        let guidance = guidance.filter(|_| self.guidance.is_cfg());
        if guidance.is_none() && true_cfg.is_none() {
            return self.default_guidance == self.cfg_off_guidance;
        }
        guidance
            .into_iter()
            .chain(true_cfg)
            .all(|value| value == self.cfg_off_guidance)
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

/// [`resolve_nag_guided`] for a request without `true_cfg`.
pub fn resolve_nag<'a>(
    capability: Option<&NagCapability>,
    config: Option<&'a NagConfig>,
    guidance: Option<f32>,
    phase_guidance: &[Option<f32>],
    pag_active: bool,
) -> Result<Option<&'a NagConfig>, NagPolicyError> {
    resolve_nag_guided(
        capability,
        config,
        guidance,
        None,
        phase_guidance,
        pag_active,
    )
}

/// Decide whether NAG runs, for the engine, the API and the worker. `Ok(None)` means the ordinary
/// path. That includes an inactive config (`phi = 0` or `alpha = 0`) whatever its other fields
/// hold, on any route; only a non-finite number in it is refused.
///
/// Classifier-free guidance must be off in every phase. A phase without its own `guidance` inherits
/// the request's, and then the route's default. Pass `true_cfg` only if the route reads it.
pub fn resolve_nag_guided<'a>(
    capability: Option<&NagCapability>,
    config: Option<&'a NagConfig>,
    guidance: Option<f32>,
    true_cfg: Option<f32>,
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
    let cfg_off = if phase_guidance.is_empty() {
        capability.cfg_is_off(guidance, true_cfg)
    } else {
        phase_guidance
            .iter()
            .all(|phase| capability.cfg_is_off(phase.or(guidance), true_cfg))
    };
    if !cfg_off {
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

    /// SW-F405 E2: `phi = 0` or `alpha = 0` is NAG off whatever else the config holds, on a route
    /// with or without NAG and under active CFG or PAG. A NaN is not 0, so it is refused, and an
    /// active config still needs valid numbers and a negative prompt.
    #[test]
    fn inactive_config_is_nag_off_without_refusal_but_nonfinite_is_refused() {
        let route = NagCapability::new(3.5, 0.0);
        // Whether NAG runs: with CFG off, under CFG and PAG, and on a route without NAG.
        let resolve = |config: &NagConfig| {
            [
                resolve_nag(Some(&route), Some(config), Some(0.0), &[], false),
                resolve_nag(Some(&route), Some(config), None, &[], true),
                resolve_nag(None, Some(config), None, &[], false),
            ]
            .map(|resolved| resolved.map(|nag| nag.is_some()))
        };
        let with = |negative: &str, phi, tau, alpha| NagConfig {
            negative_prompt: negative.into(),
            phi,
            tau,
            alpha,
        };
        for (what, config) in [
            ("phi 0, blank negative", with(" ", 0.0, 2.5, 0.25)),
            ("phi 0, empty negative", with("", 0.0, 2.5, 0.25)),
            ("alpha 0, tau above range", with("blur", 4.0, 25.0, 0.0)),
            ("alpha 0, tau below range", with("blur", 4.0, 0.0, 0.0)),
            ("alpha 0, phi above range", with("", 25.0, -1.0, 0.0)),
            ("phi 0, alpha above range", with("", 0.0, 2.5, 3.0)),
            ("negative zero phi", with("", -0.0, 2.5, 0.25)),
        ] {
            assert!(!config.is_active(), "{what}");
            assert_eq!(config.validate(), Ok(()), "{what}");
            assert_eq!(resolve(&config), [Ok(false); 3], "{what}");
        }

        for (what, config, message) in [
            (
                "NaN phi",
                with("blur", f32::NAN, 2.5, 0.25),
                "nag.phi must be finite and in [0,20]",
            ),
            (
                "NaN phi beside alpha 0",
                with("blur", f32::NAN, 2.5, 0.0),
                "nag.phi must be finite and in [0,20]",
            ),
            (
                "infinite alpha beside phi 0",
                with("blur", 0.0, 2.5, f32::INFINITY),
                "nag.alpha must be finite and in [0,1]",
            ),
            (
                "NaN tau beside phi 0",
                with("blur", 0.0, f32::NAN, 0.25),
                "nag.tau must be finite and in [0.01,20]",
            ),
            (
                "active, blank negative",
                with(" ", 4.0, 2.5, 0.25),
                "active NAG requires a nonblank negative prompt",
            ),
            (
                "active, tau out of range",
                with("blur", 4.0, 25.0, 0.25),
                "nag.tau must be finite and in [0.01,20]",
            ),
        ] {
            let refused = NagPolicyError::Invalid(message);
            assert_eq!(config.validate(), Err(refused), "{what}");
            assert_eq!(resolve(&config), [Err(refused); 3], "{what}");
        }
    }

    #[test]
    fn authored_inactive_config_is_nag_off_and_authored_nonfinite_is_refused() {
        for request in [
            r#"{"negative_prompt":"","phi":0}"#,
            r#"{"negative_prompt":"blur","alpha":0,"tau":0}"#,
            r#"{"negative_prompt":"blur","alpha":0,"tau":25,"phi":1e-50}"#,
        ] {
            let config = serde_json::from_str::<NagConfig>(request).expect(request);
            assert!(!config.is_active(), "{request}");
            assert_eq!(
                resolve_nag(None, Some(&config), None, &[], true),
                Ok(None),
                "{request}"
            );
        }
        for (phi, tau, alpha) in [
            (f64::NAN, 2.5, 0.25),
            (f64::NAN, 2.5, 0.0),
            (0.0, f64::INFINITY, 0.25),
            // Finite as authored, infinite in float32.
            (0.0, 1e300, 0.25),
        ] {
            assert!(
                NagConfig::from_authored("blur".into(), phi, tau, alpha).is_err(),
                "{phi} {tau} {alpha}"
            );
        }
        assert!(serde_json::from_str::<NagConfig>(r#"{"negative_prompt":" "}"#).is_err());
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
        let video = NagCapability::new(1.0, 1.0)
            .with_video_rows(NagVideoRows::new(4, 1).with_max_guided_frames(3));
        let wire = serde_json::to_value(video).unwrap();
        assert_eq!(
            wire,
            serde_json::json!({
                "defaultGuidance":1.0,"cfgOffGuidance":1.0,
                "video":{"frameStride":4,"temporalPatch":1,"maxGuidedFrames":3}
            })
        );
        assert_eq!(
            serde_json::from_value::<NagCapability>(wire).unwrap(),
            video
        );
        assert_eq!(
            serde_json::to_value(NagVideoRows::new(8, 1)).unwrap(),
            serde_json::json!({"frameStride":8,"temporalPatch":1})
        );
    }

    fn workspace() -> NagWorkspace {
        NagWorkspace {
            hidden_size: 64,
            intermediate_size: 128,
            text_embedding_width: 32,
            max_text_tokens: 16,
            max_edit_text_tokens: 16,
            activation_element_bytes: 4,
            image_patch_edge: 16,
        }
    }

    /// SW-7522: a video route's workspace counts the guided rows of every token frame one forward
    /// carries; the image law is the one-frame case and the explicit-row law underlies both.
    #[test]
    fn video_workspace_counts_every_guided_token_frame() {
        let rows = NagVideoRows::new(4, 1);
        // Causal VAE: frame 0 alone, then one latent frame per four frames.
        assert_eq!(rows.guided_token_frames(1), 1);
        assert_eq!(rows.guided_token_frames(0), 1);
        assert_eq!(rows.guided_token_frames(5), 2);
        assert_eq!(rows.guided_token_frames(81), 21);
        assert_eq!(NagVideoRows::new(8, 1).guided_token_frames(121), 16);
        assert_eq!(NagVideoRows::new(4, 2).guided_token_frames(81), 11);
        let chunked = rows.with_max_guided_frames(3);
        assert_eq!(chunked.guided_token_frames(81), 3);
        assert_eq!(chunked.guided_token_frames(5), 2);
        assert!(!NagVideoRows::new(0, 1).is_valid());
        assert!(!NagVideoRows::new(4, 0).is_valid());
        assert_eq!(NagVideoRows::new(4, 0).guided_token_frames(9), u64::MAX);

        let w = workspace();
        assert_eq!(w.frame_target_rows(832, 480), 52 * 30);
        let image = w.incremental_workspace_bytes(832, 480, 1, 16, 16, 0);
        assert_eq!(
            image,
            w.incremental_target_workspace_bytes(52 * 30, 1, 16, 16, 0)
        );
        let clip = w.incremental_video_workspace_bytes(rows, 832, 480, 81, 1, 16, 16, 0);
        assert_eq!(
            clip,
            w.incremental_target_workspace_bytes(21 * 52 * 30, 1, 16, 16, 0)
        );
        // 21 frames of packed rows at six hidden-width f32 activations each.
        assert!(clip - image >= 20 * 52 * 30 * 6 * 64 * 4);
        assert_eq!(
            w.incremental_video_workspace_bytes(rows, 832, 480, 1, 1, 16, 16, 0),
            image
        );
        assert_eq!(
            w.incremental_video_workspace_bytes(NagVideoRows::new(0, 1), 832, 480, 81, 1, 0, 0, 0),
            u64::MAX
        );

        let image_cap = NagCapability::new(1.0, 1.0).with_workspace(w);
        assert_eq!(
            image_cap.incremental_workspace_bytes(832, 480, Some(81), 1, 16, 16, 0),
            Some(image),
            "an image route ignores frames"
        );
        let video_cap = image_cap.with_video_rows(rows);
        assert_eq!(
            video_cap.incremental_workspace_bytes(832, 480, Some(81), 1, 16, 16, 0),
            Some(clip)
        );
        assert_eq!(
            video_cap.incremental_workspace_bytes(832, 480, None, 1, 16, 16, 0),
            Some(image)
        );
        assert_eq!(
            NagCapability::new(1.0, 1.0)
                .with_video_rows(rows)
                .incremental_workspace_bytes(832, 480, Some(81), 1, 16, 16, 0),
            None
        );
    }

    fn active() -> NagConfig {
        NagConfig {
            negative_prompt: "blur".into(),
            ..Default::default()
        }
    }

    const CFG_ON: NagPolicyError =
        NagPolicyError::Invalid("NAG requires CFG off throughout the denoise trajectory");

    #[test]
    fn embedded_guidance_checks_true_cfg_only() {
        let config = active();
        let resolve = |route: NagCapability, guidance, true_cfg, phases: &[Option<f32>]| {
            resolve_nag_guided(
                Some(&route),
                Some(&config),
                guidance,
                true_cfg,
                phases,
                false,
            )
        };
        let distilled = NagCapability::new(1.0, 1.0).with_embedded_guidance();
        for phases in [&[][..], &[Some(3.5), None][..]] {
            for (guidance, true_cfg, expected) in [
                (Some(3.5), None, Ok(Some(&config))),
                (Some(3.5), Some(1.0), Ok(Some(&config))),
                (Some(3.5), Some(4.0), Err(CFG_ON)),
                // An embedding that happens to equal the off value does not hide active CFG.
                (Some(1.0), Some(4.0), Err(CFG_ON)),
            ] {
                assert_eq!(
                    resolve(distilled, guidance, true_cfg, phases),
                    expected,
                    "{guidance:?} {true_cfg:?} {phases:?}"
                );
            }
        }
        assert_eq!(
            resolve(NagCapability::new(1.0, 1.0), Some(3.5), None, &[]),
            Err(CFG_ON)
        );
        // A route whose default `true_cfg` is on needs the request to turn it off.
        let default_on = NagCapability::new(4.0, 1.0).with_embedded_guidance();
        assert_eq!(resolve(default_on, Some(1.0), None, &[]), Err(CFG_ON));
        assert_eq!(
            resolve(default_on, Some(3.5), Some(1.0), &[]),
            Ok(Some(&config))
        );
    }

    #[test]
    fn five_argument_resolve_accepts_embedded_guidance() {
        let config = active();
        let distilled = NagCapability::new(1.0, 1.0).with_embedded_guidance();
        for phases in [&[][..], &[Some(2.0)][..]] {
            assert_eq!(
                resolve_nag(Some(&distilled), Some(&config), Some(3.5), phases, false),
                Ok(Some(&config))
            );
        }
    }

    #[test]
    fn cfg_routes_require_every_supplied_number_off() {
        let route = NagCapability::new(4.0, 1.0);
        for (guidance, true_cfg, off) in [
            (None, None, false),
            (None, Some(1.0), true),
            (Some(1.0), None, true),
            (Some(1.0), Some(1.0), true),
            (Some(4.0), Some(1.0), false),
            (Some(1.0), Some(4.0), false),
            (Some(f32::NAN), Some(1.0), false),
        ] {
            assert_eq!(
                route.cfg_is_off(guidance, true_cfg),
                off,
                "{guidance:?} {true_cfg:?}"
            );
        }
        assert!(NagCapability::new(1.0, 1.0).cfg_is_off(None, None));

        // A phase replaces the request's `guidance`, never its `true_cfg`.
        let config = active();
        for (guidance, true_cfg, phases, expected) in [
            (Some(4.0), None, &[Some(1.0)][..], Ok(Some(&config))),
            (Some(1.0), None, &[None, Some(4.0)][..], Err(CFG_ON)),
            (None, Some(4.0), &[Some(1.0)][..], Err(CFG_ON)),
            (None, Some(1.0), &[None][..], Ok(Some(&config))),
        ] {
            assert_eq!(
                resolve_nag_guided(
                    Some(&route),
                    Some(&config),
                    guidance,
                    true_cfg,
                    phases,
                    false
                ),
                expected,
                "{guidance:?} {true_cfg:?} {phases:?}"
            );
        }
    }

    #[test]
    fn selected_default_replaces_only_the_route_default() {
        let config = active();
        let route = NagCapability::new(4.0, 1.0);
        let resolve = |cap: NagCapability, guidance, true_cfg, phases: &[Option<f32>]| {
            resolve_nag_guided(Some(&cap), Some(&config), guidance, true_cfg, phases, false)
        };
        // The route default is CFG on, so an omitted value refuses.
        assert_eq!(resolve(route, None, None, &[]), Err(CFG_ON));
        assert_eq!(route.with_selected_default(None), route);
        // A selected sampler or variant whose default is CFG off resolves with nothing supplied.
        let distilled = route.with_selected_default(Some(1.0));
        assert_eq!(
            (distilled.default_guidance, distilled.cfg_off_guidance),
            (1.0, 1.0)
        );
        for phases in [&[][..], &[None, None][..]] {
            assert_eq!(resolve(distilled, None, None, phases), Ok(Some(&config)));
        }
        // An explicit CFG value is still checked against the off value.
        assert_eq!(resolve(distilled, Some(4.0), None, &[]), Err(CFG_ON));
        assert_eq!(resolve(distilled, None, Some(4.0), &[]), Err(CFG_ON));
        assert_eq!(resolve(distilled, None, None, &[Some(4.0)]), Err(CFG_ON));
        // A selected default that is not the off value still refuses.
        assert_eq!(
            resolve(route.with_selected_default(Some(0.0)), None, None, &[]),
            Err(CFG_ON)
        );
        // The selection is resolved per request; it never reaches the route's wire form.
        assert_eq!(
            serde_json::to_value(route).unwrap(),
            serde_json::json!({"defaultGuidance":4.0,"cfgOffGuidance":1.0})
        );
    }

    #[test]
    fn cfg_capability_wire_form_is_unchanged() {
        let cfg = NagCapability::new(3.5, 0.0).with_workspace(NagWorkspace {
            hidden_size: 8,
            intermediate_size: 16,
            text_embedding_width: 4,
            max_text_tokens: 2,
            max_edit_text_tokens: 3,
            activation_element_bytes: 2,
            image_patch_edge: 16,
        });
        let embedded = NagCapability::new(1.0, 1.0).with_embedded_guidance();
        for (capability, wire) in [
            (
                cfg,
                concat!(
                    r#"{"defaultGuidance":3.5,"cfgOffGuidance":0.0,"workspace":{"hiddenSize":8,"#,
                    r#""intermediateSize":16,"textEmbeddingWidth":4,"maxTextTokens":2,"#,
                    r#""maxEditTextTokens":3,"activationElementBytes":2,"imagePatchEdge":16}}"#
                ),
            ),
            (
                embedded,
                r#"{"defaultGuidance":1.0,"cfgOffGuidance":1.0,"guidance":"embedded"}"#,
            ),
        ] {
            assert_eq!(serde_json::to_string(&capability).unwrap(), wire);
            assert_eq!(
                serde_json::from_str::<NagCapability>(wire).unwrap(),
                capability
            );
        }
    }
}
