//! Strict JSON config parsers and local-path resource resolution for Kandinsky ImageSR 2.0.
//!
//! No network access or cache derivation is ever performed: every path comes directly from the
//! caller-provided [`LoadSpec`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gen_core::control::reject_unknown_components;
use gen_core::runtime::{LoadSpec, WeightsSource};
use gen_core::{Error, Result};
use serde::{Deserialize, Serialize};

use crate::constants::{
    IN_VISUAL_DIM, LEGACY_X1_CREATIVITY_TIMESTEPS, MODEL_ID, TIMESTEP_MATCH_TOLERANCE,
    VAE_SHIFT_FACTOR, VAE_SPATIAL_DOWNSAMPLE,
};

/// Component key for overriding `model_index.json` in [`LoadSpec::components`].
pub const COMPONENT_MODEL_INDEX: &str = "model_index";
/// Component key for overriding transformer weights (file or directory) in [`LoadSpec::components`].
pub const COMPONENT_TRANSFORMER: &str = "transformer";
/// Component key for overriding `transformer/config.json` in [`LoadSpec::components`].
pub const COMPONENT_TRANSFORMER_CONFIG: &str = "transformer_config";
/// Component key for overriding VAE weights (file or directory) in [`LoadSpec::components`].
pub const COMPONENT_VAE: &str = "vae";
/// Component key for overriding `vae/config.json` in [`LoadSpec::components`].
pub const COMPONENT_VAE_CONFIG: &str = "vae_config";

/// Complete set of recognized [`LoadSpec::components`] keys for `kandinsky_imagesr_2`.
pub const KNOWN_COMPONENTS: &[&str] = &[
    COMPONENT_MODEL_INDEX,
    COMPONENT_TRANSFORMER,
    COMPONENT_TRANSFORMER_CONFIG,
    COMPONENT_VAE,
    COMPONENT_VAE_CONFIG,
];

/// Relative filenames inside a standard Diffusers Kandinsky ImageSR 2.0 snapshot directory.
pub const MODEL_INDEX_FILE: &str = "model_index.json";
pub const TRANSFORMER_SUBDIR: &str = "transformer";
pub const VAE_SUBDIR: &str = "vae";
pub const CONFIG_JSON_FILE: &str = "config.json";
pub const WEIGHTS_SAFETENSORS_FILE: &str = "diffusion_pytorch_model.safetensors";

fn default_text_sequence_length() -> usize {
    4
}

fn default_scale_factor() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_act_fn() -> String {
    "silu".to_owned()
}

fn default_true() -> bool {
    true
}

/// Parsed and validated `model_index.json` of a Kandinsky ImageSR 2.0 bundle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelIndexConfig {
    #[serde(rename = "_class_name", default)]
    pub class_name: Option<String>,
    #[serde(rename = "_diffusers_version", default)]
    pub diffusers_version: Option<String>,
    pub upscale_factors: Vec<u32>,
    pub one_step_t_by_factor: BTreeMap<String, f32>,
    pub tile_size: u32,
    pub overlap: f32,
    #[serde(default = "default_text_sequence_length")]
    pub text_sequence_length: usize,
    #[serde(default = "default_scale_factor")]
    pub scale_factor: [f32; 3],
}

impl ModelIndexConfig {
    /// Parse and validate `model_index.json` from a UTF-8 string.
    pub fn from_json_str(text: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(text)
            .map_err(|e| Error::Msg(format!("{MODEL_ID}: invalid {MODEL_INDEX_FILE}: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parse and validate `model_index.json` from raw bytes with explicit UTF-8 validation.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let text = std::str::from_utf8(bytes).map_err(|e| {
            Error::Msg(format!(
                "{MODEL_ID}: {MODEL_INDEX_FILE} is not valid UTF-8: {e}"
            ))
        })?;
        Self::from_json_str(text)
    }

    /// Read, parse, and validate `model_index.json` from a local file path.
    pub fn from_path(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Msg(format!("{MODEL_ID}: read {}: {e}", path.display())))?;
        Self::from_json_bytes(&bytes)
            .map_err(|e| Error::Msg(format!("{MODEL_ID}: {}: {e}", path.display())))
    }

    /// Validate all structural and numeric invariants of `model_index.json`.
    pub fn validate(&self) -> Result<()> {
        if self.upscale_factors.is_empty() {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: {MODEL_INDEX_FILE} upscale_factors must not be empty"
            )));
        }
        let mut seen = Vec::with_capacity(self.upscale_factors.len());
        for &factor in &self.upscale_factors {
            if !matches!(factor, 1 | 2 | 4) {
                return Err(Error::Unsupported(format!(
                    "{MODEL_ID}: unsupported upscale factor {factor} in {MODEL_INDEX_FILE} \
                     (expected 1, 2, or 4)"
                )));
            }
            if seen.contains(&factor) {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: duplicate upscale factor {factor} in {MODEL_INDEX_FILE}"
                )));
            }
            seen.push(factor);
            let key = factor.to_string();
            if !self.one_step_t_by_factor.contains_key(&key) {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: {MODEL_INDEX_FILE} is missing one_step_t_by_factor[\"{key}\"]"
                )));
            }
        }
        for (factor_key, &t) in &self.one_step_t_by_factor {
            if !(t.is_finite() && t > 0.0 && t < 1.0) {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: one_step_t_by_factor[\"{factor_key}\"] = {t} must lie in (0, 1)"
                )));
            }
        }
        if self.tile_size == 0 {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: {MODEL_INDEX_FILE} tile_size must be positive"
            )));
        }
        if !(self.overlap.is_finite() && (0.0..1.0).contains(&self.overlap)) {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: {MODEL_INDEX_FILE} overlap = {} must lie in [0, 1)",
                self.overlap
            )));
        }
        for (axis, &sf) in self.scale_factor.iter().enumerate() {
            if !(sf.is_finite() && sf > 0.0) {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: {MODEL_INDEX_FILE} scale_factor[{axis}] = {sf} must be positive and finite"
                )));
            }
        }
        Ok(())
    }

    /// Look up the bundle's configured default timestep for `upscale_factor`.
    pub fn default_timestep(&self, upscale_factor: u32) -> Result<f32> {
        let key = upscale_factor.to_string();
        self.one_step_t_by_factor.get(&key).copied().ok_or_else(|| {
            Error::Unsupported(format!(
                "{MODEL_ID}: no default timestep configured for x{upscale_factor}"
            ))
        })
    }

    /// Returns `true` when this bundle carries the legacy `x1` default (`0.025`), matching
    /// upstream `KandinskyImageSRPipeline._resolve_timestep`.
    pub fn uses_legacy_x1_creativity(&self) -> bool {
        self.one_step_t_by_factor.get("1").is_some_and(|&t| {
            (t - LEGACY_X1_CREATIVITY_TIMESTEPS[4]).abs() <= TIMESTEP_MATCH_TOLERANCE
        })
    }
}

/// Parsed and validated `transformer/config.json` (`KandinskyImageSRBakedTransformer3DModel`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransformerConfig {
    #[serde(rename = "_class_name", default)]
    pub class_name: Option<String>,
    #[serde(rename = "_diffusers_version", default)]
    pub diffusers_version: Option<String>,
    pub attention_type: String,
    pub axes_dims: [usize; 3],
    #[serde(default)]
    pub baked_latent_size: Option<usize>,
    pub baked_timesteps: Vec<f32>,
    pub ff_dim: usize,
    pub in_visual_dim: usize,
    pub model_dim: usize,
    pub num_visual_blocks: usize,
    pub out_visual_dim: usize,
    pub patch_size: [usize; 3],
    pub time_dim: usize,
    #[serde(default)]
    pub visual_cond: bool,
    #[serde(default)]
    pub baked_visual_modulation: bool,
}

impl TransformerConfig {
    /// Parse and validate `transformer/config.json` from a UTF-8 string.
    pub fn from_json_str(text: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(text).map_err(|e| {
            Error::Msg(format!(
                "{MODEL_ID}: invalid transformer/{CONFIG_JSON_FILE}: {e}"
            ))
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parse and validate `transformer/config.json` from raw bytes with explicit UTF-8 validation.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let text = std::str::from_utf8(bytes).map_err(|e| {
            Error::Msg(format!(
                "{MODEL_ID}: transformer/{CONFIG_JSON_FILE} is not valid UTF-8: {e}"
            ))
        })?;
        Self::from_json_str(text)
    }

    /// Read, parse, and validate `transformer/config.json` from a local file path.
    pub fn from_path(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Msg(format!("{MODEL_ID}: read {}: {e}", path.display())))?;
        Self::from_json_bytes(&bytes)
            .map_err(|e| Error::Msg(format!("{MODEL_ID}: {}: {e}", path.display())))
    }

    /// Attention head dimension (`sum(axes_dims)`).
    pub fn head_dim(&self) -> usize {
        self.axes_dims[0] + self.axes_dims[1] + self.axes_dims[2]
    }

    /// Number of attention heads (`model_dim / head_dim`).
    pub fn num_heads(&self) -> usize {
        self.model_dim.checked_div(self.head_dim()).unwrap_or(0)
    }

    /// Input channel count fed into `visual_embeddings.in_layer`.
    pub fn visual_embed_dim(&self) -> usize {
        if self.visual_cond {
            2 * self.in_visual_dim + 1
        } else {
            self.in_visual_dim
        }
    }

    /// Required pixel tile side (`baked_latent_size * 8`) when `baked_latent_size` is configured.
    pub fn baked_tile_size(&self) -> Option<u32> {
        self.baked_latent_size
            .and_then(|s| u32::try_from(s).ok())
            .and_then(|s| s.checked_mul(VAE_SPATIAL_DOWNSAMPLE))
    }

    /// Validate all structural and numeric invariants of `transformer/config.json`.
    pub fn validate(&self) -> Result<()> {
        if self.attention_type != "regular" {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: transformer attention_type = {:?} is unsupported \
                 (only \"regular\" is supported)",
                self.attention_type
            )));
        }
        if self.baked_timesteps.is_empty() {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: transformer baked_timesteps must not be empty"
            )));
        }
        for (idx, &t) in self.baked_timesteps.iter().enumerate() {
            if !(t.is_finite() && t > 0.0 && t < 1.0) {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: transformer baked_timesteps[{idx}] = {t} must lie in (0, 1)"
                )));
            }
        }
        for (axis, &dim) in self.axes_dims.iter().enumerate() {
            if dim == 0 || !dim.is_multiple_of(2) {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: transformer axes_dims[{axis}] = {dim} must be a positive even integer"
                )));
            }
        }
        let head_dim = self.head_dim();
        if self.model_dim == 0 || head_dim == 0 || !self.model_dim.is_multiple_of(head_dim) {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: transformer model_dim ({}) must be a positive multiple of head_dim ({head_dim})",
                self.model_dim
            )));
        }
        if self.ff_dim == 0
            || self.in_visual_dim == 0
            || self.out_visual_dim == 0
            || self.time_dim == 0
            || self.num_visual_blocks == 0
        {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: transformer dimensions and block count must all be positive"
            )));
        }
        if self.patch_size.contains(&0) {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: transformer patch_size {:?} must have positive entries",
                self.patch_size
            )));
        }
        if let Some(latent) = self.baked_latent_size {
            if latent == 0
                || !latent.is_multiple_of(self.patch_size[1])
                || !latent.is_multiple_of(self.patch_size[2])
            {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: transformer baked_latent_size ({latent}) must be positive and \
                     divisible by spatial patch_size ({}, {})",
                    self.patch_size[1], self.patch_size[2]
                )));
            }
        }
        Ok(())
    }

    /// Match a requested flow timestep in `(0, 1)` against `baked_timesteps` within
    /// [`TIMESTEP_MATCH_TOLERANCE`] (`1e-6`), returning `(exact_baked_timestep, index)`.
    pub fn find_baked_timestep_index(&self, timestep: f32) -> Result<(f32, usize)> {
        if !(timestep.is_finite() && timestep > 0.0 && timestep < 1.0) {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: one_step_t must lie in (0, 1), got {timestep}"
            )));
        }
        let mut best_idx = None;
        let mut best_dist = f32::INFINITY;
        for (idx, &candidate) in self.baked_timesteps.iter().enumerate() {
            let dist = (timestep - candidate).abs();
            if dist < best_dist {
                best_dist = dist;
                best_idx = Some(idx);
            }
        }
        match best_idx {
            Some(idx) if best_dist <= TIMESTEP_MATCH_TOLERANCE => {
                Ok((self.baked_timesteps[idx], idx))
            }
            _ => Err(Error::Unsupported(format!(
                "{MODEL_ID}: one_step_t={timestep} is not present in this baked model \
                 (available values: {:?})",
                self.baked_timesteps
            ))),
        }
    }
}

/// Parsed and validated `vae/config.json` (bundled FLUX.1-schnell `AutoencoderKL`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VaeConfig {
    #[serde(rename = "_class_name", default)]
    pub class_name: Option<String>,
    #[serde(rename = "_name_or_path", default)]
    pub name_or_path: Option<String>,
    #[serde(default = "default_act_fn")]
    pub act_fn: String,
    pub block_out_channels: Vec<usize>,
    #[serde(default)]
    pub down_block_types: Vec<String>,
    #[serde(default)]
    pub up_block_types: Vec<String>,
    #[serde(default)]
    pub force_upcast: bool,
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub layers_per_block: usize,
    #[serde(default = "default_true")]
    pub mid_block_add_attention: bool,
    pub norm_num_groups: usize,
    #[serde(default)]
    pub sample_size: Option<usize>,
    pub scaling_factor: f32,
    /// Raw `shift_factor` stored in `vae/config.json` (e.g. `0.1159` from FLUX.1-schnell).
    ///
    /// **Note:** upstream Kandinsky ImageSR does **not** apply `shift_factor`; use
    /// [`Self::effective_shift_factor`] (always `0.0`) when encoding/decoding latents.
    #[serde(default)]
    pub shift_factor: Option<f32>,
    pub use_quant_conv: bool,
    pub use_post_quant_conv: bool,
}

impl VaeConfig {
    /// Parse and validate `vae/config.json` from a UTF-8 string.
    pub fn from_json_str(text: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(text)
            .map_err(|e| Error::Msg(format!("{MODEL_ID}: invalid vae/{CONFIG_JSON_FILE}: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parse and validate `vae/config.json` from raw bytes with explicit UTF-8 validation.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let text = std::str::from_utf8(bytes).map_err(|e| {
            Error::Msg(format!(
                "{MODEL_ID}: vae/{CONFIG_JSON_FILE} is not valid UTF-8: {e}"
            ))
        })?;
        Self::from_json_str(text)
    }

    /// Read, parse, and validate `vae/config.json` from a local file path.
    pub fn from_path(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Msg(format!("{MODEL_ID}: read {}: {e}", path.display())))?;
        Self::from_json_bytes(&bytes)
            .map_err(|e| Error::Msg(format!("{MODEL_ID}: {}: {e}", path.display())))
    }

    /// Effective shift factor applied by the Kandinsky ImageSR pipeline (`0.0`).
    pub const fn effective_shift_factor(&self) -> f32 {
        VAE_SHIFT_FACTOR
    }

    /// Spatial downsample factor implied by `block_out_channels` (`2^(len - 1)` = `8`).
    pub fn spatial_downsample_factor(&self) -> u32 {
        let stages = self.block_out_channels.len().saturating_sub(1);
        1u32.checked_shl(stages as u32).unwrap_or(0)
    }

    /// Validate all structural and numeric invariants of `vae/config.json`.
    pub fn validate(&self) -> Result<()> {
        if self.in_channels != 3 || self.out_channels != 3 {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: VAE must be 3-channel RGB (got in_channels={}, out_channels={})",
                self.in_channels, self.out_channels
            )));
        }
        if self.latent_channels != IN_VISUAL_DIM {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: VAE latent_channels must be {IN_VISUAL_DIM}, got {}",
                self.latent_channels
            )));
        }
        if self.use_quant_conv {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: VAE use_quant_conv must be false"
            )));
        }
        if self.use_post_quant_conv {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: VAE use_post_quant_conv must be false"
            )));
        }
        if !(self.scaling_factor.is_finite() && self.scaling_factor > 0.0) {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: VAE scaling_factor = {} must be positive and finite",
                self.scaling_factor
            )));
        }
        if self.norm_num_groups == 0 || self.layers_per_block == 0 {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: VAE norm_num_groups and layers_per_block must be positive"
            )));
        }
        if self.block_out_channels.is_empty()
            || self.spatial_downsample_factor() != VAE_SPATIAL_DOWNSAMPLE
        {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: VAE block_out_channels {:?} must have spatial downsample factor {VAE_SPATIAL_DOWNSAMPLE}",
                self.block_out_channels
            )));
        }
        for &ch in &self.block_out_channels {
            if ch == 0 || !ch.is_multiple_of(self.norm_num_groups) {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: VAE block_out_channels entry {ch} must be a positive multiple of norm_num_groups ({})",
                    self.norm_num_groups
                )));
            }
        }
        if self.act_fn != "silu" {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: VAE act_fn = {:?} is unsupported (expected \"silu\")",
                self.act_fn
            )));
        }
        Ok(())
    }
}

/// Resolved, validated local filesystem resources for a Kandinsky ImageSR 2.0 load.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageSrResources {
    /// Snapshot root directory when loaded from [`WeightsSource::Dir`].
    pub root_dir: Option<PathBuf>,
    pub model_index_path: PathBuf,
    pub transformer_config_path: PathBuf,
    pub transformer_weights_path: PathBuf,
    pub vae_config_path: PathBuf,
    pub vae_weights_path: PathBuf,
    pub model_index: ModelIndexConfig,
    pub transformer: TransformerConfig,
    pub vae: VaeConfig,
}

fn require_regular_file(path: &Path, label: &str) -> Result<()> {
    if !path.is_file() {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: missing or non-file {label} at {}",
            path.display()
        )));
    }
    Ok(())
}

/// Refuse the seven [`LoadSpec`] slots unsupported by Kandinsky ImageSR 2.0 on every backend
/// (`control`, `extra_controls`, `ip_adapter`, `adapters`, `pid`, `identity`, `text_encoder`).
///
/// Shared by `ImageSrResources::from_spec`, MLX `memory_strategy::validate_load`, and Candle
/// `refuse_unsupported_spec` so backend-specific checks (such as quantization/precision) compose
/// on top of one single owner.
pub fn reject_unsupported_load_slots(spec: &LoadSpec) -> Result<()> {
    let unsupported = [
        ("control", spec.control.is_some()),
        ("extra_controls", !spec.extra_controls.is_empty()),
        ("ip_adapter", spec.ip_adapter.is_some()),
        ("adapters", !spec.adapters.is_empty()),
        ("pid", spec.pid.is_some()),
        ("identity", spec.identity.is_some()),
        ("text_encoder", spec.text_encoder.is_some()),
    ];
    for (slot, present) in unsupported {
        if present {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: LoadSpec::{slot} is not supported by Kandinsky ImageSR 2.0"
            )));
        }
    }
    Ok(())
}

fn resolve_file_component(
    spec: &LoadSpec,
    key: &str,
    default_in_dir: Option<&str>,
    fallback: Option<PathBuf>,
    label: &str,
) -> Result<PathBuf> {
    match spec.components.get(key) {
        Some(WeightsSource::File(path)) => Ok(path.clone()),
        Some(WeightsSource::Dir(dir)) => match default_in_dir {
            Some(filename) => Ok(dir.join(filename)),
            None => Err(Error::Msg(format!(
                "{MODEL_ID}: component '{key}' ({label}) must be a file path, got directory {}",
                dir.display()
            ))),
        },
        None => fallback.ok_or_else(|| {
            Error::Msg(format!(
                "{MODEL_ID}: missing {label} — pass a snapshot directory in LoadSpec::weights or \
                 stage component '{key}' via LoadSpec::with_component"
            ))
        }),
    }
}

fn resolve_weights_and_config_component(
    spec: &LoadSpec,
    weights_key: &str,
    config_key: &str,
    default_subdir: Option<&Path>,
    primary_file_override: Option<&Path>,
    label: &str,
) -> Result<(PathBuf, PathBuf)> {
    let (weights_path, subdir_config_fallback) = match spec.components.get(weights_key) {
        Some(WeightsSource::File(path)) => (
            path.clone(),
            default_subdir.map(|d| d.join(CONFIG_JSON_FILE)),
        ),
        Some(WeightsSource::Dir(dir)) => (
            dir.join(WEIGHTS_SAFETENSORS_FILE),
            Some(dir.join(CONFIG_JSON_FILE)),
        ),
        None => match (primary_file_override, default_subdir) {
            (Some(file), _) => (file.to_path_buf(), None),
            (None, Some(dir)) => (
                dir.join(WEIGHTS_SAFETENSORS_FILE),
                Some(dir.join(CONFIG_JSON_FILE)),
            ),
            (None, None) => {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: missing {label} weights — pass a snapshot directory in \
                     LoadSpec::weights or stage component '{weights_key}'"
                )));
            }
        },
    };
    let config_path = resolve_file_component(
        spec,
        config_key,
        None,
        subdir_config_fallback,
        &format!("{label} config"),
    )?;
    Ok((weights_path, config_path))
}

impl ImageSrResources {
    /// Resolve, validate, and parse all local paths and JSON configs from `spec`.
    ///
    /// Accepts either:
    /// - `WeightsSource::Dir(root)` pointing to a Diffusers Kandinsky ImageSR 2.0 snapshot
    ///   containing `model_index.json`, `transformer/{config.json,diffusion_pytorch_model.safetensors}`,
    ///   and `vae/{config.json,diffusion_pytorch_model.safetensors}`, with optional overrides in
    ///   `spec.components` (`"model_index"`, `"transformer"`, `"transformer_config"`, `"vae"`,
    ///   `"vae_config"`), or
    /// - `WeightsSource::File(transformer_weights)` paired with explicit component overrides.
    pub fn from_spec(spec: &LoadSpec) -> Result<Self> {
        reject_unsupported_load_slots(spec)?;
        reject_unknown_components(spec, KNOWN_COMPONENTS, MODEL_ID)?;

        let (root_dir, primary_transformer_file) = match &spec.weights {
            WeightsSource::Dir(dir) => {
                if !dir.is_dir() {
                    return Err(Error::Msg(format!(
                        "{MODEL_ID}: snapshot directory does not exist or is not a directory: {}",
                        dir.display()
                    )));
                }
                (Some(dir.clone()), None)
            }
            WeightsSource::File(file) => (None, Some(file.as_path())),
        };

        let model_index_path = resolve_file_component(
            spec,
            COMPONENT_MODEL_INDEX,
            Some(MODEL_INDEX_FILE),
            root_dir.as_ref().map(|d| d.join(MODEL_INDEX_FILE)),
            "model_index.json",
        )?;

        let default_transformer_dir = root_dir.as_ref().map(|d| d.join(TRANSFORMER_SUBDIR));
        let (transformer_weights_path, transformer_config_path) =
            resolve_weights_and_config_component(
                spec,
                COMPONENT_TRANSFORMER,
                COMPONENT_TRANSFORMER_CONFIG,
                default_transformer_dir.as_deref(),
                primary_transformer_file,
                "transformer",
            )?;

        let default_vae_dir = root_dir.as_ref().map(|d| d.join(VAE_SUBDIR));
        let (vae_weights_path, vae_config_path) = resolve_weights_and_config_component(
            spec,
            COMPONENT_VAE,
            COMPONENT_VAE_CONFIG,
            default_vae_dir.as_deref(),
            None,
            "vae",
        )?;

        require_regular_file(&model_index_path, "model_index.json")?;
        require_regular_file(&transformer_config_path, "transformer config.json")?;
        require_regular_file(&transformer_weights_path, "transformer weights")?;
        require_regular_file(&vae_config_path, "vae config.json")?;
        require_regular_file(&vae_weights_path, "vae weights")?;

        let model_index = ModelIndexConfig::from_path(&model_index_path)?;
        let transformer = TransformerConfig::from_path(&transformer_config_path)?;
        let vae = VaeConfig::from_path(&vae_config_path)?;

        // Cross-component consistency checks.
        if transformer.in_visual_dim != vae.latent_channels
            || transformer.out_visual_dim != vae.latent_channels
        {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: transformer visual dims ({}/{}) do not match VAE latent_channels ({})",
                transformer.in_visual_dim, transformer.out_visual_dim, vae.latent_channels
            )));
        }
        if let Some(baked_tile) = transformer.baked_tile_size() {
            if model_index.tile_size != baked_tile {
                return Err(Error::Unsupported(format!(
                    "{MODEL_ID}: model_index.json tile_size ({}) does not match baked_latent_size * {} ({baked_tile})",
                    model_index.tile_size,
                    vae.spatial_downsample_factor()
                )));
            }
        }
        for (factor_key, &t) in &model_index.one_step_t_by_factor {
            transformer.find_baked_timestep_index(t).map_err(|e| {
                Error::Unsupported(format!(
                    "{MODEL_ID}: model_index.json default timestep for factor \"{factor_key}\" ({t}) \
                     is not baked in transformer/config.json: {e}"
                ))
            })?;
        }

        Ok(Self {
            root_dir,
            model_index_path,
            transformer_config_path,
            transformer_weights_path,
            vae_config_path,
            vae_weights_path,
            model_index,
            transformer,
            vae,
        })
    }

    /// Convenience wrapper around [`Self::from_spec`] for a standard snapshot directory.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_spec(&LoadSpec::new(WeightsSource::Dir(dir.to_path_buf())))
    }
}
