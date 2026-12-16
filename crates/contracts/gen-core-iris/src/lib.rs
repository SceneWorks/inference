//! Backend-neutral contract for the **Iris-3B** family (epic sc-25678): task identity, the
//! per-task resource layout, the release `config.yaml`, the Qwen3-VL conditioning window, the
//! FlowDPM-Solver++ step plan and the generation control surface.
//!
//! Everything here is host-side (no tensors), so the MLX provider (`mlx-gen-iris`), a Candle twin
//! and the SceneWorks worker read one definition. The tensor work lives in the backend crates.
//!
//! Frozen upstream: `speridlabs/iris-3b` code @ [`UPSTREAM_CODE_REVISION`], weights @
//! [`UPSTREAM_WEIGHTS_REVISION`], text encoder `Qwen/Qwen3-VL-4B-Instruct` @
//! [`TEXT_ENCODER_REVISION`].

use std::path::{Path, PathBuf};

use std::collections::HashMap;

use gen_core::generator::{CaptionOverflowPolicy, GenerationRequest};
use gen_core::runtime::{LoadSpec, WeightsSource};
use gen_core::{Error, Result};

pub mod degradation;
pub mod depth;
pub mod downstream;
pub mod restoration;
pub mod restoration_train;
mod tables;
pub mod train;
pub use tables::{
    key_padding_additive, pixel_sincos_table, rope_1d_angles, rope_2d_angles,
    rope_2d_angles_aspect, timestep_freqs, TIMESTEP_FREQUENCY_DIM,
};

/// GitHub `speridlabs/iris-3b` commit the port mirrors (model, pipeline, text conditioning, solver).
pub const UPSTREAM_CODE_REVISION: &str = "a8d15239dea469aba042cfa56ca3bb4e450d5ebc";
/// Hugging Face `speridlabs/iris-3b` revision (weights + `config.yaml` for every task).
pub const UPSTREAM_WEIGHTS_REVISION: &str = "7445443349bc9abe3c96f01ff793e2098ca012b3";
/// Hugging Face repository of the weights.
pub const UPSTREAM_WEIGHTS_REPO: &str = "speridlabs/iris-3b";
/// The generation task's text encoder repository.
pub const TEXT_ENCODER_REPO: &str = "Qwen/Qwen3-VL-4B-Instruct";
/// Pinned text-encoder revision — tokenizer, config and shards are taken together from it.
pub const TEXT_ENCODER_REVISION: &str = "ebb281ec70b05090aa6165b016eac8ec08e71b17";

/// Registry id of the Iris-3B text-to-image route (the SceneWorks worker's `payload.model`).
pub const GENERATION_MODEL_ID: &str = "iris_3b";
/// Model id of the Iris-3B monocular-depth task (the `depth/` export; see [`depth`]).
pub const DEPTH_MODEL_ID: &str = "iris_3b_depth";
/// Descriptor family shared by every Iris task and backend.
pub const FAMILY: &str = "iris";

/// `LoadSpec::components` key carrying the Qwen3-VL text-encoder directory of the generation task.
pub const TEXT_ENCODER_COMPONENT: &str = "text_encoder";
/// Backbone config file, as `scripts/export_checkpoint.py` writes it.
pub const BACKBONE_CONFIG_FILE: &str = "config.yaml";
/// Backbone weights file (the `IrisDiT` state dict with upstream key names).
pub const BACKBONE_WEIGHTS_FILE: &str = "model.safetensors";

/// Release sampling defaults (`SampleConfig` / `scripts/sample.py`).
pub const DEFAULT_STEPS: u32 = 100;
/// DPM-Solver++ order (`sample.order`); selected per request through the sampler name
/// ([`SOLVER_ORDER_2_SAMPLER`] / [`SOLVER_ORDER_1_SAMPLER`]).
pub const DEFAULT_SOLVER_ORDER: usize = 2;
/// The sampler name that selects upstream's default `order = 2` multistep DPM-Solver++ (2M, with the
/// lower-order warm-up and final step).
pub const SOLVER_ORDER_2_SAMPLER: &str = "dpmpp_2m";
/// The sampler name that selects upstream's `order = 1`: every step is the first-order
/// DPM-Solver++ update `x ← (t/s)·x + ((s − t)/s)·x0`, which on the rectified-flow schedule is
/// exactly the deterministic Euler (= DDIM) step — the repo's canonical name for it.
pub const SOLVER_ORDER_1_SAMPLER: &str = "euler";
/// Every sampler name the generation route advertises, default first.
pub const SAMPLERS: [&str; 2] = [SOLVER_ORDER_2_SAMPLER, SOLVER_ORDER_1_SAMPLER];
/// Classifier-free guidance scale (`sample.cfg_scale`).
pub const DEFAULT_CFG_SCALE: f32 = 3.0;
/// Guidance that turns classifier-free guidance off; NAG (SW-7519) requires it.
pub const NAG_CFG_OFF_GUIDANCE: f32 = 1.0;
/// Activation workspace of one NAG step (SW-7519) on the release backbone: the 2560-wide trunk, its
/// SwiGLU (`mlp_ratio` 4), the 2560-wide text adapter over the 300-token window, f32 operands and
/// the 16-pixel patch grid.
pub const NAG_WORKSPACE: gen_core::NagWorkspace = gen_core::NagWorkspace {
    hidden_size: 2560,
    intermediate_size: 10_240,
    text_embedding_width: 2560,
    max_text_tokens: 300,
    max_edit_text_tokens: 300,
    activation_element_bytes: 4,
    image_patch_edge: SIZE_MULTIPLE,
};

/// The NAG capability of the Iris-3B text-to-image route, shared by both backends. Guidance
/// defaults to [`DEFAULT_CFG_SCALE`], so NAG needs it explicitly at [`NAG_CFG_OFF_GUIDANCE`]. The
/// depth and restoration routes take no text prompt and declare none.
pub const fn nag_capability() -> gen_core::NagCapability {
    gen_core::NagCapability::new(DEFAULT_CFG_SCALE, NAG_CFG_OFF_GUIDANCE)
        .with_workspace(NAG_WORKSPACE)
}

/// CFG gate: guidance applies at model-evaluation times strictly inside this interval.
pub const DEFAULT_CFG_INTERVAL: (f64, f64) = (0.0, 1.0);
/// Default output side (`--height` / `--width`).
pub const DEFAULT_SIZE: u32 = 1024;
/// Output sides are admitted on this pixel grid (the release's `model.patch_size`). A backbone
/// whose patch does not divide it is refused at load, so an admitted size always patchifies.
pub const SIZE_MULTIPLE: u32 = 16;

/// The three tasks of the release. Each is its own backbone checkpoint; only generation conditions
/// on text, so only generation names the text encoder as a resource (E4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IrisTask {
    /// Text-to-image: the repo-root backbone + Qwen3-VL-4B.
    Generation,
    /// Monocular depth (`depth/`): one forward pass with the shipped empty-prompt states.
    Depth,
    /// Restoration / upscaling (`upscaler/`): one forward pass with the shipped empty-prompt states.
    Restoration,
}

impl IrisTask {
    /// Sub-directory of the weights repo holding this task's `config.yaml` + `model.safetensors`.
    pub fn backbone_subdir(self) -> &'static str {
        match self {
            IrisTask::Generation => "",
            IrisTask::Depth => "depth",
            IrisTask::Restoration => "upscaler",
        }
    }

    /// Whether the task's resources include the Qwen3-VL text encoder.
    pub fn uses_text_encoder(self) -> bool {
        matches!(self, IrisTask::Generation)
    }

    pub fn name(self) -> &'static str {
        match self {
            IrisTask::Generation => "generation",
            IrisTask::Depth => "depth",
            IrisTask::Restoration => "restoration",
        }
    }
}

/// The resolved, existence-checked resources of the generation task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationResources {
    /// Directory with `config.yaml` + `model.safetensors`.
    pub backbone_dir: PathBuf,
    /// The `Qwen/Qwen3-VL-4B-Instruct` snapshot directory.
    pub text_encoder_dir: PathBuf,
}

/// Files the text-encoder resource must carry besides its safetensors.
pub const TEXT_ENCODER_REQUIRED_FILES: [&str; 3] =
    ["config.json", "tokenizer.json", "tokenizer_config.json"];

impl GenerationResources {
    /// Resolve and check the generation task's resources from a load spec: `spec.weights` is the
    /// backbone directory, `spec.components["text_encoder"]` the Qwen3-VL snapshot. Every missing
    /// piece is a load-time error naming the path and the resource it belongs to.
    pub fn from_spec(spec: &LoadSpec, model_id: &str) -> Result<Self> {
        gen_core::control::reject_unknown_components(spec, &[TEXT_ENCODER_COMPONENT], model_id)?;
        let backbone_dir = match &spec.weights {
            WeightsSource::Dir(dir) => dir.clone(),
            WeightsSource::File(file) => {
                return Err(Error::Msg(format!(
                    "{model_id}: the generation backbone resource must be a directory holding \
                     {BACKBONE_CONFIG_FILE} + {BACKBONE_WEIGHTS_FILE} (the {UPSTREAM_WEIGHTS_REPO} \
                     root), not the single file {}",
                    file.display()
                )))
            }
        };
        let text_encoder_dir = match spec.components.get(TEXT_ENCODER_COMPONENT) {
            Some(WeightsSource::Dir(dir)) => dir.clone(),
            Some(WeightsSource::File(file)) => {
                return Err(Error::Msg(format!(
                    "{model_id}: the '{TEXT_ENCODER_COMPONENT}' resource must be the \
                     {TEXT_ENCODER_REPO} snapshot directory, not the single file {}",
                    file.display()
                )))
            }
            None => {
                return Err(Error::Msg(format!(
                    "{model_id}: the generation task needs its text encoder — stage the \
                     {TEXT_ENCODER_REPO}@{TEXT_ENCODER_REVISION} snapshot directory as the \
                     '{TEXT_ENCODER_COMPONENT}' component"
                )))
            }
        };
        let resources = Self {
            backbone_dir,
            text_encoder_dir,
        };
        resources.check(model_id)?;
        Ok(resources)
    }

    /// Existence check of every file the generation task reads. Shard completeness is checked by
    /// the backend when it resolves the shard index.
    pub fn check(&self, model_id: &str) -> Result<()> {
        require_dir(&self.backbone_dir, model_id, "generation backbone")?;
        downstream::refuse_task_export(&self.backbone_dir, model_id)?;
        for name in [BACKBONE_CONFIG_FILE, BACKBONE_WEIGHTS_FILE] {
            require_file(
                &self.backbone_dir.join(name),
                model_id,
                "generation backbone",
            )?;
        }
        require_dir(&self.text_encoder_dir, model_id, "text encoder")?;
        for name in TEXT_ENCODER_REQUIRED_FILES {
            require_file(&self.text_encoder_dir.join(name), model_id, "text encoder")?;
        }
        let index = self.text_encoder_dir.join("model.safetensors.index.json");
        let single = self.text_encoder_dir.join("model.safetensors");
        if !index.is_file() && !single.is_file() {
            return Err(Error::Msg(format!(
                "{model_id}: the text encoder resource {} has neither \
                 model.safetensors.index.json nor model.safetensors — the {TEXT_ENCODER_REPO} \
                 snapshot is incomplete",
                self.text_encoder_dir.display()
            )));
        }
        Ok(())
    }
}

fn require_dir(dir: &Path, model_id: &str, resource: &str) -> Result<()> {
    if dir.is_dir() {
        Ok(())
    } else {
        Err(Error::Msg(format!(
            "{model_id}: the {resource} resource directory {} does not exist",
            dir.display()
        )))
    }
}

fn require_file(path: &Path, model_id: &str, resource: &str) -> Result<()> {
    if path.is_file() {
        Ok(())
    } else {
        Err(Error::Msg(format!(
            "{model_id}: the {resource} resource is incomplete — {} is missing",
            path.display()
        )))
    }
}

// ---------------------------------------------------------------------------------------------
// config.yaml
// ---------------------------------------------------------------------------------------------

/// `model.pixel` (`PixelStageConfig`).
#[derive(Clone, Debug, PartialEq)]
pub struct PixelStageConfig {
    pub enabled: bool,
    pub depth: usize,
    pub hidden_size: usize,
    pub attn_hidden_size: usize,
    pub num_heads: usize,
    pub mlp_ratio: f64,
    pub modulation: String,
    pub abs_pos_embed: bool,
}

/// `model` (`ModelConfig`) — every field that changes the inference graph.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub block: String,
    pub dual_depth: usize,
    pub final_block_text: String,
    pub hidden_size: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub num_kv_heads: Option<usize>,
    pub gated_attention: bool,
    pub sandwich_norm: bool,
    pub patch_size: usize,
    pub in_channels: usize,
    pub mlp_ratio: f64,
    pub qkv_bias: bool,
    pub qk_norm: bool,
    pub norm_eps: f64,
    pub modulation: String,
    pub timestep_max_period: f64,
    pub rope_theta: f64,
    pub rope_scale: f64,
    pub rope_aspect: String,
    pub rope_frame_pairs: usize,
    pub text_rope: bool,
    pub text_rope_theta: f64,
    pub text_abs_pos_embed: bool,
    pub text_dim: usize,
    pub text_len: usize,
    pub text_adapter: String,
    pub text_lap_num_layers: usize,
    pub text_lap_num_heads: usize,
    pub text_lap_mlp_ratio: f64,
    pub pixel: PixelStageConfig,
}

/// `text_encoder` (`TextEncoderConfig`) — the conditioning contract the backbone was trained on.
#[derive(Clone, Debug, PartialEq)]
pub struct TextEncoderConfig {
    pub name: String,
    pub pretrained: String,
    pub dim: usize,
    pub max_length: usize,
    pub dtype: String,
    /// 1-based post-block hidden-state indices, sorted and unique.
    pub hidden_layers: Vec<usize>,
    pub on_caption_overflow: String,
}

/// `flow` (`FlowConfig`) — the inference-relevant part.
#[derive(Clone, Debug, PartialEq)]
pub struct FlowConfig {
    pub num_train_timesteps: usize,
    pub shift: f64,
    pub prediction: String,
    pub shift_law: String,
}

/// The parsed `config.yaml` of one task backbone (`model` / `text_encoder` / `flow` sections).
#[derive(Clone, Debug, PartialEq)]
pub struct IrisConfig {
    pub model: ModelConfig,
    pub text_encoder: TextEncoderConfig,
    pub flow: FlowConfig,
}

impl IrisConfig {
    /// Read `dir/config.yaml`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join(BACKBONE_CONFIG_FILE);
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::Msg(format!("iris: read {}: {e}", path.display())))?;
        gen_core::__model_input_result!(
            Self::parse(&text).map_err(|e| Error::Msg(format!("iris: {}: {e}", path.display()))),
            "gen-core::iris::IrisConfig::from_dir",
            Configuration,
            &[&path]
        )
    }

    /// Parse the YAML text. Keys absent from the file take upstream's structured defaults (the
    /// release `ModelConfig()` / `TextEncoderConfig()` / `FlowConfig()`), exactly as
    /// `iris3b.config.inference_config` merges a checkpoint's sections over the schema.
    pub fn parse(text: &str) -> Result<Self> {
        let root = yaml::parse(text)?;
        let model = root.get("model");
        let pixel = model.and_then(|m| m.get("pixel"));
        let te = root.get("text_encoder");
        let flow = root.get("flow");
        let m = Section(model);
        let p = Section(pixel);
        let t = Section(te);
        let f = Section(flow);
        let num_kv_heads = match model.and_then(|m| m.get("num_kv_heads")) {
            None => Some(5),
            Some(v) if v.is_null() => None,
            Some(v) => Some(v.as_usize("model.num_kv_heads")?),
        };
        Ok(Self {
            model: ModelConfig {
                block: m.string("block", "single_stream")?,
                dual_depth: m.usize("dual_depth", 8)?,
                final_block_text: m.string("final_block_text", "keep")?,
                hidden_size: m.usize("hidden_size", 2560)?,
                depth: m.usize("depth", 24)?,
                num_heads: m.usize("num_heads", 20)?,
                num_kv_heads,
                gated_attention: m.bool("gated_attention", true)?,
                sandwich_norm: m.bool("sandwich_norm", true)?,
                patch_size: m.usize("patch_size", 16)?,
                in_channels: m.usize("in_channels", 3)?,
                mlp_ratio: m.f64("mlp_ratio", 4.0)?,
                qkv_bias: m.bool("qkv_bias", false)?,
                qk_norm: m.bool("qk_norm", true)?,
                norm_eps: m.f64("norm_eps", 1e-6)?,
                modulation: m.string("modulation", "shared_bias")?,
                timestep_max_period: m.f64("timestep_max_period", 10.0)?,
                rope_theta: m.f64("rope_theta", 10_000.0)?,
                rope_scale: m.f64("rope_scale", 16.0)?,
                rope_aspect: m.string("rope_aspect", "isotropic")?,
                rope_frame_pairs: m.usize("rope_frame_pairs", 0)?,
                text_rope: m.bool("text_rope", true)?,
                text_rope_theta: m.f64("text_rope_theta", 10_000.0)?,
                text_abs_pos_embed: m.bool("text_abs_pos_embed", true)?,
                text_dim: m.usize("text_dim", 2560)?,
                text_len: m.usize("text_len", 300)?,
                text_adapter: m.string("text_adapter", "lap_blocks2")?,
                text_lap_num_layers: m.usize("text_lap_num_layers", 12)?,
                text_lap_num_heads: m.usize("text_lap_num_heads", 32)?,
                text_lap_mlp_ratio: m.f64("text_lap_mlp_ratio", 1.3)?,
                pixel: PixelStageConfig {
                    enabled: p.bool("enabled", true)?,
                    depth: p.usize("depth", 4)?,
                    hidden_size: p.usize("hidden_size", 16)?,
                    attn_hidden_size: p.usize("attn_hidden_size", 1280)?,
                    num_heads: p.usize("num_heads", 10)?,
                    mlp_ratio: p.f64("mlp_ratio", 4.0)?,
                    modulation: p.string("modulation", "post")?,
                    abs_pos_embed: p.bool("abs_pos_embed", true)?,
                },
            },
            text_encoder: TextEncoderConfig {
                name: t.string("name", "qwen3_vl")?,
                pretrained: t.string("pretrained", TEXT_ENCODER_REPO)?,
                dim: t.usize("dim", 2560)?,
                max_length: t.usize("max_length", 300)?,
                dtype: t.string("dtype", "bfloat16")?,
                hidden_layers: match te.and_then(|v| v.get("hidden_layers")) {
                    None => vec![2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35],
                    Some(v) => v.as_usize_list("text_encoder.hidden_layers")?,
                },
                on_caption_overflow: t.string("on_caption_overflow", "warn")?,
            },
            flow: FlowConfig {
                num_train_timesteps: f.usize("num_train_timesteps", 1000)?,
                shift: f.f64("shift", 4.0)?,
                prediction: f.string("prediction", "v")?,
                shift_law: f.string("shift_law", "none")?,
            },
        })
    }

    /// Refuse any config the native graph does not implement, naming the key — never a silent
    /// mis-render. The supported set is exactly the released architecture's switches; every width
    /// and depth is read from the file.
    pub fn validate_supported(&self) -> Result<()> {
        let m = &self.model;
        let checks: [(&str, bool, String); 27] = [
            ("model.block", m.block == "single_stream", m.block.clone()),
            (
                // `dual_depth: 0` renames the shared modulation core (`adaln_shared`); the native
                // graph implements the hybrid dual → single-stream trunk only.
                "model.dual_depth",
                1 <= m.dual_depth && m.dual_depth <= m.depth,
                m.dual_depth.to_string(),
            ),
            (
                "model.patch_size",
                m.patch_size > 0 && (SIZE_MULTIPLE as usize).is_multiple_of(m.patch_size),
                m.patch_size.to_string(),
            ),
            (
                "model.final_block_text",
                matches!(m.final_block_text.as_str(), "keep" | "drop"),
                m.final_block_text.clone(),
            ),
            (
                "model.modulation",
                m.modulation == "shared_bias",
                m.modulation.clone(),
            ),
            (
                "model.gated_attention",
                m.gated_attention,
                m.gated_attention.to_string(),
            ),
            (
                "model.sandwich_norm",
                m.sandwich_norm,
                m.sandwich_norm.to_string(),
            ),
            ("model.qkv_bias", !m.qkv_bias, m.qkv_bias.to_string()),
            ("model.qk_norm", m.qk_norm, m.qk_norm.to_string()),
            (
                // `square` is stage 1's law (sc-25689 implements both).
                "model.rope_aspect",
                matches!(m.rope_aspect.as_str(), "isotropic" | "square"),
                m.rope_aspect.clone(),
            ),
            (
                "model.rope_frame_pairs",
                m.rope_frame_pairs == 0,
                m.rope_frame_pairs.to_string(),
            ),
            ("model.text_rope", m.text_rope, m.text_rope.to_string()),
            (
                "model.text_abs_pos_embed",
                m.text_abs_pos_embed,
                m.text_abs_pos_embed.to_string(),
            ),
            (
                "model.text_adapter",
                m.text_adapter == "lap_blocks2",
                m.text_adapter.clone(),
            ),
            (
                "model.pixel.enabled",
                m.pixel.enabled,
                m.pixel.enabled.to_string(),
            ),
            (
                "model.pixel.modulation",
                m.pixel.modulation == "post",
                m.pixel.modulation.clone(),
            ),
            (
                "model.pixel.abs_pos_embed",
                m.pixel.abs_pos_embed,
                m.pixel.abs_pos_embed.to_string(),
            ),
            (
                // `v` (velocity) and `x` (clean image) are both implemented by the solver.
                "flow.prediction",
                Prediction::from_name(&self.flow.prediction).is_some(),
                self.flow.prediction.clone(),
            ),
            (
                // A training-only key: `scripts/sample.py` samples with `flow.shift` verbatim whatever
                // the law (the resolved stage shift lives only in the trainer). The value must still
                // be one upstream knows (`resolution_shift` raises on anything else).
                "flow.shift_law",
                matches!(self.flow.shift_law.as_str(), "none" | "sd3" | "flux"),
                self.flow.shift_law.clone(),
            ),
            (
                "flow.shift",
                self.flow.shift.is_finite() && self.flow.shift > 0.0,
                self.flow.shift.to_string(),
            ),
            (
                "flow.num_train_timesteps",
                self.flow.num_train_timesteps > 0,
                self.flow.num_train_timesteps.to_string(),
            ),
            (
                "text_encoder.name",
                self.text_encoder.name == "qwen3_vl",
                self.text_encoder.name.clone(),
            ),
            (
                // The Qwen3-VL tower always computes in bf16 (the release's dtype).
                "text_encoder.dtype",
                self.text_encoder.dtype == "bfloat16",
                self.text_encoder.dtype.clone(),
            ),
            (
                // The DiT reads exactly the window the encoder produces.
                "text_encoder.max_length",
                self.text_encoder.max_length == m.text_len,
                self.text_encoder.max_length.to_string(),
            ),
            (
                // Upstream's constructor accepts exactly warn | error | silent.
                "text_encoder.on_caption_overflow",
                CaptionOverflowPolicy::from_name(&self.text_encoder.on_caption_overflow).is_some(),
                self.text_encoder.on_caption_overflow.clone(),
            ),
            (
                "model.text_lap_num_layers",
                m.text_lap_num_layers == self.text_encoder.hidden_layers.len(),
                m.text_lap_num_layers.to_string(),
            ),
            (
                "model.text_dim",
                m.text_dim == self.text_encoder.dim,
                m.text_dim.to_string(),
            ),
        ];
        for (key, ok, value) in checks {
            if !ok {
                return Err(Error::Unsupported(format!(
                    "iris: {key} = {value} is not implemented by the native port (the released \
                     Iris-3B architecture is the supported set)"
                )));
            }
        }
        let layers = &self.text_encoder.hidden_layers;
        if layers.is_empty() || layers.windows(2).any(|w| w[0] >= w[1]) || layers[0] < 1 {
            return Err(Error::Msg(format!(
                "iris: text_encoder.hidden_layers must be sorted, unique and 1-based, got {layers:?}"
            )));
        }
        let heads_ok = m.hidden_size.is_multiple_of(m.num_heads)
            && m.num_kv_heads
                .is_none_or(|kv| kv > 0 && m.num_heads.is_multiple_of(kv))
            && m.pixel.attn_hidden_size.is_multiple_of(m.pixel.num_heads)
            && m.text_dim.is_multiple_of(m.text_lap_num_heads);
        if !heads_ok {
            return Err(Error::Msg(
                "iris: head counts do not divide the configured widths".into(),
            ));
        }
        Ok(())
    }

    /// `model.text_len` is the window the DiT reads; the encoder must produce at least that many.
    pub fn conditioning_window(&self) -> usize {
        self.text_encoder.max_length.min(self.model.text_len)
    }

    /// The checkpoint's prediction target (`flow.prediction`), validated.
    pub fn prediction(&self) -> Result<Prediction> {
        Prediction::from_name(&self.flow.prediction).ok_or_else(|| {
            Error::Unsupported(format!(
                "iris: flow.prediction = {} is not v or x",
                self.flow.prediction
            ))
        })
    }

    /// The checkpoint's configured caption-overflow policy (`text_encoder.on_caption_overflow`).
    pub fn caption_overflow(&self) -> Result<CaptionOverflowPolicy> {
        CaptionOverflowPolicy::from_name(&self.text_encoder.on_caption_overflow).ok_or_else(|| {
            Error::Unsupported(format!(
                "iris: text_encoder.on_caption_overflow = {} is not warn, error or silent",
                self.text_encoder.on_caption_overflow
            ))
        })
    }
}

/// What the network's raw output is (`flow.prediction`, a checkpoint property): the velocity
/// (`x0 = x − t·out`) or the clean image itself (`x0 = out`). Upstream's `FlowDPMSolver._pred_x0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prediction {
    /// `prediction: v` (the release).
    Velocity,
    /// `prediction: x`.
    Clean,
}

impl Prediction {
    /// Parse upstream's spelling (`v` / `x`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "v" => Some(Self::Velocity),
            "x" => Some(Self::Clean),
            _ => None,
        }
    }
}

struct Section<'a>(Option<&'a yaml::Value>);

impl Section<'_> {
    fn raw(&self, key: &str) -> Option<&yaml::Value> {
        self.0.and_then(|v| v.get(key))
    }
    fn string(&self, key: &str, default: &str) -> Result<String> {
        Ok(self
            .raw(key)
            .map(|v| v.as_str(key).map(str::to_owned))
            .transpose()?
            .unwrap_or_else(|| default.to_owned()))
    }
    fn usize(&self, key: &str, default: usize) -> Result<usize> {
        self.raw(key)
            .map(|v| v.as_usize(key))
            .transpose()
            .map(|v| v.unwrap_or(default))
    }
    fn f64(&self, key: &str, default: f64) -> Result<f64> {
        self.raw(key)
            .map(|v| v.as_f64(key))
            .transpose()
            .map(|v| v.unwrap_or(default))
    }
    fn bool(&self, key: &str, default: bool) -> Result<bool> {
        self.raw(key)
            .map(|v| v.as_bool(key))
            .transpose()
            .map(|v| v.unwrap_or(default))
    }
}

/// A strict reader for the YAML subset OmegaConf writes for these configs: block mappings by
/// indentation, `key: scalar`, `- scalar` sequences and one-line flow sequences of scalars
/// (`[a, b]`, `[]` — the upstream stage configs use them). Anything else (flow mappings, nested flow
/// collections, anchors, multi-line scalars) is an error rather than a guess.
/// Element sizes of the custom-YAML parser's allocation-bearing containers, measured on the
/// ACTUAL private types by `size_of` (no field mirror): one `Line` per parsed line, one
/// `(String, Value)` per map entry, one `Value` per list item. Requested element layouts for
/// source-derived host bounds; not malloc/process charge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YamlParserLayouts {
    pub line: usize,
    pub map_entry: usize,
    pub value: usize,
}

/// The [`YamlParserLayouts`] of this build's parser types.
pub fn yaml_parser_layouts() -> YamlParserLayouts {
    yaml::layouts()
}

mod yaml {
    use gen_core::{Error, Result};

    pub(super) fn layouts() -> super::YamlParserLayouts {
        super::YamlParserLayouts {
            line: std::mem::size_of::<Line<'static>>(),
            map_entry: std::mem::size_of::<(String, Value)>(),
            value: std::mem::size_of::<Value>(),
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub enum Value {
        Map(Vec<(String, Value)>),
        List(Vec<Value>),
        Scalar(String),
    }

    impl Value {
        pub fn get(&self, key: &str) -> Option<&Value> {
            match self {
                Value::Map(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }
        pub fn is_null(&self) -> bool {
            matches!(self, Value::Scalar(s) if matches!(s.as_str(), "null" | "~" | "None"))
        }
        fn scalar(&self, key: &str) -> Result<&str> {
            match self {
                Value::Scalar(s) => Ok(s),
                _ => Err(Error::Msg(format!("{key}: expected a scalar"))),
            }
        }
        pub fn as_str(&self, key: &str) -> Result<&str> {
            self.scalar(key)
        }
        pub fn as_usize(&self, key: &str) -> Result<usize> {
            let s = self.scalar(key)?;
            s.parse().map_err(|_| {
                Error::Msg(format!("{key}: expected a non-negative integer, got {s:?}"))
            })
        }
        pub fn as_f64(&self, key: &str) -> Result<f64> {
            let s = self.scalar(key)?;
            s.parse()
                .map_err(|_| Error::Msg(format!("{key}: expected a number, got {s:?}")))
        }
        pub fn as_bool(&self, key: &str) -> Result<bool> {
            match self.scalar(key)? {
                "true" | "True" => Ok(true),
                "false" | "False" => Ok(false),
                s => Err(Error::Msg(format!("{key}: expected true/false, got {s:?}"))),
            }
        }
        pub fn as_usize_list(&self, key: &str) -> Result<Vec<usize>> {
            match self {
                Value::List(items) => items.iter().map(|v| v.as_usize(key)).collect(),
                _ => Err(Error::Msg(format!("{key}: expected a list"))),
            }
        }
    }

    struct Line<'a> {
        indent: usize,
        text: &'a str,
        number: usize,
    }

    pub fn parse(text: &str) -> Result<Value> {
        let lines: Vec<Line> = text
            .lines()
            .enumerate()
            .filter_map(|(i, raw)| {
                let body = strip_comment(raw).trim_end();
                let trimmed = body.trim_start();
                (!trimmed.is_empty() && trimmed != "---").then(|| Line {
                    indent: body.len() - trimmed.len(),
                    text: trimmed,
                    number: i + 1,
                })
            })
            .collect();
        let mut pos = 0;
        let value = parse_map(&lines, &mut pos, 0)?;
        if pos != lines.len() {
            return Err(Error::Msg(format!(
                "yaml line {}: unexpected indentation",
                lines[pos].number
            )));
        }
        Ok(value)
    }

    fn strip_comment(line: &str) -> &str {
        let mut quote = None;
        for (i, c) in line.char_indices() {
            match (quote, c) {
                (None, '\'' | '"') => quote = Some(c),
                (Some(q), c) if c == q => quote = None,
                (None, '#') if i == 0 || line[..i].ends_with(' ') => return &line[..i],
                _ => {}
            }
        }
        line
    }

    fn unquote(s: &str) -> Result<String> {
        let s = s.trim();
        if s.starts_with('{') || s.starts_with('[') || s.starts_with('&') || s.starts_with('*') {
            return Err(Error::Msg(format!("unsupported yaml value {s:?}")));
        }
        for q in ['\'', '"'] {
            if s.len() >= 2 && s.starts_with(q) && s.ends_with(q) {
                return Ok(s[1..s.len() - 1].to_owned());
            }
        }
        Ok(s.to_owned())
    }

    fn parse_map(lines: &[Line], pos: &mut usize, indent: usize) -> Result<Value> {
        let mut entries = Vec::new();
        while *pos < lines.len() {
            let line = &lines[*pos];
            if line.indent < indent {
                break;
            }
            if line.indent > indent || line.text.starts_with("- ") || line.text == "-" {
                return Err(Error::Msg(format!(
                    "yaml line {}: expected a `key:` at indent {indent}",
                    line.number
                )));
            }
            let (key, rest) = line.text.split_once(':').ok_or_else(|| {
                Error::Msg(format!("yaml line {}: expected `key: value`", line.number))
            })?;
            let key = unquote(key)?;
            if entries.iter().any(|(k, _)| k == &key) {
                return Err(Error::Msg(format!(
                    "yaml line {}: duplicate key {key:?}",
                    line.number
                )));
            }
            *pos += 1;
            let rest = rest.trim();
            let value = if rest.starts_with('[') {
                parse_flow_list(rest, line.number)?
            } else if !rest.is_empty() {
                Value::Scalar(unquote(rest)?)
            } else if *pos < lines.len()
                && lines[*pos].indent >= indent
                && (lines[*pos].text.starts_with("- ") || lines[*pos].text == "-")
            {
                parse_list(lines, pos, lines[*pos].indent)?
            } else if *pos < lines.len() && lines[*pos].indent > indent {
                parse_map(lines, pos, lines[*pos].indent)?
            } else {
                Value::Scalar("null".into())
            };
            entries.push((key, value));
        }
        Ok(Value::Map(entries))
    }

    /// A one-line flow sequence of scalars: `[a, 'b, c', 3]` (commas inside quotes kept).
    pub fn parse_flow_list(text: &str, number: usize) -> Result<Value> {
        let inner = text
            .strip_prefix('[')
            .and_then(|t| t.strip_suffix(']'))
            .ok_or_else(|| Error::Msg(format!("yaml line {number}: unterminated flow list")))?;
        let mut items: Vec<String> = Vec::new();
        let mut cur = String::new();
        let mut quote = None;
        for c in inner.chars() {
            match (quote, c) {
                (None, '\'' | '"') => {
                    quote = Some(c);
                    cur.push(c);
                }
                (Some(q), c) if c == q => {
                    quote = None;
                    cur.push(c);
                }
                (None, ',') => items.push(std::mem::take(&mut cur)),
                (None, '[' | ']' | '{' | '}') => {
                    return Err(Error::Msg(format!(
                        "yaml line {number}: nested flow collections are not supported"
                    )))
                }
                _ => cur.push(c),
            }
        }
        if !cur.trim().is_empty() || !items.is_empty() {
            items.push(cur);
        }
        if items.iter().any(|i| i.trim().is_empty()) {
            return Err(Error::Msg(format!(
                "yaml line {number}: empty flow list item"
            )));
        }
        Ok(Value::List(
            items
                .iter()
                .map(|i| unquote(i).map(Value::Scalar))
                .collect::<Result<Vec<_>>>()?,
        ))
    }

    fn parse_list(lines: &[Line], pos: &mut usize, indent: usize) -> Result<Value> {
        let mut items = Vec::new();
        while *pos < lines.len() && lines[*pos].indent == indent {
            let line = &lines[*pos];
            let Some(item) = line.text.strip_prefix('-') else {
                break;
            };
            let item = item.trim();
            if item.is_empty() || item.contains(": ") {
                return Err(Error::Msg(format!(
                    "yaml line {}: only scalar list items are supported",
                    line.number
                )));
            }
            items.push(Value::Scalar(unquote(item)?));
            *pos += 1;
        }
        Ok(Value::List(items))
    }
}

// ---------------------------------------------------------------------------------------------
// Qwen3-VL conditioning window
// ---------------------------------------------------------------------------------------------

/// `iris3b/text/qwen3_vl.py` `_PROMPT_PREFIX`, verbatim.
pub const PROMPT_PREFIX: &str = "<|im_start|>system\nDescribe the image by detailing the color, \
    shape, size, texture, quantity, text, spatial relationships of the objects and \
    background:<|im_end|>\n<|im_start|>user\n";
/// `iris3b/text/qwen3_vl.py` `_PROMPT_SUFFIX`, verbatim.
pub const PROMPT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";

/// One prompt's assembled encoder input, as upstream's `Qwen3VLTextEncoder._run` builds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextWindow {
    /// The **real** tokens: prefix ‖ caption (truncated to the budget) ‖ suffix. Upstream right-pads
    /// this to `prefix + max_length` with the pad id; the tower is causal and the pads are trailing,
    /// so the real rows are identical with or without the pads and the backend runs only these.
    pub input_ids: Vec<i32>,
    /// Leading template tokens dropped from the hidden states (`start = len(prefix)`).
    pub prefix_len: usize,
    /// `[max_length]` 0/1 mask of the conditioning window (`attention_mask[:, start:stop]`).
    pub mask: Vec<i32>,
    /// Caption tokens dropped by the budget (upstream's overflow accounting).
    pub truncated_tokens: usize,
}

impl TextWindow {
    /// Real tokens inside the window (`caption + suffix`).
    pub fn window_tokens(&self) -> usize {
        self.input_ids.len() - self.prefix_len
    }
}

/// Assemble the window: the caption is cut to `max_length - len(suffix)` tokens **before** the
/// suffix is appended, so the assistant-turn marker can never be the part that is cut.
pub fn assemble_window(
    prefix_ids: &[i32],
    caption_ids: &[i32],
    suffix_ids: &[i32],
    max_length: usize,
) -> Result<TextWindow> {
    if prefix_ids.is_empty() || suffix_ids.is_empty() {
        return Err(Error::Msg(
            "iris: the Qwen3-VL prompt template produced an empty token prefix or suffix".into(),
        ));
    }
    if max_length <= suffix_ids.len() {
        return Err(Error::Msg(format!(
            "iris: text_encoder.max_length={max_length} leaves no room for a caption: the \
             assistant-turn suffix alone is {} tokens",
            suffix_ids.len()
        )));
    }
    let budget = max_length - suffix_ids.len();
    let n = caption_ids.len().min(budget);
    let mut input_ids = Vec::with_capacity(prefix_ids.len() + n + suffix_ids.len());
    input_ids.extend_from_slice(prefix_ids);
    input_ids.extend_from_slice(&caption_ids[..n]);
    input_ids.extend_from_slice(suffix_ids);
    let mut mask = vec![0i32; max_length];
    mask[..n + suffix_ids.len()].fill(1);
    Ok(TextWindow {
        input_ids,
        prefix_len: prefix_ids.len(),
        mask,
        truncated_tokens: caption_ids.len() - n,
    })
}

/// Apply the caption-overflow policy to one assembled window (upstream
/// `Qwen3VLTextEncoder._tokenize_captions`): `Error` refuses an overflowing caption, `Warn` returns
/// the warning for the caller to log/report, `Silent` truncates without a word. A caption that fit
/// its budget is `Ok(None)` under every policy.
pub fn apply_caption_overflow_policy(
    window: &TextWindow,
    max_length: usize,
    suffix_len: usize,
    policy: CaptionOverflowPolicy,
) -> Result<Option<String>> {
    if window.truncated_tokens == 0 {
        return Ok(None);
    }
    match policy {
        CaptionOverflowPolicy::Warn => Ok(caption_overflow_warning(window, max_length, suffix_len)),
        CaptionOverflowPolicy::Silent => Ok(None),
        CaptionOverflowPolicy::Error => {
            let budget = max_length.saturating_sub(suffix_len);
            Err(Error::Msg(format!(
                "iris: caption tokenizes to {} tokens but only {budget} fit \
                 (text_encoder.max_length={max_length} minus {suffix_len} chat-template tokens); \
                 shorten the caption, or use caption_overflow = warn to truncate it",
                budget + window.truncated_tokens
            )))
        }
    }
}

/// The `on_caption_overflow: warn` message for one window (upstream logs every truncation under
/// the release policy), or `None` when the caption fit its budget.
pub fn caption_overflow_warning(
    window: &TextWindow,
    max_length: usize,
    suffix_len: usize,
) -> Option<String> {
    (window.truncated_tokens > 0).then(|| {
        let budget = max_length.saturating_sub(suffix_len);
        format!(
            "iris: caption overflow — {} caption tokens dropped (caption {} tokens, budget {budget}; \
             text_encoder.on_caption_overflow = warn)",
            window.truncated_tokens,
            budget + window.truncated_tokens
        )
    })
}

// ---------------------------------------------------------------------------------------------
// FlowDPM-Solver++
// ---------------------------------------------------------------------------------------------

/// `sigma' = shift·sigma / (1 + (shift − 1)·sigma)`.
pub fn shift_sigma(sigma: f64, shift: f64) -> f64 {
    shift * sigma / (1.0 + (shift - 1.0) * sigma)
}

/// `FlowDPMSolver.time_grid`: `1 − linspace(1, 0.001, steps + 1)`, shifted, descending, ending at
/// exactly 0. Computed in f64 like upstream (`torch.linspace(..., dtype=float64)`).
pub fn time_grid(steps: usize, shift: f64) -> Vec<f64> {
    (0..=steps)
        .map(|index| time_grid_at(steps, shift, index))
        .collect()
}

/// The same producer expression as `time_grid`, indexed AFTER its descending reversal. Keep the
/// symmetric torch-linspace arithmetic order unchanged; metadata need not allocate the whole grid.
fn time_grid_at(steps: usize, shift: f64, index: usize) -> f64 {
    let n = steps + 1;
    let i = steps - index;
    let (start, end) = (1.0f64, 0.001f64);
    let lin = if n == 1 {
        start
    } else {
        let step = (end - start) / (n - 1) as f64;
        if i < n / 2 {
            start + step * i as f64
        } else {
            end - step * (n - 1 - i) as f64
        }
    };
    shift_sigma(1.0 - lin, shift)
}

fn lambda(t: f64) -> f64 {
    if t <= 0.0 {
        f64::INFINITY
    } else {
        ((1.0 - t) / t).ln()
    }
}

/// One solver step's update, with every scalar already in the f32 the tensors are multiplied by.
///
/// * `First`: `x ← cx·x − c0·x0`
/// * `Second`: `x ← cx·x − c0·x0 − c1·d`, `d = (x0 − x0_prev) / r0`
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DpmUpdate {
    First { cx: f32, c0: f32 },
    Second { cx: f32, c0: f32, c1: f32, r0: f32 },
}

/// One step of the plan: evaluate the model at `s`, then apply `update` to reach `t`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DpmStep {
    pub s: f64,
    pub t: f64,
    pub update: DpmUpdate,
}

impl DpmStep {
    /// Model time fed to the network (`t_model = s · num_timesteps`, f32).
    pub fn model_time(&self, num_timesteps: usize) -> f32 {
        (self.s * num_timesteps as f64) as f32
    }
    /// The `x0 = x − s·v` coefficient.
    pub fn s_f32(&self) -> f32 {
        self.s as f32
    }
}

/// The full multistep schedule of `FlowDPMSolver.sample(steps, order, shift)`: order ramps up over
/// the first steps and back down at the end (`lower_order_final`), so the terminal update is the
/// exact `x ← x0` projection. NFE == steps.
pub fn dpm_solver_plan(steps: usize, order: usize, shift: f64) -> Result<Vec<DpmStep>> {
    Ok(DpmSolverPlan::new(steps, order, shift)?.iter().collect())
}

/// Bounded canonical plan metadata. Runtime collection and pre-admission indexed access use the
/// SAME producer math; legal large step counts never require a pre-admission grid/plan allocation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DpmSolverPlan {
    steps: usize,
    order: usize,
    shift: f64,
}

impl DpmSolverPlan {
    pub fn new(steps: usize, order: usize, shift: f64) -> Result<Self> {
        if steps == 0 {
            return Err(Error::Msg("iris: steps must be >= 1".into()));
        }
        steps
            .checked_add(1)
            .ok_or_else(|| Error::Msg("iris: schedule length overflow".into()))?;
        if !(1..=2).contains(&order) {
            return Err(Error::Unsupported(format!(
                "iris: DPM-Solver++ order {order} is not a distinct upstream solver (1 and 2 are)"
            )));
        }
        if !shift.is_finite() || shift <= 0.0 {
            return Err(Error::Msg("iris: shift must be finite and positive".into()));
        }
        Ok(Self {
            steps,
            order,
            shift,
        })
    }

    pub fn len(&self) -> usize {
        self.steps
    }
    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn step(&self, index: usize) -> Option<DpmStep> {
        if index >= self.steps {
            return None;
        }
        let i = index + 1;
        let (s, t) = (
            time_grid_at(self.steps, self.shift, i - 1),
            time_grid_at(self.steps, self.shift, i),
        );
        let step_order = i.min(self.order).min(self.steps + 1 - i);
        let update = if step_order == 1 {
            let h = lambda(t) - lambda(s);
            let phi1 = (-h).exp_m1();
            DpmUpdate::First {
                cx: (t / s) as f32,
                c0: ((1.0 - t) * phi1) as f32,
            }
        } else {
            let s1 = time_grid_at(self.steps, self.shift, i - 2);
            let (lam_t, lam_0, lam_1) = (lambda(t), lambda(s), lambda(s1));
            let (h, h0) = (lam_t - lam_0, lam_0 - lam_1);
            let r0 = h0 / h;
            let phi1 = (-h).exp_m1();
            DpmUpdate::Second {
                cx: (t / s) as f32,
                c0: ((1.0 - t) * phi1) as f32,
                c1: (0.5 * (1.0 - t) * phi1) as f32,
                r0: r0 as f32,
            }
        };
        Some(DpmStep { s, t, update })
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = DpmStep> + '_ {
        (0..self.steps).map(|index| {
            self.step(index)
                .expect("index is inside the canonical plan")
        })
    }

    /// Guided evaluations form one contiguous range on the actual descending sigma grid. Strict
    /// boundaries and flat floating-point plateaus are handled by monotone index searches.
    pub fn cfg_span(&self, scale: f32, interval: (f64, f64)) -> Option<std::ops::Range<usize>> {
        if scale == 1.0 {
            return None;
        }
        let lower_bound = |threshold: f64, inclusive: bool| {
            let (mut lo, mut hi) = (0, self.steps);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let s = time_grid_at(self.steps, self.shift, mid);
                if if inclusive {
                    s <= threshold
                } else {
                    s < threshold
                } {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            lo
        };
        let start = lower_bound(interval.1, false);
        let end = lower_bound(interval.0, true);
        (start < end).then_some(start..end)
    }

    /// Complete epoch mechanism envelope: first/later history, interior update, terminal update,
    /// and both sides of the CFG transitions. Size is bounded independently of `steps`.
    pub fn epoch_indices(&self, scale: f32, interval: (f64, f64)) -> Vec<usize> {
        let mut indices = vec![0, self.steps - 1];
        if self.steps > 1 {
            indices.extend([1, self.steps - 2]);
        }
        if let Some(span) = self.cfg_span(scale, interval) {
            indices.extend([span.start, span.end - 1]);
            if span.start > 0 {
                indices.push(span.start - 1);
            }
            if span.end < self.steps {
                indices.push(span.end);
            }
        }
        indices.sort_unstable();
        indices.dedup();
        indices
    }

    /// Actual runtime-owned host payload: collected DpmStep plan and the N+1 f32 preview schedule.
    pub fn host_bytes(&self) -> Result<u64> {
        let steps =
            u64::try_from(self.steps).map_err(|_| Error::Msg("iris: steps overflow u64".into()))?;
        steps
            .checked_mul(std::mem::size_of::<DpmStep>() as u64)
            .and_then(|plan| {
                steps
                    .checked_add(1)?
                    .checked_mul(std::mem::size_of::<f32>() as u64)?
                    .checked_add(plan)
            })
            .ok_or_else(|| Error::Msg("iris: solver host payload overflow".into()))
    }
}

/// Whether CFG runs at model time `s` (`lo < s < hi`, upstream's strict gate).
pub fn cfg_active(cfg_scale: f32, s: f64, interval: (f64, f64)) -> bool {
    cfg_scale != 1.0 && interval.0 < s && s < interval.1
}

// ---------------------------------------------------------------------------------------------
// Generation control surface
// ---------------------------------------------------------------------------------------------

/// The resolved generation controls of one request (release defaults filled in) — every upstream
/// `generate(...)` argument, mapped from the request:
///
/// | upstream | request field | default |
/// | --- | --- | --- |
/// | `prompts` | `prompt` or `prompt_batch` | — |
/// | `height` / `width` | `height` / `width` | — |
/// | `steps` | `steps` | 100 |
/// | `order` | `sampler` (`dpmpp_2m` = 2, `euler` = 1) | 2 |
/// | `cfg_scale` | `guidance` | 3.0 |
/// | `cfg_interval` | `cfg_interval` | (0, 1) |
/// | `shift` | `scheduler_shift` | the checkpoint's `flow.shift` |
/// | `negative_prompt` | `negative_prompt` | `""` |
/// | `generator` seed | `seed` | the caller's default seed |
/// | `prediction`, `num_train_timesteps` | — (checkpoint `flow.*`) | — |
/// | `text_encoder.on_caption_overflow` | `caption_overflow` | the checkpoint's policy |
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationParams {
    /// The prompts rendered together as one batch (`[prompt]` for an ordinary request).
    pub prompts: Vec<String>,
    pub steps: usize,
    /// DPM-Solver++ order (1 or 2).
    pub order: usize,
    pub cfg_scale: f32,
    /// CFG runs at model times strictly inside this interval.
    pub cfg_interval: (f64, f64),
    /// The flow shift the time grid is remapped by.
    pub shift: f64,
    /// The CFG unconditional prompt — `""` (the training dropout null) unless a negative prompt is
    /// given. Encoded with the same template as the positive prompt.
    pub negative_prompt: String,
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    /// The checkpoint's prediction target.
    pub prediction: Prediction,
    /// The caption-overflow policy in force for this request.
    pub caption_overflow: CaptionOverflowPolicy,
    /// Active NAG (SW-7519): its negative caption is encoded with the prompt's template and guides
    /// the trunk attention of every step. `None` when NAG is absent or a bypass (`phi`/`alpha` 0).
    pub nag: Option<gen_core::NagConfig>,
}

impl GenerationParams {
    /// Resolve the request's controls against the checkpoint `config`. `default_seed` supplies the
    /// seed when none is given. Every value the native solver cannot honour is a typed error naming
    /// the field — never clamped, never ignored.
    pub fn resolve(
        req: &GenerationRequest,
        default_seed: u64,
        config: &IrisConfig,
    ) -> Result<Self> {
        let order = match req.sampler.as_deref() {
            None => DEFAULT_SOLVER_ORDER,
            Some(SOLVER_ORDER_2_SAMPLER) => 2,
            Some(SOLVER_ORDER_1_SAMPLER) => 1,
            Some(other) => {
                return Err(Error::Unsupported(format!(
                "iris: sampler {other:?} is not an Iris-3B solver (use {SOLVER_ORDER_2_SAMPLER} \
                     for DPM-Solver++ order 2 or {SOLVER_ORDER_1_SAMPLER} for order 1)"
            )))
            }
        };
        let shift = match req.scheduler_shift {
            None => config.flow.shift,
            Some(v) if v.is_finite() && v > 0.0 => v as f64,
            Some(v) => {
                return Err(Error::Msg(format!(
                    "iris: scheduler_shift {v} must be a finite value > 0 (the flow shift \
                     `s·σ/(1 + (s − 1)·σ)`)"
                )))
            }
        };
        let cfg_interval = match req.cfg_interval {
            None => DEFAULT_CFG_INTERVAL,
            Some((lo, hi)) if (0.0..=1.0).contains(&lo) && (0.0..=1.0).contains(&hi) && lo < hi => {
                (lo as f64, hi as f64)
            }
            Some((lo, hi)) => {
                return Err(Error::Msg(format!(
                    "iris: cfg_interval ({lo}, {hi}) must satisfy 0 <= lo < hi <= 1 (model time t \
                     runs from 1 = noise to 0 = clean)"
                )))
            }
        };
        let prompts = if req.prompt_batch.is_empty() {
            vec![req.prompt.clone()]
        } else {
            req.prompt_batch.clone()
        };
        Ok(Self {
            prompts,
            steps: req.steps.unwrap_or(DEFAULT_STEPS) as usize,
            order,
            cfg_scale: req.guidance.unwrap_or(DEFAULT_CFG_SCALE),
            cfg_interval,
            shift,
            negative_prompt: req.negative_prompt.clone().unwrap_or_default(),
            seed: req.seed.unwrap_or(default_seed),
            width: req.width,
            height: req.height,
            prediction: config.prediction()?,
            caption_overflow: match req.caption_overflow {
                Some(policy) => policy,
                None => config.caption_overflow()?,
            },
            nag: req.active_nag().cloned(),
        })
    }

    /// Whether the run needs the unconditional branch at all (`cfg_scale != 1`).
    pub fn uses_cfg(&self) -> bool {
        self.cfg_scale != 1.0
    }

    /// Bounded metadata of the solver plan these controls select (safe before admission).
    pub fn plan_metadata(&self) -> Result<DpmSolverPlan> {
        DpmSolverPlan::new(self.steps, self.order, self.shift)
    }

    /// The executable solver plan; collect only after its host payload has been admitted.
    pub fn plan(&self) -> Result<Vec<DpmStep>> {
        Ok(self.plan_metadata()?.iter().collect())
    }

    /// Whether guidance runs at `step` (the interval gate of `FlowDPMSolver._model_out`).
    pub fn cfg_at(&self, step: &DpmStep) -> bool {
        cfg_active(self.cfg_scale, step.s, self.cfg_interval)
    }
}

/// Refuse every request field the Iris generation route does not honour, by name. The shared
/// `Capabilities::validate_request` floor already polices size, count, steps, negative prompt,
/// guidance/true_cfg support, sampler/scheduler/guidance-method membership, conditioning kinds,
/// `cfg_interval` / `prompt_batch` / `caption_overflow` support; this covers the remaining
/// per-request knobs, so none is ever accepted and ignored.
pub fn reject_unhonored_generation_controls(model_id: &str, req: &GenerationRequest) -> Result<()> {
    let h3 = req.extensions.h3.as_ref();
    let svd = req.extensions.svd;
    let set: [(&str, bool); 25] = [
        (
            "timestep_to_start_cfg",
            req.extensions
                .pulid
                .and_then(|p| p.timestep_to_start_cfg)
                .is_some(),
        ),
        ("guidance_eta", req.guidance_eta.is_some()),
        ("guidance_momentum", req.guidance_momentum.is_some()),
        (
            "guidance_norm_threshold",
            req.guidance_norm_threshold.is_some(),
        ),
        ("strength", req.strength.is_some()),
        ("control_scale", req.control_scale.is_some()),
        (
            "text_style_gain",
            req.extensions
                .krea
                .and_then(|k| k.text_style_gain)
                .is_some(),
        ),
        ("image_guidance", req.image_guidance.is_some()),
        ("frames", req.frames.is_some()),
        ("fps", req.fps.is_some()),
        ("duration", req.duration.is_some()),
        ("video_mode", req.video_mode.is_some()),
        (
            "trim_first_frames",
            req.extensions
                .wan
                .and_then(|w| w.trim_first_frames)
                .is_some(),
        ),
        (
            "reference_image_short_edge",
            h3.and_then(|ext| ext.reference_image_short_edge).is_some(),
        ),
        (
            "reference_image_resize_mode",
            h3.and_then(|ext| ext.reference_image_resize_mode).is_some(),
        ),
        (
            "motion_bucket_id",
            svd.and_then(|s| s.motion_bucket_id).is_some(),
        ),
        (
            "noise_aug_strength",
            svd.and_then(|s| s.noise_aug_strength).is_some(),
        ),
        (
            "decode_chunk_size",
            svd.and_then(|s| s.decode_chunk_size).is_some(),
        ),
        (
            "conditioning_fps",
            svd.and_then(|s| s.conditioning_fps).is_some(),
        ),
        (
            "softness",
            req.extensions.seedvr2.and_then(|s| s.softness).is_some(),
        ),
        ("use_pid", req.use_pid()),
        ("pid_capture_sigma", req.pid_capture_sigma().is_some()),
        (
            "use_uncensored_enhancer",
            req.extensions
                .ltx
                .as_ref()
                .is_some_and(|ltx| ltx.use_uncensored_enhancer),
        ),
        ("phases", req.features.phases.is_some()),
        ("audio", req.audio.is_some()),
    ];
    for (field, is_set) in set {
        if is_set {
            return Err(Error::Unsupported(format!(
                "{model_id}: `{field}` is not a control of the Iris-3B generation route; drop it \
                 from the request"
            )));
        }
    }
    // At `cfg_scale == 1` the unconditional branch is never evaluated, so a negative prompt would
    // be accepted and silently dropped.
    let negative = req
        .negative_prompt
        .as_deref()
        .is_some_and(|p| !p.is_empty());
    if negative && req.guidance.unwrap_or(DEFAULT_CFG_SCALE) == 1.0 {
        return Err(Error::Unsupported(format!(
            "{model_id}: `negative_prompt` has no effect at guidance 1.0 (classifier-free guidance \
             is off); raise guidance or drop the negative prompt"
        )));
    }
    Ok(())
}

/// The full request validation of the generation route against its checkpoint `config`: the
/// per-field refusals of [`reject_unhonored_generation_controls`], then every resolved value
/// ([`GenerationParams::resolve`]) and the combinations that would accept a control and do nothing
/// with it — a `cfg_interval` or `guidance` whose guidance never runs on the resolved step plan.
pub fn validate_generation_request(
    model_id: &str,
    req: &GenerationRequest,
    config: &IrisConfig,
) -> Result<GenerationParams> {
    reject_unhonored_generation_controls(model_id, req)?;
    let params =
        GenerationParams::resolve(req, 0, config).map_err(|e| prefix_error(model_id, e))?;
    // At guidance 1.0 no step evaluates the unconditional branch, so an interval would be
    // accepted and silently dropped (the same reasoning as the `negative_prompt` refusal).
    if req.cfg_interval.is_some() && !params.uses_cfg() {
        return Err(Error::Unsupported(format!(
            "{model_id}: `cfg_interval` has no effect at guidance 1.0 (classifier-free guidance is \
             off); raise guidance or drop the interval"
        )));
    }
    let plan = DpmSolverPlan::new(params.steps, params.order, params.shift)
        .map_err(|e| prefix_error(model_id, e))?;
    if params.uses_cfg()
        && plan
            .cfg_span(params.cfg_scale, params.cfg_interval)
            .is_none()
    {
        return Err(Error::Unsupported(format!(
            "{model_id}: cfg_interval ({}, {}) contains none of the {} solver evaluation times, so \
             guidance {} (and any negative prompt) would never apply; widen the interval or set \
             guidance 1.0",
            params.cfg_interval.0,
            params.cfg_interval.1,
            plan.len(),
            params.cfg_scale
        )));
    }
    Ok(params)
}

fn prefix_error(model_id: &str, e: Error) -> Error {
    match e {
        Error::Unsupported(m) => Error::Unsupported(format!("{model_id}: {m}")),
        Error::Msg(m) => Error::Msg(format!("{model_id}: {m}")),
        other => other,
    }
}

// ---------------------------------------------------------------------------------------------
// Adapter identity
// ---------------------------------------------------------------------------------------------

/// Adapter `__metadata__` key naming the model family (the repo-wide provenance stamp).
pub const ADAPTER_FAMILY_KEY: &str = "family";
/// Adapter `__metadata__` key naming the base model id the adapter was trained on.
pub const ADAPTER_BASE_MODEL_KEY: &str = "baseModel";
/// Adapter `__metadata__` key naming the Iris **task** the adapter was trained for
/// ([`IrisTask::name`]). The three task backbones share one architecture, so tensor names and shapes
/// cannot tell a depth adapter from a generation one — this stamp is the only witness.
pub const ADAPTER_TASK_KEY: &str = "irisTask";

/// The provenance an Iris trainer stamps into an adapter it writes (family, base model, task), so
/// [`check_adapter_identity`] accepts it on exactly that task's route.
pub fn adapter_provenance(task: IrisTask, base_model: &str) -> [(&'static str, String); 3] {
    [
        (ADAPTER_FAMILY_KEY, FAMILY.to_owned()),
        (ADAPTER_BASE_MODEL_KEY, base_model.to_owned()),
        (ADAPTER_TASK_KEY, task.name().to_owned()),
    ]
}

/// Refuse an adapter that is not an Iris adapter for `task` on `base_model`, from its safetensors
/// `__metadata__`: the family and task stamps are **required** (an unstamped file cannot be told
/// apart from another task's adapter, so it is refused rather than guessed), and a base-model stamp,
/// when present, must name `base_model`. `path` only labels the error.
pub fn check_adapter_identity(
    meta: &HashMap<String, String>,
    task: IrisTask,
    base_model: &str,
    path: &Path,
) -> Result<()> {
    let label = path.display();
    match meta.get(ADAPTER_FAMILY_KEY).map(String::as_str) {
        Some(FAMILY) => {}
        Some(other) => {
            return Err(Error::Unsupported(format!(
                "{base_model}: adapter {label} was trained for the {other:?} family, not {FAMILY:?}"
            )))
        }
        None => {
            return Err(Error::Unsupported(format!(
            "{base_model}: adapter {label} carries no `{ADAPTER_FAMILY_KEY}` metadata stamp; an \
                 Iris adapter must declare `{ADAPTER_FAMILY_KEY}={FAMILY}` and \
                 `{ADAPTER_TASK_KEY}=<task>` (the task backbones share one architecture, so an \
                 unstamped file cannot be matched to a task)"
        )))
        }
    }
    match meta.get(ADAPTER_TASK_KEY).map(String::as_str) {
        Some(t) if t == task.name() => {}
        Some(other) => {
            return Err(Error::Unsupported(format!(
                "{base_model}: adapter {label} was trained for the Iris {other:?} task, not {:?}",
                task.name()
            )))
        }
        None => {
            return Err(Error::Unsupported(format!(
                "{base_model}: adapter {label} carries no `{ADAPTER_TASK_KEY}` metadata stamp; an Iris \
                 adapter must declare which task backbone it was trained on"
            )))
        }
    }
    if let Some(other) = meta.get(ADAPTER_BASE_MODEL_KEY) {
        if other != base_model {
            return Err(Error::Unsupported(format!(
                "{base_model}: adapter {label} was trained on base model {other:?}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RELEASE_CONFIG: &str = "model:
  block: single_stream
  dual_depth: 8
  final_block_text: keep
  hidden_size: 2560
  depth: 24
  num_heads: 20
  num_kv_heads: 5
  gated_attention: true
  sandwich_norm: true
  patch_size: 16
  in_channels: 3
  mlp_ratio: 4.0
  qkv_bias: false
  qk_norm: true
  norm_eps: 1.0e-06
  attn_backend: sdpa
  modulation: shared_bias
  modulation_rank: 64
  timestep_max_period: 10.0
  adaln_zero_init: true
  rope_theta: 10000.0
  rope_scale: 16.0
  rope_aspect: isotropic
  rope_frame_pairs: 0
  rope_frame_theta: 10.0
  text_rope: true
  text_rope_theta: 10000.0
  text_abs_pos_embed: true
  text_dim: 2560
  text_len: 300
  text_adapter: lap_blocks2
  text_lap_num_layers: 12
  text_lap_num_heads: 32
  text_lap_mlp_ratio: 1.3
  repa_layer: 10
  pixel:
    enabled: true
    depth: 4
    hidden_size: 16
    attn_hidden_size: 1280
    num_heads: 10
    mlp_ratio: 4.0
    modulation: post
    abs_pos_embed: true
text_encoder:
  name: qwen3_vl
  pretrained: Qwen/Qwen3-VL-4B-Instruct
  dim: 2560
  max_length: 300
  dtype: bfloat16
  attn_implementation: sdpa
  hidden_layers:
  - 2
  - 5
  - 8
  - 11
  - 14
  - 17
  - 20
  - 23
  - 26
  - 29
  - 32
  - 35
  compile: false
  on_caption_overflow: warn
flow:
  num_train_timesteps: 1000
  shift: 4.0
  timestep_sampler: logit_normal
  logit_mean: 0.0
  logit_std: 1.0
  prediction: v
  x_pred_sigma_min: 0.05
  shift_law: none
  shift_base_tokens: 256
";

    #[test]
    fn release_config_parses_and_equals_the_schema_defaults() {
        let parsed = IrisConfig::parse(RELEASE_CONFIG).unwrap();
        parsed.validate_supported().unwrap();
        // The release config is exactly `ModelConfig()` etc., so an empty file must parse to the
        // same thing (the inference_config merge-over-defaults law).
        let defaults = IrisConfig::parse("model:\n  block: single_stream\n").unwrap();
        assert_eq!(parsed, defaults);
        assert_eq!(parsed.model.num_kv_heads, Some(5));
        assert_eq!(parsed.text_encoder.hidden_layers.len(), 12);
        assert_eq!(parsed.conditioning_window(), 300);
    }

    #[test]
    fn unsupported_switches_are_typed_refusals() {
        let text = RELEASE_CONFIG.replace("rope_aspect: isotropic", "rope_aspect: diagonal");
        let err = IrisConfig::parse(&text)
            .unwrap()
            .validate_supported()
            .unwrap_err();
        assert!(matches!(err, Error::Unsupported(m) if m.contains("model.rope_aspect")));
        let text = RELEASE_CONFIG.replace("prediction: v", "prediction: eps");
        let err = IrisConfig::parse(&text)
            .unwrap()
            .validate_supported()
            .unwrap_err();
        assert!(matches!(err, Error::Unsupported(m) if m.contains("flow.prediction")));
        let text = RELEASE_CONFIG.replace("shift_law: none", "shift_law: linear");
        let err = IrisConfig::parse(&text)
            .unwrap()
            .validate_supported()
            .unwrap_err();
        assert!(matches!(err, Error::Unsupported(m) if m.contains("flow.shift_law")));
        // Every value upstream itself accepts is supported.
        for (from, to) in [
            ("prediction: v", "prediction: x"),
            ("shift_law: none", "shift_law: sd3"),
            ("shift_law: none", "shift_law: flux"),
            ("on_caption_overflow: warn", "on_caption_overflow: error"),
            ("on_caption_overflow: warn", "on_caption_overflow: silent"),
        ] {
            IrisConfig::parse(&RELEASE_CONFIG.replace(from, to))
                .unwrap()
                .validate_supported()
                .unwrap();
        }
        for (from, to, key) in [
            ("dtype: bfloat16", "dtype: float16", "text_encoder.dtype"),
            (
                "max_length: 300",
                "max_length: 256",
                "text_encoder.max_length",
            ),
            ("dual_depth: 8", "dual_depth: 0", "model.dual_depth"),
            ("patch_size: 16", "patch_size: 32", "model.patch_size"),
        ] {
            let text = RELEASE_CONFIG.replace(from, to);
            assert_ne!(text, RELEASE_CONFIG, "{from}");
            let err = IrisConfig::parse(&text)
                .unwrap()
                .validate_supported()
                .unwrap_err();
            assert!(
                matches!(&err, Error::Unsupported(m) if m.contains(key)),
                "{key}: {err:?}"
            );
        }
    }

    #[test]
    fn yaml_reader_rejects_what_it_does_not_understand() {
        assert!(IrisConfig::parse("model: {a: 1}\n").is_err());
        assert!(IrisConfig::parse("model:\n  depth: x\n").is_err());
        assert!(IrisConfig::parse("model:\n  depth: 1\n  depth: 2\n").is_err());
        let null_kv = IrisConfig::parse("model:\n  num_kv_heads: null\n").unwrap();
        assert_eq!(null_kv.model.num_kv_heads, None);
    }

    #[test]
    fn window_truncates_the_caption_and_keeps_the_suffix() {
        let w = assemble_window(&[1, 2], &[10, 11, 12, 13, 14], &[8, 9], 5).unwrap();
        assert_eq!(w.input_ids, [1, 2, 10, 11, 12, 8, 9]);
        assert_eq!(w.mask, [1, 1, 1, 1, 1]);
        assert_eq!(w.truncated_tokens, 2);
        assert_eq!(w.window_tokens(), 5);
        let msg = caption_overflow_warning(&w, 5, 2).expect("an overflow is warned");
        assert!(
            msg.contains("2 caption tokens dropped (caption 5 tokens, budget 3"),
            "{msg}"
        );
        let empty = assemble_window(&[1, 2], &[], &[8, 9], 5).unwrap();
        assert_eq!(empty.input_ids, [1, 2, 8, 9]);
        assert_eq!(empty.mask, [1, 1, 0, 0, 0]);
        assert_eq!(caption_overflow_warning(&empty, 5, 2), None);
        assert!(assemble_window(&[1], &[3], &[8, 9], 2).is_err());
    }

    #[test]
    fn indexed_plan_has_exact_cfg_spans_and_bounded_epoch_envelopes() {
        for steps in 1..=17 {
            for order in [1, 2] {
                for shift in [0.5, 1.0, 4.0] {
                    let indexed = DpmSolverPlan::new(steps, order, shift).unwrap();
                    let dense = dpm_solver_plan(steps, order, shift).unwrap();
                    let grid = time_grid(steps, shift);
                    for (i, step) in dense.iter().enumerate() {
                        assert_eq!(indexed.step(i), Some(*step));
                        assert_eq!((step.s, step.t), (grid[i], grid[i + 1]));
                    }
                    for interval in [
                        (0.0, 1.0),
                        (0.25, 0.75),
                        (0.9, 1.0),
                        (0.0, 0.1),
                        (0.5, 0.500001),
                    ] {
                        for scale in [1.0, 3.0] {
                            let expected: Vec<_> = dense
                                .iter()
                                .enumerate()
                                .filter(|(_, step)| cfg_active(scale, step.s, interval))
                                .map(|(i, _)| i)
                                .collect();
                            assert_eq!(
                                indexed
                                    .cfg_span(scale, interval)
                                    .into_iter()
                                    .flatten()
                                    .collect::<Vec<_>>(),
                                expected
                            );
                            let indices = indexed.epoch_indices(scale, interval);
                            assert!(indices.len() <= 8, "epoch envelope must not grow with N");
                            let facts = |i: usize| {
                                let step = dense[i];
                                [
                                    i != 0,
                                    i + 1 == steps,
                                    cfg_active(scale, step.s, interval),
                                    matches!(step.update, DpmUpdate::Second { .. }),
                                ]
                            };
                            for i in 0..steps {
                                assert!(
                                    indices.iter().any(|&j| facts(i) == facts(j)),
                                    "missing actual epoch mechanism"
                                );
                            }
                        }
                    }
                }
            }
        }
        let n = u32::MAX as usize;
        let large = DpmSolverPlan::new(n, 2, 4.0).unwrap();
        assert_eq!(large.len(), n);
        assert_eq!(large.step(n - 1).unwrap().t, 0.0);
        assert!(large.epoch_indices(3.0, (0.25, 0.75)).len() <= 8);
        assert!(large.host_bytes().unwrap() > n as u64);
        let request = GenerationRequest {
            prompt: "metadata only".into(),
            steps: Some(u32::MAX),
            ..Default::default()
        };
        assert_eq!(
            validate_generation_request(GENERATION_MODEL_ID, &request, &release())
                .unwrap()
                .steps,
            n
        );
    }

    #[test]
    fn solver_plan_ramps_order_and_ends_with_the_exact_projection() {
        let plan = dpm_solver_plan(5, 2, 4.0).unwrap();
        let orders: Vec<_> = plan
            .iter()
            .map(|s| matches!(s.update, DpmUpdate::Second { .. }) as u8 + 1)
            .collect();
        assert_eq!(orders, [1, 2, 2, 2, 1]);
        let last = plan.last().unwrap();
        assert_eq!(last.t, 0.0);
        // x ← 0·x + 1·x0 at t = 0
        assert_eq!(last.update, DpmUpdate::First { cx: 0.0, c0: -1.0 });
        let grid = time_grid(100, 4.0);
        assert_eq!(grid.len(), 101);
        assert_eq!(grid[100], 0.0);
        assert!((grid[0] - shift_sigma(0.999, 4.0)).abs() < 1e-15);
        assert!(grid.windows(2).all(|w| w[0] > w[1]));
        assert!(dpm_solver_plan(3, 3, 4.0).is_err());
    }

    #[test]
    fn cfg_gate_is_strictly_inside_the_interval() {
        assert!(cfg_active(3.0, 0.5, DEFAULT_CFG_INTERVAL));
        assert!(!cfg_active(3.0, 1.0, DEFAULT_CFG_INTERVAL));
        assert!(!cfg_active(3.0, 0.0, DEFAULT_CFG_INTERVAL));
        assert!(!cfg_active(1.0, 0.5, DEFAULT_CFG_INTERVAL));
    }

    #[test]
    fn unhonored_controls_are_refused_by_name() {
        let ok = GenerationRequest::default();
        reject_unhonored_generation_controls("iris_3b", &ok).unwrap();
        let req = GenerationRequest {
            extensions: gen_core::FamilyExtensions {
                pulid: Some(gen_core::PulidExtension {
                    timestep_to_start_cfg: Some(2),
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let err = reject_unhonored_generation_controls("iris_3b", &req).unwrap_err();
        assert!(matches!(err, Error::Unsupported(m) if m.contains("timestep_to_start_cfg")));
    }

    fn release() -> IrisConfig {
        IrisConfig::parse(RELEASE_CONFIG).unwrap()
    }

    /// NAG (SW-7519): only an active NAG reaches the resolved controls; `phi` or `alpha` 0 is the
    /// exact bypass and resolves to none.
    #[test]
    fn params_carry_only_an_active_nag() {
        let nag = |phi, alpha| GenerationRequest {
            guidance: Some(NAG_CFG_OFF_GUIDANCE),
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blur".into(),
                    phi,
                    tau: 2.5,
                    alpha,
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let p = GenerationParams::resolve(&nag(4.0, 0.25), 7, &release()).unwrap();
        assert_eq!(
            p.nag.as_ref().map(|n| n.negative_prompt.as_str()),
            Some("blur")
        );
        assert!(!p.uses_cfg(), "NAG runs with CFG off");
        for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
            let p = GenerationParams::resolve(&nag(phi, alpha), 7, &release()).unwrap();
            assert_eq!(p.nag, None, "phi {phi} alpha {alpha}");
        }
        let capability = nag_capability();
        assert_eq!(capability.default_guidance, DEFAULT_CFG_SCALE);
        assert_eq!(capability.cfg_off_guidance, NAG_CFG_OFF_GUIDANCE);
        assert!(NAG_WORKSPACE.is_valid());
        // The workspace mirrors the release backbone it prices.
        let model = &release().model;
        assert_eq!(NAG_WORKSPACE.hidden_size as usize, model.hidden_size);
        assert_eq!(
            NAG_WORKSPACE.intermediate_size as usize,
            (model.hidden_size as f64 * model.mlp_ratio) as usize
        );
        assert_eq!(NAG_WORKSPACE.text_embedding_width as usize, model.text_dim);
        assert_eq!(NAG_WORKSPACE.max_text_tokens as usize, model.text_len);
        assert_eq!(NAG_WORKSPACE.image_patch_edge as usize, model.patch_size);
    }

    #[test]
    fn params_take_the_release_defaults() {
        let p = GenerationParams::resolve(&GenerationRequest::default(), 7, &release()).unwrap();
        assert_eq!(p.steps, 100);
        assert_eq!(p.order, 2);
        assert_eq!(p.cfg_scale, 3.0);
        assert_eq!(p.cfg_interval, (0.0, 1.0));
        assert_eq!(p.shift, 4.0);
        assert_eq!(p.negative_prompt, "");
        assert_eq!(p.seed, 7);
        assert_eq!(p.prompts, [""]);
        assert_eq!(p.prediction, Prediction::Velocity);
        assert_eq!(p.caption_overflow, CaptionOverflowPolicy::Warn);
        assert_eq!(p.nag, None);
        assert!(p.uses_cfg());
    }

    #[test]
    fn every_control_maps_onto_its_upstream_argument() {
        let req = GenerationRequest {
            prompt_batch: vec!["a".into(), "b".into()],
            sampler: Some("euler".into()),
            scheduler_shift: Some(2.5),
            cfg_interval: Some((0.25, 0.75)),
            caption_overflow: Some(CaptionOverflowPolicy::Error),
            ..Default::default()
        };
        let p = GenerationParams::resolve(&req, 0, &release()).unwrap();
        assert_eq!(p.prompts, ["a", "b"]);
        assert_eq!(p.order, 1);
        assert_eq!(p.shift, 2.5);
        assert_eq!(p.cfg_interval, (0.25, 0.75));
        assert_eq!(p.caption_overflow, CaptionOverflowPolicy::Error);
        // The checkpoint's own shift and policy are the defaults.
        let cfg = IrisConfig::parse(
            &RELEASE_CONFIG
                .replace("shift: 4.0", "shift: 3.0")
                .replace("on_caption_overflow: warn", "on_caption_overflow: silent")
                .replace("prediction: v", "prediction: x"),
        )
        .unwrap();
        cfg.validate_supported().unwrap();
        let p = GenerationParams::resolve(&GenerationRequest::default(), 0, &cfg).unwrap();
        assert_eq!(p.shift, 3.0);
        assert_eq!(p.caption_overflow, CaptionOverflowPolicy::Silent);
        assert_eq!(p.prediction, Prediction::Clean);
    }

    #[test]
    fn invalid_control_values_are_typed_errors() {
        let cfg = release();
        for (req, needle) in [
            (
                GenerationRequest {
                    sampler: Some("heun".into()),
                    ..Default::default()
                },
                "heun",
            ),
            (
                GenerationRequest {
                    scheduler_shift: Some(0.0),
                    ..Default::default()
                },
                "scheduler_shift",
            ),
            (
                GenerationRequest {
                    cfg_interval: Some((-0.5, 0.5)),
                    ..Default::default()
                },
                "cfg_interval",
            ),
            (
                // Guidance on, but the interval holds no evaluation time of a 4-step plan.
                GenerationRequest {
                    steps: Some(4),
                    cfg_interval: Some((0.9999, 1.0)),
                    ..Default::default()
                },
                "never apply",
            ),
        ] {
            let err = validate_generation_request("iris_3b", &req, &cfg).unwrap_err();
            assert!(err.to_string().contains(needle), "{needle}: {err}");
        }
        // Any interval with guidance off is refused: no step runs the unconditional branch, so
        // the interval would be accepted and do nothing.
        let off = GenerationRequest {
            steps: Some(4),
            guidance: Some(1.0),
            cfg_interval: Some((0.25, 0.75)),
            ..Default::default()
        };
        let err = validate_generation_request("iris_3b", &off, &cfg).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(_)) && err.to_string().contains("`cfg_interval`"),
            "{err}"
        );
    }

    #[test]
    fn the_order_one_plan_is_the_euler_step() {
        let plan = dpm_solver_plan(6, 1, 4.0).unwrap();
        for step in &plan {
            let DpmUpdate::First { cx, c0 } = step.update else {
                panic!("order 1 is first-order everywhere");
            };
            // x ← (t/s)·x + ((s − t)/s)·x0, the Euler/DDIM step of the flow ODE.
            assert!((cx as f64 - step.t / step.s).abs() < 1e-6);
            assert!((-c0 as f64 - (step.s - step.t) / step.s).abs() < 1e-6);
        }
    }

    #[test]
    fn caption_overflow_policies_follow_upstream() {
        let w = assemble_window(&[1, 2], &[10, 11, 12, 13, 14], &[8, 9], 5).unwrap();
        assert!(
            apply_caption_overflow_policy(&w, 5, 2, CaptionOverflowPolicy::Warn)
                .unwrap()
                .is_some()
        );
        assert_eq!(
            apply_caption_overflow_policy(&w, 5, 2, CaptionOverflowPolicy::Silent).unwrap(),
            None
        );
        let err =
            apply_caption_overflow_policy(&w, 5, 2, CaptionOverflowPolicy::Error).unwrap_err();
        assert!(
            err.to_string()
                .contains("tokenizes to 5 tokens but only 3 fit"),
            "{err}"
        );
        let fits = assemble_window(&[1, 2], &[10], &[8, 9], 5).unwrap();
        apply_caption_overflow_policy(&fits, 5, 2, CaptionOverflowPolicy::Error).unwrap();
        let text = RELEASE_CONFIG.replace("on_caption_overflow: warn", "on_caption_overflow: drop");
        let err = IrisConfig::parse(&text)
            .unwrap()
            .validate_supported()
            .unwrap_err();
        assert!(err.to_string().contains("on_caption_overflow"), "{err}");
    }

    #[test]
    fn adapter_identity_requires_the_family_and_task_stamps() {
        let path = Path::new("a.safetensors");
        let stamped: HashMap<String, String> = adapter_provenance(IrisTask::Generation, "iris_3b")
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect();
        check_adapter_identity(&stamped, IrisTask::Generation, "iris_3b", path).unwrap();
        let err = check_adapter_identity(&stamped, IrisTask::Depth, "iris_3b", path).unwrap_err();
        assert!(err.to_string().contains("generation"), "{err}");
        let err =
            check_adapter_identity(&stamped, IrisTask::Generation, "iris_3b_x", path).unwrap_err();
        assert!(err.to_string().contains("base model"), "{err}");
        let mut other = stamped.clone();
        other.insert(ADAPTER_FAMILY_KEY.into(), "qwen-image".into());
        assert!(check_adapter_identity(&other, IrisTask::Generation, "iris_3b", path).is_err());
        for key in [ADAPTER_FAMILY_KEY, ADAPTER_TASK_KEY] {
            let mut missing = stamped.clone();
            missing.remove(key);
            let err = check_adapter_identity(&missing, IrisTask::Generation, "iris_3b", path)
                .unwrap_err();
            assert!(err.to_string().contains(key), "{key}: {err}");
        }
        let mut no_base = stamped;
        no_base.remove(ADAPTER_BASE_MODEL_KEY);
        check_adapter_identity(&no_base, IrisTask::Generation, "iris_3b", path).unwrap();
    }

    #[test]
    fn tasks_name_their_resources() {
        assert!(IrisTask::Generation.uses_text_encoder());
        assert!(!IrisTask::Depth.uses_text_encoder());
        assert!(!IrisTask::Restoration.uses_text_encoder());
        assert_eq!(IrisTask::Restoration.backbone_subdir(), "upscaler");
        for sha in [
            UPSTREAM_CODE_REVISION,
            UPSTREAM_WEIGHTS_REVISION,
            TEXT_ENCODER_REVISION,
        ] {
            assert_eq!(sha.len(), 40);
            assert!(sha.chars().all(|c| c.is_ascii_hexdigit()));
        }
    }

    #[test]
    fn missing_resources_are_load_errors_naming_the_path() {
        let dir = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()));
        let err = GenerationResources::from_spec(&spec, "iris_3b").unwrap_err();
        assert!(err.to_string().contains("text_encoder"), "{err}");
        let mut spec = spec;
        spec.components.insert(
            TEXT_ENCODER_COMPONENT.into(),
            WeightsSource::Dir(dir.path().join("te")),
        );
        let err = GenerationResources::from_spec(&spec, "iris_3b").unwrap_err();
        assert!(err.to_string().contains("config.yaml"), "{err}");
    }

    /// HOST: the parser layout accessor reports the ACTUAL private element sizes (each map entry
    /// holds its String key, each Line its text slice), so callers never mirror private types.
    #[test]
    fn yaml_parser_layouts_report_the_actual_private_element_sizes() {
        let layouts = super::yaml_parser_layouts();
        assert!(layouts.value > 0);
        assert!(layouts.map_entry >= std::mem::size_of::<String>() + layouts.value);
        assert!(layouts.line >= std::mem::size_of::<&str>() + 2 * std::mem::size_of::<usize>());
    }
}
