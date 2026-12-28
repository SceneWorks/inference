//! Tensor-free Glimmer package selection and physical storage. Selection
//! does not qualify a device, kernel, adapter pairing or provider route.

use super::{
    config::tensor_bytes, int4, q8, Attention, Config, Tier, HEAD_DIM, KV_HEADS, NUM_LAYERS,
};
use crate::adapter::glimmer::{Base, Variant};
use crate::{modelopt, DecodeBackend, Error, LoadSpec, Result};
use serde_json::Value;
use std::path::Path;

#[cfg(test)]
mod tests;

/// One entry from a shared, contiguous safetensors file layout. Preserve
/// the lexical shard path, including Hub symlinks, and all header entries.
#[derive(Clone, Copy)]
pub struct Header<'a> {
    pub shard: &'a Path,
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub bytes: u64,
}

/// Physical ownership for both resident and staged reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    Fixed,
    Vision,
    Layer(usize),
}

impl Header<'_> {
    /// Classify a validated entry. The plan checks exact names and geometry
    /// before grouping, so packed companions follow their owning matrix.
    pub fn component(self) -> Result<Component> {
        if let Some(layer) = self.name.strip_prefix("model.language_model.layers.") {
            return layer
                .split_once('.')
                .and_then(|(i, _)| i.parse::<usize>().ok())
                .filter(|&i| i < NUM_LAYERS)
                .map(Component::Layer)
                .ok_or_else(|| Error::Load(format!("invalid Glimmer layer: {}", self.name)));
        }
        if self.name.starts_with("model.vision_tower.")
            || self.name.starts_with("model.vision_adapter.")
            || self.name.starts_with("model.vision_projection.")
        {
            Ok(Component::Vision)
        } else if self.name.starts_with("model.language_model.embed_tokens.")
            || self.name == "model.language_model.norm.weight"
            || self.name.starts_with("lm_head.")
        {
            Ok(Component::Fixed)
        } else {
            Err(Error::Load(format!(
                "unknown Glimmer component: {}",
                self.name
            )))
        }
    }
}

impl Variant {
    pub(super) fn check_backend(self, backend: DecodeBackend) -> Result<()> {
        use DecodeBackend::{CandleCuda, Mlx};
        match (self, backend) {
            (Self::Bf16 | Self::Int4, Mlx | CandleCuda)
            | (Self::MlxQ8, Mlx)
            | (Self::CandleQ8 | Self::Nvfp4, CandleCuda) => Ok(()),
            _ => Err(Error::Unsupported(format!(
                "no Glimmer {self:?} source for {backend:?}"
            ))),
        }
    }
}

/// Global cache arithmetic. Local attention always uses BF16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kv {
    Bf16,
    Int4,
    Nvfp4,
}

impl Kv {
    /// K and V across all KV heads for one layer and batch row. Native
    /// layouts add rollback allowances, block rounding and scratch.
    pub const fn row_bytes(self) -> usize {
        match self {
            Self::Bf16 => 4 * HEAD_DIM * KV_HEADS,
            Self::Int4 => int4::KV_BYTES,
            // Packed E2M1 plus one E4M3 scale per block, unit global multiplier.
            Self::Nvfp4 => KV_HEADS * (HEAD_DIM + 2 * HEAD_DIM / modelopt::GROUP_SIZE),
        }
    }
}

/// Package-specific execution, independent of generic load-time weight
/// quantization and the across-token KV compression policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Bf16,
    /// Group-32 affine weights and BF16 inputs.
    MlxQ8,
    /// Candle v4 Q8_0 gate/up weights with BF16 inputs and FP32 accumulation.
    CandleQ8W8A16,
    Int4 {
        activation: int4::Execution,
        kv: Kv,
    },
    /// Static W4A4, W4A16 and MXFP8 as specified per matrix.
    Nvfp4 {
        kv: Kv,
    },
}

impl Mode {
    pub const fn kv(self, attention: Attention) -> Kv {
        match (attention, self) {
            (Attention::Global, Self::Int4 { kv, .. } | Self::Nvfp4 { kv }) => kv,
            _ => Kv::Bf16,
        }
    }
}

/// The exact storage variant stays distinct from its architectural origin.
/// Parsing classifies metadata only. A provider still needs a sealed [Plan].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Package {
    variant: Variant,
    config: Config,
}

impl Package {
    pub fn parse(raw: &Value) -> Result<Self> {
        let (variant, config) = if raw.get("quantization").is_some() {
            q8::classify(raw)?
        } else {
            let config = Config::parse(raw)?;
            let variant = match config.tier() {
                Tier::Bf16 => Variant::Bf16,
                Tier::Int4 => Variant::Int4,
                Tier::Nvfp4 => Variant::Nvfp4,
            };
            (variant, config)
        };
        Ok(Self { variant, config })
    }

    pub fn variant(self) -> Variant {
        self.variant
    }

    pub fn config(self) -> Config {
        self.config
    }

    /// The default INT4 recipe is the publisher's INT4w / INT8a / Q4-global-KV.
    /// Only omission selects defaults. Explicit incompatible modes never downgrade.
    pub fn select(self, backend: DecodeBackend, requested: Option<Mode>) -> Result<Mode> {
        self.variant.check_backend(backend)?;
        let default = match self.variant {
            Variant::Bf16 => Mode::Bf16,
            Variant::MlxQ8 => Mode::MlxQ8,
            Variant::CandleQ8 => Mode::CandleQ8W8A16,
            Variant::Int4 => Mode::Int4 {
                activation: int4::Execution::W4A8,
                kv: Kv::Int4,
            },
            Variant::Nvfp4 => Mode::Nvfp4 { kv: Kv::Bf16 },
        };
        let mode = requested.unwrap_or(default);
        if mode == default
            || matches!(
                (self.variant, mode),
                (
                    Variant::Int4,
                    Mode::Int4 {
                        kv: Kv::Int4 | Kv::Bf16,
                        ..
                    }
                ) | (Variant::Nvfp4, Mode::Nvfp4 { kv: Kv::Nvfp4 })
            )
        {
            Ok(mode)
        } else {
            Err(Error::Unsupported(format!(
                "invalid Glimmer {mode:?} for {:?}",
                self.variant
            )))
        }
    }
}

/// Unmodified physical weights. Totals exclude file headers, allocations,
/// adapter factors, conversions and scratch. Native estimators account for
/// these separately. NVFP4 index.total_size includes the shard headers.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Layout {
    pub fixed: u64,
    pub vision: u64,
    pub layers: [u64; NUM_LAYERS],
}

#[derive(Debug, PartialEq, Eq)]
pub struct Residency {
    pub resident: u64,
    pub staged_vision: u64,
    pub staged_layers: u64,
}

impl Layout {
    // Only after the format plan has checked the exact names, dtypes,
    // shapes, uniqueness and completeness against the frozen geometry.
    pub(super) fn checked(headers: &[Header<'_>]) -> Result<Self> {
        let mut layout = Self {
            fixed: 0,
            vision: 0,
            layers: [0; NUM_LAYERS],
        };
        for h in headers {
            if tensor_bytes(h.dtype, h.shape) != h.bytes {
                return Err(Error::Load(format!(
                    "wrong Glimmer tensor size: {}",
                    h.name
                )));
            }
            let bytes = match h.component()? {
                Component::Layer(i) => &mut layout.layers[i],
                Component::Vision => &mut layout.vision,
                Component::Fixed => &mut layout.fixed,
            };
            *bytes += h.bytes;
        }
        Ok(layout)
    }

    pub fn payload_bytes(&self) -> u64 {
        self.fixed + self.vision + self.layers.iter().sum::<u64>()
    }

    /// Effective decoder window and vision staging are independent. Their
    /// lifetimes and allocator costs remain the provider's responsibility.
    pub fn residency(&self, spec: &LoadSpec, window: usize) -> Result<Residency> {
        let mut bytes = Residency {
            resident: self.fixed,
            staged_vision: 0,
            staged_layers: 0,
        };
        if spec.offload_policy.is_sequential() {
            bytes.staged_vision = self.vision;
        } else {
            bytes.resident += self.vision;
        }
        if spec.layer_residency.is_sequential() {
            if window == 0 {
                return Err(Error::InvalidRequest("empty Glimmer layer window".into()));
            }
            bytes.staged_layers = self
                .layers
                .windows(window.min(NUM_LAYERS))
                .map(|w| w.iter().sum())
                .max()
                .unwrap_or(0);
        } else {
            bytes.resident += self.layers.iter().sum::<u64>();
        }
        Ok(bytes)
    }
}

/// Native matrix maps. A caller must match the actual format to its
/// loader. Only Bf16 has dense projection and embedding weights.
#[derive(Debug)]
pub enum Weights {
    Bf16,
    Q8(q8::Plan),
    Int4(int4::Plan),
    Nvfp4(modelopt::glimmer::Plan),
}

#[derive(Debug)]
pub struct Plan {
    base: Base,
    config: Config,
    mode: Mode,
    weights: Weights,
    layout: Layout,
}

impl Plan {
    /// Supply the existing verified base (or validated adapter's geometry)
    /// and original, non-deduplicated entries from its sealed shards. The
    /// scalar reader is used only for ModelOpt multipliers in those shards.
    /// Recheck base().ensure_unchanged() after each resident or staged load.
    pub fn new(
        base: &Base,
        raw: &Value,
        backend: DecodeBackend,
        requested: Option<Mode>,
        headers: &[Header<'_>],
        read_scalar: impl FnMut(&str) -> Result<[u8; 4]>,
    ) -> Result<Self> {
        let package = Package::parse(raw)?;
        if base.variant() != package.variant {
            return Err(Error::Load(
                "Glimmer config and sealed base disagree".into(),
            ));
        }
        let mode = package.select(backend, requested)?;
        let config = package.config;
        base.ensure_unchanged()?;
        // Q8 reconstructs and hashes its own exact index in q8::Plan.
        if !matches!(mode, Mode::MlxQ8 | Mode::CandleQ8W8A16) {
            let index = base.metadata("model.safetensors.index.json")?;
            check_shards(&index, &base.shards().collect::<Vec<_>>(), headers)?;
        }
        let entries = headers.iter().map(|h| (h.name, h.dtype, h.shape));
        let weights = match mode {
            Mode::Bf16 => {
                config.validate_tensors(entries)?;
                Weights::Bf16
            }
            Mode::MlxQ8 | Mode::CandleQ8W8A16 => Weights::Q8(q8::Plan::new(
                base,
                package.variant,
                headers.iter().copied(),
            )?),
            Mode::Int4 { activation, .. } => {
                Weights::Int4(int4::Plan::new(base, config, activation, entries)?)
            }
            Mode::Nvfp4 { .. } => Weights::Nvfp4(modelopt::glimmer::Plan::new(
                base,
                raw,
                entries,
                read_scalar,
            )?),
        };
        let layout = Layout::checked(headers)?;
        base.ensure_unchanged()?;
        Ok(Self {
            base: base.clone(),
            config,
            mode,
            weights,
            layout,
        })
    }

    pub fn base(&self) -> &Base {
        &self.base
    }

    pub fn config(&self) -> Config {
        self.config
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Retained absolute positions through the current token, before any
    /// backend-specific padding or rollback rows.
    pub fn cache(&self, layer: usize, position: usize) -> Result<(Kv, std::ops::Range<usize>)> {
        let attention = self.config.attention(layer)?;
        Ok((self.mode.kv(attention), attention.visible(position)?))
    }
}

fn check_shards(index: &Value, shards: &[&Path], headers: &[Header<'_>]) -> Result<()> {
    let map = index["weight_map"]
        .as_object()
        .filter(|map| map.len() == headers.len())
        .ok_or_else(|| Error::Load("invalid Glimmer index".into()))?;
    for h in headers {
        let name = map
            .get(h.name)
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Load(format!("missing Glimmer index entry: {}", h.name)))?;
        if !shards.contains(&h.shard) || h.shard.file_name() != Some(name.as_ref()) {
            return Err(Error::Load(format!("wrong Glimmer shard for {}", h.name)));
        }
    }
    Ok(())
}
