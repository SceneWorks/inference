//! Tensor-free geometry for one immutable publisher checkpoint. The hybrid
//! pattern names individual operations, not pairs of attention and FFN blocks.

use crate::{Error, Result};
use serde_json::Value;

use std::collections::BTreeMap;

mod tensors;
#[cfg(test)]
mod tests;

pub const REPOSITORY: &str = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
pub const REVISION: &str = "001e8a39c5a0559a4da5683056bcc5547f0a2a18";
pub const PARAMS_SHA256: &str = "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297";
pub const TEKKEN_SHA256: &str = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c";

pub const NUM_LAYERS: usize = 72;
pub const HIDDEN_SIZE: usize = 3072;
pub const VOCAB_SIZE: usize = 262144;
pub const MAX_POSITION_EMBEDDINGS: usize = 1048576;
pub const RMS_NORM_EPS: f64 = 1e-5;
pub const RESIDUALS: usize = 3;
pub const NUM_HEADS: usize = 16;
pub const KV_HEADS: usize = 1;
pub const HEAD_DIM: usize = 256;
pub const INDEX_HEADS: usize = 4;
pub const INDEX_HEAD_DIM: usize = 128;
pub const INDEX_TOP_K: usize = 2048;
pub const GDP_HEADS: usize = 24;
pub const GDP_KEY_DIM: usize = 128;
pub const GDP_VALUE_DIM: usize = 64;
pub const HOUSEHOLDER_STEPS: usize = 3;
pub const CONV_KERNEL_SIZE: usize = 4;
pub const INTERMEDIATE_SIZE: usize = 12288;
pub const EXPERTS: usize = 512;
pub const ACTIVE_EXPERTS: usize = 10;
pub const EXPERT_LATENT: usize = 768;
pub const EXPERT_HIDDEN: usize = 4096;
pub const ROUTED_SCALE: f64 = 3.16;
pub const BLOCK_SIZE: usize = 32;
pub const MTP_DEPTH: usize = 3;
pub const VISION_HIDDEN_SIZE: usize = 2048;
pub const VISION_LAYERS: usize = 30;
pub const VISION_HEADS: usize = 16;
pub const VISION_INTERMEDIATE_SIZE: usize = 6144;
pub const IMAGE_SIZE: usize = 1540;
pub const PATCH_SIZE: usize = 14;
pub const SPATIAL_MERGE_SIZE: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    Gdp,
    SparseAttention,
    Dense,
    Moe,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    /// Safetensors storage type and dimensions, including packed nibbles.
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub(super) packed_mxfp4: bool,
}

impl TensorSpec {
    /// Unpacked dimensions for matrix consumers. Scale grids retain their physical shape.
    pub fn logical_shape(&self) -> Vec<usize> {
        let mut shape = self.shape.clone();
        if self.packed_mxfp4 {
            shape[1] *= 2;
        }
        shape
    }
}

/// Created only after checking the entire publisher config, including the
/// MTP-specific cache format and the per-layer indexer schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    layers: [Layer; NUM_LAYERS],
}

impl Config {
    /// Family dispatch only. A matching candidate still needs verification.
    pub fn recognizes(value: &Value) -> bool {
        // A truncated params.json must still reach strict validation instead
        // of being mistaken for an untagged Llama checkpoint.
        value.get("gdp").is_some()
            || (value.get("hybrid_layer_pattern").is_some() && value.get("dsa").is_some())
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if crate::sha256_bytes_hex(bytes) != PARAMS_SHA256 {
            return Err(Error::Load(
                "unexpected NemoChonk params.json digest".into(),
            ));
        }
        let value = serde_json::from_slice(bytes).map_err(|e| Error::Load(e.to_string()))?;
        Self::from_value(&value)
    }

    pub fn from_value(value: &Value) -> Result<Self> {
        let pinned: Value = serde_json::from_str(include_str!("config/params.json"))
            .expect("pinned NemoChonk parameters");
        if value != &pinned {
            return Err(Error::Load("unsupported NemoChonk parameters".into()));
        }
        let mut layers = [Layer::Gdp; NUM_LAYERS];
        let pattern = value["hybrid_layer_pattern"]
            .as_str()
            .filter(|s| s.len() == NUM_LAYERS)
            .ok_or_else(|| Error::Load("invalid NemoChonk hybrid schedule".into()))?;
        for (slot, code) in layers.iter_mut().zip(pattern.bytes()) {
            *slot = match code {
                b'M' => Layer::Gdp,
                b'*' => Layer::SparseAttention,
                b'-' => Layer::Dense,
                b'E' => Layer::Moe,
                _ => return Err(Error::Load("invalid NemoChonk hybrid layer".into())),
            };
        }
        Ok(Self { layers })
    }

    pub fn layers(&self) -> &[Layer; NUM_LAYERS] {
        &self.layers
    }

    pub fn tensors(&self) -> BTreeMap<String, TensorSpec> {
        tensors::inventory(self)
    }
}
