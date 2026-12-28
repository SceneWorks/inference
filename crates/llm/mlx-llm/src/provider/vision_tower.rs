//! The vision encoder a loaded MLX Qwen-VL model encodes images with, which a staged model reads
//! from its snapshot when it is first needed and frees again after visual encoding or when a
//! request needs the room (`SW-7429` / `OPT-2`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use serde_json::Value;

use super::*;
use crate::models::qwen35::qwen4::SmallPieces;

/// The module a standard Qwen-VL snapshot stores its vision encoder under.
const VISION_PREFIX: &str = "model.visual";

/// The module a Prism/Bonsai MLX VLM snapshot stores its vision encoder under.
const PRISM_VISION_PREFIX: &str = "vision_tower";

/// Whether a snapshot's tensor belongs to a vision encoder stored under `prefix`.
pub(super) fn is_vision_tensor_for(name: &str, prefix: &str) -> bool {
    name.strip_prefix(prefix)
        .is_some_and(|rest| rest.starts_with('.'))
}

/// Whether a snapshot's tensor belongs to its standard `model.visual.*` vision encoder.
#[allow(dead_code)]
pub(super) fn is_vision_tensor(name: &str) -> bool {
    is_vision_tensor_for(name, VISION_PREFIX)
}

/// Whether a snapshot's tensor belongs to any Qwen-VL / Prism vision encoder (`model.visual.*` or
/// `vision_tower.*`).
#[allow(dead_code)]
pub(super) fn is_any_vision_tensor(name: &str) -> bool {
    is_vision_tensor_for(name, VISION_PREFIX) || is_vision_tensor_for(name, PRISM_VISION_PREFIX)
}

/// Which on-disk layout an on-demand MLX Qwen-VL vision tower loads with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VisionTowerLayout {
    /// Standard Qwen3.5 / Qwen3.8 / Qwen3-VL / Qwen4 checkpoint (`model.visual.*`).
    Standard,
    /// SenseNova-Loop checkpoint (`model.visual.*`, BF16 frozen-HF profile).
    SenseNovaLoop,
    /// Prism/Bonsai MLX checkpoint (`vision_tower.*`, channels-last Conv3d).
    PrismMlx,
}

impl VisionTowerLayout {
    pub(super) fn prefix(self) -> &'static str {
        match self {
            Self::Standard | Self::SenseNovaLoop => VISION_PREFIX,
            Self::PrismMlx => PRISM_VISION_PREFIX,
        }
    }
}

/// The vision encoder of a loaded MLX Qwen-VL provider.
pub(super) struct VisionTower {
    config: Qwen35VisionConfig,
    /// Where the encoder is read from; `None` for one that stays loaded.
    source: Option<TowerSource>,
    loaded: RefCell<Option<Rc<Qwen35VisionModel>>>,
}

struct TowerSource {
    shards: Vec<PathBuf>,
    layout: VisionTowerLayout,
    /// Stored bytes of the encoder tensors, used to bound on-demand load room.
    resident: u64,
}

/// Select only the files carrying the requested encoder and count its
/// resident bytes from headers, before allocating any model arrays.
pub(super) fn vision_shards(
    all_shards: Vec<PathBuf>,
    includes: impl Fn(&str) -> bool,
) -> CoreResult<(Vec<PathBuf>, HashMap<String, u64>)> {
    let mut vision_shards = Vec::new();
    let mut tensors: HashMap<String, u64> = HashMap::new();
    for shard in all_shards {
        let shard_headers =
            crate::load_memory::snapshot_header_bytes(std::slice::from_ref(&shard))?;
        let mut has_vision = false;
        for (name, bytes) in shard_headers {
            if includes(&name) {
                has_vision = true;
                tensors.insert(name, bytes);
            }
        }
        if has_vision {
            vision_shards.push(shard);
        }
    }
    Ok((vision_shards, tensors))
}

impl VisionTower {
    /// An encoder that stays loaded for as long as its model.
    pub(super) fn resident(tower: Qwen35VisionModel) -> Self {
        Self {
            config: tower.config().clone(),
            source: None,
            loaded: RefCell::new(Some(Rc::new(tower))),
        }
    }

    /// The encoder of the Qwen-VL snapshot in `dir` under `layout`, not read yet. `None` when the
    /// snapshot has no vision tensors under that layout's prefix; an incomplete one is refused
    /// eagerly from headers without loading any tensor payload.
    pub(super) fn on_demand_with(
        dir: &Path,
        config_val: &Value,
        config: &Qwen35VisionConfig,
        layout: VisionTowerLayout,
    ) -> CoreResult<Option<Self>> {
        let prefix = layout.prefix();
        let all_shards =
            crate::sensenova_snapshot::configured_shards(dir, config_val).map_err(to_core)?;
        let (vision_shards, tensors) =
            vision_shards(all_shards, |name| is_vision_tensor_for(name, prefix))?;
        if tensors.is_empty() {
            return Ok(None);
        }
        let mut missing = Qwen35VisionModel::required_keys(prefix, config);
        missing.retain(|key| !tensors.contains_key(key));
        if !missing.is_empty() {
            return Err(CoreError::Load(format!(
                "the snapshot's vision encoder is incomplete; missing {}",
                missing.join(", ")
            )));
        }
        let resident = tensors.values().copied().sum();
        Ok(Some(Self {
            config: config.clone(),
            source: Some(TowerSource {
                shards: vision_shards,
                layout,
                resident,
            }),
            loaded: RefCell::new(None),
        }))
    }

    pub(super) fn config(&self) -> &Qwen35VisionConfig {
        &self.config
    }

    /// The active attention-score cap when [`SmallPieces`] is enabled, or `None` for full-frame
    /// vision attention.
    pub(super) fn attention_scores(&self) -> Option<usize> {
        SmallPieces::vision_attn_scores_cap()
    }

    /// Whether the vision encoder tensors are currently resident in memory.
    pub(super) fn is_loaded(&self) -> bool {
        self.loaded.borrow().is_some()
    }

    /// Bytes [`Self::get`] adds: the encoder's resident bytes, unless already loaded.
    pub(super) fn load_bytes(&self) -> u64 {
        match &self.source {
            Some(source) if self.loaded.borrow().is_none() => source.resident,
            _ => 0,
        }
    }

    /// Bytes [`Self::release`] frees; `None` for a resident encoder that cannot be released.
    pub(super) fn freeable_bytes(&self) -> Option<u64> {
        let source = self.source.as_ref()?;
        Some(self.loaded.borrow().as_ref().map_or(0, |_| source.resident))
    }

    /// The encoder, read from the snapshot unless it is already loaded.
    pub(super) fn get(&self) -> CoreResult<Rc<Qwen35VisionModel>> {
        if let Some(tower) = self.loaded.borrow().as_ref() {
            return Ok(tower.clone());
        }
        let source = self.source.as_ref().ok_or_else(|| {
            CoreError::Load("qwen-vl vision: the encoder has nowhere to load from".into())
        })?;
        let tower = Rc::new(source.read(&self.config).map_err(to_core)?);
        *self.loaded.borrow_mut() = Some(tower.clone());
        Ok(tower)
    }

    /// Free an on-demand encoder and return its freed buffers to MLX's allocator cache.
    pub(super) fn release(&self) {
        if self.source.is_some() {
            let had = self.loaded.borrow_mut().take().is_some();
            if had {
                mlx_rs::memory::clear_cache();
            }
        }
    }

    /// RAII guard that releases an on-demand encoder and clears MLX's buffer cache on drop
    /// (both success and error/unwind). Callers on the success path must materialize any
    /// lazy visual output arrays before dropping the guard.
    pub(super) fn release_guard(&self) -> VisionReleaseGuard<'_> {
        VisionReleaseGuard { tower: self }
    }
}

/// RAII guard ensuring [`VisionTower::release`] and [`mlx_rs::memory::clear_cache`] run on both
/// success and error paths.
pub(super) struct VisionReleaseGuard<'a> {
    tower: &'a VisionTower,
}

impl Drop for VisionReleaseGuard<'_> {
    fn drop(&mut self) {
        self.tower.release();
        mlx_rs::memory::clear_cache();
    }
}

impl TowerSource {
    fn read(&self, config: &Qwen35VisionConfig) -> crate::error::Result<Qwen35VisionModel> {
        let prefix = self.layout.prefix();
        let weights =
            Weights::from_selected_shards(&self.shards, |name| is_vision_tensor_for(name, prefix))?;
        match self.layout {
            VisionTowerLayout::Standard => {
                Qwen35VisionModel::from_weights(&weights, prefix, config.clone())
            }
            VisionTowerLayout::SenseNovaLoop => {
                Qwen35VisionModel::from_sensenova_weights(&weights, prefix, config.clone())
            }
            VisionTowerLayout::PrismMlx => {
                Qwen35VisionModel::from_mlx_weights(&weights, prefix, config.clone())
            }
        }
    }
}
