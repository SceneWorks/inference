//! The vision encoder a loaded Qwen-VL model encodes images with, which a staged model reads from
//! its snapshot when it is first needed and frees again when a request needs the room or runs in
//! sequential residency (`SW-7429` / `OPT-2`).

use std::path::PathBuf;
use std::sync::Arc;

use candle_layers::attention::CONSTRAINED_ATTN_SCORES_BUDGET;

use super::*;
use crate::models::glimmer_vision;
use core_llm::adapter::glimmer::Base;
use core_llm::glimmer;
pub(super) type GlimmerTower =
    VisionTower<(glimmer::Config, Base, Option<Arc<super::PackedGlimmer>>), glimmer_vision::Vision>;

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
pub(super) fn is_vision_tensor(name: &str) -> bool {
    is_vision_tensor_for(name, VISION_PREFIX)
}

/// Whether a snapshot's tensor belongs to any Qwen-VL / Prism vision encoder (`model.visual.*` or
/// `vision_tower.*`).
pub(super) fn is_any_vision_tensor(name: &str) -> bool {
    is_vision_tensor_for(name, VISION_PREFIX) || is_vision_tensor_for(name, PRISM_VISION_PREFIX)
}

/// Which on-disk layout and compute dtype an on-demand Qwen-VL vision tower loads with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VisionTowerLayout {
    /// Standard Qwen3.5 / Qwen3.8 / Qwen3-VL / Qwen4 checkpoint (`model.visual.*`, cast to F32).
    Standard,
    /// SenseNova-Loop checkpoint (`model.visual.*`, loaded from Loop release shards at compute dtype).
    SenseNovaLoop,
    /// Prism/Bonsai MLX checkpoint (`vision_tower.*`, channels-last Conv3d, cast to F32).
    PrismMlx,
}

impl VisionTowerLayout {
    pub(super) fn prefix(self) -> &'static str {
        match self {
            Self::Standard | Self::SenseNovaLoop => VISION_PREFIX,
            Self::PrismMlx => PRISM_VISION_PREFIX,
        }
    }

    fn resident_dtype(self, device: &Device) -> DType {
        match self {
            Self::Standard | Self::PrismMlx => DType::F32,
            Self::SenseNovaLoop => crate::device::compute_dtype(device),
        }
    }
}

/// The encoder of a loaded model.
pub(super) struct VisionTower<C = Qwen35VisionConfig, T = Qwen35VisionModel> {
    config: C,
    attention_scores: usize,
    /// Where the encoder is read from; `None` for one that stays loaded.
    source: Option<TowerSource>,
    loaded: Mutex<Option<Arc<T>>>,
}

struct TowerSource {
    dir: PathBuf,
    device: Device,
    layout: VisionTowerLayout,
    /// Bytes of the loaded encoder, which is also the most its load holds on the device.
    resident: u64,
}

impl VisionTower {
    /// An encoder that stays loaded for as long as its model.
    pub(super) fn resident(tower: Qwen35VisionModel) -> Self {
        Self {
            config: tower.config().clone(),
            attention_scores: tower.attention_scores(),
            source: None,
            loaded: Mutex::new(Some(Arc::new(tower))),
        }
    }

    /// The encoder of the standard Qwen-VL snapshot in `dir`, not read yet. `None` when the
    /// snapshot has none; an incomplete one is refused.
    pub(super) fn on_demand(
        dir: &Path,
        device: &Device,
        config: &Qwen35VisionConfig,
    ) -> CoreResult<Option<Self>> {
        Self::on_demand_with(dir, device, config, VisionTowerLayout::Standard)
    }

    /// The encoder of the Qwen-VL snapshot in `dir` under `layout`, not read yet. `None` when the
    /// snapshot has no vision tensors under that layout's prefix; an incomplete one is refused.
    pub(super) fn on_demand_with(
        dir: &Path,
        device: &Device,
        config: &Qwen35VisionConfig,
        layout: VisionTowerLayout,
    ) -> CoreResult<Option<Self>> {
        let prefix = layout.prefix();
        let mut tensors = match layout {
            VisionTowerLayout::SenseNovaLoop => {
                snapshot_tensor_headers_for_shards(&crate::sensenova_loop::shards(dir))?
            }
            VisionTowerLayout::Standard | VisionTowerLayout::PrismMlx => {
                snapshot_tensor_headers(dir)?
            }
        };
        tensors.retain(|name, _| is_vision_tensor_for(name, prefix));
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
        let elements: u64 = tensors
            .values()
            .map(|t| t.shape.iter().map(|&d| d as u64).product::<u64>())
            .sum();
        let dtype = layout.resident_dtype(device);
        Ok(Some(Self {
            config: config.clone(),
            attention_scores: CONSTRAINED_ATTN_SCORES_BUDGET as usize,
            source: Some(TowerSource {
                dir: dir.to_path_buf(),
                device: device.clone(),
                layout,
                resident: elements * dtype.size_in_bytes() as u64,
            }),
            loaded: Mutex::new(None),
        }))
    }

    pub(super) fn config(&self) -> &Qwen35VisionConfig {
        &self.config
    }

    /// The most attention scores the encoder computes at once for a request of this thread.
    pub(super) fn attention_scores(&self) -> usize {
        SmallPieces::attn_scores_cap(self.attention_scores)
    }

    /// The bytes encoding `tokens` visual tokens needs beside the encoder, with the `pixels` bytes
    /// they are made of. `None` on overflow.
    pub(super) fn workspace_bytes(&self, tokens: usize, pixels: u64) -> Option<u64> {
        let cfg = &self.config;
        let dim = |n: i32| n.max(0) as u64;
        let layers = (cfg.depth + cfg.deepstack_visual_indexes.len() + 2) as u64;
        let activations = (tokens as u64)
            .checked_mul(dim(cfg.hidden_size))?
            .checked_mul(layers)?
            .checked_mul(4)?;
        // The tower attends over unmerged patches, not the merged language tokens.
        // Pricing all frames together is conservative even when attention is frame-local.
        let merge = cfg.spatial_merge_size.max(1) as u64;
        let patches = (tokens as u64).checked_mul(merge)?.checked_mul(merge)?;
        // A block computes a tile of the scores at a time, of one patch's row at least.
        let row = patches.checked_mul(dim(cfg.num_heads))?;
        let attention = row
            .checked_mul(patches)?
            .min(row.max(self.attention_scores() as u64))
            .checked_mul(12)?;
        let mlp = patches
            .checked_mul(dim(cfg.intermediate_size))?
            .checked_mul(12)?;
        pixels
            .checked_add(activations)?
            .checked_add(attention)?
            .checked_add(mlp)
    }

    /// What describing a picture ([`core_llm::DESCRIBED_PICTURE_SIDE`]) needs: the encoder and its
    /// workspace. It is freed before the prompt runs, which needs less than that.
    fn describe_bytes(&self) -> Option<u64> {
        let side = core_llm::DESCRIBED_PICTURE_SIDE;
        let token = (self.config.patch_size * self.config.spatial_merge_size).max(1) as usize;
        let workspace = self.workspace_bytes((side / token).pow(2), (side * side * 12) as u64)?;
        self.load_bytes().checked_add(workspace)
    }

    pub(super) fn get(&self) -> CoreResult<Arc<Qwen35VisionModel>> {
        self.get_or_read(|src| src.read(&self.config))
    }
}

impl GlimmerTower {
    pub(super) fn glimmer(
        dir: &Path,
        device: &Device,
        config: glimmer::Config,
        base: Base,
        packed: Option<&Arc<super::PackedGlimmer>>,
        resident: Option<&Weights>,
    ) -> CoreResult<Self> {
        let loaded = resident
            .map(|weights| glimmer_vision::Vision::load(weights, config).map(Arc::new))
            .transpose()
            .map_err(to_core)?;
        let source = loaded.is_none().then(|| TowerSource {
            dir: dir.to_owned(),
            device: device.clone(),
            layout: VisionTowerLayout::Standard,
            resident: packed.map_or_else(
                || {
                    config
                        .tensors()
                        .into_iter()
                        .filter(|(k, _)| glimmer_vision::is_vision(k))
                        .map(|(_, (_, shape))| shape.iter().product::<usize>() as u64 * 2)
                        .sum()
                },
                |p| p.plan.layout().vision,
            ),
        });
        Ok(Self {
            config: (config, base, packed.filter(|_| loaded.is_none()).cloned()),
            attention_scores: 0,
            source,
            loaded: Mutex::new(loaded),
        })
    }

    pub(super) fn get_glimmer(&self) -> CoreResult<Arc<glimmer_vision::Vision>> {
        self.get_or_read(|src| {
            let (config, base, packed) = &self.config;
            if let Some(source) = packed {
                let weights =
                    source.load(&src.device, |c| c == glimmer::source::Component::Vision)?;
                return glimmer_vision::Vision::load(&weights, *config);
            }
            let check = || {
                base.ensure_unchanged()
                    .map_err(|e| crate::Error::Config(e.to_string()))
            };
            check()?;
            let weights = Weights::from_shards_without(
                base.shards().map(Path::to_owned).collect(),
                &src.device,
                &|name| !glimmer_vision::is_vision(name),
            )?;
            check()?;
            glimmer_vision::Vision::load(&weights, *config)
        })
    }

    /// Retain the validated PEFT seals alongside the target seals for staged reads.
    pub(super) fn bind_adapter_base(&mut self, base: Base) -> CoreResult<()> {
        let target = self.base();
        target.ensure_unchanged()?;
        base.ensure_unchanged()?;
        if target.variant() != base.variant()
            || target.config_sha256() != base.config_sha256()
            || !target.shards().eq(base.shards())
        {
            return Err(core_llm::Error::Load(
                "Glimmer adapter base changed during load".into(),
            ));
        }
        self.config.1 = base;
        Ok(())
    }

    pub(super) fn base(&self) -> &Base {
        &self.config.1
    }
    pub(super) fn ensure_unchanged(&self) -> CoreResult<()> {
        self.base().ensure_unchanged()
    }
}

impl<C, T> VisionTower<C, T> {
    /// Additional device bytes needed by an encoder that is not loaded yet.
    pub(super) fn load_bytes(&self) -> u64 {
        match &self.source {
            Some(source) if self.slot().is_none() => source.resident,
            _ => 0,
        }
    }

    /// Device bytes [`Self::release`] frees; `None` for an encoder that stays loaded.
    pub(super) fn freeable_bytes(&self) -> Option<u64> {
        let source = self.source.as_ref()?;
        Some(self.slot().as_ref().map_or(0, |_| source.resident))
    }

    /// The encoder, read from the snapshot unless it is loaded.
    fn get_or_read(
        &self,
        read: impl FnOnce(&TowerSource) -> crate::Result<T>,
    ) -> CoreResult<Arc<T>> {
        let mut slot = self.slot();
        if let Some(tower) = &*slot {
            return Ok(tower.clone());
        }
        let source = self.source.as_ref().ok_or_else(|| {
            CoreError::Load("vision: the encoder has nowhere to load from".into())
        })?;
        let tower = Arc::new(read(source).map_err(to_core)?);
        *slot = Some(tower.clone());
        Ok(tower)
    }

    /// Free an encoder that can be read again.
    pub(super) fn release(&self) {
        if self.source.is_some() {
            *self.slot() = None;
        }
    }

    /// RAII guard that synchronizes `device` and frees an on-demand encoder on both success
    /// ([`VisionReleaseGuard::finish`]) and error/unwind (`Drop`).
    pub(super) fn release_guard<'a>(&'a self, device: &'a Device) -> VisionReleaseGuard<'a, C, T> {
        VisionReleaseGuard {
            tower: self,
            device,
            disarmed: false,
        }
    }

    fn slot(&self) -> std::sync::MutexGuard<'_, Option<Arc<T>>> {
        self.loaded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// RAII guard that synchronizes `device` and calls [`VisionTower::release`] on both success
/// ([`Self::finish`]) and error/unwind (`Drop`).
pub(super) struct VisionReleaseGuard<'a, C, T> {
    tower: &'a VisionTower<C, T>,
    device: &'a Device,
    disarmed: bool,
}

impl<C, T> VisionReleaseGuard<'_, C, T> {
    pub(super) fn finish(mut self) -> CoreResult<()> {
        let sync = sync_device(self.device);
        self.tower.release();
        self.disarmed = true;
        sync.map_err(|e| to_core(e.into()))
    }
}

impl<C, T> Drop for VisionReleaseGuard<'_, C, T> {
    fn drop(&mut self) {
        if !self.disarmed {
            let _ = sync_device(self.device);
            self.tower.release();
        }
    }
}

/// What the Qwen4 snapshot in `dir` needs free once it is loaded to describe a picture
/// ([`VisionTower::describe_bytes`]); `0` without an encoder.
pub(super) fn describe_bytes(dir: &Path, device: &Device, config: &Value) -> CoreResult<u64> {
    // The load also takes a config that describes no encoder for a text model's.
    let Ok(vision) = Qwen35VisionConfig::from_json(config) else {
        return Ok(0);
    };
    VisionTower::on_demand(dir, device, &vision)?.map_or(Ok(0), |tower| {
        tower
            .describe_bytes()
            .ok_or_else(|| CoreError::Load("the snapshot's vision encoder is too large".into()))
    })
}

impl TowerSource {
    /// Read on the host and cast there to the dtype the encoder computes in, so the device never
    /// holds a tensor twice.
    fn read(&self, config: &Qwen35VisionConfig) -> crate::Result<Qwen35VisionModel> {
        let prefix = self.layout.prefix();
        let dtype = self.layout.resident_dtype(&self.device);
        let stored = match self.layout {
            VisionTowerLayout::SenseNovaLoop => Weights::from_shards_without(
                crate::sensenova_loop::shards(&self.dir),
                &Device::Cpu,
                &|name| !is_vision_tensor_for(name, prefix),
            )?,
            VisionTowerLayout::Standard | VisionTowerLayout::PrismMlx => {
                Weights::from_dir_without(&self.dir, &Device::Cpu, |name| {
                    !is_vision_tensor_for(name, prefix)
                })?
            }
        };
        let tensors = stored
            .try_into_map()?
            .into_iter()
            .map(|(name, tensor)| {
                let tensor = tensor.to_dtype(dtype)?.to_device(&self.device)?;
                Ok((name, tensor))
            })
            .collect::<candle_core::Result<_>>()?;
        let weights = Weights::from_map(tensors, self.device.clone());
        match self.layout {
            VisionTowerLayout::Standard => {
                Qwen35VisionModel::from_weights(&weights, prefix, config.clone())
            }
            VisionTowerLayout::SenseNovaLoop => {
                Qwen35VisionModel::from_weights_dtype(&weights, prefix, config.clone(), dtype)
            }
            VisionTowerLayout::PrismMlx => {
                Qwen35VisionModel::from_mlx_weights(&weights, prefix, config.clone())
            }
        }
    }
}
