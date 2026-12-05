//! The vision encoder a loaded Qwen-VL model encodes images with, which a Qwen4 model reads from
//! its snapshot when it is first needed and frees again when a request needs the room.

use std::path::PathBuf;
use std::sync::Arc;

use candle_layers::attention::CONSTRAINED_ATTN_SCORES_BUDGET;

use super::*;

/// The module a Qwen snapshot stores its vision encoder under.
const VISION_PREFIX: &str = "model.visual";

/// Whether a snapshot's tensor belongs to its vision encoder.
pub(super) fn is_vision_tensor(name: &str) -> bool {
    name.strip_prefix(VISION_PREFIX)
        .is_some_and(|rest| rest.starts_with('.'))
}

/// The most attention scores an encoder computes at once for a request short of memory
/// ([`SmallPieces`]): 50 MB of them where [`CONSTRAINED_ATTN_SCORES_BUDGET`] is 800 MB.
const SMALL_ATTN_SCORES: usize = 4 * 1024 * 1024;

/// The encoder of a loaded model.
pub(super) struct VisionTower {
    config: Qwen35VisionConfig,
    attention_scores: usize,
    /// Where the encoder is read from; `None` for one that stays loaded.
    source: Option<TowerSource>,
    loaded: Mutex<Option<Arc<Qwen35VisionModel>>>,
}

struct TowerSource {
    dir: PathBuf,
    device: Device,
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

    /// The encoder of the Qwen4 snapshot in `dir`, not read yet. `None` when the snapshot has none;
    /// an incomplete one is refused.
    pub(super) fn on_demand(
        dir: &Path,
        device: &Device,
        config: &Qwen35VisionConfig,
    ) -> CoreResult<Option<Self>> {
        let mut tensors = snapshot_tensor_headers(dir)?;
        tensors.retain(|name, _| is_vision_tensor(name));
        if tensors.is_empty() {
            return Ok(None);
        }
        let mut missing = Qwen35VisionModel::required_keys(VISION_PREFIX, config);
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
        Ok(Some(Self {
            config: config.clone(),
            attention_scores: CONSTRAINED_ATTN_SCORES_BUDGET as usize,
            source: Some(TowerSource {
                dir: dir.to_path_buf(),
                device: device.clone(),
                resident: elements * DType::F32.size_in_bytes() as u64,
            }),
            loaded: Mutex::new(None),
        }))
    }

    pub(super) fn config(&self) -> &Qwen35VisionConfig {
        &self.config
    }

    /// The most attention scores the encoder computes at once for a request of this thread.
    pub(super) fn attention_scores(&self) -> usize {
        if SmallPieces::active() {
            self.attention_scores.min(SMALL_ATTN_SCORES)
        } else {
            self.attention_scores
        }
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

    /// Device bytes [`Self::get`] adds: the encoder's, unless it is loaded.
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
    pub(super) fn get(&self) -> CoreResult<Arc<Qwen35VisionModel>> {
        let mut slot = self.slot();
        if let Some(tower) = &*slot {
            return Ok(tower.clone());
        }
        let source = self.source.as_ref().ok_or_else(|| {
            CoreError::Load("qwen-vl vision: the encoder has nowhere to load from".into())
        })?;
        let tower = Arc::new(source.read(&self.config).map_err(to_core)?);
        *slot = Some(tower.clone());
        Ok(tower)
    }

    /// Free an encoder that can be read again.
    pub(super) fn release(&self) {
        if self.source.is_some() {
            *self.slot() = None;
        }
    }

    fn slot(&self) -> std::sync::MutexGuard<'_, Option<Arc<Qwen35VisionModel>>> {
        self.loaded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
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
    /// Read on the host and cast there to the f32 the encoder computes in, so the device never
    /// holds a tensor twice.
    fn read(&self, config: &Qwen35VisionConfig) -> crate::Result<Qwen35VisionModel> {
        let stored =
            Weights::from_dir_without(&self.dir, &Device::Cpu, |name| !is_vision_tensor(name))?;
        let tensors = stored
            .try_into_map()?
            .into_iter()
            .map(|(name, tensor)| {
                let tensor = tensor.to_dtype(DType::F32)?.to_device(&self.device)?;
                Ok((name, tensor))
            })
            .collect::<candle_core::Result<_>>()?;
        Qwen35VisionModel::from_weights(
            &Weights::from_map(tensors, self.device.clone()),
            VISION_PREFIX,
            config.clone(),
        )
    }
}
