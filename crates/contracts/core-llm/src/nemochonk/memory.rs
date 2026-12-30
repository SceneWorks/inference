//! Single-lane admission for the sealed Nano model. Estimates count physical
//! tensors, not active parameters. Providers supply observed headroom after
//! subtracting allocator reserves and applying the operational memory cap.

use super::config::*;
use crate::{Error, Result};
use std::sync::OnceLock;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Backend {
    Mlx,
    Cuda,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LoadPlan {
    /// Transport payload before discarding consumed FP8 scale grids.
    pub source_bytes: u64,
    /// Both native loaders retain BF16 W8 containers and packed U8 routed banks.
    pub resident_bytes: u64,
    /// Includes source tensors and the largest simultaneous conversion group.
    pub peak_bytes: u64,
}

impl LoadPlan {
    pub fn admit(&self, available_bytes: u64) -> Result<()> {
        crate::admit_load_memory(self.peak_bytes, available_bytes)
    }
}

struct Layout {
    source: u64,
    consumed_scales: u64,
    largest_projection: u64,
    recurrent_layers: u64,
    sparse_layers: u64,
}

// Config accepts only the embedded, hash-checked schedule. Walk its full
// inventory once, including inactive experts, the image tower and the MTP bank.
fn layout() -> &'static Layout {
    static LAYOUT: OnceLock<Layout> = OnceLock::new();
    LAYOUT.get_or_init(|| {
        let config =
            Config::parse(include_bytes!("config/params.json")).expect("pinned Nano config");
        let count = |kind| {
            config
                .layers()
                .iter()
                .filter(|&&layer| layer == kind)
                .count() as u64
        };
        let mut layout = Layout {
            source: 0,
            consumed_scales: 0,
            largest_projection: 0,
            recurrent_layers: count(Layer::Gdp),
            sparse_layers: count(Layer::SparseAttention),
        };
        for (name, tensor) in config.tensors() {
            let elements = tensor.shape.iter().product::<usize>() as u64;
            let bytes = elements
                * match tensor.dtype {
                    "U8" => 1,
                    "BF16" => 2,
                    "F32" => 4,
                    _ => unreachable!("pinned physical dtype"),
                };
            layout.source += bytes;
            if name.ends_with(".qscale_weight") {
                layout.consumed_scales += bytes;
                layout.largest_projection =
                    layout.largest_projection.max(elements * BLOCK_SIZE as u64);
            }
        }
        layout
    })
}

pub fn load_plan(backend: Backend) -> Result<LoadPlan> {
    let layout = layout();
    let source_bytes = layout.source;
    let resident_bytes = source_bytes - layout.consumed_scales;
    let staging = match backend {
        Backend::Mlx => {
            // One bank: stacked transport plus normalized packed output and a
            // masking temporary. FP8 groups materialize up to eight BF16 results
            // beside temporary F32 widened, scaled, clipped and rounded values.
            let bank = (EXPERTS * EXPERT_HIDDEN * EXPERT_LATENT) as u64;
            let packing = 3 * (bank / 2 + bank / BLOCK_SIZE as u64);
            let rounding = layout.largest_projection * (8 * 2 + 4 * 4);
            packing.max(rounding)
        }
        Backend::Cuda => {
            // The uploader fills a bank one slot at a time and rounds one
            // projection directly to a second BF16 matrix in the device kernel.
            let slot = (EXPERT_HIDDEN * EXPERT_LATENT / 2) as u64;
            slot.max(layout.largest_projection * 2)
        }
    };
    Ok(LoadPlan {
        source_bytes,
        resident_bytes,
        peak_bytes: add(source_bytes, staging)?,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Request {
    pub backend: Backend,
    /// Actual rendered rows, already including image markers and row breaks.
    pub prompt_tokens: usize,
    pub max_new_tokens: u32,
    /// Total unmerged patch count, across every image in the request.
    pub image_patches: usize,
    /// Largest prefill chunk submitted to the decoder and output projection.
    pub chunk_tokens: usize,
    /// Number of speculative positions. Zero selects ordinary decoding.
    pub draft_tokens: usize,
    /// Additional adapter allocations not already charged to the loaded model.
    pub adapter_bytes: u64,
    /// Already resident prefix/cache allocations included in peak reporting.
    pub live_cache_bytes: u64,
    /// Backend-specific scratch beyond the named tensor workspaces.
    pub device_workspace_bytes: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RequestPlan {
    /// One full sequence, with all recurrent and sparse layers.
    pub cache_bytes: u64,
    pub workspace_bytes: u64,
    /// Additional headroom, excluding resident weights and already live cache.
    pub required_bytes: u64,
    live_cache_bytes: u64,
}

impl RequestPlan {
    /// Pass the provider's observed physical weight bytes after packing.
    pub fn peak_bytes(&self, resident_bytes: u64) -> Result<u64> {
        add(
            add(resident_bytes, self.live_cache_bytes)?,
            self.required_bytes,
        )
    }
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| Error::InvalidRequest("Nano memory estimate overflow".into()))
}

impl Request {
    /// Price proposed work without conflating positional support with device fit.
    pub fn plan(&self) -> Result<RequestPlan> {
        if self.prompt_tokens == 0
            || self.chunk_tokens == 0
            || self.draft_tokens > MTP_DEPTH
            || self.image_patches / SPATIAL_MERGE_SIZE.pow(2) > self.prompt_tokens
            || !self.image_patches.is_multiple_of(SPATIAL_MERGE_SIZE.pow(2))
        {
            return Err(Error::InvalidRequest(
                "invalid Nano request memory geometry".into(),
            ));
        }
        super::check_positions(self.prompt_tokens, self.max_new_tokens as usize)?;
        let positions = self.prompt_tokens + self.max_new_tokens as usize;
        if self.draft_tokens > MAX_POSITION_EMBEDDINGS - positions {
            return Err(Error::InvalidRequest(
                "Nano draft exceeds remaining context".into(),
            ));
        }
        let context = positions + self.draft_tokens;
        let cache_bytes = self.cache(context);
        // Keep both the in-flight sequence and the decoder's transactional fork
        // beside any previous prefix. A draft also keeps proposed and rollback
        // copies and the predictor's own shared sparse layer.
        let mut states = 2 * cache_bytes;
        if self.draft_tokens > 0 {
            states += 2 * (cache_bytes + self.sparse_layer(context));
        }
        let rows = self
            .prompt_tokens
            .min(self.chunk_tokens)
            .max(1 + self.draft_tokens);
        let decoder = self.decoder(context, rows);
        let vision = self.vision();
        let retained = (self.image_patches / SPATIAL_MERGE_SIZE.pow(2) * HIDDEN_SIZE * 2) as u64;
        let workspace_bytes = add(
            add(decoder.max(vision), retained)?,
            self.device_workspace_bytes,
        )?;
        let required_bytes = add(add(states, workspace_bytes)?, self.adapter_bytes)?;
        let plan = RequestPlan {
            cache_bytes,
            workspace_bytes,
            required_bytes,
            live_cache_bytes: self.live_cache_bytes,
        };
        plan.peak_bytes(0)?;
        Ok(plan)
    }

    /// Available bytes are fresh headroom beside weights and the live prefix.
    pub fn admit(&self, available_bytes: u64) -> Result<RequestPlan> {
        let plan = self.plan()?;
        crate::admit_request_memory_with_geometry(
            self.prompt_tokens,
            self.max_new_tokens,
            MAX_POSITION_EMBEDDINGS,
            plan.required_bytes,
            available_bytes,
        )?;
        Ok(plan)
    }

    fn sparse_layer(&self, context: usize) -> u64 {
        // MLX grows by whole 256-position blocks relative to the live offset.
        // Candle concatenates exactly. KV and the index key survive in BF16.
        let slots = match self.backend {
            Backend::Mlx => context + 255,
            Backend::Cuda => context,
        };
        (slots * (2 * KV_HEADS * HEAD_DIM + INDEX_HEAD_DIM) * 2) as u64
    }

    fn cache(&self, context: usize) -> u64 {
        let matrix = GDP_HEADS * GDP_KEY_DIM * GDP_VALUE_DIM * 4;
        // The MLX tail is a slice of the current concatenation and may pin its
        // entire backing tile. Candle explicitly calls force_contiguous().
        let history_rows = match self.backend {
            Backend::Mlx => {
                CONV_KERNEL_SIZE - 1 + self.prompt_tokens.min(self.chunk_tokens).min(128)
            }
            Backend::Cuda => CONV_KERNEL_SIZE - 1,
        };
        let fir = history_rows
            * GDP_HEADS
            * (GDP_KEY_DIM + HOUSEHOLDER_STEPS * (GDP_KEY_DIM + GDP_VALUE_DIM));
        // The recurrent state is FP32. The MLX FIR receives widened inputs,
        // while CUDA retains the BF16 history before its FP32 convolution.
        let history = fir
            * match self.backend {
                Backend::Mlx => 4,
                Backend::Cuda => 2,
            };
        let layout = layout();
        layout.recurrent_layers * (matrix + history) as u64
            + layout.sparse_layers * self.sparse_layer(context)
    }

    fn decoder(&self, context: usize, rows: usize) -> u64 {
        // The two providers process at most 128 token rows per layer.
        let tile = rows.min(128);
        let retained = rows as u64 * HIDDEN_SIZE as u64 * 2 * 3; // embeddings, chunk outputs and join
        let residuals = tile * RESIDUALS * HIDDEN_SIZE * 4 * 3;
        let projections =
            GDP_HEADS * (GDP_KEY_DIM + HOUSEHOLDER_STEPS * (GDP_KEY_DIM + GDP_VALUE_DIM));
        let recurrent = tile * projections * 4 * 6; // FIR, normalization, expanded steps
        let experts = tile * ACTIVE_EXPERTS * (EXPERT_HIDDEN + EXPERT_LATENT) * 4 * 4;
        let dense = tile * INTERMEDIATE_SIZE * 4 * 4;
        let sparse = self.sparse_workspace(context, tile);
        // One FP32 vocabulary tile and both partial and concatenated logits.
        let head = (16_384 * HIDDEN_SIZE * 4) as u64 + rows as u64 * VOCAB_SIZE as u64 * 4 * 2;
        let block = recurrent.max(experts).max(dense).max(sparse) as u64;
        // Metal takes one trunk projection at a time through FP32. Its largest
        // matrix is a dense 3072 x 12288 map, with one tile of input and output.
        let widened = match self.backend {
            Backend::Mlx => {
                4 * (HIDDEN_SIZE * INTERMEDIATE_SIZE + tile * (HIDDEN_SIZE + INTERMEDIATE_SIZE))
            }
            Backend::Cuda => 0,
        };
        retained + residuals as u64 + (block + widened as u64).max(head)
    }

    fn sparse_workspace(&self, context: usize, rows: usize) -> usize {
        let retained = INDEX_TOP_K.min(context);
        // MLX sorts a full prefix, keeping at most 2^20 row/key pairs.
        // CUDA folds each new tile into a running top-k via a 2k sort.
        let (rank_rows, columns, gathered) = match self.backend {
            Backend::Mlx => (rows.min(((1 << 20) / context).clamp(1, 16)), context, 16),
            Backend::Cuda => (rows, 2 * retained, 8),
        };
        let index = columns * INDEX_HEAD_DIM * 4;
        let ranking = rank_rows * columns * (INDEX_HEADS * 3 + 8) * 4;
        let kv = rows.min(gathered) * retained * (HEAD_DIM * 2 * (2 + 4) + NUM_HEADS * 4 * 4);
        // A growing sparse layer may hold both its concatenation and old storage.
        index + ranking + kv + self.sparse_layer(context) as usize
    }

    fn vision(&self) -> u64 {
        // Each encoder runs one image at a time. Keep all decoded pixels,
        // bounding the largest encoder layer by the maximum legal patch grid.
        let patches = self.image_patches.min((IMAGE_SIZE / PATCH_SIZE).pow(2));
        let pixels = self.image_patches as u64 * PATCH_SIZE.pow(2) as u64 * 3 * 4;
        let tower = patches * (VISION_HIDDEN_SIZE * 12 + VISION_INTERMEDIATE_SIZE * 4) * 4;
        let plane = (VISION_HEADS * patches * patches).min(16 * 1024 * 1024);
        pixels + (tower + plane * (4 + 4 + 2)) as u64
    }
}
