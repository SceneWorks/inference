//! The H3-Image **training memory estimate** on candle/CUDA (SW-7098), computed the way inference
//! admission computes a render's ([`crate::image_memory_strategy::admission`]): the same
//! header-read weight facts ([`ImageMemoryFacts::resolve`]), the same rung-4 selection the trainer
//! runs every inference phase at, the same separate GPU and host columns per phase, and the same
//! rule that the peak is the **largest phase** (each phase releases its component and synchronizes
//! before the next maps). The GPU column is compared with the device's training budget, as
//! admission compares a render's.
//!
//! | phase | priced as |
//! | --- | --- |
//! | conditioning | inference admission's own vision-tower / conditioning / reference-encode phases for each item at rung 4, plus the cache built so far |
//! | latents | the VAE encoder's tiled encode of the largest target (admission's own tiled-encode term), plus the cache |
//! | train | [`gen_core_train::h3_image::train_step_bytes`] (one streamed block or, resident, every block body; every block input; one block's backward) plus candle's float32 attention operands and allocator slack, plus the cache, plus the frozen training adapter ([`TrainingAdapterBytes`]: every factor resident, or the trunk share and one block's window streamed; its retained forward rows); host: the runtime-format DiT stack the load builds (and the streamed route keeps, with the adapter's block share) |
//! | preview | inference admission's whole-render peak at rung 4 for the preview request, plus the training state that stays resident through it |
//!
//! Every number is DERIVED (structural counts over the staged tier's headers and the request's
//! shapes), never measured; the family's measured anchors are taken once at the end of the feature.

use candle_gen::gen_core::h3_image as contract;
use candle_gen::gen_core::{
    Error, LoadSpec, MemoryBudget, MemoryNumericTier, MemoryProviderContract, MemorySelection,
    MemoryStrategy, Result,
};

use gen_core_train::h3_image::{
    train_step_bytes, DitGeometry, DitWeightBytes, TrainStepBytes, TrainStepShape,
    TrainingAdapterBytes, TRAINER_ID,
};

use crate::image_memory_strategy::admission::{
    estimate, ladder, ImageMemoryEstimate, ImageMemoryFacts, ImagePhase, ImageRequestShape,
};

/// Float32 score-shaped tensors an **unbounded** composable attention would hold per block beyond
/// the activation-width ones [`train_step_bytes`] counts: the scores, the max-shifted scores, their
/// exponent and the float32 probabilities. Priced only when `chunked_attention` is off.
pub const F32_SCORE_BUFFERS: u64 = 4;
/// Float32 `[S, heads·head_dim]` tensors the bounded training attention keeps per live block: its
/// q / k / v operands taken to float32 and its float32 output ([`crate::nn`]'s
/// `differentiable_sdpa`), which its reference owner retains in place of any score.
pub const F32_ATTENTION_OPERANDS: u64 = 4;

/// Heads whose `[S, S]` scores cover one training attention tile over `seq_len` rows: the
/// reference owner's [`candle_gen::fused_attention::TRAINING_SCORE_TILE_ELEMENTS`] bound, rounded
/// UP to whole heads so the shared envelope's chunk arrays over-cover the tile, at least one.
pub fn training_attention_heads_per_chunk(seq_len: u64) -> u64 {
    let heads = DitGeometry::SHIPPED.heads;
    let per_head = seq_len.saturating_mul(seq_len).max(1);
    candle_gen::fused_attention::TRAINING_SCORE_TILE_ELEMENTS
        .div_ceil(per_head)
        .clamp(1, heads)
}

/// The conditioner's output width (Qwen3-VL-32B's layer-50 hidden state).
const TEXT_DIM: u64 = 5120;
/// Headroom for the CUDA caching allocator's fragmentation around one block's backward.
const ALLOCATOR_SLACK_BYTES: u64 = 1 << 30;

/// One dataset item as the estimate sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainingItemShape {
    /// The target's training canvas `(width, height)` at the run's largest edge.
    pub canvas: (u32, u32),
    /// Caption tokens after the 4096-token truncation.
    pub caption_tokens: u32,
    /// Each reference's original `(width, height)`; empty for a captioned item.
    pub references: Vec<(u32, u32)>,
}

/// The run-level settings the estimate reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainingRunShape {
    pub items: Vec<TrainingItemShape>,
    /// Bucket edges: every item is cached once per edge.
    pub edges: u32,
    /// Activation width (2 bf16, 4 f32).
    pub width: u64,
    pub trainable_elements: u64,
    pub optimizer_state_per_element: u64,
    /// LoKr vec-trick intermediate elements per sequence row: the largest block's (streamed) and
    /// all blocks' (resident). Candle never forms a dense `[out, in]` delta.
    pub lokr_rows_block_max: u64,
    pub lokr_rows_total: u64,
    /// Token-refiner blocks the run trains (SW-F369): their forward over the caption rows is
    /// retained whole every step, whatever the block residency. `0` when no refiner leaf is a
    /// target.
    pub refiner_layers: u64,
    /// LoKr vec-trick intermediate elements per **caption** row over the trained refiner leaves,
    /// retained with that forward (included in [`Self::lokr_rows_total`] too).
    pub lokr_rows_refiner: u64,
    /// The DiT tier is packed (q4 / q8): every projection dequantizes per forward, and autograd
    /// retains each dense copy until its backward.
    pub packed_base: bool,
    /// The frozen training adapter's footprint (zero when none is configured).
    pub training_adapter: TrainingAdapterBytes,
    pub checkpointed: bool,
    /// Under `checkpointed`: keep every block body on the device ([`BlockResidency::Resident`])
    /// instead of streaming the blocks through a one-block window. Chosen by
    /// [`plan_block_residency`]; ignored when `checkpointed` is off (always resident).
    pub resident_blocks: bool,
    /// Training attention through the bounded reference owner (no call holds more than one score
    /// tile; the backward recomputes it) — the trainer always runs this; `false` prices an
    /// unbounded composable attention.
    pub chunked_attention: bool,
    /// The preview request (`None` when previews are off): item 0's canvas and references.
    pub preview: Option<TrainingItemShape>,
}

/// One phase's demand in the two pools, which are physically separate on CUDA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseBytes {
    pub device: u64,
    pub host: u64,
}

/// The four phases' demand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingEstimate {
    pub conditioning: PhaseBytes,
    pub latents: PhaseBytes,
    pub train: PhaseBytes,
    pub preview: PhaseBytes,
    /// The train phase's own breakdown.
    pub step: TrainStepBytes,
}

impl TrainingEstimate {
    fn phases(&self) -> [(&'static str, PhaseBytes); 4] {
        [
            ("caption encoding", self.conditioning),
            ("latent encoding", self.latents),
            ("the training step", self.train),
            ("the preview render", self.preview),
        ]
    }

    /// The run's GPU peak: the largest phase.
    pub fn peak_device(&self) -> u64 {
        self.phases()
            .iter()
            .map(|(_, p)| p.device)
            .max()
            .unwrap_or(0)
    }

    /// The run's host peak: the largest phase.
    pub fn peak_host(&self) -> u64 {
        self.phases().iter().map(|(_, p)| p.host).max().unwrap_or(0)
    }

    /// The phase that sets [`Self::peak_device`].
    pub fn binding_phase(&self) -> &'static str {
        let peak = self.peak_device();
        self.phases()
            .into_iter()
            .find(|(_, p)| p.device == peak)
            .map_or("the training step", |(name, _)| name)
    }
}

/// The rung-4 selection (both transformers streamed one block at a time) the trainer runs every
/// inference phase at — the cheapest rung on the ladder.
pub fn streamed_selection(
    contract: &MemoryProviderContract,
    tier: MemoryNumericTier,
) -> Result<MemorySelection> {
    ladder(contract, tier)
        .into_iter()
        .find(|s| s.strategy == MemoryStrategy::BoundedTransformerResidency)
        .ok_or_else(|| {
            Error::Unsupported(format!(
                "{TRAINER_ID} trainer: the load declares no transformer-streaming rung; training \
                 streams the frozen DiT and text encoder and needs a \
                 LoadShape::DeferredMaterialization load of a streamable source"
            ))
        })
}

fn request_shape(item: &TrainingItemShape) -> ImageRequestShape {
    ImageRequestShape {
        width: item.canvas.0,
        height: item.canvas.1,
        count: 1,
        prompt_tokens: Some(item.caption_tokens),
        references: item.references.clone(),
        refmods: Vec::new(),
        step_curve: false,
        nag_prompt_tokens: None,
    }
}

fn phase(estimate: &ImageMemoryEstimate, which: &[ImagePhase]) -> PhaseBytes {
    estimate
        .phases
        .iter()
        .filter(|p| which.contains(&p.phase))
        .fold(PhaseBytes::default(), |acc, p| PhaseBytes {
            device: acc.device.max(p.device_bytes),
            host: acc.host.max(p.host_bytes),
        })
}

/// `(text, reference, image)` rows of one item's training sequence: the caption and reference rows
/// exactly as admission counts them, and the target's rows on its own training canvas (a target
/// is encoded at the training canvas, never at the generator's larger minimum-area canvas).
fn train_rows(item: &TrainingItemShape) -> (u64, u64, u64) {
    let rows = crate::image_memory_strategy::admission::ImageRequestRows::of(&request_shape(item));
    let cell = u64::from(gen_core_train::h3_image::TRAINING_CANVAS_STRIDE);
    let image = (u64::from(item.canvas.0) / cell) * (u64::from(item.canvas.1) / cell);
    (rows.text_rows, rows.reference_rows.iter().sum(), image)
}

/// The cached dataset on the device: each item's caption rows and reference latents once, its
/// target latent once per edge (float32 packed rows). A caption row is the larger of its two forms:
/// the conditioner's float32 `[T, text_dim]` output, held from caption encoding through the DiT
/// load, and the refined `[T, hidden]` rows at activation width the train phase reads.
fn cache_bytes(hidden: u64, run: &TrainingRunShape) -> u64 {
    let per_row = DitGeometry::SHIPPED.patch_dim * 4;
    let text_row = (TEXT_DIM * 4).max(hidden * run.width);
    run.items.iter().fold(0u64, |total, item| {
        let (text, reference, image) = train_rows(item);
        total
            .saturating_add(text * text_row)
            .saturating_add(reference * per_row)
            .saturating_add(u64::from(run.edges.max(1)) * image * per_row)
    })
}

/// The DiT weight bytes the train phase holds, from admission's header-read facts: the trunk, each
/// block's body (its stack bytes less its `adaln_proj`, evicted after the precompute), each block's
/// `adaln_proj`, and the modulation tables over the run's distinct timesteps. Admission's figures
/// are the bf16 store; a dense tier loaded at a float32 compute dtype widens every float weight, so
/// it is priced at twice them (the float32 heads included, an upper bound). A packed tier keeps its
/// packed bytes whatever the compute dtype.
fn dit_weights(facts: &ImageMemoryFacts, edit: bool, run: &TrainingRunShape) -> DitWeightBytes {
    let stream = &facts.stream;
    let widen = if !run.packed_base && run.width > 2 {
        run.width / 2
    } else {
        1
    };
    let blocks = stream.stacks.first().cloned().unwrap_or_default();
    let adaln = facts.task.evicted_bytes / blocks.len().max(1) as u64;
    DitWeightBytes {
        trunk: stream.resident_bytes * widen,
        block_body: blocks
            .iter()
            .map(|b| b.saturating_sub(adaln) * widen)
            .collect(),
        block_adaln: vec![adaln * widen; blocks.len()],
        modulation_tables: facts.task.table_bytes_per_timestep
            * (u64::from(contract::FIXED_STEPS) + u64::from(edit)),
    }
}

/// Elements of one block body's dense projections: q / k / v and the output, the SwiGLU pair.
fn dense_block_elements(g: &DitGeometry) -> u64 {
    let inner = g.heads * g.head_dim;
    4 * inner * g.hidden + 3 * g.ffn * g.hidden
}

/// The estimate of `run` against `facts` on `contract` — see the module docs.
pub fn estimate_training(
    contract: &MemoryProviderContract,
    facts: &ImageMemoryFacts,
    tier: MemoryNumericTier,
    run: &TrainingRunShape,
) -> Result<TrainingEstimate> {
    let selection = streamed_selection(contract, tier)?;
    let geometry = DitGeometry::SHIPPED;
    let cache = cache_bytes(geometry.hidden, run);
    let edit = run.items.iter().any(|i| !i.references.is_empty());
    let weights = dit_weights(facts, edit, run);

    let host_dit = if run.checkpointed {
        facts.dit_prepare_host.max(facts.dit_retained_host)
    } else {
        facts.dit_prepare_host
    };
    let mut conditioning = PhaseBytes::default();
    let mut latents = PhaseBytes::default();
    let mut train = PhaseBytes::default();
    let mut step = TrainStepBytes::default();
    for item in &run.items {
        let inference = estimate(contract, facts, &request_shape(item), &selection)?;
        let c = phase(
            &inference,
            &[
                ImagePhase::VisionTower,
                ImagePhase::Conditioning,
                ImagePhase::ReferenceEncode,
            ],
        );
        conditioning.device = conditioning.device.max(c.device);
        conditioning.host = conditioning.host.max(c.host);
        // The target encode: the VAE encoder tiles it exactly as an edit reference's encode is
        // tiled, so it is priced by admission's own tiled-encode term.
        let pixels = u64::from(item.canvas.0) * u64::from(item.canvas.1);
        latents.device =
            latents
                .device
                .max(crate::image_memory_strategy::admission::tiled_encode_bytes(
                    facts, pixels,
                )?);
        latents.host = latents.host.max(pixels * 3 * (1 + 4));
        let (text_rows, reference_rows, image_rows) = train_rows(item);
        let s = TrainStepShape {
            text_rows,
            reference_rows,
            image_rows,
            width: run.width,
            trainable_elements: run.trainable_elements,
            optimizer_state_per_element: run.optimizer_state_per_element,
            // Candle's LoKr forms no dense delta; its intermediates are priced below.
            lokr_delta_block_max: 0,
            lokr_delta_total: 0,
            checkpointed: run.checkpointed,
            resident_blocks: run.resident_blocks,
            attention_heads_per_chunk: if run.chunked_attention {
                training_attention_heads_per_chunk(text_rows + reference_rows + image_rows)
            } else {
                geometry.heads
            },
            refiner_layers: run.refiner_layers,
        };
        let bytes = train_step_bytes(&geometry, &weights, &s);
        let seq = s.sequence();
        // Bounded: the shared envelope's 6 + 11 one-chunk arrays at activation width cover the
        // owner's float32 tile working set (at most five float32 tile arrays); what candle adds is
        // the float32 operands each live block keeps. Unbounded: the float32 score island.
        let f32_attention = if run.chunked_attention {
            F32_ATTENTION_OPERANDS * seq * geometry.heads * geometry.head_dim * 4
        } else {
            geometry.heads * seq * seq * 4 * F32_SCORE_BUFFERS
        };
        let live_blocks = if run.checkpointed { 1 } else { geometry.layers };
        // A packed projection's dequantized dense weight is an operand of its matmul, which
        // autograd retains for the input gradient: one block's (streamed) or every block's — plus
        // every trained refiner block's, whose forward is retained whole all step (the packed
        // tiers pack the refiner's attention and feed-forward too; its blocks have the DiT
        // blocks' widths).
        let dequantized = if run.packed_base {
            (live_blocks + run.refiner_layers) * dense_block_elements(&geometry) * run.width
        } else {
            0
        };
        // LoKr's `[S, in_a, out_b]` intermediates, retained for the backward.
        let lokr_rows = if run.checkpointed {
            run.lokr_rows_block_max
        } else {
            run.lokr_rows_total
        };
        // The frozen training adapter's residual intermediates and outputs, retained for the
        // backward: one live block's (checkpointed) or every block's.
        let training_adapter_rows = run.training_adapter.rows(run.checkpointed) * seq;
        // A trained refiner's forward is retained whole (never checkpointed): each refiner block's
        // float32 attention operands over the caption rows, and its LoKr intermediates. The
        // shared envelope already counts its activation-width saved tensors.
        let refiner_attention = if run.chunked_attention {
            F32_ATTENTION_OPERANDS * text_rows * geometry.heads * geometry.head_dim * 4
        } else {
            geometry.heads * text_rows * text_rows * 4 * F32_SCORE_BUFFERS
        };
        let refiner = run.refiner_layers * refiner_attention
            + if run.checkpointed {
                run.lokr_rows_refiner * text_rows * run.width
            } else {
                // Resident: `lokr_rows_total` already prices them at every row.
                0
            };
        let total = bytes.total()
            + live_blocks * f32_attention
            + dequantized
            + lokr_rows * seq * run.width
            + training_adapter_rows
            + refiner
            + ALLOCATOR_SLACK_BYTES;
        if total > train.device {
            train.device = total;
            step = bytes;
        }
    }
    let with_cache = |p: PhaseBytes| PhaseBytes {
        device: p.device.saturating_add(cache),
        host: p.host,
    };
    let conditioning = with_cache(conditioning);
    let latents = with_cache(latents);
    let streamed = run.checkpointed && !run.resident_blocks;
    // The frozen training adapter's factors: on the device in full (resident blocks), or its trunk
    // share plus one block's window there and the blocks' share on the host (streamed).
    let adapter_device = run.training_adapter.device(streamed);
    let adapter_host = run.training_adapter.host(streamed);
    let train = PhaseBytes {
        device: train
            .device
            .saturating_add(cache)
            .saturating_add(adapter_device),
        host: host_dit.saturating_add(adapter_host),
    };
    // Previews run the generator with the training DiT's trunk and tables still on the device — and,
    // resident (checkpointed or not), its whole block stack — the adapter state live, and
    // (streamed) its host stack held. The training adapter stays installed on that DiT (its
    // trunk share, or all of it resident), though the preview's own generator never carries it.
    let preview = match &run.preview {
        Some(item) => {
            let render = estimate(contract, facts, &request_shape(item), &selection)?;
            PhaseBytes {
                device: render
                    .peak_device_bytes()
                    .saturating_add(cache)
                    .saturating_add(step.adapter_state)
                    .saturating_add(weights.trunk + weights.modulation_tables)
                    .saturating_add(if streamed {
                        run.training_adapter.trunk
                    } else {
                        weights.block_body.iter().sum::<u64>() + run.training_adapter.resident
                    }),
                host: render
                    .peak_host_bytes()
                    .saturating_add(if streamed { facts.dit_retained_host } else { 0 })
                    .saturating_add(adapter_host),
            }
        }
        None => PhaseBytes::default(),
    };
    Ok(TrainingEstimate {
        conditioning,
        latents,
        train,
        preview,
        step,
    })
}

/// Where a checkpointed run keeps its 50 block bodies during the train phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockResidency {
    /// Every body on the device: the forward and the backward recompute read them in place, so no
    /// step transfers a weight. Still checkpointed (only the block inputs are retained).
    Resident,
    /// The bodies stay on the host and stream through a one-block device window, twice per step
    /// (forward, then the backward's recompute) — the fallback for a device that cannot hold them.
    Streamed,
}

impl BlockResidency {
    pub fn name(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Streamed => "streamed",
        }
    }
}

/// Choose the block residency of `run` against `budget` and return it with the estimate the
/// preflight then admits: a checkpointed run keeps its blocks resident when that whole-run peak
/// (every phase, the preview included) fits the budget, and streams them otherwise. A run with
/// checkpointing off is always resident (its estimate prices the whole DiT and every activation).
/// Pure arithmetic over the header facts and the request — no weight is read.
pub fn plan_block_residency(
    contract: &MemoryProviderContract,
    facts: &ImageMemoryFacts,
    tier: MemoryNumericTier,
    run: &TrainingRunShape,
    budget: MemoryBudget,
) -> Result<(BlockResidency, TrainingRunShape, TrainingEstimate)> {
    if !run.checkpointed {
        let run = TrainingRunShape {
            resident_blocks: false,
            ..run.clone()
        };
        let estimate = estimate_training(contract, facts, tier, &run)?;
        return Ok((BlockResidency::Resident, run, estimate));
    }
    let resident = TrainingRunShape {
        resident_blocks: true,
        ..run.clone()
    };
    let estimate = estimate_training(contract, facts, tier, &resident)?;
    if budget.fits(estimate.peak_device()) {
        return Ok((BlockResidency::Resident, resident, estimate));
    }
    let streamed = TrainingRunShape {
        resident_blocks: false,
        ..run.clone()
    };
    let estimate = estimate_training(contract, facts, tier, &streamed)?;
    Ok((BlockResidency::Streamed, streamed, estimate))
}

/// A training budget of `free_bytes` of device memory (no further headroom: the caller's figure
/// already carries the engine's training safe fraction).
pub fn budget_of(free_bytes: u64) -> MemoryBudget {
    MemoryBudget {
        total_bytes: free_bytes,
        committed_bytes: 0,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    }
}

fn gb(bytes: u64) -> f64 {
    crate::image_memory_strategy::admission::decimal_gb(bytes)
}

/// Refuse `estimate` when its GPU peak does not fit `budget`, naming the binding phase and the
/// levers.
pub fn admit_training(
    estimate: &TrainingEstimate,
    budget: MemoryBudget,
    run: &TrainingRunShape,
    edge: u32,
) -> Result<()> {
    if budget.fits(estimate.peak_device()) {
        return Ok(());
    }
    let mut advice = Vec::new();
    if !run.checkpointed {
        advice.push(
            "enable Gradient Checkpointing (retains only each block's input and recomputes \
             each block in the backward; the blocks stream from the host when they do not fit)"
                .to_string(),
        );
    }
    advice.push(format!("lower the training resolution (now {edge} px)"));
    if run.items.iter().any(|i| !i.references.is_empty()) {
        advice.push("use fewer or smaller reference images".to_string());
    }
    if run.preview.is_some() {
        advice.push("turn off preview samples".to_string());
    }
    advice.push("stage the q4 or q8 DiT tier".to_string());
    advice.push("lower the rank".to_string());
    let p = |b: PhaseBytes| format!("{:.1}/{:.1}", gb(b.device), gb(b.host));
    Err(Error::Unsupported(format!(
        "{TRAINER_ID} trainer: this run's derived GPU peak is ~{:.1} GB in {}, which exceeds this \
         device's ~{:.1} GB training budget (GPU/host GB: captions {} / latents {} / train {} / \
         preview {}). Refusing before any weight is read. To fit: {}.",
        gb(estimate.peak_device()),
        estimate.binding_phase(),
        gb(budget.effective_bytes()),
        p(estimate.conditioning),
        p(estimate.latents),
        p(estimate.train),
        p(estimate.preview),
        advice.join("; ")
    )))
}

/// The contract and tier a trainer spec prices at.
pub fn contract_and_tier(spec: &LoadSpec) -> Result<(MemoryProviderContract, MemoryNumericTier)> {
    Ok((
        crate::image_memory_strategy::contract_for(spec)?,
        MemoryNumericTier {
            precision: spec.precision,
            quant: spec.quantize,
            component_precision_floors: &[],
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{LoadShape, Quant, WeightsSource};

    const GB: u64 = 1_000_000_000;

    fn contract() -> MemoryProviderContract {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-minimax-h3-image".into()))
            .with_load_shape(LoadShape::DeferredMaterialization);
        crate::image_memory_strategy::weights_free_contract(&spec).unwrap()
    }

    fn tier(quant: Option<Quant>) -> MemoryNumericTier {
        MemoryNumericTier {
            precision: candle_gen::gen_core::Precision::Bf16,
            quant,
            component_precision_floors: &[],
        }
    }

    fn facts() -> ImageMemoryFacts {
        crate::image_memory_strategy::admission::shipped_scale_facts(0)
    }

    fn item(references: Vec<(u32, u32)>) -> TrainingItemShape {
        TrainingItemShape {
            canvas: (2048, 2048),
            caption_tokens: 120,
            references,
        }
    }

    fn run(checkpointed: bool) -> TrainingRunShape {
        TrainingRunShape {
            items: vec![item(vec![]); 8],
            edges: 1,
            width: 2,
            // Rank-16 LoRA on every block leaf.
            trainable_elements: 50
                * 16
                * (3 * (5376 + 7168) + (7168 + 5376) + (5376 + 2 * 14336) + (14336 + 5376)),
            optimizer_state_per_element: 2,
            lokr_rows_block_max: 0,
            lokr_rows_total: 0,
            refiner_layers: 0,
            lokr_rows_refiner: 0,
            packed_base: false,
            training_adapter: TrainingAdapterBytes::default(),
            checkpointed,
            resident_blocks: false,
            chunked_attention: true,
            preview: None,
        }
    }

    /// A trained refiner (SW-F369) adds the shared envelope's retained refiner forward plus
    /// candle's float32 attention operands over the caption rows — in both residencies — and
    /// nothing else. Mutation: price the operands over the whole sequence ⇒ the delta assert fails.
    #[test]
    fn a_trained_refiner_adds_its_retained_caption_forward() {
        let c = contract();
        let f = facts();
        let t = tier(None);
        let g = DitGeometry::SHIPPED;
        for checkpointed in [true, false] {
            let frozen = run(checkpointed);
            let trained = TrainingRunShape {
                refiner_layers: 2,
                ..frozen.clone()
            };
            let a = estimate_training(&c, &f, t, &frozen).unwrap();
            let b = estimate_training(&c, &f, t, &trained).unwrap();
            let rows = u64::from(frozen.items[0].caption_tokens);
            let shared = b.step.retained - a.step.retained;
            assert!(shared > 0);
            assert_eq!(
                b.train.device - a.train.device,
                shared + 2 * F32_ATTENTION_OPERANDS * rows * g.heads * g.head_dim * 4,
                "checkpointed: {checkpointed}"
            );
            // On a packed tier the retained refiner forward also holds each trained refiner
            // block's dequantized dense weights. Mutation: price only the DiT blocks' ⇒ red.
            let packed = |r: &TrainingRunShape| TrainingRunShape {
                packed_base: true,
                ..r.clone()
            };
            let pa = estimate_training(&c, &f, t, &packed(&frozen)).unwrap();
            let pb = estimate_training(&c, &f, t, &packed(&trained)).unwrap();
            assert_eq!(
                (pb.train.device - pa.train.device) - (b.train.device - a.train.device),
                2 * dense_block_elements(&g) * frozen.width,
                "packed, checkpointed: {checkpointed}"
            );
        }
    }

    /// The conditioning phase IS inference admission's, at rung 4 (plus the cache): the same
    /// facts, the same selection, the same per-phase maximum; the peak is the largest phase.
    #[test]
    fn conditioning_is_inference_admissions_own_phase() {
        let c = contract();
        let f = facts();
        let t = tier(None);
        let r = run(true);
        let est = estimate_training(&c, &f, t, &r).unwrap();
        let sel = streamed_selection(&c, t).unwrap();
        let inference = estimate(&c, &f, &request_shape(&r.items[0]), &sel).unwrap();
        let want = phase(&inference, &[ImagePhase::Conditioning]);
        assert_eq!(est.conditioning.device, want.device + cache_bytes(5376, &r));
        assert_eq!(est.conditioning.host, want.host);
        assert_eq!(
            est.peak_device(),
            [
                est.conditioning.device,
                est.latents.device,
                est.train.device,
                est.preview.device
            ]
            .into_iter()
            .max()
            .unwrap()
        );
    }

    /// The default run — 2048², checkpointed (streamed) — fits an 80 GB card by design, and its
    /// train phase holds one block of DiT weights on the device, not fifty, with the stack on the
    /// host; the same run with the whole DiT resident and every block's activations retained does
    /// not fit.
    #[test]
    fn the_default_2048_run_is_admitted_streamed_and_refused_resident() {
        let c = contract();
        let f = facts();
        let t = tier(None);
        let streamed = estimate_training(&c, &f, t, &run(true)).unwrap();
        let dit: u64 = f.stream.resident_bytes + f.stream.stacks[0].iter().sum::<u64>();
        assert!(
            streamed.step.weights < dit / 10,
            "{} vs {dit}",
            streamed.step.weights
        );
        assert!(streamed.train.host >= f.dit_retained_host);
        admit_training(&streamed, budget_of(80 * GB), &run(true), 2048).unwrap();
        let resident = estimate_training(&c, &f, t, &run(false)).unwrap();
        assert!(resident.train.device > streamed.train.device);
        let err = admit_training(&resident, budget_of(80 * GB), &run(false), 2048)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Gradient Checkpointing"), "{err}");
        // Even streamed, a small card refuses with the binding phase named.
        let err = admit_training(&streamed, budget_of(8 * GB), &run(true), 2048)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds"), "{err}");
    }

    /// An edit's references lengthen the sequence, so the train phase grows with them, and so does
    /// the conditioning phase (the vision tower and the reference encode).
    #[test]
    fn references_raise_the_train_phase() {
        let c = contract();
        let f = facts();
        let t = tier(None);
        let t2i = estimate_training(&c, &f, t, &run(true)).unwrap();
        let mut edit = run(true);
        edit.items = vec![item(vec![(1024, 1024); 2]); 8];
        let edit = estimate_training(&c, &f, t, &edit).unwrap();
        assert!(edit.train.device > t2i.train.device);
        assert!(edit.conditioning.device > t2i.conditioning.device);
    }

    /// The target encode is tiled by design: at 2048² it is admission's tiled-encode term, a few
    /// GB, and sits well under the training step.
    #[test]
    fn the_target_encode_is_tiled_and_under_the_train_phase() {
        let c = contract();
        let f = facts();
        let est = estimate_training(&c, &f, tier(None), &run(true)).unwrap();
        let tiled =
            crate::image_memory_strategy::admission::tiled_encode_bytes(&f, 2048 * 2048).unwrap();
        assert_eq!(est.latents.device, tiled + cache_bytes(5376, &run(true)));
        assert!(est.latents.device * 2 < est.train.device, "{est:?}");
    }

    /// A preview adds the generator's whole render on top of the training state.
    #[test]
    fn a_preview_prices_the_render_over_the_training_state() {
        let c = contract();
        let f = facts();
        let t = tier(None);
        let mut with = run(true);
        with.preview = Some(item(vec![]));
        let est = estimate_training(&c, &f, t, &with).unwrap();
        let sel = streamed_selection(&c, t).unwrap();
        let render = estimate(&c, &f, &request_shape(&with.items[0]), &sel).unwrap();
        assert!(est.preview.device > render.peak_device_bytes());
        assert!(est.preview.host >= render.peak_host_bytes() + f.dit_retained_host);
    }

    /// The 2048² edit with two 1024² references (about 8.4 k rows) is admitted on an 80 GB card
    /// with the bounded training attention by design. Unbounded, the six full `[56, S, S]` score
    /// arrays and the float32 score island make the train phase the binding phase and the run is
    /// refused at 80 GB.
    #[test]
    fn the_2048_two_reference_edit_fits_80_gb_with_bounded_attention() {
        let c = contract();
        let f = facts();
        let t = tier(None);
        let mut edit = run(true);
        edit.items = vec![item(vec![(1024, 1024); 2])];
        let (text, reference, image) = train_rows(&edit.items[0]);
        let seq = text + reference + image;
        assert!(seq > 8_000, "{text} + {reference} + {image}");
        assert!(training_attention_heads_per_chunk(seq) < 56);
        let bounded = estimate_training(&c, &f, t, &edit).unwrap();
        admit_training(&bounded, budget_of(80 * GB), &edit, 2048).unwrap();
        let unbounded_run = TrainingRunShape {
            chunked_attention: false,
            ..edit.clone()
        };
        let unbounded = estimate_training(&c, &f, t, &unbounded_run).unwrap();
        assert!(unbounded.train.device > bounded.train.device + 6 * 56 * seq * seq * 2 / 2);
        assert_eq!(unbounded.binding_phase(), "the training step");
        assert!(admit_training(&unbounded, budget_of(80 * GB), &unbounded_run, 2048).is_err());
    }

    /// One tile's heads over-cover the owner's score tile and never exceed the head count.
    #[test]
    fn a_training_attention_chunk_covers_one_score_tile() {
        let tile = candle_gen::fused_attention::TRAINING_SCORE_TILE_ELEMENTS;
        for seq in [256u64, 4216, 8400, 20_000] {
            let heads = training_attention_heads_per_chunk(seq);
            assert!((1..=56).contains(&heads));
            assert!(heads == 56 || heads * seq * seq >= tile, "{seq}: {heads}");
        }
    }

    /// A dense tier trained at float32 holds float32 weights; a packed tier keeps its packed bytes
    /// and adds the dense copies autograd retains — one block streamed, every block resident.
    #[test]
    fn weights_follow_the_compute_dtype_and_the_retained_dequantized_copies() {
        let c = contract();
        let f = facts();
        let t = tier(None);
        let bf16 = estimate_training(&c, &f, t, &run(true)).unwrap();
        let f32_run = TrainingRunShape {
            width: 4,
            ..run(true)
        };
        let f32_est = estimate_training(&c, &f, t, &f32_run).unwrap();
        // The weights double; the modulation tables are projected at the cache's own dtype.
        let tables = dit_weights(&f, false, &run(true)).modulation_tables;
        assert_eq!(
            f32_est.step.weights - tables,
            2 * (bf16.step.weights - tables)
        );
        let packed = TrainingRunShape {
            packed_base: true,
            ..run(true)
        };
        let packed_est = estimate_training(&c, &f, t, &packed).unwrap();
        let dense = dense_block_elements(&DitGeometry::SHIPPED) * 2;
        assert_eq!(packed_est.train.device, bf16.train.device + dense);
        let resident = estimate_training(
            &c,
            &f,
            t,
            &TrainingRunShape {
                packed_base: true,
                ..run(false)
            },
        )
        .unwrap();
        let resident_dense = estimate_training(&c, &f, t, &run(false)).unwrap();
        assert_eq!(
            resident.train.device,
            resident_dense.train.device + 50 * dense
        );
    }

    /// LoKr is priced at its vec-trick intermediates, never a dense `[out, in]` delta.
    #[test]
    fn lokr_prices_its_intermediates_not_dense_deltas() {
        let c = contract();
        let f = facts();
        let t = tier(None);
        let base = estimate_training(&c, &f, t, &run(true)).unwrap();
        let lokr = TrainingRunShape {
            lokr_rows_block_max: 1000,
            lokr_rows_total: 50_000,
            ..run(true)
        };
        let est = estimate_training(&c, &f, t, &lokr).unwrap();
        assert_eq!(est.step.lokr_deltas, 0);
        let (text, reference, image) = train_rows(&lokr.items[0]);
        assert_eq!(
            est.train.device,
            base.train.device + 1000 * (text + reference + image) * 2
        );
    }

    /// A resident preview keeps the training block stack on the device beside the render.
    #[test]
    fn a_resident_preview_includes_the_training_blocks() {
        let c = contract();
        let f = facts();
        let t = tier(None);
        let with = |checkpointed| TrainingRunShape {
            preview: Some(item(vec![])),
            ..run(checkpointed)
        };
        let streamed = estimate_training(&c, &f, t, &with(true)).unwrap();
        let resident = estimate_training(&c, &f, t, &with(false)).unwrap();
        let blocks: u64 = dit_weights(&f, false, &run(false)).block_body.iter().sum();
        assert!(
            resident.preview.device
                >= streamed.preview.device + blocks - streamed.step.adapter_state
        );
    }

    /// A caption row is priced at the larger of the conditioner's float32 output and the refined
    /// activation-width rows.
    #[test]
    fn the_caption_cache_is_priced_at_its_larger_form() {
        let bf16 = run(true);
        let (text, reference, image) = train_rows(&bf16.items[0]);
        let per_item = text * 5120 * 4 + reference * 384 + image * 384;
        assert_eq!(cache_bytes(5376, &bf16), 8 * per_item);
        let f32_run = TrainingRunShape {
            width: 4,
            ..run(true)
        };
        let per_item = text * 5376 * 4 + reference * 384 + image * 384;
        assert_eq!(cache_bytes(5376, &f32_run), 8 * per_item);
    }

    /// The usable training budget of a card whose free memory is `free_gib` GiB: the engine's
    /// training safe fraction of it, as `flow_match::device_training_budget_bytes` computes.
    fn card_budget(free_gib: f64) -> MemoryBudget {
        budget_of(
            (free_gib * candle_gen::train::flow_match::TRAIN_SAFE_FRAC * (1u64 << 30) as f64)
                as u64,
        )
    }

    fn at_edge(edge: u32, checkpointed: bool) -> TrainingRunShape {
        TrainingRunShape {
            items: vec![
                TrainingItemShape {
                    canvas: (edge, edge),
                    caption_tokens: 256,
                    references: vec![],
                };
                8
            ],
            ..run(checkpointed)
        }
    }

    /// The residency rule: a 96 GB card (≈94 GiB free) keeps all 50 block bodies resident at 2048²
    /// and at 1024² — no per-step weight transfer — while a 32 GB card streams them. The resident
    /// choice is admitted; the estimate it returns prices every body plus the streamed run's
    /// activations (block inputs only, one block's backward).
    #[test]
    fn the_residency_rule_keeps_blocks_resident_on_96_gb_and_streams_on_32_gb() {
        let c = contract();
        let f = facts();
        let t = tier(None);
        let bodies: u64 = dit_weights(&f, false, &run(true)).block_body.iter().sum();
        for edge in [2048u32, 1024] {
            let r = at_edge(edge, true);
            let (residency, chosen, est) =
                plan_block_residency(&c, &f, t, &r, card_budget(94.0)).unwrap();
            let streamed = estimate_training(&c, &f, t, &r).unwrap();
            eprintln!(
                "edge {edge}: resident train {:.1} GB (weights {:.1}, retained {:.1}, \
                 block backward {:.1}), peak {:.1} GB in {}; streamed train {:.1} GB; budget {:.1} GB",
                gb(est.train.device),
                gb(est.step.weights),
                gb(est.step.retained),
                gb(est.step.block_backward),
                gb(est.peak_device()),
                est.binding_phase(),
                gb(streamed.train.device),
                gb(card_budget(94.0).effective_bytes()),
            );
            assert_eq!(residency, BlockResidency::Resident, "edge {edge}");
            assert!(chosen.resident_blocks);
            assert_eq!(
                est.train.device,
                streamed.train.device + bodies - bodies / 50
            );
            admit_training(&est, card_budget(94.0), &chosen, edge).unwrap();

            let (residency, chosen, est) =
                plan_block_residency(&c, &f, t, &r, card_budget(30.0)).unwrap();
            assert_eq!(residency, BlockResidency::Streamed, "edge {edge}");
            assert!(!chosen.resident_blocks);
            assert_eq!(est, streamed);
        }
        // Checkpointing off is the fully resident run whatever the budget.
        let (residency, chosen, _) =
            plan_block_residency(&c, &f, t, &at_edge(1024, false), card_budget(30.0)).unwrap();
        assert_eq!(residency, BlockResidency::Resident);
        assert!(!chosen.resident_blocks && !chosen.checkpointed);
    }

    #[test]
    fn a_resident_load_declares_no_streaming_rung() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-minimax-h3-image".into()));
        let c = crate::image_memory_strategy::weights_free_contract(&spec).unwrap();
        assert!(streamed_selection(&c, tier(None)).is_err());
    }

    /// The frozen training adapter is priced in every residency: all of it on the device for
    /// resident blocks, the trunk share plus one block's window when streamed (the blocks' share on
    /// the host), plus its retained forward rows — one live block's checkpointed, every block's
    /// otherwise. Mutations: drop the device term ⇒ the resident assert fails; price the whole
    /// adapter streamed ⇒ the streamed device assert fails; drop the host share ⇒ the host assert
    /// fails; take every block's rows checkpointed ⇒ the rows assert fails.
    #[test]
    fn the_training_adapter_is_priced_per_residency() {
        let c = contract();
        let f = facts();
        let t = tier(None);
        // The shipped Fizgig adapter's shape: rank 16 over the 50 blocks' attention and MLP, bf16.
        let ta = TrainingAdapterBytes {
            resident: 150_000_000,
            trunk: 0,
            block_max: 3_000_000,
            rows_block_max: 1_000,
            rows_total: 50_000,
        };
        let with = |base: TrainingRunShape| TrainingRunShape {
            training_adapter: ta,
            ..base
        };
        let seq = {
            let (text, reference, image) = train_rows(&run(true).items[0]);
            text + reference + image
        };
        let streamed_run = run(true);
        let resident_run = TrainingRunShape {
            resident_blocks: true,
            ..run(true)
        };
        for (base, device, rows, host) in [
            (streamed_run, ta.block_max, ta.rows_block_max, ta.resident),
            (resident_run, ta.resident, ta.rows_block_max, 0),
            (run(false), ta.resident, ta.rows_total, 0),
        ] {
            let bare = estimate_training(&c, &f, t, &base).unwrap();
            let adapted = estimate_training(&c, &f, t, &with(base.clone())).unwrap();
            assert_eq!(
                adapted.train.device,
                bare.train.device + device + rows * seq,
                "checkpointed {} resident {}",
                base.checkpointed,
                base.resident_blocks
            );
            assert_eq!(adapted.train.host, bare.train.host + host);
        }
    }
}
