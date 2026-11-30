//! Bounded encoder hidden-state tap policy and partial-load options (`SW-7002` / `ENG-11`).
//!
//! This module is the canonical tensor-free L0 contract shared between `core-llm` and `gen-core`
//! (re-exported by both) and implemented symmetrically by `mlx-llm` and `candle-llm` on
//! `CausalLm`. It lets multimodal and generative text encoders extract exactly the hidden states
//! they consume — with early exit, bounded state retention, cache-free attention, bidirectional or
//! explicit masking, optional prefix drop, and encoder-only weight loading — without duplicating
//! transformer towers or allocating unused KV caches.

use std::collections::BTreeSet;

use thiserror::Error;

/// Which decoder layers (or embeddings) to tap during an encoder forward pass.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TapLayers {
    /// Output of the final decoder block (`num_layers - 1`).
    Final,
    /// Output of the penultimate decoder block (`num_layers - 2`).
    Penultimate,
    /// Full Hugging Face `output_hidden_states=True` stack: `[Embedding, Block(0), ..., Block(num_layers - 1)]`.
    All,
    /// Explicit 0-based decoder block indices (`0..num_layers`), in caller order.
    Blocks(Vec<usize>),
    /// Explicit Hugging Face `output_hidden_states` indices (`0` = post-embedding,
    /// `1..=num_layers` = after decoder block `i - 1`), in caller order.
    HiddenStates(Vec<usize>),
}

/// Whether and where to apply the model's final RMSNorm (`model.norm`) to tapped states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FinalNormPolicy {
    /// Never apply `model.norm` to any tapped hidden state.
    None,
    /// Apply `model.norm` only to slots that tap the final decoder block (`num_layers - 1`).
    ///
    /// Matches Hugging Face `output_hidden_states=True`, where only `hidden_states[num_layers]`
    /// carries `model.norm` and intermediate blocks are raw.
    #[default]
    ApplyToFinalBlock,
    /// Apply `model.norm` to the last tapped block slot in the resolved tap list (even if it is
    /// not the model's final block). Embedding slots are never final-normed.
    ApplyToLastTap,
}

/// How multiple tapped hidden states `[batch, seq_out, hidden]` are combined into the output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TapCombine {
    /// Return each tap separately in resolved order (`TapOutput::List`).
    #[default]
    List,
    /// Return a single tensor (`TapOutput::Single`); requires exactly one resolved tap.
    Single,
    /// Concatenate taps along the last dimension (`[batch, seq_out, taps * hidden]`, layer-major
    /// within each token row — e.g. FLUX 3).
    ConcatLastDim,
    /// Stack taps along a new dimension `axis` (`0..=3`, e.g. `axis = 2` gives
    /// `[batch, seq_out, taps, hidden]` for Iris).
    Stack { axis: usize },
    /// Interleave taps along the last dimension (`[batch, seq_out, hidden, taps]` reshaped to
    /// `[batch, seq_out, hidden * taps]`, feature-major across taps).
    InterleaveLastDim,
}

/// Attention masking semantics for an encoder tap forward pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TapMaskMode {
    /// Standard causal attention without padding mask (`AttnMask::Causal` / `SlidingCausal`).
    #[default]
    Causal,
    /// Causal attention intersected with a caller-supplied padding mask (`AttnMask::Additive`).
    CausalWithPadding,
    /// Fully bidirectional attention without causal triangle (`AttnMask::None`; uses symmetric
    /// sliding windows on sliding-attention layers when configured).
    Bidirectional,
    /// Bidirectional attention intersected with a caller-supplied padding mask
    /// (`AttnMask::Additive`; uses symmetric sliding windows without forcing causality).
    BidirectionalWithPadding,
    /// Caller-supplied explicit mask (e.g. hybrid vision-bidirectional + text-causal flex mask),
    /// passed through without injecting an extra causal triangle.
    Explicit,
}

impl TapMaskMode {
    /// Whether this mask mode is explicitly bidirectional (no causal triangle).
    pub const fn is_bidirectional(self) -> bool {
        matches!(self, Self::Bidirectional | Self::BidirectionalWithPadding)
    }

    /// Whether this mask mode is causal.
    pub const fn is_causal(self) -> bool {
        matches!(self, Self::Causal | Self::CausalWithPadding)
    }

    /// Whether this mask mode requires an explicit additive mask tensor from the caller.
    pub const fn requires_additive_mask(self) -> bool {
        matches!(
            self,
            Self::CausalWithPadding | Self::BidirectionalWithPadding
        )
    }
}

/// Declarative policy for bounded encoder hidden-state extraction on `CausalLm`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TapPolicy {
    pub layers: TapLayers,
    pub final_norm: FinalNormPolicy,
    pub combine: TapCombine,
    pub mask_mode: TapMaskMode,
    /// Number of leading sequence tokens to drop from each tapped state before combining.
    pub drop_prefix: usize,
}

impl TapPolicy {
    /// Create a tap policy for `layers` with default settings (`ApplyToFinalBlock`, `List`,
    /// `Causal`, `drop_prefix = 0`).
    pub fn new(layers: TapLayers) -> Self {
        Self {
            layers,
            final_norm: FinalNormPolicy::ApplyToFinalBlock,
            combine: TapCombine::List,
            mask_mode: TapMaskMode::Causal,
            drop_prefix: 0,
        }
    }

    /// Tap only the final-normed last hidden state as `TapOutput::Single`.
    pub fn final_hidden() -> Self {
        Self::new(TapLayers::Final)
            .with_final_norm(FinalNormPolicy::ApplyToFinalBlock)
            .with_combine(TapCombine::Single)
    }

    /// Tap only the raw penultimate block output as `TapOutput::Single`.
    pub fn penultimate() -> Self {
        Self::new(TapLayers::Penultimate)
            .with_final_norm(FinalNormPolicy::None)
            .with_combine(TapCombine::Single)
    }

    /// Tap the full Hugging Face `output_hidden_states=True` stack (`num_layers + 1` tensors,
    /// final-norm applied only to the last block) as `TapOutput::List`.
    pub fn all_hidden_states() -> Self {
        Self::new(TapLayers::All)
            .with_final_norm(FinalNormPolicy::ApplyToFinalBlock)
            .with_combine(TapCombine::List)
    }

    /// Tap explicit 0-based decoder blocks.
    pub fn blocks(indices: impl Into<Vec<usize>>) -> Self {
        Self::new(TapLayers::Blocks(indices.into()))
    }

    /// Tap explicit Hugging Face `output_hidden_states` indices (`0` = embeddings,
    /// `1..=num_layers` = after block `i - 1`).
    pub fn hidden_states(indices: impl Into<Vec<usize>>) -> Self {
        Self::new(TapLayers::HiddenStates(indices.into()))
    }

    /// Set the final-norm policy.
    pub fn with_final_norm(mut self, final_norm: FinalNormPolicy) -> Self {
        self.final_norm = final_norm;
        self
    }

    /// Set how tapped hidden states are combined.
    pub fn with_combine(mut self, combine: TapCombine) -> Self {
        self.combine = combine;
        self
    }

    /// Set the attention mask mode.
    pub fn with_mask_mode(mut self, mask_mode: TapMaskMode) -> Self {
        self.mask_mode = mask_mode;
        self
    }

    /// Drop the first `drop_prefix` tokens from every tapped hidden state.
    pub fn with_drop_prefix(mut self, drop_prefix: usize) -> Self {
        self.drop_prefix = drop_prefix;
        self
    }

    /// Validate and resolve this policy against a model with `num_layers` decoder blocks.
    ///
    /// Computes exact early-exit bounds (`deepest_block`, `max_layers_executed`) and bounded
    /// capture counts (`retained_count`) with zero tensor allocations.
    pub fn resolve(
        &self,
        num_layers: usize,
    ) -> std::result::Result<ResolvedTapPlan, TapPolicyError> {
        let mut raw_slots: Vec<TapSlot> = match &self.layers {
            TapLayers::Final => {
                if num_layers == 0 {
                    return Err(TapPolicyError::EmptyModel);
                }
                vec![TapSlot::Block {
                    index: num_layers - 1,
                    apply_final_norm: false,
                }]
            }
            TapLayers::Penultimate => {
                if num_layers < 2 {
                    return Err(TapPolicyError::InsufficientLayersForPenultimate { num_layers });
                }
                vec![TapSlot::Block {
                    index: num_layers - 2,
                    apply_final_norm: false,
                }]
            }
            TapLayers::All => {
                let mut slots = Vec::with_capacity(num_layers + 1);
                slots.push(TapSlot::Embedding);
                for index in 0..num_layers {
                    slots.push(TapSlot::Block {
                        index,
                        apply_final_norm: false,
                    });
                }
                slots
            }
            TapLayers::Blocks(indices) => {
                if indices.is_empty() {
                    return Err(TapPolicyError::EmptySelection);
                }
                let mut slots = Vec::with_capacity(indices.len());
                for &index in indices {
                    if index >= num_layers {
                        return Err(TapPolicyError::BlockOutOfRange { index, num_layers });
                    }
                    slots.push(TapSlot::Block {
                        index,
                        apply_final_norm: false,
                    });
                }
                slots
            }
            TapLayers::HiddenStates(indices) => {
                if indices.is_empty() {
                    return Err(TapPolicyError::EmptySelection);
                }
                let mut slots = Vec::with_capacity(indices.len());
                for &index in indices {
                    if index > num_layers {
                        return Err(TapPolicyError::HiddenStateOutOfRange { index, num_layers });
                    }
                    if index == 0 {
                        slots.push(TapSlot::Embedding);
                    } else {
                        slots.push(TapSlot::Block {
                            index: index - 1,
                            apply_final_norm: false,
                        });
                    }
                }
                slots
            }
        };

        // Apply final-norm policy to resolved slots.
        match self.final_norm {
            FinalNormPolicy::None => {}
            FinalNormPolicy::ApplyToFinalBlock => {
                if let Some(final_block) = num_layers.checked_sub(1) {
                    for slot in &mut raw_slots {
                        if let TapSlot::Block {
                            index,
                            apply_final_norm,
                        } = slot
                        {
                            if *index == final_block {
                                *apply_final_norm = true;
                            }
                        }
                    }
                }
            }
            FinalNormPolicy::ApplyToLastTap => {
                if let Some(apply_final_norm) =
                    raw_slots.iter_mut().rev().find_map(|slot| match slot {
                        TapSlot::Block {
                            apply_final_norm, ..
                        } => Some(apply_final_norm),
                        TapSlot::Embedding => None,
                    })
                {
                    *apply_final_norm = true;
                }
            }
        }

        // Validate combine mode against resolved slot count.
        match self.combine {
            TapCombine::Single if raw_slots.len() != 1 => {
                return Err(TapPolicyError::SingleRequiresOneTap {
                    count: raw_slots.len(),
                });
            }
            TapCombine::Stack { axis } if axis > 3 => {
                return Err(TapPolicyError::InvalidStackAxis { axis });
            }
            _ => {}
        }

        let mut include_embeddings = false;
        let mut unique_blocks = BTreeSet::new();
        for slot in &raw_slots {
            match *slot {
                TapSlot::Embedding => include_embeddings = true,
                TapSlot::Block { index, .. } => {
                    unique_blocks.insert(index);
                }
            }
        }
        let deepest_block = unique_blocks.iter().next_back().copied();
        let max_layers_executed = deepest_block.map_or(0, |last| last + 1);
        let retained_count = usize::from(include_embeddings) + unique_blocks.len();

        Ok(ResolvedTapPlan {
            include_embeddings,
            taps: raw_slots,
            deepest_block,
            max_layers_executed,
            retained_count,
            combine: self.combine,
            mask_mode: self.mask_mode,
            drop_prefix: self.drop_prefix,
        })
    }
}

/// One resolved tap entry in output order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TapSlot {
    /// Post-embedding hidden state (`hidden_states[0]`).
    Embedding,
    /// Output of 0-based decoder block `index` (`hidden_states[index + 1]`).
    Block {
        index: usize,
        apply_final_norm: bool,
    },
}

/// Pure execution plan derived from [`TapPolicy::resolve`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedTapPlan {
    /// Whether the post-embedding state must be retained.
    pub include_embeddings: bool,
    /// Ordered tap slots to emit.
    pub taps: Vec<TapSlot>,
    /// Highest 0-based decoder block index that must execute (`None` for embedding-only plans).
    /// Implementations break out of the layer loop immediately after this block.
    pub deepest_block: Option<usize>,
    /// Total number of decoder layers executed (`deepest_block + 1`, or `0` for embedding-only).
    pub max_layers_executed: usize,
    /// Number of distinct hidden-state tensors retained during the layer loop (never retains
    /// unrequested intermediate layers).
    pub retained_count: usize,
    /// Resolved combination rule for emitted taps.
    pub combine: TapCombine,
    /// Resolved attention masking mode.
    pub mask_mode: TapMaskMode,
    /// Leading sequence tokens to slice off each tapped state.
    pub drop_prefix: usize,
}

impl ResolvedTapPlan {
    /// Whether any emitted tap slot requires `model.norm`.
    pub fn needs_final_norm(&self) -> bool {
        self.taps.iter().any(|slot| {
            matches!(
                slot,
                TapSlot::Block {
                    apply_final_norm: true,
                    ..
                }
            )
        })
    }

    /// Whether 0-based decoder block `block_index` must be retained when it finishes.
    pub fn captures_block(&self, block_index: usize) -> bool {
        self.taps.iter().any(|slot| {
            matches!(
                slot,
                TapSlot::Block { index, .. } if *index == block_index
            )
        })
    }

    /// Validate that `drop_prefix` leaves at least one token in a sequence of length `seq_len`,
    /// returning the remaining output sequence length.
    pub fn validate_seq_len(&self, seq_len: usize) -> std::result::Result<usize, TapPolicyError> {
        if self.drop_prefix >= seq_len {
            return Err(TapPolicyError::DropPrefixExceedsSeqLen {
                drop_prefix: self.drop_prefix,
                seq_len,
            });
        }
        Ok(seq_len - self.drop_prefix)
    }
}

/// Requested activation compute precision for [`EncoderLoadOptions`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ComputePrecision {
    /// Keep the backend's default compute dtype (e.g. BF16 on GPU, F32 on CPU).
    #[default]
    Default,
    /// Run activations, norms (`input_layernorm` / `q_norm` / `k_norm` / `norm`), RoPE, and SDPA
    /// in `F32` while keeping resident projection weights in their compact storage dtype (upcasting
    /// per matmul without doubling resident weight memory).
    F32,
    /// Run compute in `BF16`.
    BF16,
    /// Run compute in `F16`.
    F16,
}

/// Partial / encoder-only loading options for `CausalLm`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderLoadOptions {
    /// Whether to load `lm_head.weight` (or bind the tied projection). `false` skips `lm_head`.
    pub load_lm_head: bool,
    /// Whether to load `model.norm.weight`. `false` skips the final RMSNorm.
    pub load_final_norm: bool,
    /// Optional cap on how many leading decoder blocks (`0..max_layers`) to load. `None` loads
    /// all `cfg.num_layers` blocks.
    pub max_layers: Option<usize>,
    /// Optional explicit weight-key prefix override (e.g. `"model.language_model"`,
    /// `"text_encoder"`, or `""`). When `None`, the loader uses the caller-provided prefix and
    /// standard architecture probing.
    pub weight_prefix: Option<String>,
    /// Activation compute precision override. [`ComputePrecision::F32`] preserves compact weight
    /// storage (BF16 / packed) while upcasting per matmul and keeping norms/RoPE/SDPA in F32.
    pub compute_precision: ComputePrecision,
    /// When `true`, stored GGML block projections load in weight-only `Dequant` mode (keeping
    /// activations full-precision for conditioning parity) instead of `QMatMul`.
    pub prefer_dequant_forward: bool,
    /// When `true`, keep token embeddings pinned to the CPU stream/host and transfer only gathered
    /// rows to the accelerator (e.g. 32B text encoders like MiniMax-H3).
    pub cpu_pinned_embeddings: bool,
}

impl Default for EncoderLoadOptions {
    fn default() -> Self {
        Self::full()
    }
}

impl EncoderLoadOptions {
    /// Full causal-LM load (`lm_head`, `norm`, all layers, default prefix).
    pub const fn full() -> Self {
        Self {
            load_lm_head: true,
            load_final_norm: true,
            max_layers: None,
            weight_prefix: None,
            compute_precision: ComputePrecision::Default,
            prefer_dequant_forward: false,
            cpu_pinned_embeddings: false,
        }
    }

    /// Encoder-only load with all layers and `norm`, skipping `lm_head`.
    pub const fn encoder_only() -> Self {
        Self {
            load_lm_head: false,
            load_final_norm: true,
            max_layers: None,
            weight_prefix: None,
            compute_precision: ComputePrecision::Default,
            prefer_dequant_forward: false,
            cpu_pinned_embeddings: false,
        }
    }

    /// Derive the minimal load options required to execute `policy` on a `num_layers`-block model:
    /// skips `lm_head`, loads `norm` only if `policy` needs it, and caps loaded layers at
    /// `plan.max_layers_executed`.
    pub fn for_tap_policy(
        policy: &TapPolicy,
        num_layers: usize,
    ) -> std::result::Result<Self, TapPolicyError> {
        let plan = policy.resolve(num_layers)?;
        Ok(Self {
            load_lm_head: false,
            load_final_norm: plan.needs_final_norm(),
            max_layers: Some(plan.max_layers_executed),
            weight_prefix: None,
            compute_precision: ComputePrecision::Default,
            prefer_dequant_forward: false,
            cpu_pinned_embeddings: false,
        })
    }

    /// Override whether `lm_head` is loaded.
    pub const fn with_load_lm_head(mut self, load_lm_head: bool) -> Self {
        self.load_lm_head = load_lm_head;
        self
    }

    /// Override whether `model.norm` is loaded.
    pub const fn with_load_final_norm(mut self, load_final_norm: bool) -> Self {
        self.load_final_norm = load_final_norm;
        self
    }

    /// Override the maximum number of decoder layers to load.
    pub const fn with_max_layers(mut self, max_layers: Option<usize>) -> Self {
        self.max_layers = max_layers;
        self
    }

    /// Override the weight-key prefix.
    pub fn with_weight_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.weight_prefix = Some(prefix.into());
        self
    }

    /// Override activation compute precision while preserving resident weight storage.
    pub const fn with_compute_precision(mut self, precision: ComputePrecision) -> Self {
        self.compute_precision = precision;
        self
    }

    /// Prefer weight-only `Dequant` forward for stored GGML block projections.
    pub const fn with_prefer_dequant_forward(mut self, prefer: bool) -> Self {
        self.prefer_dequant_forward = prefer;
        self
    }

    /// Pin token embeddings to the CPU stream / host memory and move only gathered rows.
    pub const fn with_cpu_pinned_embeddings(mut self, pinned: bool) -> Self {
        self.cpu_pinned_embeddings = pinned;
        self
    }

    /// Resolve and validate the number of decoder layers to load against `model_num_layers`.
    pub fn resolve_num_layers(
        &self,
        model_num_layers: usize,
    ) -> std::result::Result<usize, TapPolicyError> {
        match self.max_layers {
            Some(max_layers) if max_layers > model_num_layers => {
                Err(TapPolicyError::MaxLayersOutOfRange {
                    max_layers,
                    num_layers: model_num_layers,
                })
            }
            Some(max_layers) => Ok(max_layers),
            None => Ok(model_num_layers),
        }
    }
}

/// Errors produced when validating or resolving a [`TapPolicy`] or [`EncoderLoadOptions`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TapPolicyError {
    #[error("tap policy selected no layers or hidden states")]
    EmptySelection,
    #[error("tap policy requires at least 1 decoder layer, but model has 0")]
    EmptyModel,
    #[error("penultimate tap requires at least 2 decoder layers, but model has {num_layers}")]
    InsufficientLayersForPenultimate { num_layers: usize },
    #[error("tap block index {index} out of range for model with {num_layers} layers")]
    BlockOutOfRange { index: usize, num_layers: usize },
    #[error(
        "tap hidden_state index {index} out of range for model with {num_layers} layers (valid: 0..={num_layers})"
    )]
    HiddenStateOutOfRange { index: usize, num_layers: usize },
    #[error("TapCombine::Single requires exactly 1 resolved tap, got {count}")]
    SingleRequiresOneTap { count: usize },
    #[error("TapCombine::Stack axis {axis} out of range for 3-D [batch, seq, hidden] states (valid: 0..=3)")]
    InvalidStackAxis { axis: usize },
    #[error("drop_prefix ({drop_prefix}) must be strictly less than sequence length ({seq_len})")]
    DropPrefixExceedsSeqLen { drop_prefix: usize, seq_len: usize },
    #[error(
        "EncoderLoadOptions::max_layers ({max_layers}) exceeds model num_layers ({num_layers})"
    )]
    MaxLayersOutOfRange {
        max_layers: usize,
        num_layers: usize,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flux3_hidden_states_policy_exits_early_and_bounds_retention() {
        // FLUX 3 taps HF hidden_states [4, 8, 12, 16, 20, 24, 28, 32] on 36-layer Qwen3-VL-4B.
        let policy = TapPolicy::hidden_states(vec![4, 8, 12, 16, 20, 24, 28, 32])
            .with_final_norm(FinalNormPolicy::ApplyToFinalBlock)
            .with_combine(TapCombine::ConcatLastDim)
            .with_mask_mode(TapMaskMode::CausalWithPadding);

        let plan = policy.resolve(36).unwrap();
        assert!(!plan.include_embeddings);
        assert_eq!(plan.deepest_block, Some(31));
        assert_eq!(plan.max_layers_executed, 32);
        assert_eq!(plan.retained_count, 8);
        assert!(!plan.needs_final_norm());
        assert_eq!(plan.taps.len(), 8);
        assert_eq!(
            plan.taps[0],
            TapSlot::Block {
                index: 3,
                apply_final_norm: false,
            }
        );
        assert_eq!(
            plan.taps[7],
            TapSlot::Block {
                index: 31,
                apply_final_norm: false,
            }
        );
        assert!(plan.captures_block(3));
        assert!(plan.captures_block(31));
        assert!(!plan.captures_block(0));
        assert!(!plan.captures_block(32));
        assert!(!plan.captures_block(35));

        let load_opts = EncoderLoadOptions::for_tap_policy(&policy, 36).unwrap();
        assert!(!load_opts.load_lm_head);
        assert!(!load_opts.load_final_norm);
        assert_eq!(load_opts.max_layers, Some(32));
        assert_eq!(load_opts.resolve_num_layers(36).unwrap(), 32);
    }

    #[test]
    fn final_and_penultimate_policies_and_norm_variants() {
        let final_plan = TapPolicy::final_hidden().resolve(28).unwrap();
        assert!(!final_plan.include_embeddings);
        assert_eq!(final_plan.deepest_block, Some(27));
        assert_eq!(final_plan.max_layers_executed, 28);
        assert_eq!(final_plan.retained_count, 1);
        assert!(final_plan.needs_final_norm());
        assert_eq!(
            final_plan.taps,
            vec![TapSlot::Block {
                index: 27,
                apply_final_norm: true,
            }]
        );

        let pen_raw = TapPolicy::penultimate().resolve(28).unwrap();
        assert_eq!(pen_raw.deepest_block, Some(26));
        assert_eq!(pen_raw.max_layers_executed, 27);
        assert_eq!(pen_raw.retained_count, 1);
        assert!(!pen_raw.needs_final_norm());
        assert_eq!(
            pen_raw.taps,
            vec![TapSlot::Block {
                index: 26,
                apply_final_norm: false,
            }]
        );

        let pen_normed = TapPolicy::penultimate()
            .with_final_norm(FinalNormPolicy::ApplyToLastTap)
            .resolve(28)
            .unwrap();
        assert!(pen_normed.needs_final_norm());
        assert_eq!(
            pen_normed.taps,
            vec![TapSlot::Block {
                index: 26,
                apply_final_norm: true,
            }]
        );

        let opts = EncoderLoadOptions::for_tap_policy(
            &TapPolicy::penultimate().with_final_norm(FinalNormPolicy::ApplyToLastTap),
            28,
        )
        .unwrap();
        assert!(!opts.load_lm_head);
        assert!(opts.load_final_norm);
        assert_eq!(opts.max_layers, Some(27));
    }

    #[test]
    fn all_hidden_states_matches_hf_layout() {
        let plan = TapPolicy::all_hidden_states().resolve(4).unwrap();
        assert!(plan.include_embeddings);
        assert_eq!(plan.deepest_block, Some(3));
        assert_eq!(plan.max_layers_executed, 4);
        assert_eq!(plan.retained_count, 5);
        assert!(plan.needs_final_norm());
        assert_eq!(
            plan.taps,
            vec![
                TapSlot::Embedding,
                TapSlot::Block {
                    index: 0,
                    apply_final_norm: false,
                },
                TapSlot::Block {
                    index: 1,
                    apply_final_norm: false,
                },
                TapSlot::Block {
                    index: 2,
                    apply_final_norm: false,
                },
                TapSlot::Block {
                    index: 3,
                    apply_final_norm: true,
                },
            ]
        );
    }

    #[test]
    fn embedding_only_tap_runs_zero_layers() {
        let policy = TapPolicy::hidden_states(vec![0]).with_combine(TapCombine::Single);
        let plan = policy.resolve(12).unwrap();
        assert!(plan.include_embeddings);
        assert_eq!(plan.deepest_block, None);
        assert_eq!(plan.max_layers_executed, 0);
        assert_eq!(plan.retained_count, 1);
        assert!(!plan.needs_final_norm());

        let opts = EncoderLoadOptions::for_tap_policy(&policy, 12).unwrap();
        assert_eq!(opts.max_layers, Some(0));
        assert!(!opts.load_final_norm);
        assert!(!opts.load_lm_head);
    }

    #[test]
    fn apply_to_last_tap_finds_last_block_even_with_trailing_embedding() {
        let policy =
            TapPolicy::hidden_states(vec![4, 0]).with_final_norm(FinalNormPolicy::ApplyToLastTap);
        let plan = policy.resolve(8).unwrap();
        assert!(plan.include_embeddings);
        assert!(plan.needs_final_norm());
        assert_eq!(
            plan.taps,
            vec![
                TapSlot::Block {
                    index: 3,
                    apply_final_norm: true,
                },
                TapSlot::Embedding,
            ]
        );

        let embed_only = TapPolicy::hidden_states(vec![0])
            .with_final_norm(FinalNormPolicy::ApplyToLastTap)
            .with_combine(TapCombine::Single);
        let embed_plan = embed_only.resolve(8).unwrap();
        assert!(!embed_plan.needs_final_norm());
        assert_eq!(embed_plan.taps, vec![TapSlot::Embedding]);
    }

    #[test]
    fn duplicate_and_out_of_order_taps_preserve_order_and_dedup_retention() {
        let policy = TapPolicy::blocks(vec![5, 2, 5])
            .with_final_norm(FinalNormPolicy::ApplyToLastTap)
            .with_combine(TapCombine::InterleaveLastDim)
            .with_mask_mode(TapMaskMode::Bidirectional)
            .with_drop_prefix(7);

        let plan = policy.resolve(10).unwrap();
        assert!(!plan.include_embeddings);
        assert_eq!(plan.deepest_block, Some(5));
        assert_eq!(plan.max_layers_executed, 6);
        assert_eq!(plan.retained_count, 2);
        assert_eq!(plan.drop_prefix, 7);
        assert!(plan.mask_mode.is_bidirectional());
        assert!(!plan.mask_mode.is_causal());
        assert!(!plan.mask_mode.requires_additive_mask());
        assert_eq!(
            plan.taps,
            vec![
                TapSlot::Block {
                    index: 5,
                    apply_final_norm: false,
                },
                TapSlot::Block {
                    index: 2,
                    apply_final_norm: false,
                },
                TapSlot::Block {
                    index: 5,
                    apply_final_norm: true,
                },
            ]
        );
        assert_eq!(plan.validate_seq_len(20).unwrap(), 13);
        assert_eq!(
            plan.validate_seq_len(7).unwrap_err(),
            TapPolicyError::DropPrefixExceedsSeqLen {
                drop_prefix: 7,
                seq_len: 7,
            }
        );
    }

    #[test]
    fn mask_mode_predicates_cover_all_variants() {
        assert!(TapMaskMode::Causal.is_causal());
        assert!(!TapMaskMode::Causal.is_bidirectional());
        assert!(!TapMaskMode::Causal.requires_additive_mask());

        assert!(TapMaskMode::CausalWithPadding.is_causal());
        assert!(!TapMaskMode::CausalWithPadding.is_bidirectional());
        assert!(TapMaskMode::CausalWithPadding.requires_additive_mask());

        assert!(!TapMaskMode::Bidirectional.is_causal());
        assert!(TapMaskMode::Bidirectional.is_bidirectional());
        assert!(!TapMaskMode::Bidirectional.requires_additive_mask());

        assert!(!TapMaskMode::BidirectionalWithPadding.is_causal());
        assert!(TapMaskMode::BidirectionalWithPadding.is_bidirectional());
        assert!(TapMaskMode::BidirectionalWithPadding.requires_additive_mask());

        assert!(!TapMaskMode::Explicit.is_causal());
        assert!(!TapMaskMode::Explicit.is_bidirectional());
        assert!(!TapMaskMode::Explicit.requires_additive_mask());
    }

    #[test]
    fn refusal_and_bounds_errors_are_typed() {
        assert_eq!(
            TapPolicy::final_hidden().resolve(0).unwrap_err(),
            TapPolicyError::EmptyModel
        );
        assert_eq!(
            TapPolicy::penultimate().resolve(1).unwrap_err(),
            TapPolicyError::InsufficientLayersForPenultimate { num_layers: 1 }
        );
        assert_eq!(
            TapPolicy::blocks(vec![]).resolve(8).unwrap_err(),
            TapPolicyError::EmptySelection
        );
        assert_eq!(
            TapPolicy::hidden_states(vec![]).resolve(8).unwrap_err(),
            TapPolicyError::EmptySelection
        );
        assert_eq!(
            TapPolicy::blocks(vec![8]).resolve(8).unwrap_err(),
            TapPolicyError::BlockOutOfRange {
                index: 8,
                num_layers: 8,
            }
        );
        assert_eq!(
            TapPolicy::hidden_states(vec![9]).resolve(8).unwrap_err(),
            TapPolicyError::HiddenStateOutOfRange {
                index: 9,
                num_layers: 8,
            }
        );
        assert_eq!(
            TapPolicy::blocks(vec![0, 1])
                .with_combine(TapCombine::Single)
                .resolve(8)
                .unwrap_err(),
            TapPolicyError::SingleRequiresOneTap { count: 2 }
        );
        assert_eq!(
            TapPolicy::blocks(vec![0, 1])
                .with_combine(TapCombine::Stack { axis: 4 })
                .resolve(8)
                .unwrap_err(),
            TapPolicyError::InvalidStackAxis { axis: 4 }
        );
        assert_eq!(
            EncoderLoadOptions::full()
                .with_max_layers(Some(10))
                .resolve_num_layers(8)
                .unwrap_err(),
            TapPolicyError::MaxLayersOutOfRange {
                max_layers: 10,
                num_layers: 8,
            }
        );
    }

    #[test]
    fn encoder_load_options_defaults_and_builders() {
        let full = EncoderLoadOptions::default();
        assert_eq!(full, EncoderLoadOptions::full());
        assert!(full.load_lm_head);
        assert!(full.load_final_norm);
        assert_eq!(full.max_layers, None);
        assert_eq!(full.weight_prefix, None);
        assert_eq!(full.compute_precision, ComputePrecision::Default);
        assert!(!full.prefer_dequant_forward);
        assert!(!full.cpu_pinned_embeddings);

        let custom = EncoderLoadOptions::encoder_only()
            .with_load_final_norm(false)
            .with_max_layers(Some(6))
            .with_weight_prefix("text_encoder")
            .with_compute_precision(ComputePrecision::F32)
            .with_prefer_dequant_forward(true)
            .with_cpu_pinned_embeddings(true);
        assert!(!custom.load_lm_head);
        assert!(!custom.load_final_norm);
        assert_eq!(custom.max_layers, Some(6));
        assert_eq!(custom.weight_prefix.as_deref(), Some("text_encoder"));
        assert_eq!(custom.compute_precision, ComputePrecision::F32);
        assert!(custom.prefer_dequant_forward);
        assert!(custom.cpu_pinned_embeddings);
    }
}
