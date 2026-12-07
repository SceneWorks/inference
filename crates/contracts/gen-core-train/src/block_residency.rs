//! Shared trainer block-residency contract and planner (`SW-7433` / OPT-6, E11 `equiv-memory`).
//!
//! Reduces device training weight residency from all transformer/UNet blocks to **1 block + trunk**
//! during checkpointed forward and reverse-order recompute backward while keeping trainable adapter
//! parameters (`LoRA`, `LoKr`, `ControlNet` branches) resident on device.
//!
//! This is the single backend-neutral planner shared by every Candle and MLX trainer:
//! - Under [`TrainerBlockResidency::Auto`], resident blocks are selected whenever the effective
//!   device budget covers `trunk + all blocks + non_block_step_bytes` and optimized composition is
//!   not requested; otherwise 1-block-window streaming is selected automatically when eligible.
//! - Under optimized memory composition (`optimized_composition = true`), `Auto` selects 1-block
//!   streaming whenever checkpointed adapter training is eligible so peak device weight residency
//!   stays bounded to `trunk + max_block`.
//! - Peak weight accounting is exact:
//!   - [`ResolvedBlockResidency::Resident`]: `trunk_weight_bytes + sum(block_weight_bytes)`
//!   - [`ResolvedBlockResidency::Streamed1Block`]: `trunk_weight_bytes + max(block_weight_bytes)`

use gen_core::train::{TrainerBlockResidency, TrainingConfig};
use gen_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// Resolved block residency selected for one training run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolvedBlockResidency {
    /// All frozen blocks remain resident on device.
    Resident,
    /// Frozen blocks stay off-device (host RAM on Candle, deferred/lazy on MLX) and stream
    /// through a 1-block device window during checkpointed forward and reverse-order backward.
    Streamed1Block,
}

impl ResolvedBlockResidency {
    /// Canonical diagnostic label.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Streamed1Block => "streamed_1_block",
        }
    }

    /// Whether 1-block-window streaming is active.
    pub const fn is_streamed(self) -> bool {
        matches!(self, Self::Streamed1Block)
    }

    /// Number of simultaneously device-resident blocks for a stack of `block_count` blocks.
    pub const fn window_blocks(self, block_count: usize) -> usize {
        if block_count == 0 {
            return 0;
        }
        match self {
            Self::Resident => block_count,
            Self::Streamed1Block => 1,
        }
    }
}

/// Optional `model_options` key allowing callers to request a specific block residency via the
/// portable `TrainingConfig::model_options` bag when `TrainingConfig::block_residency` is `Auto`.
pub const MODEL_OPTION_BLOCK_RESIDENCY: &str = "block_residency";

/// Optional `model_options` boolean key selecting E11 optimized memory composition for training.
pub const MODEL_OPTION_OPTIMIZED_COMPOSITION: &str = "optimized_composition";

/// Resolve the effective [`TrainerBlockResidency`] requested by `cfg`, honoring explicit
/// [`TrainingConfig::block_residency`] first and otherwise checking
/// `cfg.model_options["block_residency"]`.
pub fn trainer_block_residency_from_config(cfg: &TrainingConfig) -> Result<TrainerBlockResidency> {
    if cfg.block_residency != TrainerBlockResidency::Auto {
        return Ok(cfg.block_residency);
    }
    match cfg.model_options.get(MODEL_OPTION_BLOCK_RESIDENCY) {
        None | Some(serde_json::Value::Null) => Ok(TrainerBlockResidency::Auto),
        Some(serde_json::Value::String(raw)) => TrainerBlockResidency::parse(raw).ok_or_else(|| {
            Error::Unsupported(format!(
                "training config: unsupported model_options.{MODEL_OPTION_BLOCK_RESIDENCY} \
                 '{raw}'; expected one of auto, resident, streamed_1_block"
            ))
        }),
        Some(other) => Err(Error::Unsupported(format!(
            "training config: model_options.{MODEL_OPTION_BLOCK_RESIDENCY} must be a string, got {other}"
        ))),
    }
}

/// Whether `cfg` requests E11 optimized memory composition via
/// `cfg.model_options["optimized_composition"]`.
pub fn optimized_composition_from_config(cfg: &TrainingConfig) -> Result<bool> {
    match cfg.model_options.get(MODEL_OPTION_OPTIMIZED_COMPOSITION) {
        None | Some(serde_json::Value::Null) => Ok(false),
        Some(serde_json::Value::Bool(flag)) => Ok(*flag),
        Some(other) => Err(Error::Unsupported(format!(
            "training config: model_options.{MODEL_OPTION_OPTIMIZED_COMPOSITION} must be a boolean, \
             got {other}"
        ))),
    }
}

/// Inputs to [`plan_trainer_block_residency`].
///
/// All optional/newer fields carry `#[serde(default)]` so serialized configs remain backward
/// compatible.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainerBlockResidencyInput {
    /// Requested residency policy (`Auto`, `Resident`, or `Streamed1Block`).
    #[serde(default)]
    pub requested: TrainerBlockResidency,
    /// Whether gradient checkpointing is active for the block stack.
    #[serde(default)]
    pub checkpointed: bool,
    /// Whether the run updates base model weights directly (full fine-tune). 1-block streaming
    /// applies only to frozen base blocks with resident trainable adapters.
    #[serde(default)]
    pub full_finetune: bool,
    /// Whether E11 optimized memory composition is active. Under `Auto`, optimized composition
    /// chooses 1-block streaming whenever checkpointed adapter training is eligible.
    #[serde(default)]
    pub optimized_composition: bool,
    /// Always-resident trunk weight bytes (embedders, patch/conv in, norm_out, output heads,
    /// precomputed modulation tables, non-streamed refiners/conditioners).
    #[serde(default)]
    pub trunk_weight_bytes: u64,
    /// Frozen base weight bytes of each streamable transformer/UNet block.
    #[serde(default)]
    pub block_weight_bytes: Vec<u64>,
    /// Device bytes required during the step independent of block weight residency (trainable
    /// adapter factors, gradients, optimizer state, boundary activations, one block's backward
    /// working set, caches).
    #[serde(default)]
    pub non_block_step_bytes: u64,
    /// Effective device memory budget in bytes (`None` when unbounded / unknown).
    #[serde(default)]
    pub budget_bytes: Option<u64>,
}

impl TrainerBlockResidencyInput {
    /// Construct an input for a stack of `block_count` uniform blocks of `per_block_bytes` each.
    #[allow(clippy::too_many_arguments)]
    pub fn uniform_blocks(
        requested: TrainerBlockResidency,
        checkpointed: bool,
        full_finetune: bool,
        optimized_composition: bool,
        trunk_weight_bytes: u64,
        block_count: usize,
        per_block_bytes: u64,
        non_block_step_bytes: u64,
        budget_bytes: Option<u64>,
    ) -> Self {
        Self {
            requested,
            checkpointed,
            full_finetune,
            optimized_composition,
            trunk_weight_bytes,
            block_weight_bytes: vec![per_block_bytes; block_count],
            non_block_step_bytes,
            budget_bytes,
        }
    }

    /// Construct an input directly from a [`TrainingConfig`] and a trainer's measured/structural
    /// weight and step byte counts.
    pub fn from_config(
        cfg: &TrainingConfig,
        trunk_weight_bytes: u64,
        block_weight_bytes: Vec<u64>,
        non_block_step_bytes: u64,
        budget_bytes: Option<u64>,
    ) -> Result<Self> {
        Ok(Self {
            requested: trainer_block_residency_from_config(cfg)?,
            checkpointed: cfg.gradient_checkpointing,
            full_finetune: cfg.full_finetune,
            optimized_composition: optimized_composition_from_config(cfg)?,
            trunk_weight_bytes,
            block_weight_bytes,
            non_block_step_bytes,
            budget_bytes,
        })
    }
}

/// Resolved block residency plan and peak-weight accounting produced by
/// [`plan_trainer_block_residency`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainerBlockResidencyPlan {
    /// Selected residency mode.
    pub residency: ResolvedBlockResidency,
    /// Number of blocks simultaneously resident on device (`1` when streamed, `block_count` when
    /// resident).
    pub window_blocks: usize,
    /// Total streamable blocks in the stack.
    pub block_count: usize,
    /// Always-resident trunk weight bytes.
    pub trunk_weight_bytes: u64,
    /// Sum of frozen weight bytes across all blocks in the stack.
    pub total_block_weight_bytes: u64,
    /// Largest single block's frozen weight bytes.
    pub max_block_weight_bytes: u64,
    /// Peak device weight residency for `residency`:
    /// - `Resident`: `trunk_weight_bytes + total_block_weight_bytes`
    /// - `Streamed1Block`: `trunk_weight_bytes + max_block_weight_bytes`
    pub peak_device_weight_bytes: u64,
    /// Frozen block weight bytes retained off-device (host RAM / lazy backing store):
    /// - `Resident`: `0`
    /// - `Streamed1Block`: `total_block_weight_bytes`
    pub host_block_weight_bytes: u64,
    /// Estimated total device step bytes (`peak_device_weight_bytes + non_block_step_bytes`).
    pub estimated_device_bytes: u64,
    /// Estimated total device step bytes if every block stayed resident.
    pub resident_estimated_device_bytes: u64,
    /// Estimated total device step bytes under 1-block-window streaming.
    pub streamed_estimated_device_bytes: u64,
    /// Device weight bytes saved compared to resident blocks (`0` when resident).
    pub saved_device_weight_bytes: u64,
    /// Whether `estimated_device_bytes` fits inside `budget_bytes` (`true` when unbounded).
    pub fits_budget: bool,
}

impl TrainerBlockResidencyPlan {
    /// Convenience predicate matching [`ResolvedBlockResidency::is_streamed`].
    pub const fn is_streamed(&self) -> bool {
        self.residency.is_streamed()
    }
}

/// Plan frozen block weight residency for one training run.
///
/// Selection rules:
/// 1. [`TrainerBlockResidency::Resident`]: always keeps all blocks resident on device.
/// 2. [`TrainerBlockResidency::Streamed1Block`]: requires `checkpointed == true` and
///    `full_finetune == false` (returns [`Error::Unsupported`] otherwise). Selects 1-block-window
///    streaming (or `Resident` only when `block_count == 0`).
/// 3. [`TrainerBlockResidency::Auto`]:
///    - If `!checkpointed || full_finetune || block_count <= 1`: selects `Resident`.
///    - Else if `optimized_composition`: selects `Streamed1Block`.
///    - Else if `budget_bytes` is `Some(budget)` and `resident_estimated_device_bytes > budget`:
///      selects `Streamed1Block`.
///    - Otherwise (budget covers resident blocks, or unbounded): selects `Resident`.
pub fn plan_trainer_block_residency(
    input: &TrainerBlockResidencyInput,
) -> Result<TrainerBlockResidencyPlan> {
    let block_count = input.block_weight_bytes.len();
    let total_block_weight_bytes = input
        .block_weight_bytes
        .iter()
        .copied()
        .fold(0u64, u64::saturating_add);
    let max_block_weight_bytes = input.block_weight_bytes.iter().copied().max().unwrap_or(0);

    let resident_weight_bytes = input
        .trunk_weight_bytes
        .saturating_add(total_block_weight_bytes);
    let streamed_weight_bytes = input
        .trunk_weight_bytes
        .saturating_add(max_block_weight_bytes);

    let resident_estimated_device_bytes =
        resident_weight_bytes.saturating_add(input.non_block_step_bytes);
    let streamed_estimated_device_bytes =
        streamed_weight_bytes.saturating_add(input.non_block_step_bytes);

    let residency = match input.requested {
        TrainerBlockResidency::Resident => ResolvedBlockResidency::Resident,
        TrainerBlockResidency::Streamed1Block => {
            if !input.checkpointed {
                return Err(Error::Unsupported(
                    "trainer block residency: streamed_1_block requires gradient_checkpointing = true"
                        .into(),
                ));
            }
            if input.full_finetune {
                return Err(Error::Unsupported(
                    "trainer block residency: streamed_1_block requires frozen base blocks \
                     (adapter training, not full_finetune)"
                        .into(),
                ));
            }
            if block_count == 0 {
                ResolvedBlockResidency::Resident
            } else {
                ResolvedBlockResidency::Streamed1Block
            }
        }
        TrainerBlockResidency::Auto => {
            let eligible = input.checkpointed && !input.full_finetune && block_count > 1;
            if !eligible {
                ResolvedBlockResidency::Resident
            } else if input.optimized_composition {
                ResolvedBlockResidency::Streamed1Block
            } else if let Some(budget) = input.budget_bytes {
                if resident_estimated_device_bytes <= budget {
                    ResolvedBlockResidency::Resident
                } else {
                    ResolvedBlockResidency::Streamed1Block
                }
            } else {
                ResolvedBlockResidency::Resident
            }
        }
    };

    let (peak_device_weight_bytes, host_block_weight_bytes, estimated_device_bytes) =
        match residency {
            ResolvedBlockResidency::Resident => {
                (resident_weight_bytes, 0, resident_estimated_device_bytes)
            }
            ResolvedBlockResidency::Streamed1Block => (
                streamed_weight_bytes,
                total_block_weight_bytes,
                streamed_estimated_device_bytes,
            ),
        };

    let saved_device_weight_bytes = resident_weight_bytes.saturating_sub(peak_device_weight_bytes);
    let fits_budget = input
        .budget_bytes
        .is_none_or(|budget| estimated_device_bytes <= budget);

    Ok(TrainerBlockResidencyPlan {
        residency,
        window_blocks: residency.window_blocks(block_count),
        block_count,
        trunk_weight_bytes: input.trunk_weight_bytes,
        total_block_weight_bytes,
        max_block_weight_bytes,
        peak_device_weight_bytes,
        host_block_weight_bytes,
        estimated_device_bytes,
        resident_estimated_device_bytes,
        streamed_estimated_device_bytes,
        saved_device_weight_bytes,
        fits_budget,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resume::training_config_fingerprint;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    #[test]
    fn auto_selects_resident_when_budget_covers_all_blocks() {
        // 40 blocks x 500 MiB = 20 GiB blocks + 1 GiB trunk + 4 GiB step = 25 GiB resident.
        let input = TrainerBlockResidencyInput::uniform_blocks(
            TrainerBlockResidency::Auto,
            true,
            false,
            false,
            GIB,
            40,
            500 * MIB,
            4 * GIB,
            Some(32 * GIB),
        );
        let plan = plan_trainer_block_residency(&input).unwrap();
        assert_eq!(plan.residency, ResolvedBlockResidency::Resident);
        assert_eq!(plan.window_blocks, 40);
        assert_eq!(plan.peak_device_weight_bytes, GIB + 40 * 500 * MIB);
        assert_eq!(plan.host_block_weight_bytes, 0);
        assert_eq!(plan.saved_device_weight_bytes, 0);
        assert!(plan.fits_budget);
    }

    #[test]
    fn auto_selects_1_block_streaming_when_resident_exceeds_budget_and_prices_1_block_plus_trunk() {
        // 40 blocks x 500 MiB = 20 GiB blocks + 1 GiB trunk + 4 GiB step = 25 GiB resident,
        // 1 block + trunk + step = 5.5 GiB streamed -> fits 12 GiB budget!
        let input = TrainerBlockResidencyInput::uniform_blocks(
            TrainerBlockResidency::Auto,
            true,
            false,
            false,
            GIB,
            40,
            500 * MIB,
            4 * GIB,
            Some(12 * GIB),
        );
        let plan = plan_trainer_block_residency(&input).unwrap();
        assert_eq!(plan.residency, ResolvedBlockResidency::Streamed1Block);
        assert_eq!(plan.window_blocks, 1);
        assert_eq!(
            plan.peak_device_weight_bytes,
            GIB + 500 * MIB,
            "peak device weights must equal exactly 1 block + trunk"
        );
        assert_eq!(plan.host_block_weight_bytes, 40 * 500 * MIB);
        assert_eq!(plan.saved_device_weight_bytes, 39 * 500 * MIB);
        assert_eq!(plan.estimated_device_bytes, GIB + 500 * MIB + 4 * GIB);
        assert!(plan.fits_budget);
    }

    #[test]
    fn auto_selects_1_block_streaming_in_optimized_composition_even_when_budget_covers_resident() {
        let input = TrainerBlockResidencyInput::uniform_blocks(
            TrainerBlockResidency::Auto,
            true,
            false,
            true,
            512 * MIB,
            24,
            256 * MIB,
            2 * GIB,
            Some(96 * GIB),
        );
        let plan = plan_trainer_block_residency(&input).unwrap();
        assert_eq!(plan.residency, ResolvedBlockResidency::Streamed1Block);
        assert_eq!(plan.window_blocks, 1);
        assert_eq!(plan.peak_device_weight_bytes, 512 * MIB + 256 * MIB);
        assert_eq!(plan.saved_device_weight_bytes, 23 * 256 * MIB);
        assert!(plan.fits_budget);
    }

    #[test]
    fn heterogeneous_unet_and_flux3_blocks_price_largest_single_block_plus_trunk() {
        let input = TrainerBlockResidencyInput {
            requested: TrainerBlockResidency::Streamed1Block,
            checkpointed: true,
            full_finetune: false,
            optimized_composition: false,
            trunk_weight_bytes: 120 * MIB,
            // Heterogeneous down/mid/up UNet or early/single DiT blocks.
            block_weight_bytes: vec![80 * MIB, 320 * MIB, 640 * MIB, 400 * MIB, 90 * MIB],
            non_block_step_bytes: 512 * MIB,
            budget_bytes: Some(2 * GIB),
        };
        let plan = plan_trainer_block_residency(&input).unwrap();
        assert_eq!(plan.residency, ResolvedBlockResidency::Streamed1Block);
        assert_eq!(plan.window_blocks, 1);
        assert_eq!(plan.max_block_weight_bytes, 640 * MIB);
        assert_eq!(
            plan.total_block_weight_bytes,
            (80 + 320 + 640 + 400 + 90) * MIB
        );
        assert_eq!(
            plan.peak_device_weight_bytes,
            120 * MIB + 640 * MIB,
            "heterogeneous peak device weights must equal trunk + max_block"
        );
        assert_eq!(plan.host_block_weight_bytes, plan.total_block_weight_bytes);
        assert!(plan.fits_budget);
    }

    #[test]
    fn explicit_streamed_refuses_uncheckpointed_or_full_finetune() {
        let unckpt = TrainerBlockResidencyInput::uniform_blocks(
            TrainerBlockResidency::Streamed1Block,
            false,
            false,
            false,
            GIB,
            8,
            100 * MIB,
            GIB,
            None,
        );
        assert!(matches!(
            plan_trainer_block_residency(&unckpt),
            Err(Error::Unsupported(_))
        ));

        let full = TrainerBlockResidencyInput::uniform_blocks(
            TrainerBlockResidency::Streamed1Block,
            true,
            true,
            false,
            GIB,
            8,
            100 * MIB,
            GIB,
            None,
        );
        assert!(matches!(
            plan_trainer_block_residency(&full),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn serde_defaults_preserve_backward_compatibility() {
        let legacy_json =
            r#"{"checkpointed": true, "trunk_weight_bytes": 100, "block_weight_bytes": [50, 60]}"#;
        let parsed: TrainerBlockResidencyInput = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(parsed.requested, TrainerBlockResidency::Auto);
        assert!(!parsed.full_finetune);
        assert!(!parsed.optimized_composition);
        assert_eq!(parsed.non_block_step_bytes, 0);
        assert_eq!(parsed.budget_bytes, None);

        let roundtrip: TrainerBlockResidency = serde_json::from_str(
            &serde_json::to_string(&TrainerBlockResidency::Streamed1Block).unwrap(),
        )
        .unwrap();
        assert_eq!(roundtrip, TrainerBlockResidency::Streamed1Block);
    }

    #[test]
    fn config_model_options_and_resume_fingerprint_invariance() {
        let mut cfg = TrainingConfig {
            gradient_checkpointing: true,
            ..TrainingConfig::default()
        };
        let fp_auto = training_config_fingerprint(&cfg);

        cfg.block_residency = TrainerBlockResidency::Streamed1Block;
        assert_eq!(
            training_config_fingerprint(&cfg),
            fp_auto,
            "1-block streaming is numerically equivalent and must preserve resume fingerprint"
        );

        cfg.block_residency = TrainerBlockResidency::Auto;
        cfg.model_options.insert(
            MODEL_OPTION_BLOCK_RESIDENCY.into(),
            serde_json::Value::String("streamed_1_block".into()),
        );
        cfg.model_options.insert(
            MODEL_OPTION_OPTIMIZED_COMPOSITION.into(),
            serde_json::Value::Bool(true),
        );
        assert_eq!(
            trainer_block_residency_from_config(&cfg).unwrap(),
            TrainerBlockResidency::Streamed1Block
        );
        assert!(optimized_composition_from_config(&cfg).unwrap());
    }
}
