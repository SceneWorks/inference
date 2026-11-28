//! Declarative [`WeightPlan`] compilation, typed pre-GPU receipts, and the 10-stage weight
//! lifecycle contract (`SW-6992`, `WGT-1`, `WGT-2`, `REG-1`, `M1`, `AP13`).
//!
//! This module stays strictly tensor-neutral (`gen-core` zero-tensor invariant):
//! - [`WeightPlan`] / [`ComponentPlan`] declare source dialects, key rules, backend-conditional
//!   layout rules, dtype policies and dtype islands, quantization predicates and alignment
//!   fallbacks, per-component quant tiers and [`TierIntegrityPolicy`] floors, [`BlockLayout`], and
//!   [`WeightExpectation`]s.
//! - [`compile_weight_plan`] compiles purely from checkpoint headers ([`HeaderInventory`]),
//!   reusing [`crate::checkpoint_codec::CheckpointCodecRegistry`], [`crate::stored_ggml`],
//!   [`crate::tier_integrity`], and [`crate::ArtifactSeal`] / [`crate::PreparedFilePins`]. It
//!   fails closed on missing keys, dialect mismatches, unsupported codecs, tier-floor violations,
//!   or duplicate/ambiguous key mappings **before any GPU payload movement**, emitting a
//!   deterministic canonical JSON [`WeightPlanReceipt`] (`AP13`).
//! - [`WeightLifecycleStage`] / [`WeightLifecycleHooks`] / [`WeightLifecycleDriver`] define the
//!   10-stage lifecycle (`Stage -> PinSeal -> Plan -> Decode -> Layout -> Quantize -> Residency ->
//!   Bind -> Adapters -> Receipt`) with [`crate::LoadActivityContext`] integration and
//!   [`crate::CancelFlag`] checkpoints at every stage.

mod compile;
mod lifecycle;
mod plan;

#[cfg(test)]
mod tests;

pub use compile::*;
pub use lifecycle::*;
pub use plan::*;
