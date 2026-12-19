//! Family-agnostic trainer helpers for the backend-neutral [`Trainer`] contract (split out of
//! gen-core in sc-27316): request validation against a [`TrainerDescriptor`], rectangular
//! aspect-ratio assignment and cropping, subject-mask decode, auxiliary-loss scheduling, resume
//! identity, and the body/face loss geometry. The contract itself — [`Trainer`],
//! [`TrainingRequest`], [`TrainingConfig`] and the shapes they carry — stays in
//! [`gen_core::train`] and is re-exported here so a trainer reaches the whole surface from one
//! path. Tensor-free, like gen-core.

pub use gen_core::train::*;

pub mod aspect_ratio;
pub mod aux_schedule;
pub mod block_residency;
pub mod body;
pub mod canvas;
pub mod face_loss;
pub mod h3_image;
pub mod ideogram_4_6;
pub mod prodigy;
pub mod qlora;
pub mod resume;
pub mod subject_mask;

pub use aux_schedule::{
    combine_step_terms, perceptual_footprint_bytes, plan_in_band, plan_step, AltKey,
    AuxAlternation, AuxModelFootprint, StepPlan,
};
pub use block_residency::{
    optimized_composition_from_config, plan_trainer_block_residency,
    trainer_block_residency_from_config, ResolvedBlockResidency, TrainerBlockResidencyInput,
    TrainerBlockResidencyPlan, MODEL_OPTION_BLOCK_RESIDENCY, MODEL_OPTION_OPTIMIZED_COMPOSITION,
};
pub use prodigy::{
    prodigy_d_coef_from_config, DEFAULT_PRODIGY_D_COEF, MODEL_OPTION_PRODIGY_D_COEF,
};
pub use qlora::{
    optimizer_precision_from_config, qlora_quantized_base_from_config, validate_qlora_load_quant,
    validate_qlora_request, MODEL_OPTION_OPTIMIZER_PRECISION, MODEL_OPTION_QLORA_QUANTIZED_BASE,
};
use serde_json::{Map as JsonMap, Value as JsonValue};

/// Anima's domain-separated per-step training noise key, shared by MLX and Candle.
pub fn anima_noise_seed(seed: u64, step: u32) -> u64 {
    // Independent from the timestep stream and avoids the old seed+step adjacent collision.
    technique_noise_key(seed, 0x414e_494d_415f_4e53, step, 0)
}

mod validate;
pub use validate::*;

#[cfg(test)]
mod tests;
