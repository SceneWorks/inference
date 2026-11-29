//! **The parameterized QK-norm + RoPE + layout primitive** and the **adapter/quant-aware fused QKV
//! projection** (SC-18319, epic 18304 P4).
//!
//! Implementation owned by [`mlx_layers::qkv`] (`SW-6987` / `BACK-4`) and re-exported here verbatim
//! so every `mlx_gen::qkv::*` consumer and test keeps identical APIs and diagnostics.

pub use mlx_layers::qkv::{
    apply_rope, apply_rope_1d, apply_rope_eager, fused_qkv, fused_rope, merge_heads,
    plan_fused_rope, prepare, repeat_kv, set_fused_qkv, set_fused_rope, split_heads,
    transpose_heads, AttnPrepSpec, Exemption, FusedQkvGuard, FusedQkvProjection, FusedRopeGuard,
    FusedRopePlan, FusedRopeRefusal, NoFusion, NormDtype, QkNormPlacement, QkNormSpec, QkvHeads,
    QkvPart, QkvSource, Rope1d, RopeDtype, RopeFrequencies, RopeSpec, RopeStyle, RopeTables,
    RotationAxes, StreamOrder, EXEMPTIONS, FUSED_ROPE_SITE, FUSED_ROPE_TOGGLE,
};

#[cfg(test)]
use crate::adapters::AdaptableLinear;
#[cfg(test)]
use mlx_rs::ops::{add, concatenate_axis, multiply, split_sections};
#[cfg(test)]
use mlx_rs::{Array, Dtype};

#[cfg(test)]
mod rope_route_tests;
#[cfg(test)]
mod tests;
