//! The shared **AdaLN modulation** for the candle DiT providers (SW-6127, feature SW-F287).
//!
//! Owned by [`candle_layers::adaln`] (`SW-6987` / `BACK-4`, backed by `candle_quant_kernels::adaln`
//! and `candle_quant_kernels::adaln_chain`) and re-exported here verbatim.

pub use candle_layers::adaln::{
    adaln, adaln_block_dim, adaln_chain, adaln_chain_norm_reference, adaln_chain_reference,
    adaln_chain_scale_only, adaln_chain_scale_only_reference, adaln_norm_reference,
    adaln_reference, adaln_scale_only, adaln_scale_only_reference, chain_block_dim, check_adaln,
    check_adaln_chain, gated, layer_adaln, modulate, modulate_eager, modulate_with, plan_adaln,
    plan_adaln_chain, rms_adaln, scale_shift, AdaLayerNormContinuous, AdaLayerNormSingle,
    AdaLayerNormZero, AdaLn, AdaLnChain, AdaLnPlan, AdaLnRefusal, AdaNorm, ChainNorm, ChainPlan,
    ChainPrecision, Modulation, OperandMeta, ParamKind, ScaleForm, ADALN_CHAIN_SRC,
    ADALN_MAX_ELEMS, ADALN_PATH, ADALN_SRC,
};
