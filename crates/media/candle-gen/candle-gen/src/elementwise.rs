//! Fused elementwise chains of a DiT block, shared by the candle providers: the `situ` feed-forward
//! gate and the scaled residual add. Owned by `candle_quant_kernels::dit_elementwise`.

pub use candle_quant_kernels::dit_elementwise::{
    add_scaled, add_scaled_reference, situ, situ_reference, AddScale, ADD_SCALED_PATH, SITU_PATH,
};
