//! Leaf + stage building blocks of the Qwen-Image causal-Conv3d VAE, re-exported from the
//! shared [`mlx_gen::codecs::wan_causal3d`] codec (`ENG-10` / `COMP-2`).

pub use mlx_gen::codecs::wan_causal3d::blocks::{
    rms_norm_channels, WanAttnBlock as AttentionBlock3D, WanConv as CausalConv3d,
    WanMidBlock as MidBlock3D, WanResBlock as ResBlock3D, WanResample as Resample3d,
    DECODE_ATTENTION_QUANTUM, DECODE_ATTENTION_SCORE_ELEMENTS, DECODE_RESNET_QUANTUM,
    DECODE_UPSAMPLE_QUANTUM,
};
