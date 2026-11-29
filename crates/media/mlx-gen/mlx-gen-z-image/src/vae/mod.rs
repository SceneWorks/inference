//! Z-Image 16-ch AutoencoderKL VAE backed by shared [`mlx_gen::codecs::AutoencoderKl2d`] (`SW-6997`).
//!
//! Modules take/return NCHW (mirroring the fork's per-module transpose convention) and delegate all
//! execution and bounded tiling to the shared NHWC codec implementation.

pub mod attention;
pub mod conv_layers;
pub mod decoder;
pub mod down_encoder_block;
pub mod down_sampler;
pub mod encoder;
mod hooks;
pub mod mid_block;
pub mod resnet_block;
pub mod up_decoder_block;
pub mod up_sampler;

pub use attention::VaeAttention;
pub use decoder::{Decoder, Vae, VaeDecoderConfig};
pub use down_encoder_block::DownEncoderBlock;
pub use down_sampler::DownSampler;
pub use encoder::{Encoder, EncoderRef, VaeEncoderConfig};
pub use resnet_block::ResnetBlock2D;
pub use up_sampler::UpSampler;
