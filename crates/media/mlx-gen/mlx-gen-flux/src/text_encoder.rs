//! FLUX.1 prompt text path: thin facade over the shared L2 [`mlx_gen::towers::clip_text`] and
//! [`mlx_gen::towers::t5`] towers (`SW-7004`).

use mlx_gen::quant::DEFAULT_GROUP_SIZE;
use mlx_gen::towers::clip_text::{ClipTextConfig, ClipTextTower};
use mlx_gen::towers::t5::{T5Config, T5TextEncoder as SharedT5TextEncoder};
use mlx_gen::weights::{join, Weights};
use mlx_gen::Result;
use mlx_rs::Array;

pub use mlx_gen::towers::t5::{validate_t5_group_size, T5BlockStream, T5Geometry, T5_BLOCKS};

pub struct FluxTextEncoders {
    pub t5: T5TextEncoder,
    pub clip: ClipTextEncoder,
}

impl FluxTextEncoders {
    pub fn encode(&self, t5_ids: &Array, clip_ids: &Array) -> Result<(Array, Array)> {
        Ok((self.t5.forward(t5_ids)?, self.clip.forward(clip_ids)?))
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.t5.quantize(bits)?;
        self.clip.quantize(bits)?;
        Ok(())
    }
}

/// FLUX.1 CLIP-L pooled text encoder backed by [`mlx_gen::towers::clip_text::ClipTextTower`].
pub struct ClipTextEncoder {
    tower: ClipTextTower,
}

impl ClipTextEncoder {
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        let clip_prefix = join(prefix, "text_model");
        let cfg = ClipTextConfig::flux_clip_l_77();
        let tower = ClipTextTower::from_weights_with_linear_loader(
            w,
            &clip_prefix,
            &cfg,
            DEFAULT_GROUP_SIZE,
            |weights, base, bias| mlx_gen::quant::lin(weights, base, bias, DEFAULT_GROUP_SIZE),
        )?;
        Ok(Self { tower })
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.tower.quantize(bits, true)
    }

    /// `tokens`: `[1, 77]` int32. Returns pooled CLIP embedding `[1, 768]`, selected at the
    /// first argmax token id.
    pub fn forward(&self, tokens: &Array) -> Result<Array> {
        Ok(self.tower.forward(tokens)?.pooled)
    }
}

/// FLUX.1 T5 v1.1 text encoder backed by [`mlx_gen::towers::t5::T5TextEncoder`].
pub struct T5TextEncoder {
    inner: SharedT5TextEncoder,
}

impl T5TextEncoder {
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Self::from_weights_with_group_size(w, prefix, DEFAULT_GROUP_SIZE)
    }

    pub fn from_weights_with_group_size(
        w: &Weights,
        prefix: &str,
        group_size: i32,
    ) -> Result<Self> {
        Self::from_weights_with_geometry(w, prefix, group_size, T5Geometry::XXL)
    }

    pub fn from_weights_with_geometry(
        w: &Weights,
        prefix: &str,
        group_size: i32,
        geometry: T5Geometry,
    ) -> Result<Self> {
        let cfg = T5Config::hf_with_geometry(geometry);
        let inner = SharedT5TextEncoder::from_weights_with_linear_loader(
            w,
            prefix,
            group_size,
            &cfg,
            |weights, base, gs| mlx_gen::quant::lin(weights, base, false, gs),
        )?;
        Ok(Self { inner })
    }

    pub fn with_block_stream(mut self, stream: T5BlockStream) -> Result<Self> {
        self.inner = self.inner.with_block_stream(stream)?;
        Ok(self)
    }

    pub fn is_streamable(&self) -> bool {
        self.inner.is_streamable()
    }

    pub fn resident_block_count(&self) -> usize {
        self.inner.resident_block_count()
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.inner.quantize(bits)
    }

    pub fn quantize_with_group_size(&mut self, bits: i32, group_size: i32) -> Result<()> {
        self.inner.quantize_with_group_size(bits, group_size)
    }

    pub fn forward(&self, tokens: &Array) -> Result<Array> {
        self.inner.forward(tokens)
    }

    pub fn forward_masked(&self, tokens: &Array, mask: Option<&Array>) -> Result<Array> {
        self.inner.forward_masked(tokens, mask)
    }

    pub fn forward_masked_windowed(
        &self,
        tokens: &Array,
        mask: Option<&Array>,
        window: Option<usize>,
        cancel: &mlx_gen::CancelFlag,
    ) -> Result<Array> {
        self.inner
            .forward_masked_windowed(tokens, mask, window, cancel)
    }
}
