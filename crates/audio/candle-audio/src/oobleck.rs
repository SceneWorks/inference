//! Shared Oobleck VAE building blocks (`SW-6999`, `COMP-2`).
//!
//! Serves both [`candle-audio-acestep`] and [`candle-audio-yue2`] without creating cross-crate
//! kernel dependencies (`candle-quant-kernels` stays inside `yue2` and plugs in via
//! [`OobleckConvKernel`]) and without shifting floating-point operation order (`DEC-7` Class `(a)`):
//! - `acestep` keeps log-scale runtime-exponentiated SnakeBeta (`OobleckSnakeBeta::LogScale`),
//!   `fold_weight_norm_gv`, and `ConvTranspose1d` native `padding`/`output_padding`.
//! - `yue2` keeps pre-exponentiated FP32->dtype SnakeBeta (`OobleckSnakeBeta::Precomputed`),
//!   `fold_weight_norm`, unpadded `conv_transpose1d` + symmetric `narrow` crop, and optional
//!   CUDA fixed-reduction BF16 hooks via [`OobleckConvKernel`].

use std::marker::PhantomData;

use candle_core::{DType, Result, Tensor, D};
use candle_nn::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig};

/// Default SnakeBeta non-zero denominator floor (`1e-9`).
pub const OOBLECK_SNAKE_EPS: f64 = 1e-9;

/// Shared Oobleck encoder/decoder stack hyperparameter shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OobleckStackConfig {
    /// Audio channels on the waveform side (`in_channels` / `out_channels`).
    pub audio_channels: usize,
    /// Base channel width.
    pub channels: usize,
    /// Latent channel width (encoder carries `2 * latent_dim` for posterior mean + scale).
    pub latent_dim: usize,
    /// Width multipliers per stage.
    pub c_mults: Vec<usize>,
    /// Temporal downsample/upsample strides per stage (encoder order; decoder reverses).
    pub strides: Vec<usize>,
}

impl OobleckStackConfig {
    /// Total temporal hop factor (`∏ strides`).
    pub fn hop_length(&self) -> usize {
        self.strides.iter().product()
    }
}

/// 1-D convolution kernel dispatch hook for Oobleck layers.
///
/// [`StandardOobleckKernel`] runs Candle's built-in `Tensor::conv1d` / `Tensor::conv_transpose1d`.
/// Families with custom backend reductions (e.g. `yue2` CUDA BF16 fixed reduction) supply their
/// own implementation locally without adding kernel dependencies to `candle-audio`.
pub trait OobleckConvKernel {
    fn conv1d(
        x: &Tensor,
        w: &Tensor,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Result<Tensor>;

    fn conv_transpose1d(
        x: &Tensor,
        w: &Tensor,
        stride: usize,
        padding: usize,
        output_padding: usize,
    ) -> Result<Tensor>;
}

/// Default Candle `conv1d` / `conv_transpose1d` kernel dispatcher.
#[derive(Clone, Copy, Debug, Default)]
pub struct StandardOobleckKernel;

impl OobleckConvKernel for StandardOobleckKernel {
    fn conv1d(
        x: &Tensor,
        w: &Tensor,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Result<Tensor> {
        __model_proof_output!(x.conv1d(w, padding, stride, dilation, 1))
    }

    fn conv_transpose1d(
        x: &Tensor,
        w: &Tensor,
        stride: usize,
        padding: usize,
        output_padding: usize,
    ) -> Result<Tensor> {
        __model_proof_output!(x.conv_transpose1d(w, padding, output_padding, stride, 1, 1))
    }
}

/// Shared Oobleck SnakeBeta activation preserving the family's exact numerical form.
#[derive(Clone, Debug)]
pub enum OobleckSnakeBeta {
    /// Log-scale parameters exponentiated per forward pass (`s² / (exp(β) + eps)`), matching ACE-Step.
    LogScale { alpha: Tensor, beta: Tensor },
    /// Pre-exponentiated FP32→dtype parameters (`inv_beta · sin²(alpha · x)`), matching YuE2.
    Precomputed { alpha: Tensor, inv_beta: Tensor },
}

impl OobleckSnakeBeta {
    /// Build a precomputed SnakeBeta node from stored log-scale `[C]` parameters in FP32, then
    /// cast to `dtype` (YuE2 load semantics).
    pub fn from_log_params_precomputed(
        raw_alpha: &Tensor,
        raw_beta: &Tensor,
        channels: usize,
        dtype: DType,
    ) -> Result<Self> {
        let alpha = raw_alpha
            .to_dtype(DType::F32)?
            .exp()?
            .reshape((1, channels, 1))?
            .to_dtype(dtype)?;
        let inv_beta = (raw_beta.to_dtype(DType::F32)?.exp()? + OOBLECK_SNAKE_EPS)?
            .recip()?
            .reshape((1, channels, 1))?
            .to_dtype(dtype)?;
        Ok(Self::Precomputed { alpha, inv_beta })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::LogScale { alpha, beta } => {
                let alpha = alpha.exp()?;
                let beta = beta.exp()?;
                let ax = __model_proof_output!(x.broadcast_mul(&alpha))?;
                let s = ax.sin()?;
                let s2 = (&s * &s)?;
                __model_proof_output!(
                    x + __model_proof_output!(s2.broadcast_div(&(&beta + OOBLECK_SNAKE_EPS)?))?
                )
            }
            Self::Precomputed { alpha, inv_beta } => {
                let s = __model_proof_output!(x.broadcast_mul(alpha))?
                    .sin()?
                    .sqr()?;
                __model_proof_output!(x + __model_proof_output!(s.broadcast_mul(inv_beta))?)
            }
        }
    }
}

/// Compute 1-D dilated convolution output length (`floor((n + 2*p - d*(k - 1) - 1) / s) + 1`).
pub const fn oobleck_conv1d_output_length(
    n: i64,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> i64 {
    (n + 2 * padding as i64 - dilation as i64 * (kernel as i64 - 1) - 1).div_euclid(stride as i64)
        + 1
}

/// Compute transposed 1-D convolution output length before/after crop.
pub const fn oobleck_conv_transpose1d_output_length(
    n: i64,
    kernel: usize,
    stride: usize,
    padding: usize,
    output_padding: usize,
) -> i64 {
    (n - 1) * stride as i64 - 2 * padding as i64 + (kernel as i64 - 1) + output_padding as i64 + 1
}

/// Weight-norm-folded 1-D conv parameterized by [`OobleckConvKernel`].
#[derive(Clone, Debug)]
pub struct OobleckConv1d<K = StandardOobleckKernel> {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    _kernel: PhantomData<fn() -> K>,
}

impl<K: OobleckConvKernel> OobleckConv1d<K> {
    pub fn new(
        weight: Tensor,
        bias: Option<Tensor>,
        kernel: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Self {
        Self {
            weight,
            bias,
            kernel,
            stride,
            padding,
            dilation,
            _kernel: PhantomData,
        }
    }

    pub fn from_candle_conv(c: &Conv1d, cfg: Conv1dConfig) -> Result<Self> {
        let kernel = c.weight().dim(2)?;
        Ok(Self::new(
            c.weight().clone(),
            c.bias().cloned(),
            kernel,
            cfg.stride,
            cfg.padding,
            cfg.dilation,
        ))
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = K::conv1d(x, &self.weight, self.stride, self.padding, self.dilation)?;
        match &self.bias {
            Some(b) => __model_proof_output!(y.broadcast_add(&b.reshape((1, (), 1))?)),
            None => Ok(y),
        }
    }

    pub fn output_length(&self, n: i64) -> i64 {
        oobleck_conv1d_output_length(n, self.kernel, self.stride, self.padding, self.dilation)
    }
}

/// Weight-norm-folded transposed 1-D conv supporting both Candle native `padding`/`output_padding`
/// (ACE-Step) and unpadded `conv_transpose1d` + symmetric narrow crop (YuE2).
#[derive(Clone, Debug)]
pub struct OobleckConvT1d<K = StandardOobleckKernel> {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
    pub output_padding: usize,
    pub crop_symmetric_padding: bool,
    _kernel: PhantomData<fn() -> K>,
}

impl<K: OobleckConvKernel> OobleckConvT1d<K> {
    /// Construct a transposed conv matching YuE2 (unpadded kernel + post-crop by `padding`).
    pub fn new_post_cropped(
        weight: Tensor,
        bias: Option<Tensor>,
        kernel: usize,
        stride: usize,
        padding: usize,
    ) -> Self {
        Self {
            weight,
            bias,
            kernel,
            stride,
            padding,
            output_padding: 0,
            crop_symmetric_padding: true,
            _kernel: PhantomData,
        }
    }

    /// Construct a transposed conv passing `padding` and `output_padding` directly to Candle (ACE-Step).
    pub fn from_candle_conv_t(c: &ConvTranspose1d, cfg: ConvTranspose1dConfig) -> Result<Self> {
        let kernel = c.weight().dim(2)?;
        Ok(Self {
            weight: c.weight().clone(),
            bias: c.bias().cloned(),
            kernel,
            stride: cfg.stride,
            padding: cfg.padding,
            output_padding: cfg.output_padding,
            crop_symmetric_padding: false,
            _kernel: PhantomData,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = if self.crop_symmetric_padding {
            let raw = K::conv_transpose1d(x, &self.weight, self.stride, 0, 0)?;
            let len = raw.dim(D::Minus1)? - 2 * self.padding;
            raw.narrow(D::Minus1, self.padding, len)?
        } else {
            K::conv_transpose1d(
                x,
                &self.weight,
                self.stride,
                self.padding,
                self.output_padding,
            )?
        };
        match &self.bias {
            Some(b) => __model_proof_output!(y.broadcast_add(&b.reshape((1, (), 1))?)),
            None => Ok(y),
        }
    }

    pub fn output_length(&self, n: i64) -> i64 {
        oobleck_conv_transpose1d_output_length(
            n,
            self.kernel,
            self.stride,
            self.padding,
            self.output_padding,
        )
    }
}

/// Shared Oobleck residual unit (`Snake -> k7(dil) -> Snake -> k1 + symmetric residual add`).
#[derive(Clone, Debug)]
pub struct OobleckResidualUnit<K = StandardOobleckKernel> {
    pub snake1: OobleckSnakeBeta,
    pub conv1: OobleckConv1d<K>,
    pub snake2: OobleckSnakeBeta,
    pub conv2: OobleckConv1d<K>,
}

impl<K: OobleckConvKernel> OobleckResidualUnit<K> {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.conv1.forward(&self.snake1.forward(x)?)?;
        let y = self.conv2.forward(&self.snake2.forward(&h)?)?;
        let pad = (x.dim(D::Minus1)? - y.dim(D::Minus1)?) / 2;
        if pad > 0 {
            y.broadcast_add(&x.narrow(D::Minus1, pad, y.dim(D::Minus1)?)?)
        } else {
            y + x
        }
    }
}

/// Shared Oobleck decoder upsample block (`SnakeBeta -> ConvTranspose1d -> 3 x ResidualUnit`).
#[derive(Clone, Debug)]
pub struct OobleckDecoderBlock<K = StandardOobleckKernel> {
    pub snake: OobleckSnakeBeta,
    pub up: OobleckConvT1d<K>,
    pub res: [OobleckResidualUnit<K>; 3],
}

impl<K: OobleckConvKernel> OobleckDecoderBlock<K> {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = self.up.forward(&self.snake.forward(x)?)?;
        for r in &self.res {
            x = r.forward(&x)?;
        }
        Ok(x)
    }
}

/// Shared Oobleck encoder downsample block (`3 x ResidualUnit -> SnakeBeta -> strided Conv1d`).
#[derive(Clone, Debug)]
pub struct OobleckEncoderBlock<K = StandardOobleckKernel> {
    pub res: [OobleckResidualUnit<K>; 3],
    pub snake: OobleckSnakeBeta,
    pub down: OobleckConv1d<K>,
}

impl<K: OobleckConvKernel> OobleckEncoderBlock<K> {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for r in &self.res {
            x = r.forward(&x)?;
        }
        self.down.forward(&self.snake.forward(&x)?)
    }
}

/// Candle wrapper helper preserving `candle_nn::Conv1d` parity checks.
pub fn fold_candle_conv1d(c: &Conv1d, cfg: Conv1dConfig) -> Result<OobleckConv1d> {
    OobleckConv1d::from_candle_conv(c, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oobleck_length_arithmetic_matches_acestep_and_yue2_schedules() {
        // ACE-Step strides [2, 4, 4, 6, 10] -> product 1920 (even strides yield exact n * s).
        for s in [2usize, 4, 6, 8, 10] {
            let p = s.div_ceil(2);
            let op = (2 * s).saturating_sub(s + 2 * p);
            for n in [1i64, 8, 25] {
                assert_eq!(
                    oobleck_conv_transpose1d_output_length(n, 2 * s, s, p, op),
                    n * s as i64
                );
            }
            // YuE2 strides with output_padding=0: k=2*s, s, p=ceil(s/2), op=0
            let n = 10i64;
            let raw = oobleck_conv_transpose1d_output_length(n, 2 * s, s, 0, 0);
            let cropped = oobleck_conv_transpose1d_output_length(n, 2 * s, s, p, 0);
            assert_eq!(raw - 2 * p as i64, cropped);
        }
        // Odd stride s=5 with symmetric post-crop padding p=3: raw=55, cropped=49.
        assert_eq!(
            oobleck_conv_transpose1d_output_length(10, 10, 5, 0, 0) - 6,
            oobleck_conv_transpose1d_output_length(10, 10, 5, 3, 0)
        );
        let cfg = OobleckStackConfig {
            audio_channels: 2,
            channels: 128,
            latent_dim: 64,
            c_mults: vec![1, 2, 4, 8, 16],
            strides: vec![2, 4, 4, 6, 10],
        };
        assert_eq!(cfg.hop_length(), 1920);
        assert_eq!(oobleck_conv1d_output_length(1920, 4, 2, 1, 1), 960);
    }
}
