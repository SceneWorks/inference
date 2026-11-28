//! Backend-neutral Layer Kit II contracts and pure host math (`SW-6987` / `BACK-4` / `COMP-4`).
//!
//! Zero tensor dependencies: every type and helper here operates purely on Rust scalars, slices,
//! and standard library containers so `mlx-layers` and `candle-layers` share one audited source of
//! truth for:
//!
//! - [`SinusoidSpec`] and sinusoidal timestep math ([`sinusoid_inv_freq_f32`],
//!   [`sinusoid_embed_host_f32`]).
//! - Shared QKV / RoPE / Norm / MLP / Patchify policy enums ([`RopeStyle`], [`QkNormPlacement`],
//!   [`StreamOrder`], [`RotationAxes`], [`NormDtype`], [`RopeDtype`], [`QkvPart`],
//!   [`ActivationKind`], [`ConvLayout`], [`PatchOrder`]).
//! - Shared rotary frequency schedules ([`standard_inv_freq`], [`proportional_inv_freq`],
//!   [`ntk_inv_freq`], [`yarn_inv_freq`]) and 3-D multimodal MRoPE positions ([`mrope_positions`]).
//! - Bounded FIFO geometry cache ([`GeometryCache`]) and 2-D / 3-D coordinate grid builders
//!   ([`pos_ids_2d_coords`], [`pos_ids_3d_coords`]).

use std::sync::Mutex;

use crate::error::{Error, Result};

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Sinusoidal timestep specification & host math
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Scalar precision used to evaluate sinusoidal timestep exponents and trig.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SinusoidComputeDtype {
    /// Standard `f32` arithmetic (matching diffusers / PyTorch `torch.float32`).
    #[default]
    F32,
    /// `f64` frequency/angle computation rounded once to `f32` at the output.
    F64,
}

/// Where and in what precision the inverse-frequency exponent is evaluated.
///
/// Some pinned family goldens depend on the ~1e-7 ULP difference between host `libm::exp` and
/// device `exp` (e.g., FLUX.1 MLX evaluates `exp` on-device in `f32`, whereas Z-Image, SenseNova,
/// MiniMax-H3, and Candle providers compute `inv_freq` on the host). Making this an explicit field
/// of [`SinusoidSpec`] lets every family migrate bit-exactly without silently perturbing goldens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SinusoidFreqEval {
    /// Host `f32` `(-max_period.ln() * i / denom).exp()`.
    #[default]
    HostF32,
    /// Host `f64` `(-max_period.ln() * i / denom).exp() as f32` (Anima, MiniMax-H3).
    HostF64,
    /// On-device `f32` `exp((arange * -ln(max_period)) / denom)` (FLUX.1 MLX parity).
    DeviceF32,
}

/// Complete, backend-neutral specification for sinusoidal timestep embeddings (`[N, dim]`).
///
/// Unifies every diffusers / GLIDE / DiT sinusoidal variant across the workspace:
/// - `args[k] = (t * time_factor * scale) * exp(-ln(max_period) * k / (half - downscale_freq_shift))`
/// - Output channel order: `[cos, sin]` when [`Self::effective_cos_first`] is `true`, `[sin, cos]`
///   otherwise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SinusoidSpec {
    /// When `true`, emit `[cos(args), sin(args)]`; when `false`, emit `[sin(args), cos(args)]`.
    pub cos_first: bool,
    /// Maximum sinusoidal period (typically `10_000.0`).
    pub max_period: f64,
    /// Multiplicative scale applied to the timestep (`1000.0` for raw sigmas in `[0, 1]`, `1.0`
    /// when pre-scaled).
    pub scale: f32,
    /// Subtracted from `dim / 2` in the frequency denominator (`0.0` for modern DiTs, `1.0` for
    /// classic diffusers `Timesteps` with `downscale_freq_shift = 1`).
    pub downscale_freq_shift: f64,
    /// Additional timestep multiplier applied before `scale` (e.g., `1000.0` for models whose
    /// scheduler supplies normalized `t ∈ [0, 1]` while `scale` remains `1.0`).
    pub time_factor: f32,
    /// Diffusers alias for `cos_first`: `true` flips `[sin, cos]` to `[cos, sin]`. Both
    /// `cos_first` and `flip_sin_to_cos` stay synchronized through the builder methods; see
    /// [`Self::effective_cos_first`].
    pub flip_sin_to_cos: bool,
    /// Precision of angle/trig computation ([`SinusoidComputeDtype::F32`] or `F64`).
    pub compute_dtype: SinusoidComputeDtype,
    /// Host vs device inverse-frequency exponent evaluation policy.
    pub freq_eval: SinusoidFreqEval,
}

impl Default for SinusoidSpec {
    fn default() -> Self {
        Self::diffusers_cos_first()
    }
}

impl SinusoidSpec {
    /// Standard diffusers `get_timestep_embedding(..., flip_sin_to_cos=True,
    /// downscale_freq_shift=0, max_period=10000)` with unit scale and host `f32` frequencies.
    pub const fn diffusers_cos_first() -> Self {
        Self {
            cos_first: true,
            max_period: 10_000.0,
            scale: 1.0,
            downscale_freq_shift: 0.0,
            time_factor: 1.0,
            flip_sin_to_cos: true,
            compute_dtype: SinusoidComputeDtype::F32,
            freq_eval: SinusoidFreqEval::HostF32,
        }
    }

    /// Diffusers `Timesteps(scale=scale, flip_sin_to_cos=True, downscale_freq_shift=0)`.
    pub const fn diffusers_scaled(scale: f32) -> Self {
        Self {
            scale,
            ..Self::diffusers_cos_first()
        }
    }

    /// `[sin, cos]` ordering (`cos_first = false`, `flip_sin_to_cos = false`).
    pub const fn sin_first() -> Self {
        Self {
            cos_first: false,
            flip_sin_to_cos: false,
            ..Self::diffusers_cos_first()
        }
    }

    /// FLUX.1 / Chroma on-device `f32` exponent policy (`mlx_gen::nn::timestep_sincos`).
    pub const fn flux_device() -> Self {
        Self {
            freq_eval: SinusoidFreqEval::DeviceF32,
            ..Self::diffusers_cos_first()
        }
    }

    /// Host `f64` frequency exponent rounded to `f32` (Anima / MiniMax-H3).
    pub const fn host_f64_freqs() -> Self {
        Self {
            freq_eval: SinusoidFreqEval::HostF64,
            ..Self::diffusers_cos_first()
        }
    }

    /// Effective `[cos, sin]` vs `[sin, cos]` ordering.
    ///
    /// Both `cos_first` and `flip_sin_to_cos` default to `true`, so disabling either via struct
    /// update syntax produces `[sin, cos]`. Using [`Self::with_cos_first`] or
    /// [`Self::with_flip_sin_to_cos`] keeps both fields synchronized.
    #[inline]
    pub const fn effective_cos_first(&self) -> bool {
        self.cos_first && self.flip_sin_to_cos
    }

    #[inline]
    pub const fn with_cos_first(mut self, cos_first: bool) -> Self {
        self.cos_first = cos_first;
        self.flip_sin_to_cos = cos_first;
        self
    }

    #[inline]
    pub const fn with_flip_sin_to_cos(mut self, flip: bool) -> Self {
        self.cos_first = flip;
        self.flip_sin_to_cos = flip;
        self
    }

    #[inline]
    pub const fn with_max_period(mut self, max_period: f64) -> Self {
        self.max_period = max_period;
        self
    }

    #[inline]
    pub const fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    #[inline]
    pub const fn with_downscale_freq_shift(mut self, shift: f64) -> Self {
        self.downscale_freq_shift = shift;
        self
    }

    #[inline]
    pub const fn with_time_factor(mut self, time_factor: f32) -> Self {
        self.time_factor = time_factor;
        self
    }

    #[inline]
    pub const fn with_compute_dtype(mut self, compute_dtype: SinusoidComputeDtype) -> Self {
        self.compute_dtype = compute_dtype;
        self
    }

    #[inline]
    pub const fn with_freq_eval(mut self, freq_eval: SinusoidFreqEval) -> Self {
        self.freq_eval = freq_eval;
        self
    }

    /// Validate `dim` and spec parameters before computing frequencies.
    pub fn validate(&self, dim: usize) -> Result<usize> {
        if dim == 0 || !dim.is_multiple_of(2) {
            return Err(Error::Msg(format!(
                "SinusoidSpec: dim must be positive and even, got {dim}"
            )));
        }
        if !self.max_period.is_finite() || self.max_period <= 0.0 {
            return Err(Error::Msg(format!(
                "SinusoidSpec: max_period must be finite and > 0, got {}",
                self.max_period
            )));
        }
        let half = dim / 2;
        let denom = half as f64 - self.downscale_freq_shift;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(Error::Msg(format!(
                "SinusoidSpec: half ({half}) - downscale_freq_shift ({}) must be > 0",
                self.downscale_freq_shift
            )));
        }
        Ok(half)
    }
}

/// Compute the `dim / 2` sinusoidal inverse frequencies on the host as `f32`, honouring
/// `spec.freq_eval`, `spec.max_period`, and `spec.downscale_freq_shift`.
pub fn sinusoid_inv_freq_f32(dim: usize, spec: &SinusoidSpec) -> Result<Vec<f32>> {
    let half = spec.validate(dim)?;
    let denom = half as f64 - spec.downscale_freq_shift;
    let freqs = match spec.freq_eval {
        SinusoidFreqEval::HostF32 | SinusoidFreqEval::DeviceF32 => {
            let neg_ln = -(spec.max_period as f32).ln();
            let denom32 = denom as f32;
            (0..half)
                .map(|k| (neg_ln * k as f32 / denom32).exp())
                .collect()
        }
        SinusoidFreqEval::HostF64 => {
            let neg_ln = -spec.max_period.ln();
            (0..half)
                .map(|k| ((neg_ln * k as f64) / denom).exp() as f32)
                .collect()
        }
    };
    Ok(freqs)
}

/// Compute sinusoidal timestep embeddings on the host for `timesteps`, returning row-major
/// `[timesteps.len(), dim]` `f32` values.
pub fn sinusoid_embed_host_f32(
    timesteps: &[f32],
    dim: usize,
    spec: &SinusoidSpec,
) -> Result<Vec<f32>> {
    let half = spec.validate(dim)?;
    let cos_first = spec.effective_cos_first();
    let mut out = Vec::with_capacity(timesteps.len() * dim);

    match spec.compute_dtype {
        SinusoidComputeDtype::F32 => {
            let inv = sinusoid_inv_freq_f32(dim, spec)?;
            for &t in timesteps {
                let scaled_t = if spec.time_factor == 1.0 {
                    t * spec.scale
                } else {
                    (t * spec.time_factor) * spec.scale
                };
                if cos_first {
                    for &f in &inv {
                        out.push((scaled_t * f).cos());
                    }
                    for &f in &inv {
                        out.push((scaled_t * f).sin());
                    }
                } else {
                    for &f in &inv {
                        out.push((scaled_t * f).sin());
                    }
                    for &f in &inv {
                        out.push((scaled_t * f).cos());
                    }
                }
            }
        }
        SinusoidComputeDtype::F64 => {
            let neg_ln = -spec.max_period.ln();
            let denom = half as f64 - spec.downscale_freq_shift;
            let inv: Vec<f64> = (0..half)
                .map(|k| ((neg_ln * k as f64) / denom).exp())
                .collect();
            let factor = f64::from(spec.time_factor) * f64::from(spec.scale);
            for &t in timesteps {
                let scaled_t = f64::from(t) * factor;
                if cos_first {
                    for &f in &inv {
                        out.push((scaled_t * f).cos() as f32);
                    }
                    for &f in &inv {
                        out.push((scaled_t * f).sin() as f32);
                    }
                } else {
                    for &f in &inv {
                        out.push((scaled_t * f).sin() as f32);
                    }
                    for &f in &inv {
                        out.push((scaled_t * f).cos() as f32);
                    }
                }
            }
        }
    }

    Ok(out)
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Shared Layer Kit II policy enums
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Which rotary-embedding pairing / table convention a stream uses (`qkv` knobs 2, 3, 7).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RopeStyle {
    /// No rotation applied; any supplied tables are ignored.
    #[default]
    None,
    /// Adjacent-pair complex rotation (`(x[2i], x[2i+1])`) with half-width `[.., head_dim/2]`
    /// tables.
    AdjacentPair,
    /// Half-split (`rotate_half`, HF/NeoX convention) with full-width `[.., head_dim]` tables.
    RotateHalf,
    /// Half-split paired form (`(a, b)` halves rotated via `rope_rotate`) with half-width
    /// `[.., head_dim/2]` tables.
    HalvesPaired,
    /// Adjacent-pair rotation with full-width `[.., head_dim]` repeat-interleaved tables
    /// (`x * cos + rotate_pairwise(x) * sin`).
    InterleavedFull,
}

/// Where QK-norm sits relative to the head split, and over which axis it reduces (`qkv` knob 1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QkNormPlacement {
    /// Per-head RMSNorm over `head_dim`, applied after the head split.
    #[default]
    PerHeadPostSplit,
    /// RMSNorm over the full `heads * head_dim` projection, applied before the head split.
    FullDimPreSplit,
}

/// Which stream leads a joint image/text attention sequence (`qkv` knob 11).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamOrder {
    /// `[image, text]` (Lens, Ideogram).
    ImageFirst,
    /// `[text, image]` (Mage, Chroma, PID).
    TextFirst,
}

impl StreamOrder {
    /// Number of tokens in the leading stream — the split boundary after joint attention.
    #[inline]
    pub const fn lead_tokens(self, image_tokens: usize, text_tokens: usize) -> usize {
        match self {
            Self::ImageFirst => image_tokens,
            Self::TextFirst => text_tokens,
        }
    }
}

/// Axis layout in which a family runs QK-norm and RoPE.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RotationAxes {
    /// `[B, S, H, D]` — rotate before the SDPA transpose.
    #[default]
    TokenMajor,
    /// `[B, H, S, D]` — transpose first, then rotate.
    HeadMajor,
}

/// Precision policy under which QK-norm / RMSNorm runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NormDtype {
    /// No explicit casts; run in the stream's own dtype.
    #[default]
    Native,
    /// Cast the stream to `f32` before normalizing and leave the result (and value stream in `qkv`)
    /// in `f32`.
    PromoteToF32,
    /// Cast stream and weight to `f32`, normalize, then cast the result back to the stream's dtype.
    F32RoundTrip,
    /// Eager `f32` `x * rsqrt(mean(x^2) + eps)` followed by a separate `f32` weight multiply,
    /// leaving the result in `f32`.
    EagerF32,
}

/// Output dtype policy of rotary embeddings (`qkv` knob 12).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RopeDtype {
    /// Leave backend dtype promotion standing (e.g., `bf16` stream × `f32` tables → `f32` SDPA).
    #[default]
    Promoted,
    /// Compute promoted in `f32`, then cast the result back to the input stream's dtype.
    RestoreInput,
    /// Narrow `(cos, sin)` tables to the stream's dtype before multiplying so nothing promotes.
    Stream,
}

/// Named selector for Q/K/V parts of a [`FusedQkvProjection`](crate::layer_kit::QkvPart).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QkvPart {
    Q,
    K,
    V,
}

impl QkvPart {
    /// Position of this projection in `[q | k | v]` packed row order.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Q => 0,
            Self::K => 1,
            Self::V => 2,
        }
    }
}

/// Activation function selector for shared MLP blocks (`FeedForward`, `GatedMlp`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ActivationKind {
    #[default]
    Silu,
    GeluTanh,
    GeluExact,
    GeluQuick,
}

/// Explicit tensor layout at convolution boundaries (`patchify` / VAE / DiT conv helpers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConvLayout {
    /// Channels-last (`[B, H, W, C]` for 2-D, `[B, D, H, W, C]` for 3-D — native MLX layout).
    Nhwc,
    /// Channels-first (`[B, C, H, W]` for 2-D, `[B, C, D, H, W]` for 3-D — native PyTorch/Candle).
    Nchw,
}

/// Channel-vs-patch ordering inside flattened patch vectors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PatchOrder {
    /// Patch spatial/temporal dims slowest, channels fastest: `(ph, pw, C)` or `(pt, ph, pw, C)`.
    #[default]
    ChannelLast,
    /// Channels slowest, patch dims fastest: `(C, ph, pw)` or `(C, pt, ph, pw)`.
    ChannelFirst,
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Shared RoPE frequency schedules & MRoPE positions (pure host math)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Standard RoPE inverse-frequency schedule: `inv_freq[i] = 1 / theta^(2i / dim)` for
/// `i in 0..dim/2`.
pub fn standard_inv_freq(dim: usize, theta: f32) -> Vec<f32> {
    let half = dim / 2;
    (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / dim as f32))
        .collect()
}

/// Proportional RoPE inverse-frequency schedule (Gemma 4 `rope_type: "proportional"`):
/// the leading `floor(partial_rotary_factor * head_dim / 2)` entries hold
/// `theta^(-2i / head_dim) / factor`, and the tail is `0.0`.
pub fn proportional_inv_freq(
    head_dim: usize,
    theta: f32,
    partial_rotary_factor: f32,
    factor: f32,
) -> Vec<f32> {
    let half = head_dim / 2;
    let rope_angles = ((partial_rotary_factor * head_dim as f32) / 2.0)
        .floor()
        .clamp(0.0, half as f32) as usize;
    (0..half)
        .map(|i| {
            if i < rope_angles {
                1.0 / theta.powf((2 * i) as f32 / head_dim as f32) / factor
            } else {
                0.0
            }
        })
        .collect()
}

/// Llama-3 NTK-by-parts inverse-frequency schedule (`rope_scaling: "llama3"`).
///
/// Low-frequency components (long wavelength) are divided by `factor`; high-frequency components
/// pass through unchanged; the band between is linearly smoothed. Collapses to
/// [`standard_inv_freq`] when `factor == 1.0`.
pub fn ntk_inv_freq(
    head_dim: usize,
    theta: f32,
    factor: f32,
    low_freq_factor: f32,
    high_freq_factor: f32,
    original_context: f32,
) -> Vec<f32> {
    let half = head_dim / 2;
    let low_freq_wavelen = original_context / low_freq_factor;
    let high_freq_wavelen = original_context / high_freq_factor;
    (0..half)
        .map(|i| {
            let inv = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
            let wavelen = 2.0 * std::f32::consts::PI / inv;
            if wavelen > low_freq_wavelen {
                inv / factor
            } else if wavelen < high_freq_wavelen {
                inv
            } else {
                let smooth = (original_context / wavelen - low_freq_factor)
                    / (high_freq_factor - low_freq_factor);
                (1.0 - smooth) * inv / factor + smooth * inv
            }
        })
        .collect()
}

/// YaRN wavelength-ramped inverse-frequency schedule (`rope_scaling: "yarn"`, DeepSeek-V2/V3).
///
/// Blends extrapolated (`theta^(-2i/rope_dim)`) and interpolated (`extra / factor`) frequencies
/// across the `[beta_fast, beta_slow]` correction band over `original_context`.
pub fn yarn_inv_freq(
    rope_dim: usize,
    theta: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    original_context: f32,
) -> Vec<f32> {
    let dim = rope_dim as f32;
    let half = rope_dim / 2;
    let correction_dim = |num_rotations: f32| -> f32 {
        (dim * (original_context / (num_rotations * 2.0 * std::f32::consts::PI)).ln())
            / (2.0 * theta.ln())
    };
    let low = correction_dim(beta_fast).floor().max(0.0);
    let high = correction_dim(beta_slow).ceil().min(dim - 1.0);
    let span = if (high - low).abs() < 1e-3 {
        1e-3
    } else {
        high - low
    };
    (0..half)
        .map(|i| {
            let freq_extra = 1.0 / theta.powf((2 * i) as f32 / dim);
            let freq_inter = freq_extra / factor;
            let ramp = ((i as f32 - low) / span).clamp(0.0, 1.0);
            freq_inter * ramp + freq_extra * (1.0 - ramp)
        })
        .collect()
}

/// Vision spatial merge size used by Qwen3-VL MRoPE position assignment.
const MROPE_SPATIAL_MERGE: i64 = 2;

/// 3-D MRoPE positions per token (Qwen3-VL `get_rope_index` + `get_vision_position_ids`):
/// text tokens advance `(cur, cur, cur)`; the `k`-th image block (with `grids[k] = [t, h, w]`)
/// spans `(h / 2) × (w / 2)` merged tokens with `t = cur`, `h = cur + row`, `w = cur + col`, then
/// advances `cur += max(h, w) / 2`.
pub fn mrope_positions(
    ids: &[u32],
    image_token_id: u32,
    grids: &[[i32; 3]],
) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let (mut pt, mut ph, mut pw) = (Vec::new(), Vec::new(), Vec::new());
    let mut cur = 0i64;
    let mut i = 0usize;
    let mut img_k = 0usize;
    while i < ids.len() {
        if ids[i] == image_token_id {
            let g = grids[img_k];
            let (llm_h, llm_w) = (
                g[1] as i64 / MROPE_SPATIAL_MERGE,
                g[2] as i64 / MROPE_SPATIAL_MERGE,
            );
            let step = (g[1].max(g[2]) as i64) / MROPE_SPATIAL_MERGE;
            for idx in 0..(llm_h * llm_w) {
                pt.push(cur);
                ph.push(cur + idx / llm_w);
                pw.push(cur + idx % llm_w);
            }
            cur += step;
            i += (llm_h * llm_w) as usize;
            img_k += 1;
        } else {
            pt.push(cur);
            ph.push(cur);
            pw.push(cur);
            cur += 1;
            i += 1;
        }
    }
    (pt, ph, pw)
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Coordinate grid builders (pure host math)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Build 2-D row-major coordinate pairs `[h, w]` for a grid of height `h` and width `w`.
///
/// When `centered` is `true`, coordinates are centered by `h - h/2` and `w - w/2` (Qwen-Image /
/// Lens convention); otherwise they are `0..h` and `0..w`.
pub fn pos_ids_2d_coords(h: usize, w: usize, centered: bool) -> Vec<[f32; 2]> {
    let h_off = if centered { (h - h / 2) as isize } else { 0 };
    let w_off = if centered { (w - w / 2) as isize } else { 0 };
    let mut out = Vec::with_capacity(h * w);
    for y in 0..h {
        for x in 0..w {
            out.push([(y as isize - h_off) as f32, (x as isize - w_off) as f32]);
        }
    }
    out
}

/// Build 3-D row-major `(t, h, w)` coordinate triples for a `(t, h, w)` grid.
///
/// When `centered_hw` is `true`, spatial `(h, w)` coordinates are centered by `h - h/2` /
/// `w - w/2` while `t` stays `0..t`.
pub fn pos_ids_3d_coords(t: usize, h: usize, w: usize, centered_hw: bool) -> Vec<[f32; 3]> {
    let h_off = if centered_hw { (h - h / 2) as isize } else { 0 };
    let w_off = if centered_hw { (w - w / 2) as isize } else { 0 };
    let mut out = Vec::with_capacity(t * h * w);
    for f in 0..t {
        for y in 0..h {
            for x in 0..w {
                out.push([
                    f as f32,
                    (y as isize - h_off) as f32,
                    (x as isize - w_off) as f32,
                ]);
            }
        }
    }
    out
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Bounded FIFO geometry cache (backend-neutral, poison-tolerant)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// A small bounded, geometry-keyed FIFO cache for per-render RoPE tables and coordinate grids.
///
/// Tables depend only on the render's fixed token geometry — never on `σ` or the current latent —
/// so they are identical across every denoise step. Past `cap` entries the oldest is evicted.
/// Uses a poison-tolerant `Mutex` so shared `Arc<Model>` providers stay `Send + Sync`.
pub struct GeometryCache<K, V> {
    entries: Mutex<Vec<(K, V)>>,
    cap: usize,
}

impl<K: PartialEq, V: Clone> GeometryCache<K, V> {
    /// An empty cache holding at most `cap` (`>= 1`) geometries.
    pub fn new(cap: usize) -> Self {
        assert!(cap >= 1, "a geometry cache must hold at least one entry");
        Self {
            entries: Mutex::new(Vec::new()),
            cap,
        }
    }

    /// Return the cached value for `key`, building and inserting it on a miss. A failed build
    /// caches nothing.
    pub fn get_or_build<E>(
        &self,
        key: K,
        build: impl FnOnce() -> std::result::Result<V, E>,
    ) -> std::result::Result<V, E> {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, v)) = guard.iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let v = build()?;
        self.insert(&mut guard, key, v.clone());
        Ok(v)
    }

    /// [`Self::get_or_build`] for a key that is costly to own (e.g., a per-token id list):
    /// `is_key` probes cached entries without allocating, and `key` materializes the owned key
    /// only on a miss.
    pub fn get_or_build_by<E>(
        &self,
        is_key: impl Fn(&K) -> bool,
        key: impl FnOnce() -> K,
        build: impl FnOnce() -> std::result::Result<V, E>,
    ) -> std::result::Result<V, E> {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, v)) = guard.iter().find(|(k, _)| is_key(k)) {
            return Ok(v.clone());
        }
        let v = build()?;
        self.insert(&mut guard, key(), v.clone());
        Ok(v)
    }

    fn insert(&self, entries: &mut Vec<(K, V)>, key: K, value: V) {
        if entries.len() >= self.cap {
            entries.remove(0);
        }
        entries.push((key, value));
    }

    /// Drop every cached entry (e.g., after the owner moved to another device).
    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinusoid_spec_variants_and_orderings() {
        let cos_first = SinusoidSpec::diffusers_scaled(1000.0);
        assert!(cos_first.effective_cos_first());
        let emb_cos = sinusoid_embed_host_f32(&[0.0], 8, &cos_first).unwrap();
        // At t = 0: cos(0) = 1 for first 4, sin(0) = 0 for last 4.
        assert_eq!(emb_cos, vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);

        let sin_first = SinusoidSpec::sin_first();
        assert!(!sin_first.effective_cos_first());
        let emb_sin = sinusoid_embed_host_f32(&[0.0], 8, &sin_first).unwrap();
        assert_eq!(emb_sin, vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);

        // Struct update syntax disabling flip_sin_to_cos flips to [sin, cos].
        let flipped = SinusoidSpec {
            flip_sin_to_cos: false,
            ..SinusoidSpec::default()
        };
        assert!(!flipped.effective_cos_first());

        // Time factor and scale compose multiplicatively.
        let spec_a = SinusoidSpec::diffusers_cos_first()
            .with_time_factor(1000.0)
            .with_scale(1.0);
        let spec_b = SinusoidSpec::diffusers_scaled(1000.0);
        assert_eq!(
            sinusoid_embed_host_f32(&[0.25, 0.75], 16, &spec_a).unwrap(),
            sinusoid_embed_host_f32(&[0.25, 0.75], 16, &spec_b).unwrap()
        );

        // F64 compute path matches F32 closely for normal inputs.
        let f64_spec =
            SinusoidSpec::diffusers_cos_first().with_compute_dtype(SinusoidComputeDtype::F64);
        let a =
            sinusoid_embed_host_f32(&[500.0], 16, &SinusoidSpec::diffusers_cos_first()).unwrap();
        let b = sinusoid_embed_host_f32(&[500.0], 16, &f64_spec).unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }

        // Validation rejects odd or zero dim and invalid downscale_freq_shift.
        assert!(sinusoid_inv_freq_f32(0, &cos_first).is_err());
        assert!(sinusoid_inv_freq_f32(7, &cos_first).is_err());
        assert!(sinusoid_inv_freq_f32(2, &cos_first.with_downscale_freq_shift(1.0)).is_err());
    }

    #[test]
    fn rope_frequency_schedules_match_formulas() {
        let std_f = standard_inv_freq(128, 500_000.0);
        assert_eq!(std_f.len(), 64);
        assert!((std_f[0] - 1.0).abs() < 1e-6);

        // NTK with factor=1 collapses to standard.
        let ntk_1 = ntk_inv_freq(128, 500_000.0, 1.0, 1.0, 4.0, 8192.0);
        for (a, b) in std_f.iter().zip(&ntk_1) {
            assert!((a - b).abs() < 1e-6);
        }
        // NTK with factor=8 scales lowest frequencies down by 8.
        let ntk_8 = ntk_inv_freq(128, 500_000.0, 8.0, 1.0, 4.0, 8192.0);
        assert!((ntk_8[63] - std_f[63] / 8.0).abs() < 1e-9);

        // YaRN blends high-freq extrapolated and low-freq interpolated.
        let yarn = yarn_inv_freq(64, 10_000.0, 40.0, 32.0, 1.0, 4096.0);
        let extra = standard_inv_freq(64, 10_000.0);
        assert!((yarn[0] - extra[0]).abs() < 1e-9);
        assert!((yarn[31] - extra[31] / 40.0).abs() < 1e-9);
        assert!(yarn[16] < extra[16] && yarn[16] > extra[16] / 40.0);

        // Proportional zeros tail channels past partial_rotary_factor.
        let prop = proportional_inv_freq(16, 10_000.0, 0.5, 1.0);
        assert_eq!(prop.len(), 8);
        assert!(prop[..4].iter().all(|&v| v > 0.0));
        assert!(prop[4..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn mrope_positions_match_qwen3vl_grid_advancement() {
        const IMG: u32 = 151_655;
        let ids = [9u32, 9, IMG, IMG, IMG, IMG, 9, IMG, IMG, 9];
        let grids = [[1, 4, 4], [1, 4, 2]];
        let (pt, ph, pw) = mrope_positions(&ids, IMG, &grids);
        assert_eq!((pt[0], pt[1]), (0, 1));
        assert_eq!(&pt[2..6], &[2, 2, 2, 2]);
        assert_eq!(&ph[2..6], &[2, 2, 3, 3]);
        assert_eq!(&pw[2..6], &[2, 3, 2, 3]);
        assert_eq!(pt[6], 4);
        assert_eq!(&pt[7..9], &[5, 5]);
        assert_eq!(&ph[7..9], &[5, 6]);
        assert_eq!(&pw[7..9], &[5, 5]);
        assert_eq!(pt[9], 7);
    }

    #[test]
    fn pos_ids_coords_uncentered_and_centered() {
        let p2 = pos_ids_2d_coords(2, 3, false);
        assert_eq!(
            p2,
            vec![
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 2.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [1.0, 2.0],
            ]
        );
        let p2c = pos_ids_2d_coords(2, 3, true);
        // h_off = 2 - 1 = 1, w_off = 3 - 1 = 2
        assert_eq!(p2c[0], [-1.0, -2.0]);
        assert_eq!(p2c[5], [0.0, 0.0]);

        let p3 = pos_ids_3d_coords(2, 2, 2, false);
        assert_eq!(p3.len(), 8);
        assert_eq!(p3[0], [0.0, 0.0, 0.0]);
        assert_eq!(p3[7], [1.0, 1.0, 1.0]);
    }

    #[test]
    fn geometry_cache_evicts_fifo_and_never_caches_errors() {
        let cache: GeometryCache<usize, usize> = GeometryCache::new(2);
        let mut builds = 0usize;
        assert_eq!(
            cache
                .get_or_build(1, || -> std::result::Result<usize, &'static str> {
                    builds += 1;
                    Ok(10)
                })
                .unwrap(),
            10
        );
        assert_eq!(
            cache
                .get_or_build(1, || -> std::result::Result<usize, &'static str> {
                    builds += 1;
                    Ok(99)
                })
                .unwrap(),
            10
        );
        assert_eq!(builds, 1);

        // Failed build is not cached.
        assert!(cache
            .get_or_build(2, || -> std::result::Result<usize, &'static str> {
                Err("fail")
            })
            .is_err());

        // Inserting keys 2 and 3 evicts key 1 (FIFO, cap = 2).
        let _ = cache.get_or_build(2, || Ok::<_, ()>(20)).unwrap();
        let _ = cache.get_or_build(3, || Ok::<_, ()>(30)).unwrap();
        let rebuilt = cache
            .get_or_build(1, || {
                builds += 1;
                Ok::<_, ()>(100)
            })
            .unwrap();
        assert_eq!(rebuilt, 100);
        assert_eq!(builds, 2);

        cache.clear();
        let rebuilt_after_clear = cache
            .get_or_build_by(
                |&k| k == 1,
                || 1,
                || {
                    builds += 1;
                    Ok::<_, ()>(101)
                },
            )
            .unwrap();
        assert_eq!(rebuilt_after_clear, 101);
        assert_eq!(builds, 3);
    }
}
