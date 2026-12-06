//! Tensor-free spectral DSP shared by audio and audio/video providers.

use crate::{Error, Result};

/// A periodic Hann window of length `n` spelled `0.5 − 0.5 · cos(2πi/n)` with an **f32** cosine —
/// the form the Chatterbox (S3 tokenizer, 24 kHz mel, voice encoder) and OpenVoice front-ends
/// port from `torch.hann_window(n)`.
pub fn hann_window_torch_f32(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos())
        .collect()
}

/// Reflect-pad `samples` by `pad` on both ends (numpy/torch `mode="reflect"`, the edge sample
/// excluded) — the `center=True` framing librosa and `torch.stft` use.
///
/// For `pad < samples.len()` (the only range the reflection is defined on, and the only one the
/// callers use) this is exact; beyond it the indices clamp instead of panicking. An empty input
/// yields an empty output.
pub fn reflect_pad(samples: &[f32], pad: usize) -> Vec<f32> {
    let n = samples.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n + 2 * pad);
    out.extend((1..=pad).rev().map(|i| samples[i.min(n - 1)]));
    out.extend_from_slice(samples);
    out.extend((0..pad).map(|i| samples[n.saturating_sub(2 + i)]));
    out
}

/// A one-sided complex spectrogram: `n_bins = n_fft / 2 + 1` rows by `n_frames` columns,
/// stored bin-major (`index = bin * n_frames + frame`) — the layout of a `[n_bins,
/// n_frames]` model tensor's host copy, so provider code moves data without transposes.
#[derive(Clone, Debug)]
pub struct Spectrogram {
    pub n_bins: usize,
    pub n_frames: usize,
    /// Real parts, bin-major.
    pub re: Vec<f32>,
    /// Imaginary parts, bin-major.
    pub im: Vec<f32>,
}

impl Spectrogram {
    /// Per-bin magnitudes `sqrt(re² + im²)`, bin-major.
    pub fn magnitude(&self) -> Vec<f32> {
        self.re
            .iter()
            .zip(&self.im)
            .map(|(r, i)| (r * r + i * i).sqrt())
            .collect()
    }

    /// Per-bin phases `atan2(im, re)`, bin-major.
    pub fn phase(&self) -> Vec<f32> {
        self.re
            .iter()
            .zip(&self.im)
            .map(|(r, i)| i.atan2(*r))
            .collect()
    }
}

/// The sample type of an [`FftPlan`]: `f32` (the STFT front-ends) or `f64` (long analysis FFTs such
/// as Sheet Sage's octave check). Sealed — only those two.
pub trait FftScalar:
    Copy
    + std::fmt::Debug
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + sealed::Sealed
{
    /// Round an f64 twiddle to this precision (the identity for `f64`).
    fn from_f64(x: f64) -> Self;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

impl FftScalar for f32 {
    fn from_f64(x: f64) -> Self {
        x as f32
    }
}

impl FftScalar for f64 {
    fn from_f64(x: f64) -> Self {
        x
    }
}

/// A radix-2 complex FFT plan: the size and its precomputed twiddle tables (sc-27356), shared by
/// [`stft`] / [`istft`] and by providers whose framing differs from theirs (sc-27261).
///
/// The transform is the in-place iterative Cooley–Tukey FFT over `(re, im)` pairs of `T` (`f32` by
/// default, or `f64`). Its twiddles are computed once per plan in f64 and rounded to `T`:
/// `tw[j] = (cos, sin)(±2π/n · j)`. The stage of span `len` reads `tw[k · n/len]`, and because
/// `n/len` is a power of two, `±2π/n · (k · n/len)` is the same real number as the per-stage angle
/// `±2π/len · k` and rounds to the same f64 — so the plan is **bit-identical** to evaluating each
/// butterfly's twiddle on the fly (the pre-sc-27356 code, pinned by
/// the Candle audio conformance tests), at `n/2` trig pairs per plan instead of
/// `n/2 · log2 n` per frame. For the same reason (division by a power of two is exact) it is also
/// bit-identical to a table spelled `−2π·j / n`, the form Sheet Sage's front-end and octave check
/// carried (also covered by those tests).
#[derive(Clone, Debug)]
pub struct FftPlan<T: FftScalar = f32> {
    n: usize,
    /// Forward (`e^{-iθ}`) twiddles, `n / 2` entries.
    forward: Vec<(T, T)>,
    /// Inverse (`e^{+iθ}`) twiddles, `n / 2` entries.
    inverse: Vec<(T, T)>,
}

impl<T: FftScalar> FftPlan<T> {
    /// Plan an `n`-point transform. `n` must be a power of two `>= 2`.
    pub fn new(n: usize) -> Result<Self> {
        require_power_of_two(n)?;
        let table = |sign: f64| -> Vec<(T, T)> {
            let ang = sign * 2.0 * std::f64::consts::PI / n as f64;
            (0..n / 2)
                .map(|j| {
                    (
                        T::from_f64((ang * j as f64).cos()),
                        T::from_f64((ang * j as f64).sin()),
                    )
                })
                .collect()
        };
        Ok(Self {
            n,
            forward: table(-1.0),
            inverse: table(1.0),
        })
    }

    /// The transform size `n`.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Always `false` — a plan has at least two points.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Forward FFT of `data` in place (no scaling — the `torch.stft(normalized=False)` / numpy
    /// convention). Panics if `data.len() != self.len()`.
    pub fn forward_in_place(&self, data: &mut [(T, T)]) {
        self.transform(data, &self.forward);
    }

    /// Inverse FFT of `data` in place **without** the `1/n` scale (callers apply it). Panics if
    /// `data.len() != self.len()`.
    pub fn inverse_in_place(&self, data: &mut [(T, T)]) {
        self.transform(data, &self.inverse);
    }

    fn transform(&self, data: &mut [(T, T)], twiddles: &[(T, T)]) {
        let n = self.n;
        assert_eq!(
            data.len(),
            n,
            "FftPlan of size {n} given {} points",
            data.len()
        );
        // Bit-reversal permutation.
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                data.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let stride = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (wr, wi) = twiddles[k * stride];
                    let (ar, ai) = data[start + k];
                    let (br, bi) = data[start + k + len / 2];
                    let (tr, ti) = (br * wr - bi * wi, br * wi + bi * wr);
                    data[start + k] = (ar + tr, ai + ti);
                    data[start + k + len / 2] = (ar - tr, ai - ti);
                }
            }
            len <<= 1;
        }
    }
}

fn require_power_of_two(n_fft: usize) -> Result<()> {
    if n_fft < 2 || !n_fft.is_power_of_two() {
        return Err(Error::Msg(format!(
            "n_fft {n_fft} must be a power of two >= 2 (radix-2 STFT)"
        )));
    }
    Ok(())
}

fn require_window(window: &[f32], n_fft: usize) -> Result<()> {
    if window.len() != n_fft {
        return Err(Error::Msg(format!(
            "window length {} does not match n_fft {n_fft}",
            window.len()
        )));
    }
    Ok(())
}

/// Real FFT of one `n_fft`-long frame into `scratch` (resized to `n_fft`); the first
/// `n_fft / 2 + 1` entries of `scratch` are then the one-sided bins.
fn rfft_into(plan: &FftPlan, frame: &[f32], scratch: &mut Vec<(f32, f32)>) {
    scratch.clear();
    scratch.extend(frame.iter().map(|&x| (x, 0.0)));
    plan.forward_in_place(scratch);
}

/// Inverse real FFT of `n / 2 + 1` one-sided bins → an `n`-long real frame in `scratch`'s real
/// parts (the `1/n` scale is left to the caller), reconstructing the negative frequencies by
/// conjugate symmetry.
fn irfft_into(plan: &FftPlan, bins: &[(f32, f32)], scratch: &mut Vec<(f32, f32)>) {
    let n = plan.len();
    scratch.clear();
    scratch.extend_from_slice(bins);
    for k in (1..n / 2).rev() {
        let (r, i) = bins[k];
        scratch.push((r, -i));
    }
    plan.inverse_in_place(scratch);
}

/// Forward STFT with `center=True` reflect padding — the analysis half of the pair. The
/// output layout matches a `[n_bins, n_frames]` model tensor (see [`Spectrogram`]).
pub fn stft(samples: &[f32], n_fft: usize, hop: usize, window: &[f32]) -> Result<Spectrogram> {
    require_power_of_two(n_fft)?;
    require_window(window, n_fft)?;
    if hop == 0 {
        return Err(Error::Msg("hop must be >= 1".into()));
    }
    if samples.len() < 2 {
        return Err(Error::Msg(format!(
            "stft needs at least 2 samples to reflect-pad, got {}",
            samples.len()
        )));
    }
    let pad = n_fft / 2;
    if pad >= samples.len() {
        return Err(Error::Msg(format!(
            "stft reflect pad {pad} needs input longer than n_fft/2, got {} samples",
            samples.len()
        )));
    }
    // Reflect-pad by n_fft/2 on both ends (librosa `pad_mode="reflect"`).
    let padded = reflect_pad(samples, pad);

    let plan = FftPlan::new(n_fft)?;
    let mut scratch = Vec::with_capacity(n_fft);
    let n_bins = n_fft / 2 + 1;
    let n_frames = 1 + (padded.len() - n_fft) / hop;
    let mut re = vec![0.0f32; n_bins * n_frames];
    let mut im = vec![0.0f32; n_bins * n_frames];
    let mut frame = vec![0.0f32; n_fft];
    for t in 0..n_frames {
        let start = t * hop;
        for (dst, (x, w)) in frame
            .iter_mut()
            .zip(padded[start..start + n_fft].iter().zip(window))
        {
            *dst = x * w;
        }
        rfft_into(&plan, &frame, &mut scratch);
        for (bin, &(r, i)) in scratch[..n_bins].iter().enumerate() {
            re[bin * n_frames + t] = r;
            im[bin * n_frames + t] = i;
        }
    }
    Ok(Spectrogram {
        n_bins,
        n_frames,
        re,
        im,
    })
}

/// Inverse STFT from bin-major magnitude + phase arrays (`[n_bins, n_frames]`, the host
/// copy of an iSTFT-Net head's output tensors) → time-domain samples. Windowed
/// overlap-add with summed-squared-window normalization, trimming the `center=True` pad —
/// the synthesis half of [`stft`] and the vocoder tail Kokoro's decoder needs (sc-12836).
pub fn istft(
    magnitude: &[f32],
    phase: &[f32],
    n_frames: usize,
    n_fft: usize,
    hop: usize,
    window: &[f32],
) -> Result<Vec<f32>> {
    require_power_of_two(n_fft)?;
    require_window(window, n_fft)?;
    if hop == 0 {
        return Err(Error::Msg("hop must be >= 1".into()));
    }
    let n_bins = n_fft / 2 + 1;
    if magnitude.len() != n_bins * n_frames || phase.len() != n_bins * n_frames {
        return Err(Error::Msg(format!(
            "istft expects bin-major [{n_bins}, {n_frames}] magnitude and phase \
             ({} values), got {} and {}",
            n_bins * n_frames,
            magnitude.len(),
            phase.len()
        )));
    }
    if n_frames == 0 {
        return Ok(Vec::new());
    }
    let out_len = n_fft + (n_frames - 1) * hop;
    let mut out = vec![0.0f32; out_len];
    let mut wsum = vec![0.0f32; out_len];
    let mut bins = vec![(0.0f32, 0.0f32); n_bins];
    let plan = FftPlan::new(n_fft)?;
    let mut scratch = Vec::with_capacity(n_fft);
    let scale = 1.0 / n_fft as f32;
    for t in 0..n_frames {
        for (bin, dst) in bins.iter_mut().enumerate() {
            let m = magnitude[bin * n_frames + t];
            let p = phase[bin * n_frames + t];
            *dst = (m * p.cos(), m * p.sin());
        }
        irfft_into(&plan, &bins, &mut scratch);
        let start = t * hop;
        for (i, (&(x, _), w)) in scratch.iter().zip(window).enumerate() {
            let x = x * scale;
            out[start + i] += x * w;
            wsum[start + i] += w * w;
        }
    }
    for (x, w) in out.iter_mut().zip(&wsum) {
        // Skip the (near-)zero-coverage edges rather than dividing by ~0.
        if *w > 1e-8 {
            *x /= *w;
        }
    }
    // Trim the center=True analysis pad so a stft→istft round trip aligns with the input.
    let pad = n_fft / 2;
    let end = out_len.saturating_sub(pad);
    Ok(out[pad.min(end)..end].to_vec())
}
