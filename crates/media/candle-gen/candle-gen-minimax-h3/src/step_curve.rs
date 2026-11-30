//! The **RefMod denoising-step curve** on the Candle engine (SW-6059) — the twin of
//! `mlx-gen-minimax-h3::step_curve`.
//!
//! Upstream `MiniMaxH3RefModStepCurve` wraps the diffusion model: on every forward it reads the
//! video sigma, evaluates the curve at `x = 1 − σ` and replaces **every** condition video latent
//! (`cond_video_latents`: fl2va keyframes, native references and RefMods alike — ComfyUI
//! `model_base.py` `_cond_latents`) with `s · pristine + (1 − s) · blur(pristine)`, or the pristine
//! list when `s ≥ 1`. Condition audio is never re-mixed.
//!
//! The engine holds condition latents as **rows** (noise-augmented to `0.999`, then patchified),
//! and both of those are linear with the augmentation noise fixed per condition index, so
//!
//! ```text
//! rows(s·p + (1−s)·blur(p)) = s·rows(p) + (1−s)·rows(blur(p))
//! ```
//!
//! [`StepCurveRows`] therefore keeps the pristine rows and the rows of the blurred latents (built
//! once per request, with the same seeded noise) and [`StepCurveVelocity`] swaps the mixed prefix
//! into each evaluation's video rows before the DiT sees them — the scheduler's own state keeps the
//! pristine rows, exactly as upstream's payload swap leaves the sampler's latents untouched.
//!
//! Everything is built per request and borrowed for one render: nothing is cached on the
//! provider or its warm set, so a later request on a warm provider never sees an earlier
//! composition (unlike upstream's wrapper, which caches the first run's latents per model clone).

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::refmod::{blur_latent, step_curve_mix, RefModCurveEnvelope};
use candle_gen::{CandleError, Result};

use crate::conditioning::{keyframe_condition_rows, KeyframeNoise};
use crate::denoise::{JointStep, JointVelocity};

/// The rows of `blur(condition)` for one condition latent — the same noise augmentation (seeded
/// at `index`) and patchify [`keyframe_condition_rows`] gives the pristine latent, so the two row
/// blocks mix linearly. The blur ([`blur_latent`], upstream `_blur_latent`, factor 8) runs on the
/// host in `f32`; the result returns in `condition`'s dtype on `device`.
pub fn blurred_condition_rows(
    condition: &Tensor,
    patch: [usize; 3],
    noise: &KeyframeNoise,
    index: usize,
    device: &Device,
) -> Result<Tensor> {
    let s = condition.dims().to_vec();
    if s.len() != 5 || s[0] != 1 {
        return Err(CandleError::Msg(format!(
            "minimax-h3 step curve: a condition latent is [1, C, T, H, W], got {s:?}"
        )));
    }
    let host = condition
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let blurred = blur_latent(&host, [s[1], s[2], s[3], s[4]]);
    let blurred = Tensor::from_vec(blurred, s.as_slice(), device)?.to_dtype(condition.dtype())?;
    keyframe_condition_rows(&blurred, patch, noise, index, device)
}

/// The blurred rows of every RefMod block, in the order and noise indices
/// [`crate::conditioning::refmod_condition_rows`] packs them (`first_index + j`), blurring each
/// block's **effective** latent — upstream's `cond_video_latents` hold the strength/curve-mixed
/// block latent, and the step curve blurs that.
pub fn refmod_blurred_condition_rows(
    refmods: &[gen_core_h3::h3_reference::RefModReference],
    patch: [usize; 3],
    dtype: DType,
    noise: &KeyframeNoise,
    first_index: usize,
    device: &Device,
) -> Result<Vec<Tensor>> {
    refmods
        .iter()
        .enumerate()
        .map(|(j, r)| {
            let latent = r.effective_latent()?;
            let [c, t, h, w] = latent.shape();
            let blurred = blur_latent(latent.data(), latent.shape());
            let condition = Tensor::from_vec(blurred, (1, c, t, h, w), device)?.to_dtype(dtype)?;
            keyframe_condition_rows(&condition, patch, noise, first_index + j, device)
        })
        .collect()
}

/// One request's condition-row pair and its step curve.
#[derive(Debug)]
pub struct StepCurveRows {
    pristine: Tensor,
    blurred: Tensor,
    curve: RefModCurveEnvelope,
}

impl StepCurveRows {
    /// `pristine` and `blurred` are `[1, condition_rows, features]` in the same row order.
    pub fn new(pristine: Tensor, blurred: Tensor, curve: RefModCurveEnvelope) -> Result<Self> {
        curve
            .validate("step curve")
            .map_err(|e| CandleError::Msg(e.to_string()))?;
        if pristine.dims() != blurred.dims() || pristine.rank() != 3 {
            return Err(CandleError::Msg(format!(
                "minimax-h3 step curve: pristine rows {:?} and blurred rows {:?} must be the same \
                 [1, rows, features] block",
                pristine.dims(),
                blurred.dims()
            )));
        }
        let blurred = blurred.to_dtype(pristine.dtype())?;
        Ok(Self {
            pristine,
            blurred,
            curve,
        })
    }

    /// The condition rows one evaluation at video timestep `t = 1 − σ` uses: `None` = pristine
    /// (the curve is at full strength), else `s · pristine + (1 − s) · blurred`.
    pub fn rows_at(&self, video_timestep: f32) -> Result<Option<Tensor>> {
        let Some(s) = step_curve_mix(&self.curve, video_timestep) else {
            return Ok(None);
        };
        let s = f64::from(s);
        let mixed = self
            .pristine
            .affine(s, 0.0)?
            .add(&self.blurred.affine(1.0 - s, 0.0)?)?;
        Ok(Some(mixed))
    }

    /// Condition rows covered.
    pub fn num_rows(&self) -> usize {
        self.pristine.dims()[1]
    }
}

/// A [`JointVelocity`] that re-mixes the condition prefix of every evaluation's video rows by the
/// step curve, then defers to `inner` — upstream's `DIFFUSION_MODEL` wrapper. With no rows (no
/// step curve on the request) it is a pass-through.
pub struct StepCurveVelocity<'a> {
    inner: &'a mut dyn JointVelocity,
    rows: Option<StepCurveRows>,
}

impl<'a> StepCurveVelocity<'a> {
    pub fn new(inner: &'a mut dyn JointVelocity, rows: Option<StepCurveRows>) -> Self {
        Self { inner, rows }
    }
}

impl JointVelocity for StepCurveVelocity<'_> {
    fn forward(&mut self, step: &JointStep<'_>) -> Result<(Tensor, Tensor)> {
        let Some(rows) = &self.rows else {
            return self.inner.forward(step);
        };
        let n = step.layout.num_condition_video_rows();
        if n != rows.num_rows() {
            return Err(CandleError::Msg(format!(
                "minimax-h3 step curve: the layout reserves {n} condition rows, the curve holds {}",
                rows.num_rows()
            )));
        }
        let Some(mixed) = rows.rows_at(step.row_timesteps[0])? else {
            return self.inner.forward(step);
        };
        let total = step.video_rows.dims()[1];
        let tail = step.video_rows.narrow(1, n, total - n)?;
        let mixed = mixed
            .to_dtype(step.video_rows.dtype())?
            .to_device(step.video_rows.device())?;
        let video_rows = Tensor::cat(&[&mixed, &tail], 1)?.contiguous()?;
        self.inner.forward(&JointStep {
            index: step.index,
            layout: step.layout,
            video_rows: &video_rows,
            audio_rows: step.audio_rows,
            adaln_indices: step.adaln_indices,
            row_timesteps: step.row_timesteps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(rows: usize, k: f32) -> Tensor {
        let v: Vec<f32> = (0..rows * 4).map(|i| i as f32 * k).collect();
        Tensor::from_vec(v, (1, rows, 4), &Device::Cpu).unwrap()
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    /// Pure row arithmetic (no model): pristine at `s ≥ 1`, the linear mix otherwise.
    #[test]
    fn rows_mix_linearly_and_full_strength_is_pristine() {
        let (p, b) = (block(3, 1.0), block(3, -0.5));
        let rows = StepCurveRows::new(
            p.clone(),
            b.clone(),
            RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT,
        )
        .unwrap();
        assert!(
            rows.rows_at(0.0).unwrap().is_none(),
            "x = 0 is full strength"
        );
        let mid = host(&rows.rows_at(0.5).unwrap().unwrap());
        let want: Vec<f32> = host(&p)
            .iter()
            .zip(host(&b))
            .map(|(x, y)| 0.5 * x + 0.5 * y)
            .collect();
        assert_eq!(mid, want);
        assert_eq!(
            host(&rows.rows_at(1.0).unwrap().unwrap()),
            host(&b),
            "x = 1 is fully blurred"
        );
        assert!(StepCurveRows::new(p, block(2, 1.0), RefModCurveEnvelope::FLAT).is_err());
    }
}
