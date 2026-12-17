//! The **RefMod denoising-step curve** on the MLX engine (SW-6059).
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
//! provider, so a later request on a warm provider never sees an earlier composition (unlike
//! upstream's wrapper, which caches the first run's latents per model clone).

use mlx_gen::gen_core::refmod::{blur_latent, step_curve_mix, RefModCurveEnvelope};
use mlx_gen::{Error, Result};
use mlx_rs::{Array, Dtype};

use gen_core_h3::h3_image_refmod::H3ImageStepRows;

use crate::conditioning::{keyframe_condition_rows, KeyframeNoise};
use crate::denoise::{JointStep, JointVelocity};
use crate::drivers::MlxH3ImageForward;

/// `blur(latent)` of one `[1, C, T, H, W]` condition latent ([`blur_latent`], upstream
/// `_blur_latent`, factor 8): computed on the host in `f32`, returned in `latent`'s dtype.
pub fn blurred_latent(latent: &Array) -> Result<Array> {
    let s = latent.shape().to_vec();
    if s.len() != 5 || s[0] != 1 {
        return Err(Error::Msg(format!(
            "minimax-h3 step curve: a condition latent is [1, C, T, H, W], got {s:?}"
        )));
    }
    let host = latent.as_dtype(Dtype::Float32)?;
    // One forced readback per condition latent, at conditioning time (never per denoise step).
    mlx_gen::exec_policy::materialize(&host)?;
    let shape = [s[1] as usize, s[2] as usize, s[3] as usize, s[4] as usize];
    let blurred = blur_latent(host.as_slice::<f32>(), shape);
    Ok(Array::from_slice(&blurred, &s).as_dtype(latent.dtype())?)
}

/// `s · pristine + (1 − s) · blurred`, row for row.
fn mix_rows(pristine: &Array, blurred: &Array, s: f32) -> Result<Array> {
    Ok(pristine
        .multiply(Array::from_f32(s))?
        .add(blurred.multiply(Array::from_f32(1.0 - s))?)?)
}

/// `rows` with its leading `prefix.shape()[1]` condition rows replaced by `prefix`.
fn replace_prefix(rows: &Array, prefix: &Array) -> Result<Array> {
    let tail = crate::tensor::slice_axis(rows, 1, prefix.shape()[1], rows.shape()[1])?;
    Ok(mlx_rs::ops::concatenate_axis(
        &[prefix.as_dtype(rows.dtype())?, tail],
        1,
    )?)
}

/// The rows of `blur(condition)` for one condition latent — the same noise augmentation (seeded
/// at `index`) and patchify [`keyframe_condition_rows`] gives the pristine latent, so the two row
/// blocks mix linearly.
pub fn blurred_condition_rows(
    condition: &Array,
    patch: [i32; 3],
    noise: &KeyframeNoise,
    index: usize,
) -> Result<Array> {
    keyframe_condition_rows(&blurred_latent(condition)?, patch, noise, index)
}

/// The blurred rows of every RefMod block, in the order and noise indices
/// [`crate::conditioning::refmod_condition_rows`] packs them (`first_index + j`), blurring each
/// block's **effective** latent — upstream's `cond_video_latents` hold the strength/curve-mixed
/// block latent, and the step curve blurs that. Renders build both row sets in one pass with
/// [`crate::conditioning::refmod_condition_rows_with_blur`].
pub fn refmod_blurred_condition_rows(
    refmods: &[gen_core_h3::h3_reference::RefModReference],
    patch: [i32; 3],
    dtype: Dtype,
    noise: &KeyframeNoise,
    first_index: usize,
) -> Result<Vec<Array>> {
    let (_, blurred, _) = crate::conditioning::refmod_condition_rows_with_blur(
        refmods,
        patch,
        dtype,
        noise,
        first_index,
        true,
    )?;
    Ok(blurred.unwrap_or_default())
}

/// One request's condition-row pair and its step curve.
#[derive(Debug, Clone)]
pub struct StepCurveRows {
    pristine: Array,
    blurred: Array,
    curve: RefModCurveEnvelope,
}

impl StepCurveRows {
    /// `pristine` and `blurred` are `[1, condition_rows, features]` in the same row order.
    pub fn new(pristine: Array, blurred: Array, curve: RefModCurveEnvelope) -> Result<Self> {
        curve
            .validate("step curve")
            .map_err(|e| Error::Msg(e.to_string()))?;
        if pristine.shape() != blurred.shape() || pristine.ndim() != 3 {
            return Err(Error::Msg(format!(
                "minimax-h3 step curve: pristine rows {:?} and blurred rows {:?} must be the same \
                 [1, rows, features] block",
                pristine.shape(),
                blurred.shape()
            )));
        }
        Ok(Self {
            pristine,
            blurred,
            curve,
        })
    }

    /// The condition rows one evaluation at video timestep `t = 1 − σ` uses: `None` = pristine
    /// (the curve is at full strength), else `s · pristine + (1 − s) · blurred`.
    pub fn rows_at(&self, video_timestep: f32) -> Result<Option<Array>> {
        let Some(s) = step_curve_mix(&self.curve, video_timestep) else {
            return Ok(None);
        };
        Ok(Some(mix_rows(&self.pristine, &self.blurred, s)?))
    }

    /// Condition rows covered.
    pub fn num_rows(&self) -> i32 {
        self.pristine.shape()[1]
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
    fn forward(&mut self, step: &JointStep<'_>) -> Result<(Array, Array)> {
        let Some(rows) = &self.rows else {
            return self.inner.forward(step);
        };
        let n = step.layout.num_condition_video_rows();
        if n != rows.num_rows() {
            return Err(Error::Msg(format!(
                "minimax-h3 step curve: the layout reserves {n} condition rows, the curve holds {}",
                rows.num_rows()
            )));
        }
        let Some(mixed) = rows.rows_at(step.row_timesteps[0])? else {
            return self.inner.forward(step);
        };
        let video_rows = replace_prefix(step.video_rows, &mixed)?;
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

/// The H3-Image twin of [`StepCurveVelocity`] (SW-7368): every evaluation of one denoising step, the
/// perturbed PAG pass included, sees that step's reference rows, and the sampler's own rows keep the
/// unchanged ones. With no rows (no step curve on the request) it is a pass-through.
pub struct StepCurveImageForward<M> {
    inner: M,
    rows: Option<H3ImageStepRows<Array>>,
}

impl<M: MlxH3ImageForward> StepCurveImageForward<M> {
    pub fn new(inner: M, rows: Option<H3ImageStepRows<Array>>) -> Self {
        Self { inner, rows }
    }

    /// `image_rows` with the reference rows of `step`, or `None` when they are already right.
    fn remixed(&mut self, step: usize, image_rows: &Array) -> Result<Option<Array>> {
        let references = self.inner.num_reference_rows();
        let Some(rows) = &mut self.rows else {
            return Ok(None);
        };
        let Some(mixed) = rows.at(step, |clean, blurred, s| -> Result<Array> {
            let mixed = mix_rows(clean, blurred, s)?;
            mlx_gen::exec_policy::materialize(&mixed)?;
            Ok(mixed)
        })?
        else {
            return Ok(None);
        };
        if mixed.shape()[1] != references {
            return Err(Error::Msg(format!(
                "minimax-h3-image step curve: the layout reserves {references} reference rows, the \
                 curve holds {}",
                mixed.shape()[1]
            )));
        }
        Ok(Some(replace_prefix(image_rows, mixed)?))
    }
}

impl<M: MlxH3ImageForward> MlxH3ImageForward for StepCurveImageForward<M> {
    fn sigmas(&self) -> &[f32] {
        self.inner.sigmas()
    }

    fn timesteps(&self) -> &[f32] {
        self.inner.timesteps()
    }

    fn num_reference_rows(&self) -> i32 {
        self.inner.num_reference_rows()
    }

    fn forward_cond(&mut self, step: usize, image_rows: &Array) -> Result<Array> {
        let remixed = self.remixed(step, image_rows)?;
        self.inner
            .forward_cond(step, remixed.as_ref().unwrap_or(image_rows))
    }

    fn forward_perturbed(
        &mut self,
        step: usize,
        image_rows: &Array,
        perturbed_layers: &[u32],
    ) -> Result<Array> {
        let remixed = self.remixed(step, image_rows)?;
        self.inner.forward_perturbed(
            step,
            remixed.as_ref().unwrap_or(image_rows),
            perturbed_layers,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(rows: i32, k: f32) -> Array {
        let v: Vec<f32> = (0..rows * 4).map(|i| i as f32 * k).collect();
        Array::from_slice(&v, &[1, rows, 4])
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
        let mid = rows.rows_at(0.5).unwrap().unwrap();
        let want = p
            .multiply(Array::from_f32(0.5))
            .unwrap()
            .add(b.multiply(Array::from_f32(0.5)).unwrap())
            .unwrap();
        assert_eq!(mid.as_slice::<f32>(), want.as_slice::<f32>());
        let end = rows.rows_at(1.0).unwrap().unwrap();
        assert_eq!(
            end.as_slice::<f32>(),
            b.as_slice::<f32>(),
            "x = 1 is fully blurred"
        );
        assert!(StepCurveRows::new(p, block(2, 1.0), RefModCurveEnvelope::FLAT).is_err());
    }

    /// `(step, perturbed pass, packed rows)`.
    type Evaluation = (usize, bool, Vec<f32>);

    /// Records the rows each evaluation was given and returns them as its velocity.
    struct Recorder {
        schedule: crate::denoise::SigmaSchedule,
        seen: std::rc::Rc<std::cell::RefCell<Vec<Evaluation>>>,
    }

    impl MlxH3ImageForward for Recorder {
        fn sigmas(&self) -> &[f32] {
            self.schedule.sigmas()
        }

        fn timesteps(&self) -> &[f32] {
            self.schedule.timesteps()
        }

        fn num_reference_rows(&self) -> i32 {
            2
        }

        fn forward_cond(&mut self, step: usize, image_rows: &Array) -> Result<Array> {
            let rows = image_rows.as_slice::<f32>().to_vec();
            self.seen.borrow_mut().push((step, false, rows));
            Ok(image_rows.clone())
        }

        fn forward_perturbed(&mut self, step: usize, rows: &Array, _: &[u32]) -> Result<Array> {
            let rows_seen = rows.as_slice::<f32>().to_vec();
            self.seen.borrow_mut().push((step, true, rows_seen));
            Ok(rows.clone())
        }
    }

    /// SW-7368: on the image route every evaluation of a step, the perturbed pass included, sees
    /// `s · clean + (1 − s) · blurred` reference rows, under every sampler; the sampler's own
    /// reference rows never change; and without a curve the evaluations see exactly those. A recorder
    /// stands in for the DiT. The other backend's test of this name pins the same numbers.
    #[test]
    fn image_evaluations_see_the_step_s_reference_rows() {
        use crate::drivers::step_packed_image_rows;
        use mlx_gen::gen_core::h3_image::{
            minimax_h3_image_pag_capability, H3ImageSampler, H3ImageScheduler,
        };
        let schedule =
            crate::denoise::SigmaSchedule::h3_image(H3ImageScheduler::Published).unwrap();
        let pag = minimax_h3_image_pag_capability()
            .resolve(Some(&mlx_gen::gen_core::PagConfig {
                scale: 1.2,
                ..Default::default()
            }))
            .unwrap();
        let (clean, blurred) = (block(2, 1.0), block(2, -0.5));
        // The published sigmas: a straight 1 -> 0 fade.
        let mixes: Vec<f32> = schedule.timesteps().iter().map(|t| 1.0 - t).collect();
        assert_eq!(mixes[0], 1.0);
        for sampler in [
            H3ImageSampler::Euler,
            H3ImageSampler::EulerAncestral,
            H3ImageSampler::lcm_default(),
        ] {
            for curved in [false, true] {
                let seen = std::rc::Rc::default();
                let recorder = Recorder {
                    schedule: schedule.clone(),
                    seen: std::rc::Rc::clone(&seen),
                };
                let rows = curved
                    .then(|| H3ImageStepRows::new(clean.clone(), blurred.clone(), mixes.clone()));
                let mut model = StepCurveImageForward::new(recorder, rows);
                let mut x =
                    mlx_rs::ops::concatenate_axis(&[clean.clone(), block(3, 0.25)], 1).unwrap();
                for step in 0..6 {
                    x = step_packed_image_rows(&mut model, &sampler, Some(&pag), 7, step, &x, None)
                        .unwrap();
                    assert_eq!(x.as_slice::<f32>()[..8], *clean.as_slice::<f32>());
                }
                let seen = seen.borrow();
                assert!(seen.iter().any(|(_, perturbed, _)| *perturbed));
                assert_eq!(
                    seen.iter().filter(|(_, perturbed, _)| !perturbed).count(),
                    6
                );
                for (step, _, rows) in seen.iter() {
                    let s = if curved { mixes[*step] } else { 1.0 };
                    let want = clean
                        .as_slice::<f32>()
                        .iter()
                        .zip(blurred.as_slice::<f32>());
                    for (got, (c, b)) in rows[..8].iter().zip(want) {
                        assert!((got - (s * c + (1.0 - s) * b)).abs() < 1e-5, "step {step}");
                    }
                }
            }
        }
    }
}
