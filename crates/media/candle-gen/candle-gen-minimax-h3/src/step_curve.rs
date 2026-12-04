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

use gen_core_h3::h3_image_refmod::H3ImageStepRows;

use crate::conditioning::{keyframe_condition_rows, KeyframeNoise};
use crate::denoise::{JointStep, JointVelocity};
use crate::image_pipeline::ImageVelocity;

/// `blur(latent)` of one `[1, C, T, H, W]` condition latent ([`blur_latent`], upstream
/// `_blur_latent`, factor 8): computed on the host in `f32`, returned in `latent`'s dtype on
/// `device`.
pub fn blurred_latent(latent: &Tensor, device: &Device) -> Result<Tensor> {
    let s = latent.dims().to_vec();
    if s.len() != 5 || s[0] != 1 {
        return Err(CandleError::Msg(format!(
            "minimax-h3 step curve: a condition latent is [1, C, T, H, W], got {s:?}"
        )));
    }
    let host = latent
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let blurred = blur_latent(&host, [s[1], s[2], s[3], s[4]]);
    Ok(Tensor::from_vec(blurred, s.as_slice(), device)?.to_dtype(latent.dtype())?)
}

/// `s · pristine + (1 − s) · blurred`, row for row.
fn mix_rows(pristine: &Tensor, blurred: &Tensor, s: f32) -> Result<Tensor> {
    let s = f64::from(s);
    Ok(pristine
        .affine(s, 0.0)?
        .add(&blurred.affine(1.0 - s, 0.0)?)?)
}

/// `rows` with its leading `prefix.dims()[1]` condition rows replaced by `prefix`.
fn replace_prefix(rows: &Tensor, prefix: &Tensor) -> Result<Tensor> {
    let n = prefix.dims()[1];
    let tail = rows.narrow(1, n, rows.dims()[1] - n)?;
    let prefix = prefix.to_dtype(rows.dtype())?.to_device(rows.device())?;
    Ok(Tensor::cat(&[&prefix, &tail], 1)?.contiguous()?)
}

/// The rows of `blur(condition)` for one condition latent — the same noise augmentation (seeded
/// at `index`) and patchify [`keyframe_condition_rows`] gives the pristine latent, so the two row
/// blocks mix linearly.
pub fn blurred_condition_rows(
    condition: &Tensor,
    patch: [usize; 3],
    noise: &KeyframeNoise,
    index: usize,
    device: &Device,
) -> Result<Tensor> {
    keyframe_condition_rows(
        &blurred_latent(condition, device)?,
        patch,
        noise,
        index,
        device,
    )
}

/// The blurred rows of every RefMod block, in the order and noise indices
/// [`crate::conditioning::refmod_condition_rows`] packs them (`first_index + j`), blurring each
/// block's **effective** latent — upstream's `cond_video_latents` hold the strength/curve-mixed
/// block latent, and the step curve blurs that. Renders build both row sets in one pass with
/// [`crate::conditioning::refmod_condition_rows_with_blur`].
pub fn refmod_blurred_condition_rows(
    refmods: &[gen_core_h3::h3_reference::RefModReference],
    patch: [usize; 3],
    dtype: DType,
    noise: &KeyframeNoise,
    first_index: usize,
    device: &Device,
) -> Result<Vec<Tensor>> {
    let (_, blurred, _) = crate::conditioning::refmod_condition_rows_with_blur(
        refmods,
        patch,
        dtype,
        noise,
        first_index,
        device,
        true,
    )?;
    Ok(blurred.unwrap_or_default())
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
        Ok(Some(mix_rows(&self.pristine, &self.blurred, s)?))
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
pub struct StepCurveImageVelocity<'a> {
    inner: &'a mut dyn ImageVelocity,
    rows: Option<H3ImageStepRows<Tensor>>,
}

impl<'a> StepCurveImageVelocity<'a> {
    pub fn new(inner: &'a mut dyn ImageVelocity, rows: Option<H3ImageStepRows<Tensor>>) -> Self {
        Self { inner, rows }
    }

    /// `image_rows` with the reference rows of `step`, or `None` when they are already right.
    fn remixed(&mut self, step: usize, image_rows: &Tensor) -> Result<Option<Tensor>> {
        let Some(rows) = &mut self.rows else {
            return Ok(None);
        };
        match rows.at(step, mix_rows)? {
            None => Ok(None),
            Some(mixed) => Ok(Some(replace_prefix(image_rows, mixed)?)),
        }
    }
}

impl ImageVelocity for StepCurveImageVelocity<'_> {
    fn forward(&mut self, step: usize, image_rows: &Tensor) -> Result<Tensor> {
        let remixed = self.remixed(step, image_rows)?;
        self.inner
            .forward(step, remixed.as_ref().unwrap_or(image_rows))
    }

    fn forward_perturbed(
        &mut self,
        step: usize,
        image_rows: &Tensor,
        perturbed_layers: &[u32],
    ) -> Result<Tensor> {
        let remixed = self.remixed(step, image_rows)?;
        self.inner.forward_perturbed(
            step,
            remixed.as_ref().unwrap_or(image_rows),
            perturbed_layers,
        )
    }

    fn forward_heads(
        &mut self,
        step: usize,
        heads: &[(usize, f32)],
        image_rows: &Tensor,
    ) -> Result<Tensor> {
        let remixed = self.remixed(step, image_rows)?;
        self.inner
            .forward_heads(step, heads, remixed.as_ref().unwrap_or(image_rows))
    }

    fn forward_perturbed_heads(
        &mut self,
        step: usize,
        heads: &[(usize, f32)],
        image_rows: &Tensor,
        perturbed_layers: &[u32],
    ) -> Result<Tensor> {
        let remixed = self.remixed(step, image_rows)?;
        self.inner.forward_perturbed_heads(
            step,
            heads,
            remixed.as_ref().unwrap_or(image_rows),
            perturbed_layers,
        )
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

    /// Records the rows each evaluation was given and returns them as its velocity.
    #[derive(Default)]
    struct Recorder {
        seen: Vec<(usize, bool, Vec<f32>)>,
    }

    impl ImageVelocity for Recorder {
        fn forward(&mut self, step: usize, image_rows: &Tensor) -> Result<Tensor> {
            self.seen.push((step, false, host(image_rows)));
            Ok(image_rows.clone())
        }

        fn forward_perturbed(&mut self, step: usize, rows: &Tensor, _: &[u32]) -> Result<Tensor> {
            self.seen.push((step, true, host(rows)));
            Ok(rows.clone())
        }
    }

    /// SW-7368: on the image route every evaluation of a step, the perturbed pass included, sees
    /// `s · clean + (1 − s) · blurred` reference rows, under every sampler; and without a curve the
    /// evaluations see the unchanged ones. A recorder stands in for the DiT. The other backend's test
    /// of this name pins the same numbers.
    #[test]
    fn image_evaluations_see_the_step_s_reference_rows() {
        use candle_gen::gen_core::h3_image::{
            minimax_h3_image_pag_capability, H3ImageSampler, H3ImageScheduler,
        };
        use gen_core_h3::h3_schedule::SigmaSchedule;
        let schedule = SigmaSchedule::h3_image(H3ImageScheduler::Published).unwrap();
        let pag = minimax_h3_image_pag_capability()
            .resolve(Some(&candle_gen::gen_core::PagConfig {
                scale: 1.2,
                ..Default::default()
            }))
            .unwrap();
        let (clean, blurred) = (block(2, 1.0), block(2, -0.5));
        // The published sigmas: a straight 1 -> 0 fade.
        let mixes: Vec<f32> = schedule.timesteps().iter().map(|t| 1.0 - t).collect();
        assert_eq!(mixes[0], 1.0);
        let initial = Tensor::cat(&[&clean, &block(3, 0.25)], 1).unwrap();
        for sampler in [
            H3ImageSampler::Euler,
            H3ImageSampler::EulerAncestral,
            H3ImageSampler::lcm_default(),
        ] {
            for curved in [false, true] {
                let mut recorder = Recorder::default();
                let rows = curved
                    .then(|| H3ImageStepRows::new(clean.clone(), blurred.clone(), mixes.clone()));
                let mut model = StepCurveImageVelocity::new(&mut recorder, rows);
                crate::image_pipeline::denoise_image_with_pag(
                    &mut model,
                    &schedule,
                    &sampler,
                    7,
                    &initial,
                    2,
                    &Device::Cpu,
                    &candle_gen::gen_core::CancelFlag::default(),
                    Some(&pag),
                    &mut |_| {},
                )
                .unwrap();
                let seen = recorder.seen;
                assert!(seen.iter().any(|(_, perturbed, _)| *perturbed));
                assert_eq!(
                    seen.iter().filter(|(_, perturbed, _)| !perturbed).count(),
                    6
                );
                for (step, _, rows) in &seen {
                    let s = if curved { mixes[*step] } else { 1.0 };
                    let want = host(&clean).into_iter().zip(host(&blurred));
                    for (got, (c, b)) in rows[..8].iter().zip(want) {
                        assert!((got - (s * c + (1.0 - s) * b)).abs() < 1e-5, "step {step}");
                    }
                }
            }
        }
    }
}
