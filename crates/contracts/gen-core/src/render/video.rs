//! A fixed-geometry video denoise phase. Expert changes occur *inside* its solver
//! trajectory, including at corrector evaluations between the schedule nodes.

use super::RenderPhaseIdentity;
use crate::{
    sampling::Solver, CancelFlag, Error, MemoryGeometry, MemoryPhase, PhaseObserver, Result,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VideoModelCoordinate {
    Sigma,
    /// Wan MLX compares the integer-valued model time, including the f32 multiplication.
    TruncatedTimestep {
        num_train_timesteps: usize,
    },
}

impl VideoModelCoordinate {
    pub fn at_sigma(self, sigma: f32) -> f32 {
        match self {
            Self::Sigma => sigma,
            Self::TruncatedTimestep {
                num_train_timesteps,
            } => (sigma * num_train_timesteps as f32).trunc(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VideoModelRule<S> {
    Fixed(S),
    AtOrAbove {
        coordinate: VideoModelCoordinate,
        threshold: f32,
        high: S,
        low: S,
    },
}

impl<S: Copy> VideoModelRule<S> {
    pub fn slot(self, sigma: f32) -> S {
        match self {
            Self::Fixed(slot) => slot,
            Self::AtOrAbove {
                coordinate,
                threshold,
                high,
                low,
            } => {
                if coordinate.at_sigma(sigma) >= threshold {
                    high
                } else {
                    low
                }
            }
        }
    }
}

/// A single whole-pass span. One request-owned SolverRunState covers every evaluation,
/// including both sides of an expert crossing. The solver still owns absolute draw indices.
/// The phase uses the same physical identity as [`RenderRun`](super::RenderRun) and
/// [`PhaseObserver`]. Its separate latent time axis remains explicit for temporally compressed
/// video.
#[derive(Debug)]
pub struct VideoDenoisePhase<S, P = Solver> {
    pub identity: RenderPhaseIdentity,
    pub latent_frames: u32,
    pub solver: P,
    pub sigmas: Vec<f32>,
    pub seed: u64,
    pub models: VideoModelRule<S>,
}

impl<P> VideoDenoisePhase<(), P> {
    /// A single-pass trajectory using the same model at every evaluation.
    pub fn fixed(
        geometry: MemoryGeometry,
        latent_frames: u32,
        solver: P,
        sigmas: Vec<f32>,
        seed: u64,
    ) -> Self {
        Self {
            identity: RenderPhaseIdentity {
                pass: 0,
                phase: 0,
                geometry,
            },
            latent_frames,
            solver,
            sigmas,
            seed,
            models: VideoModelRule::Fixed(()),
        }
    }
}

/// Two adjacent nodes in a native video schedule. The index is absolute within the pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoStep {
    pub index: usize,
    pub sigma: f32,
    pub next_sigma: f32,
}

/// Drive a whole native schedule in its original direction, including an update at zero
/// for ascending flow schedules. The backend controls materialization and the point at
/// which it reports progress or previews within its numerical step.
pub fn run_video_steps<E: From<Error>>(
    sigmas: &[f32],
    cancel: &CancelFlag,
    mut step: impl FnMut(VideoStep) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    for (index, pair) in sigmas.windows(2).enumerate() {
        if cancel.is_cancelled() {
            return Err(Error::Canceled.into());
        }
        step(VideoStep {
            index,
            sigma: pair[0],
            next_sigma: pair[1],
        })?;
    }
    Ok(())
}

/// Keeps a caller-owned reservation active across preparation, sampling and release.
pub struct ActiveVideoDenoiseObserver<'s>(Option<&'s mut dyn PhaseObserver>);

impl ActiveVideoDenoiseObserver<'_> {
    pub fn finish(self) -> Result<()> {
        if let Some(observer) = self.0 {
            observer.on_leave_phase(MemoryPhase::Denoise)?;
        }
        Ok(())
    }
}

impl<S, P> VideoDenoisePhase<S, P> {
    /// Observe a complete trajectory under [`PhaseObserver`] (`SW-7014`). As in `RenderRun`, a
    /// failed phase returns the original error and lets the execution owner handle teardown.
    pub fn run_with_observer<T, E: From<Error>>(
        &self,
        cancel: &CancelFlag,
        observer: Option<&mut dyn PhaseObserver>,
        body: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        let active = self.enter_with_observer(cancel, observer)?;
        let output = body()?;
        active.finish()?;
        Ok(output)
    }

    pub fn enter_with_observer<'s>(
        &self,
        cancel: &CancelFlag,
        mut observer: Option<&'s mut dyn PhaseObserver>,
    ) -> Result<ActiveVideoDenoiseObserver<'s>> {
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        self.validate()?;
        if let Some(observer) = observer.as_deref_mut() {
            observer.on_enter_video_phase(&self.identity, self.latent_frames)?;
        }
        Ok(ActiveVideoDenoiseObserver(observer))
    }

    pub fn validate(&self) -> Result<()> {
        let geometry = self.identity.geometry;
        if geometry.width == 0
            || geometry.height == 0
            || geometry.batch == 0
            || geometry.frames == 0
            || self.latent_frames == 0
            || self.sigmas.len() < 2
            || self.sigmas.iter().any(|s| !s.is_finite() || *s < 0.)
        {
            return Err(Error::Unsupported(
                "invalid video denoise geometry or sigma schedule".into(),
            ));
        }
        if let VideoModelRule::AtOrAbove {
            coordinate,
            threshold,
            ..
        } = self.models
        {
            if !threshold.is_finite()
                || matches!(
                    coordinate,
                    VideoModelCoordinate::TruncatedTimestep {
                        num_train_timesteps: 0
                    }
                )
            {
                return Err(Error::Unsupported("invalid video model threshold".into()));
            }
        }
        Ok(())
    }
}

impl<S> VideoDenoisePhase<S> {
    /// The curated flow solver spans descend to a terminal zero. Other numerical
    /// policies, including an ascending native schedule, own their schedule laws.
    pub fn validate_descending_schedule(&self, first_before_guard: Option<f32>) -> Result<()> {
        self.validate()?;
        // A native log-SNR scheduler can nudge only its first evaluation away from 1.
        // Use the unguarded start for the ordering check, never for integration.
        let initial = first_before_guard.unwrap_or(self.sigmas[0]);
        let tail = &self.sigmas[1..];
        if !initial.is_finite()
            || initial < 0.0
            || self.sigmas.last() != Some(&0.0)
            || tail[0] > initial.max(self.sigmas[0])
            || tail.windows(2).any(|pair| pair[0] < pair[1])
        {
            return Err(Error::Unsupported(
                "curated video sampling needs descending sigma nodes ending in zero".into(),
            ));
        }
        Ok(())
    }
}
