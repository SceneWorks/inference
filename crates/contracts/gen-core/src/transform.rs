//! The `Transform` contract — non-prompt image→image (restore / upscale), designed around
//! SeedVR2. See `docs/MODEL_ARCHITECTURE.md` §3.3.
//!
//! Restorers/upscalers are **not** `Generator`s: there is no prompt — the input image *is* the
//! subject. SeedVR2 is a diffusion-based single-image super-resolution model (`seed` + input +
//! target size + softness → restored image, 1-step, its own VAE+transformer, fixed text
//! embedding). Scope is image→image; a video restorer would extend this later, not now.

use crate::generator::ExecutionIdentity;
use crate::media::Image;
use crate::runtime::{CancelFlag, Progress};
use crate::Result;

/// One successful transform and the execution facts from that same attempt. An error or
/// cancellation returns neither image nor report; providers do not keep a mutable last report.
#[derive(Debug)]
pub struct CompletedTransform {
    pub image: Image,
    pub execution: ExecutionIdentity,
}

impl CompletedTransform {
    pub fn new(
        image: Image,
        execution: ExecutionIdentity,
        descriptor: &TransformDescriptor,
    ) -> Result<Self> {
        let bytes = usize::try_from(image.width)
            .ok()
            .and_then(|width| {
                usize::try_from(image.height)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|pixels| pixels.checked_mul(Image::CHANNELS))
            .ok_or_else(|| {
                crate::Error::Msg("completed transform image dimensions overflow".into())
            })?;
        if bytes == 0 || image.pixels.len() != bytes {
            return Err(crate::Error::Msg(
                "completed transform needs a nonempty RGB image matching its dimensions".into(),
            ));
        }
        execution.validate(descriptor.id, descriptor.backend, 1)?;
        Ok(Self { image, execution })
    }
}

/// A non-prompt image→image transform (super-resolution / restoration).
pub trait Transform {
    /// Latest measured representation for the primary checkpoint.
    fn checkpoint_weight_facts(&self) -> Option<crate::CheckpointWeightFacts> {
        None
    }
    /// Every source measured by this loaded model, including deferred components.
    fn checkpoint_weight_facts_by_source(&self) -> Vec<crate::CheckpointWeightFacts> {
        self.checkpoint_weight_facts().into_iter().collect()
    }
    fn descriptor(&self) -> &TransformDescriptor;
    fn validate(&self, req: &TransformRequest) -> Result<()>;
    fn apply(&self, req: &TransformRequest, on_progress: &mut dyn FnMut(Progress))
        -> Result<Image>;
    /// Additive same-attempt result. The default is explicit about missing provider facts; a
    /// provider overrides this only when it can report values observed on its completed path.
    fn apply_with_execution_report(
        &self,
        req: &TransformRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<CompletedTransform> {
        let image = self.apply(req, on_progress)?;
        if req.cancel.is_cancelled() {
            return Err(crate::Error::Canceled);
        }
        CompletedTransform::new(
            image,
            ExecutionIdentity::provider_default(),
            self.descriptor(),
        )
    }
}

/// Model-specific options for Kandinsky ImageSR 2.0 (`kandinsky_imagesr_2`).
///
/// Every field is optional; omitted fields resolve to the loaded bundle's calibrated defaults.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KandinskyImageSrOptions {
    /// Calibrated creativity preset `0..=8` (default `4`). Mutually exclusive with `one_step_t`.
    pub creativity: Option<u8>,
    /// Raw flow timestep in `(0.0, 1.0)`. Mutually exclusive with `creativity`.
    pub one_step_t: Option<f32>,
    /// Output tile side in pixels (default `1024`; baked checkpoints require `baked_latent_size * 8`).
    pub tile_size: Option<u32>,
    /// Low-quality tile overlap fraction in `[0.0, 1.0)` (default `0.25`).
    pub overlap: Option<f32>,
    /// Number of tiles evaluated together per model call (default `1`).
    pub tile_batch_size: Option<u32>,
}

/// A transform request — `Default`-able like [`GenerationRequest`](crate::generator::GenerationRequest).
#[derive(Clone, Debug, Default)]
pub struct TransformRequest {
    pub image: Image,
    pub target: TargetSize,
    /// Diffusion restorers (SeedVR2) use this; deterministic ones ignore it.
    pub seed: Option<u64>,
    /// Model-defined restoration knob (SeedVR2 "softness", 0..1).
    pub strength: Option<f32>,
    /// SeedVR2 is 1-step; override only if the model allows it.
    pub steps: Option<u32>,
    /// How the input is sized before the transform runs (sc-25683). [`InputSizing::Budgeted`] (the
    /// default) applies the provider's declared [`TransformCapabilities::input_budget`];
    /// [`InputSizing::Original`] processes the input at its own size. A provider never switches
    /// between the two on its own.
    pub input_sizing: InputSizing,
    /// Model-defined colour correction (Iris-3B: the wavelet colour fix). `None` ⇒ the provider's
    /// declared default; a provider without the knob refuses `Some(_)`
    /// ([`TransformCapabilities::supports_color_fix`]).
    pub color_fix: Option<bool>,
    /// Optional request-scoped memory strategy controls (e.g. bounded attention on Iris-3B
    /// restoration, `SW-7439` / OPT-12). `None` keeps the provider's default execution path.
    pub memory: Option<crate::GenerationMemory>,
    /// Model-specific options for Kandinsky ImageSR 2.0 (`kandinsky_imagesr_2`). `None` uses the
    /// bundle's calibrated defaults.
    pub kandinsky_imagesr: Option<KandinskyImageSrOptions>,
    pub cancel: CancelFlag,
}

/// Whether a transform first fits its input into the provider's declared input budget
/// ([`TransformCapabilities::input_budget`]) or processes it at its original size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InputSizing {
    /// Downscale (never upscale) the input into the provider's declared budget first. A provider
    /// whose `input_budget` is `None` has no budget, so this is its original-size path.
    #[default]
    Budgeted,
    /// Process the input at its original size (compute grows with the output area).
    Original,
}

/// A transform's declared input budget: inputs are downscaled (never upscaled) so the short side is
/// at most `short_side` and the long side at most `long_side`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InputBudget {
    pub short_side: u32,
    pub long_side: u32,
}

/// How big to make the output.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum TargetSize {
    /// The provider's declared default ([`TransformCapabilities::default_scale`]) — so an omitted
    /// target is never silently a different scale than the model's own default (sc-25683).
    #[default]
    ModelDefault,
    /// ESRGAN-style factor × the min edge (SeedVR2 "2x"/"3x").
    Scale(f32),
    /// Target for `min(w, h)` (SeedVR2 `resolution: int`).
    MinEdge(u32),
    /// Explicit output resolution.
    Resolution { width: u32, height: u32 },
}

/// A transform's stable identity + advertised capabilities.
#[derive(Clone, Debug)]
pub struct TransformDescriptor {
    pub id: &'static str,
    pub family: &'static str,
    /// Tensor backend that registered this transform ("mlx" | "candle"); used by the worker's
    /// per-backend capability advertisement (sc-4906, epic 3720).
    pub backend: &'static str,
    pub capabilities: TransformCapabilities,
}

/// What target modes / knobs a transform supports.
#[derive(Clone, Debug, Default)]
pub struct TransformCapabilities {
    pub scale: bool,
    pub min_edge: bool,
    pub resolution: bool,
    pub max_scale: f32,
    /// Uses a seed (diffusion-based, e.g. SeedVR2).
    pub is_diffusion: bool,
    pub supports_strength: bool,
    pub mac_only: bool,
    /// The scale [`TargetSize::ModelDefault`] resolves to.
    pub default_scale: f32,
    /// The budget [`InputSizing::Budgeted`] applies; `None` = no budget (inputs run as given).
    pub input_budget: Option<InputBudget>,
    /// Honours [`TransformRequest::color_fix`].
    pub supports_color_fix: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct Stub {
        descriptor: TransformDescriptor,
        calls: Cell<u32>,
    }

    impl Transform for Stub {
        fn descriptor(&self) -> &TransformDescriptor {
            &self.descriptor
        }
        fn validate(&self, _req: &TransformRequest) -> Result<()> {
            Ok(())
        }
        fn apply(
            &self,
            req: &TransformRequest,
            _progress: &mut dyn FnMut(Progress),
        ) -> Result<Image> {
            let call = self.calls.get() + 1;
            self.calls.set(call);
            if req.cancel.is_cancelled() {
                return Err(crate::Error::Canceled);
            }
            if call == 2 {
                return Err(crate::Error::Msg("failed tile".into()));
            }
            Ok(Image {
                width: 1,
                height: 1,
                pixels: vec![1, 2, 3],
            })
        }
    }

    #[test]
    fn default_report_is_same_attempt_and_unavailable_after_success_only() {
        let stub = Stub {
            descriptor: TransformDescriptor {
                id: "stub",
                family: "test",
                backend: "candle",
                capabilities: TransformCapabilities::default(),
            },
            calls: Cell::new(0),
        };
        let req = TransformRequest::default();
        let first = stub.apply_with_execution_report(&req, &mut |_| {}).unwrap();
        assert_eq!(first.image.pixels, [1, 2, 3]);
        assert!(first.execution.resolved().is_none());
        assert!(stub.apply_with_execution_report(&req, &mut |_| {}).is_err());
        let retry = stub.apply_with_execution_report(&req, &mut |_| {}).unwrap();
        assert!(retry.execution.resolved().is_none());
        assert_eq!(stub.calls.get(), 3);
        req.cancel.cancel();
        assert!(matches!(
            stub.apply_with_execution_report(&req, &mut |_| {}),
            Err(crate::Error::Canceled)
        ));
        assert_eq!(stub.calls.get(), 4);
    }

    #[test]
    fn completed_transform_requires_one_real_rgb_output() {
        let descriptor = TransformDescriptor {
            id: "stub",
            family: "test",
            backend: "candle",
            capabilities: TransformCapabilities::default(),
        };
        assert!(CompletedTransform::new(
            Image::default(),
            ExecutionIdentity::provider_default(),
            &descriptor
        )
        .is_err());
        assert!(CompletedTransform::new(
            Image {
                width: 1,
                height: 1,
                pixels: vec![1, 2]
            },
            ExecutionIdentity::provider_default(),
            &descriptor,
        )
        .is_err());
    }
}
