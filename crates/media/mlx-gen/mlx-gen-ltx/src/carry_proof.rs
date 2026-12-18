//! Request-local observations for the dedicated LTX-2.3 real-weight proof.

use std::cell::RefCell;

use mlx_gen::{Error, Result};
use mlx_rs::{Array, Dtype};

use crate::conditioning::VideoTokenState;

#[derive(Debug, Default)]
pub struct DecodedGuideEvidence {
    pub appended_video_tokens: usize,
    pub conditioned_video_tokens: usize,
    pub ic_lora_applied_projections: usize,
    /// Largest absolute effective stage-one scale among installed guide projections.
    pub ic_lora_applied_strength: f32,
}

thread_local! {
    static ACTIVE: RefCell<Option<DecodedGuideEvidence>> = const { RefCell::new(None) };
}

/// Observe the ordinary generator while the registered proof renders its decoded guide.
pub fn observe_decoded_guide<T>(render: impl FnOnce() -> T) -> (T, DecodedGuideEvidence) {
    struct Scope(Option<DecodedGuideEvidence>);
    impl Drop for Scope {
        fn drop(&mut self) {
            ACTIVE.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let _scope = Scope(ACTIVE.with(|slot| slot.replace(Some(DecodedGuideEvidence::default()))));
    let output = render();
    let evidence = ACTIVE.with(|slot| slot.borrow_mut().take().expect("active guide observation"));
    (output, evidence)
}

pub(crate) fn observe_guide_install(projections: usize, max_abs_scale: f32) {
    ACTIVE.with(|slot| {
        if let Some(evidence) = slot.borrow_mut().as_mut() {
            evidence.ic_lora_applied_projections = projections;
            evidence.ic_lora_applied_strength = max_abs_scale;
        }
    });
}

pub(crate) fn observe_appended_guide(state: &VideoTokenState) -> Result<()> {
    if !ACTIVE.with(|slot| slot.borrow().is_some()) {
        return Ok(());
    }
    let indices: Vec<_> = (state.target_tokens..state.latent.shape()[1]).collect();
    let selected = state
        .denoise_mask
        .take_axis(Array::from_slice(&indices, &[indices.len() as i32]), 1)?
        .as_dtype(Dtype::Float32)?;
    let selected = mlx_gen::array::contiguous(&selected)?;
    mlx_gen::exec_policy::materialize(&selected)?;
    let applied = selected
        .try_as_slice::<f32>()
        .map_err(|error| Error::Msg(format!("LTX-2.3 guide mask readback: {error}")))?
        .iter()
        .filter(|&&mask| mask != 1.0)
        .count();
    ACTIVE.with(|slot| {
        if let Some(evidence) = slot.borrow_mut().as_mut() {
            evidence.appended_video_tokens = indices.len();
            evidence.conditioned_video_tokens = applied;
        }
    });
    Ok(())
}
