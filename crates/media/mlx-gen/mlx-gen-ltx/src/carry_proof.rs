//! Request-local controls and observations for the dedicated LTX-2.3 real-weight proofs.

use std::cell::{Cell, RefCell};

use mlx_gen::gen_core::ltx_continuity::LtxCarryStage;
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
    static STAGE1_ONLY_SCENE: Cell<bool> = const { Cell::new(false) };
}

/// SW-7553 qualification: omit only the inherited scene keyframe at refinement.
/// Scope this experimental setting to the synchronous proof render on this thread.
pub fn with_stage1_only_scene<T>(render: impl FnOnce() -> T) -> T {
    struct Scope(bool);
    impl Drop for Scope {
        fn drop(&mut self) {
            STAGE1_ONLY_SCENE.with(|slot| slot.set(self.0));
        }
    }
    let _scope = Scope(STAGE1_ONLY_SCENE.with(|slot| slot.replace(true)));
    render()
}

pub(crate) fn scene_anchor_enabled(stage: LtxCarryStage) -> bool {
    stage == LtxCarryStage::Stage1 || !STAGE1_ONLY_SCENE.with(Cell::get)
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
