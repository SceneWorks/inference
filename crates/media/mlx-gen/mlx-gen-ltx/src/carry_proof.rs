//! Request-local controls and observations for the dedicated LTX-2.3 real-weight proofs.

use std::cell::{Cell, RefCell};

use gen_core_ltx::ltx_continuity::LtxCarryPlan;
use mlx_gen::gen_core::ltx_continuity::LtxCarryStage;
use mlx_gen::{Error, Result};
use mlx_rs::{Array, Dtype};
use sha2::{Digest, Sha256};

use crate::conditioning::{I2vConditioning, VideoTokenState};
use crate::pipeline::StageKeyframe;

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
    static INITIAL_SCENE_ONLY: Cell<bool> = const { Cell::new(false) };
}

/// SW-7553 qualification: apply the scene keyframe only to the stage-one noiser.
/// Scope this experimental setting to the synchronous proof render on this thread.
pub fn with_initial_scene_only<T>(render: impl FnOnce() -> T) -> T {
    struct Scope(bool);
    impl Drop for Scope {
        fn drop(&mut self) {
            INITIAL_SCENE_ONLY.with(|slot| slot.set(self.0));
        }
    }
    let _scope = Scope(INITIAL_SCENE_ONLY.with(|slot| slot.replace(true)));
    render()
}

pub(crate) fn scene_anchor_enabled(stage: LtxCarryStage) -> bool {
    stage == LtxCarryStage::Stage1 || !INITIAL_SCENE_ONLY.with(Cell::get)
}

/// Keep the scene-conditioned noised latent, but denoise with the exact ordinary carry
/// conditioning. Read back both initializations before handing the state to the sampler.
pub(crate) fn release_initial_scene(
    conditioned: I2vConditioning,
    plan: Option<&LtxCarryPlan>,
    keyframes: &[StageKeyframe<'_>],
    base: &Array,
    noise: &Array,
    sigma: f32,
) -> Result<I2vConditioning> {
    use crate::continuity::{read_rows, video_state};

    let Some((plan, row)) = plan
        .filter(|_| INITIAL_SCENE_ONLY.with(Cell::get))
        .and_then(|plan| plan.scene_anchor().map(|(row, _)| (plan, row)))
    else {
        return Ok(conditioned);
    };
    let ordinary = video_state(base, keyframes, plan, LtxCarryStage::Stage1, None)?
        .expect("initial-only qualification requires ordinary carry conditioning")
        .noised(noise, sigma)?;
    let frames = conditioned.latent.shape()[2] as usize;
    assert_eq!(conditioned.latent.shape()[0], 1);
    let read = |array: &Array| read_rows(array, &(0..frames), &[0, 2, 1, 3, 4]);
    let initial = read(&conditioned.latent)?;
    let ordinary_initial = read(&ordinary.latent)?;
    let clean = read(&conditioned.clean_latent)?;
    let ordinary_clean = read(&ordinary.clean_latent)?;
    let initial_mask = read(&conditioned.denoise_mask)?;
    let released_mask = read(&ordinary.denoise_mask)?;
    let plane = initial.len() / frames;
    let scene = row * plane..(row + 1) * plane;
    let bits_equal = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|x| x.to_bits())
            .eq(b.iter().map(|x| x.to_bits()))
    };
    let other_rows_equal = |a: &[f32], b: &[f32]| {
        bits_equal(&a[..scene.start], &b[..scene.start])
            && bits_equal(&a[scene.end..], &b[scene.end..])
    };
    let hash = |values: &[f32]| {
        let mut hash = Sha256::new();
        for value in values {
            hash.update(value.to_bits().to_le_bytes());
        }
        format!("{:x}", hash.finalize())
    };
    let initial_scene_sha256 = hash(&initial[scene.clone()]);
    let ordinary_scene_sha256 = hash(&ordinary_initial[scene.clone()]);
    let other_noised_rows_exact = other_rows_equal(&initial, &ordinary_initial);
    let other_clean_rows_exact = other_rows_equal(&clean, &ordinary_clean);
    let released_scene_clean_zero = ordinary_clean[scene].iter().all(|&v| v == 0.0);
    assert_ne!(initial_scene_sha256, ordinary_scene_sha256);
    assert!(other_noised_rows_exact && other_clean_rows_exact && released_scene_clean_zero);
    mlx_gen::video_execution::policy(
        "ltx_carry_initial_scene",
        serde_json::json!({
            "row": row,
            "initial_mask": initial_mask,
            "released_mask": released_mask,
            "initial_scene_sha256": initial_scene_sha256,
            "ordinary_scene_sha256": ordinary_scene_sha256,
            "other_noised_rows_exact": other_noised_rows_exact,
            "other_clean_rows_exact": other_clean_rows_exact,
            "released_scene_clean_zero": released_scene_clean_zero,
        }),
    );
    Ok(I2vConditioning {
        latent: conditioned.latent,
        ..ordinary
    })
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
