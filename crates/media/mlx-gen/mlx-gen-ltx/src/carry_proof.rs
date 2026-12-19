//! Request-local controls and observations for the dedicated LTX-2.3 real-weight proofs.

use std::{
    cell::{Cell, RefCell},
    ops::Range,
};

use gen_core_ltx::ltx_continuity::LtxCarryPlan;
use mlx_gen::gen_core::{
    ltx_continuity::{LtxCarryGeometry, LtxCarryStage},
    MemoryBudget,
};
use mlx_gen::{Error, GenerationRequest, Result};
use mlx_rs::{Array, Dtype};
use sha2::{Digest, Sha256};

use crate::{
    conditioning::{append_keyframe_clip_at, patchify_grid, unpatchify_grid, VideoTokenState},
    config::LtxConfig,
    continuity::{read_rows, video_grid},
    positions::{SPATIAL_SCALE, TEMPORAL_SCALE},
};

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
    static NATIVE_HISTORY: Cell<bool> = const { Cell::new(false) };
}

/// SW-7553 qualification only: append the inherited native scene as frozen past tokens.
/// The ordinary carry request uses zero in-place scene strength on both stages.
pub fn with_native_history<T>(render: impl FnOnce() -> T) -> T {
    struct Scope(bool);
    impl Drop for Scope {
        fn drop(&mut self) {
            NATIVE_HISTORY.with(|slot| slot.set(self.0));
        }
    }
    let _scope = Scope(NATIVE_HISTORY.with(|slot| slot.replace(true)));
    render()
}

pub(crate) fn native_history_active() -> bool {
    NATIVE_HISTORY.with(Cell::get)
}

/// Charge the extra stage-one token work before staging model assets. The bounded proof is
/// 216 target tokens + one 24-token plane; stage two still has 864 target tokens. As in the
/// continuous-window admission, bound the active block's F32 score/softmax and overlapping
/// activations conservatively. Also charge the token assembly and proof readback buffers.
pub(crate) fn admit_native_history(
    req: &GenerationRequest,
    plan: &LtxCarryPlan,
    config: &LtxConfig,
    max_prompt_tokens: usize,
    nag_bytes: u64,
    budget: MemoryBudget,
) -> Result<()> {
    let geometry = plan.geometry();
    let expected = LtxCarryGeometry {
        width: 384,
        height: 256,
        frames: 65,
        fps: 24,
    };
    if geometry != expected
        || plan.start_frame() < 40
        || plan.scene_anchor().is_some()
        || plan.scene_state().map(|state| state.digest())
            != plan.input_state().map(|state| state.digest())
        || plan.scene_state().is_none()
        || plan.video_hold().map(|hold| hold.target.clone()) != Some(0..3)
        || plan.audio_hold().is_none()
        || plan.end_video_hold().is_some()
        || plan.end_audio_hold().is_some()
        || plan.capture_layout().is_none()
        || !req.conditioning.is_empty()
        || req.source_image.is_some()
        || req.memory.is_some()
        || req.sampler.is_some()
        || req.step_cache.is_some()
        || nag_bytes != 0
        || req.count != 1
    {
        return Err(Error::Unsupported(
            "native history qualification requires the frozen ordinary carry request".into(),
        ));
    }
    let heads = config
        .num_attention_heads
        .max(config.audio_num_attention_heads) as u64;
    let features = config.inner_dim().max(config.audio_inner_dim()) as u64;
    if (heads, features, max_prompt_tokens) != (32, 4096, 1024) {
        return Err(Error::Unsupported(
            "native history qualification requires the pinned transformer shape".into(),
        ));
    }
    let [channels, h, w] = geometry.video_plane_shape(LtxCarryStage::Stage1);
    let appended = (h * w) as u64;
    let target = 9 * appended;
    let audio = plan.audio_frames() as u64;
    let plain = target + audio + max_prompt_tokens as u64;
    let extended = plain + appended;
    let score_bytes = (extended * extended - plain * plain) * heads * 8;
    let activation_bytes = appended * features * 64;
    let tensor_bytes = (target + appended) * (channels as u64 * 8 + 7) * 4;
    let extra = score_bytes + activation_bytes + tensor_bytes;
    let carry_bytes = plan.memory()?.unified_bytes();
    let needed = carry_bytes
        .checked_add(extra)
        .ok_or_else(|| Error::Unsupported("native history memory allowance overflows".into()))?;
    if !budget.fits(needed) {
        return Err(Error::Unsupported(format!("native history and carry require {needed} extra unified-memory bytes; {} are available", budget.effective_bytes())));
    }
    mlx_gen::video_execution::policy(
        "ltx_carry_history_admission",
        serde_json::json!({
            "target_tokens": target, "appended_tokens": appended, "audio_tokens": audio,
            "prompt_token_bound": max_prompt_tokens, "heads": heads, "features": features,
            "extra_workspace_bytes": extra, "carry_bytes": carry_bytes, "total_extra_bytes": needed,
            "available_bytes": budget.effective_bytes(),
        }),
    );
    Ok(())
}

fn read_array(array: &Array) -> Result<Vec<f32>> {
    let array = mlx_gen::array::contiguous(&array.as_dtype(Dtype::Float32)?)?;
    mlx_gen::exec_policy::materialize(&array)?;
    array
        .try_as_slice::<f32>()
        .map(<[f32]>::to_vec)
        .map_err(|error| Error::Msg(format!("native history readback: {error}")))
}

fn select_tokens(array: &Array, indices: Range<i32>, axis: i32) -> Result<Array> {
    let indices: Vec<_> = indices.collect();
    Ok(array.take_axis(Array::from_slice(&indices, &[indices.len() as i32]), axis)?)
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.iter()
        .map(|x| x.to_bits())
        .eq(b.iter().map(|x| x.to_bits()))
}

fn hash(values: &[f32]) -> String {
    let mut hash = Sha256::new();
    for value in values {
        hash.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn history_values(array: &Array, target: i32, geometry: LtxCarryGeometry) -> Result<Vec<f32>> {
    let [c, h, w] = geometry
        .video_plane_shape(LtxCarryStage::Stage1)
        .map(|v| v as i32);
    let appended = select_tokens(array, target..array.shape()[1], 1)?;
    let grid = unpatchify_grid(&appended, c, 1, h, w)?;
    read_rows(&grid, &(0..1), &[0, 2, 1, 3, 4])
}

/// The appended plane is at [start-15,start-7), immediately before the first held
/// [start-7,start+1) interval on the absolute 24-fps causal lattice. It is not placed
/// at any target row and has no effect on the ordinary target initial latent or mask.
pub(crate) fn append_native_history(
    base: VideoTokenState,
    plan: &LtxCarryPlan,
) -> Result<VideoTokenState> {
    let geometry = plan.geometry();
    let [_, h, w] = geometry.video_plane_shape(LtxCarryStage::Stage1);
    let plane = (h * w) as i32;
    let target = base.target_tokens;
    let scene = plan
        .scene_state()
        .expect("admitted native history")
        .scene(LtxCarryStage::Stage1);
    let grid = video_grid(scene, 1, geometry.video_plane_shape(LtxCarryStage::Stage1))?;
    let tokens = append_keyframe_clip_at(
        &base,
        &grid,
        -15,
        1.0,
        TEMPORAL_SCALE,
        SPATIAL_SCALE,
        geometry.fps as f32,
        plan.start_frame(),
    )?;
    assert_eq!(target, 9 * plane);
    assert_eq!(tokens.target_tokens, target);
    assert_eq!(tokens.latent.shape()[1], target + plane);
    for (original, appended, axis) in [
        (&base.latent, &tokens.latent, 1),
        (&base.clean_latent, &tokens.clean_latent, 1),
        (&base.denoise_mask, &tokens.denoise_mask, 1),
        (&base.positions, &tokens.positions, 2),
    ] {
        assert!(bits_equal(
            &read_array(original)?,
            &read_array(&select_tokens(appended, 0..target, axis)?)?
        ));
    }
    let mask = read_array(&tokens.denoise_mask)?;
    let held_target_tokens = 3 * plane as usize;
    assert!(mask[..held_target_tokens].iter().all(|&v| v == 0.0));
    assert!(mask[held_target_tokens..target as usize]
        .iter()
        .all(|&v| v == 1.0));
    assert!(mask[target as usize..].iter().all(|&v| v == 0.0));
    assert!(bits_equal(
        scene,
        &history_values(&tokens.latent, target, geometry)?
    ));
    assert!(bits_equal(
        scene,
        &history_values(&tokens.clean_latent, target, geometry)?
    ));
    let interval = [plan.start_frame() - 15, plan.start_frame() - 7];
    let prefix_interval = plan.video_interval_frames(0);
    let positions = read_array(&select_tokens(
        &tokens.positions,
        target..target + plane,
        2,
    )?)?;
    let base_plane = read_array(&select_tokens(&base.positions, 0..plane, 2)?)?;
    let temporal_values = plane as usize * 2;
    let fps = geometry.fps as f32;
    for pair in positions[..temporal_values].chunks_exact(2) {
        assert_eq!(pair, interval.map(|frame| frame as f32 / fps));
    }
    for pair in base_plane[..temporal_values].chunks_exact(2) {
        assert_eq!(pair, prefix_interval.map(|frame| frame as f32 / fps));
    }
    assert!(bits_equal(
        &positions[temporal_values..],
        &base_plane[temporal_values..]
    ));
    mlx_gen::video_execution::policy(
        "ltx_carry_history_input",
        serde_json::json!({
            "stage": 1, "strength": 1.0, "target_tokens": target, "appended_tokens": plane,
            "held_target_tokens": held_target_tokens, "target_prefix_exact": true,
            "history_mask_zero": true, "history_interval_frames": interval,
            "first_held_interval_frames": prefix_interval, "spatial_positions_exact": true,
            "native_scene_sha256": hash(scene),
        }),
    );
    Ok(tokens)
}

/// The token solver must leave the native history plane exact and return only the target grid
/// for stage-one capture, upsampling, stage-two denoising and decoding.
pub(crate) fn observe_native_history_output(
    output: &VideoTokenState,
    generated: &Array,
    plan: &LtxCarryPlan,
) -> Result<()> {
    let geometry = plan.geometry();
    let [c, h, w] = geometry
        .video_plane_shape(LtxCarryStage::Stage1)
        .map(|v| v as i32);
    let target = 9 * h * w;
    assert_eq!(output.target_tokens, target);
    assert_eq!(output.latent.shape()[1], target + h * w);
    assert_eq!(generated.shape(), &[1, c, 9, h, w]);
    assert!(bits_equal(
        &read_array(&patchify_grid(generated)?)?,
        &read_array(&select_tokens(&output.latent, 0..target, 1)?)?,
    ));
    let scene = plan
        .scene_state()
        .expect("admitted native history")
        .scene(LtxCarryStage::Stage1);
    let sampled_history = history_values(&output.latent, target, geometry)?;
    assert!(bits_equal(scene, &sampled_history));
    mlx_gen::video_execution::policy(
        "ltx_carry_history_output",
        serde_json::json!({
            "stage": 1, "solver_tokens": output.latent.shape()[1], "generated_tokens": target,
            "generated_shape": generated.shape(), "target_grid_exact": true,
            "final_history_sha256": hash(&sampled_history),
        }),
    );
    Ok(())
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
