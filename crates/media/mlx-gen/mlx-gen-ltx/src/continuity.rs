//! Native LTX-2.3 carry adapters between the shared plan and MLX arrays.

use std::{ops::Range, sync::Arc};

use gen_core_ltx::ltx_continuity::{LtxCaptureLayout, LtxCarryHold, LtxCarryPlan};
use mlx_gen::gen_core::ltx_continuity::{LtxCarryStage, LtxCarryStageBuffers};
use mlx_gen::{Error, Result};
use mlx_rs::{ops, Array, Dtype};

use crate::conditioning::{apply_keyframes, I2vConditioning, Keyframe};
use crate::pipeline::StageKeyframe;

pub(crate) fn video_position_grid(
    plan: &LtxCarryPlan,
    frames: usize,
    height: usize,
    width: usize,
) -> Array {
    let grid = crate::positions::video_grid_with_intervals(
        frames,
        height,
        width,
        plan.geometry().fps as f32,
        |row| plan.video_position_seconds(row),
    );
    mlx_gen::video_execution::policy(
        "ltx_carry_video_positions",
        serde_json::json!({"first_seconds": &grid[..2]}),
    );
    Array::from_slice(&grid, &[1, 3, (frames * height * width) as i32, 2])
}

pub(crate) fn audio_position_grid(plan: &LtxCarryPlan) -> Array {
    let frames = plan.audio_frames();
    let data: Vec<f32> = (0..frames)
        .flat_map(|row| plan.audio_position_seconds(row))
        .collect();
    mlx_gen::video_execution::policy(
        "ltx_carry_audio_positions",
        serde_json::json!({"first_rope_interval": &data[..2]}),
    );
    Array::from_slice(&data, &[1, 1, frames as i32, 2])
}

pub(crate) fn video_grid(values: &[f32], rows: usize, dimensions: [usize; 3]) -> Result<Array> {
    let [c, h, w] = dimensions.map(|axis| axis as i32);
    Ok(Array::from_slice(values, &[1, rows as i32, c, h, w]).transpose_axes(&[0, 2, 1, 3, 4])?)
}

pub(crate) fn audio_grid(values: &[f32], rows: usize, channels: i32, bins: i32) -> Result<Array> {
    Ok(Array::from_slice(values, &[1, rows as i32, channels, bins])
        .transpose_axes(&[0, 2, 1, 3])?)
}

fn select_rows<'a>(values: &'a [f32], rows: &Range<usize>, plane: usize) -> &'a [f32] {
    &values[rows.start * plane..rows.end * plane]
}

pub(crate) fn video_state(
    base: &Array,
    keyframes: &[StageKeyframe<'_>],
    plan: &LtxCarryPlan,
    stage: LtxCarryStage,
) -> Result<Option<I2vConditioning>> {
    let dimensions = plan.geometry().video_plane_shape(stage);
    let plane = plan.geometry().video_plane_values(stage)?;
    let dt = base.dtype();
    let mut owned: Vec<(Array, i32, f32)> = keyframes
        .iter()
        .map(|keyframe| {
            let source = match stage {
                LtxCarryStage::Stage1 => keyframe.stage1,
                LtxCarryStage::Stage2 => keyframe.stage2,
            };
            Ok((source.as_dtype(dt)?, keyframe.frame_idx, keyframe.strength))
        })
        .collect::<Result<_>>()?;
    let mut add_hold = |hold: &LtxCarryHold, saved: &[f32]| -> Result<()> {
        owned.push((
            video_grid(
                select_rows(saved, &hold.source, plane),
                hold.source.len(),
                dimensions,
            )?
            .as_dtype(dt)?,
            hold.target.start as i32,
            1.0,
        ));
        Ok(())
    };
    if let (Some(hold), Some(parent)) = (plan.video_hold(), plan.input_state()) {
        add_hold(hold, parent.video_tail(stage))?;
    }
    if let (Some(hold), Some(end)) = (plan.end_video_hold(), plan.end_state()) {
        add_hold(hold, end.video_head(stage))?;
    }
    let scene_anchor = plan.scene_anchor();
    #[cfg(feature = "model-inference-proof")]
    let scene_anchor = scene_anchor.filter(|_| crate::carry_proof::scene_anchor_enabled(stage));
    if let (Some((row, strength)), Some(scene)) = (scene_anchor, plan.scene_state()) {
        owned.push((
            video_grid(scene.scene(stage), 1, dimensions)?.as_dtype(dt)?,
            row as i32,
            strength,
        ));
        let observation = serde_json::json!({"row":row, "strength":strength});
        #[cfg(feature = "model-inference-proof")]
        let observation = {
            let mut observation = observation;
            observation["stage"] = serde_json::json!(match stage {
                LtxCarryStage::Stage1 => 1,
                LtxCarryStage::Stage2 => 2,
            });
            observation
        };
        mlx_gen::video_execution::policy("ltx_carry_scene_anchor", observation);
    }
    if owned.is_empty() {
        return Ok(None);
    }
    let keyframes: Vec<_> = owned
        .iter()
        .map(|(latent, frame_idx, strength)| Keyframe {
            latent,
            frame_idx: *frame_idx,
            strength: *strength,
        })
        .collect();
    Ok(Some(apply_keyframes(base, &keyframes)?))
}

pub(crate) struct AudioHold {
    pub(crate) latent: Array,
    pub(crate) mask: Array,
    pub(crate) pins: ExactHold,
}

impl AudioHold {
    /// Overlay a clean model-view prefix without modifying the continuous solver's state.
    pub(crate) fn window_prefix(base: &Array, prefix: &[f32], held: usize) -> Result<Self> {
        let [_, c, t, f] = <[i32; 4]>::try_from(base.shape()).expect("audio grid");
        let values = (c * f) as usize;
        if held == 0 || held > t as usize || prefix.len() != held * values {
            return Err(Error::Msg(
                "LTX-2.3 continuous audio hold shape mismatch".into(),
            ));
        }
        let clean = audio_grid(prefix, held, c, f)?.as_dtype(base.dtype())?;
        let clean = if held < t as usize {
            let tail = Array::zeros::<f32>(&[1, c, t - held as i32, f])?.as_dtype(base.dtype())?;
            ops::concatenate_axis(&[&clean, &tail], 2)?
        } else {
            clean
        };
        let mut rows = vec![1.0f32; t as usize];
        rows[..held].fill(0.0);
        let mask = Array::from_slice(&rows, &[1, 1, t, 1]).as_dtype(base.dtype())?;
        let pins = ExactHold::new(&clean, &mask)?;
        let latent = pins.restore(base)?;
        Ok(Self { latent, mask, pins })
    }

    pub(crate) fn new(
        base: &Array,
        noise: &Array,
        sigma: f32,
        plan: &LtxCarryPlan,
        stage: LtxCarryStage,
    ) -> Result<Option<Self>> {
        let [b, c, t, f] = <[i32; 4]>::try_from(base.shape()).expect("audio grid");
        let mut owned = Vec::new();
        let mut add_hold = |hold: &LtxCarryHold, saved: &[f32]| -> Result<()> {
            let rows = select_rows(saved, &hold.source, c as usize * f as usize);
            let native = Array::from_slice(rows, &[b, hold.source.len() as i32, c, f, 1])
                .transpose_axes(&[0, 2, 1, 3, 4])?
                .as_dtype(base.dtype())?;
            owned.push((native, hold.target.start as i32));
            Ok(())
        };
        if let (Some(hold), Some(parent)) = (plan.audio_hold(), plan.input_state()) {
            add_hold(hold, parent.audio_tail(stage))?;
        }
        if let (Some(hold), Some(end)) = (plan.end_audio_hold(), plan.end_state()) {
            add_hold(hold, end.audio_head(stage))?;
        }
        if owned.is_empty() {
            return Ok(None);
        }
        let keyframes: Vec<_> = owned
            .iter()
            .map(|(latent, frame_idx)| Keyframe {
                latent,
                frame_idx: *frame_idx,
                strength: 1.0,
            })
            .collect();
        let shape = [b, c, t, f, 1];
        let state = apply_keyframes(&base.reshape(&shape)?, &keyframes)?
            .noised(&noise.reshape(&shape)?, sigma)?;
        let mask = state.denoise_mask.reshape(&[b, 1, t, 1])?;
        let clean = state.clean_latent.reshape(&[b, c, t, f])?;
        let pins = ExactHold::new(&clean, &mask)?;
        let latent = pins.restore(&state.latent.reshape(&[b, c, t, f])?)?;
        Ok(Some(Self { latent, mask, pins }))
    }
}

/// A select is exact even when the generated lane contains signed zeros or NaNs.
pub(crate) struct ExactHold {
    clean: Array,
    held: Array,
}

impl ExactHold {
    pub(crate) fn new(clean: &Array, mask: &Array) -> Result<Self> {
        Ok(Self {
            clean: clean.clone(),
            held: mask.eq(&mlx_gen::array::scalar(0.0).as_dtype(mask.dtype())?)?,
        })
    }

    pub(crate) fn restore(&self, value: &Array) -> Result<Array> {
        Ok(ops::r#where(&self.held, &self.clean, value)?)
    }
}

pub(crate) fn capture_stage(
    layout: &LtxCaptureLayout,
    video: &Array,
    audio: &Array,
) -> Result<LtxCarryStageBuffers> {
    let video_shape = video.shape();
    let audio_shape = audio.shape();
    mlx_gen::video_execution::policy(
        "ltx_carry_stage",
        serde_json::json!({
            "video_shape": [video_shape[2], video_shape[1], video_shape[3], video_shape[4]],
            "audio_shape": [audio_shape[2], audio_shape[1], audio_shape[3]],
        }),
    );
    let video_rows = |range: &Range<usize>| read_rows(video, range, &[0, 2, 1, 3, 4]);
    let audio_rows = |range: &Range<usize>| read_rows(audio, range, &[0, 2, 1, 3]);
    Ok(LtxCarryStageBuffers {
        video_tail: video_rows(&layout.rows.video_tail)?,
        video_head: video_rows(&layout.rows.video_head)?,
        audio_tail: audio_rows(&layout.rows.audio_tail)?,
        audio_head: audio_rows(&layout.rows.audio_head)?,
        scene: Arc::new(match layout.scene_row {
            Some(row) => video_rows(&(row..row + 1))?,
            None => Vec::new(),
        }),
    })
}

pub(crate) fn read_rows(native: &Array, rows: &Range<usize>, order: &[i32]) -> Result<Vec<f32>> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let indices: Vec<i32> = (rows.start as i32..rows.end as i32).collect();
    let selected = native.take_axis(Array::from_slice(&indices, &[indices.len() as i32]), 2)?;
    let selected =
        mlx_gen::array::contiguous(&selected.transpose_axes(order)?.as_dtype(Dtype::Float32)?)?;
    mlx_gen::exec_policy::materialize(&selected)?;
    selected
        .try_as_slice::<f32>()
        .map(<[f32]>::to_vec)
        .map_err(|error| Error::Msg(format!("LTX-2.3 carry readback: {error}")))
}

use std::{
    cell::RefCell,
    fs::Metadata,
    path::{Path, PathBuf},
};

use gen_core_ltx::ltx_continuity::{seal_weights_with_cancel, LtxCarryWeightSeal};
use mlx_gen::LoadSpec;

/// Remember the file identities read at provider load, then acquire the complete weight
/// digest only on the first carry request. Ordinary generation never hashes a checkpoint
/// for carry. Lazy weights and adapter sources are verified on each carry invocation.
pub(crate) struct CarryWeights {
    spec: LoadSpec,
    loaded: Vec<(PathBuf, Option<Metadata>)>,
    seal: RefCell<Option<LtxCarryWeightSeal>>,
}

impl CarryWeights {
    pub(crate) fn new(spec: &LoadSpec, root: &Path, gemma: &Path) -> Self {
        let paths = [
            root.join("embedded_config.json"),
            root.join("split_model.json"),
            root.join("vae_decoder.safetensors"),
            root.join("audio_vae.safetensors"),
            root.join("vocoder.safetensors"),
            root.join("upsampler.safetensors"),
            gemma.join("tokenizer.json"),
            gemma.join("config.json"),
        ];
        let loaded = paths
            .into_iter()
            .map(|path| {
                let identity = std::fs::metadata(&path).ok();
                (path, identity)
            })
            .collect();
        Self {
            spec: spec.clone(),
            loaded,
            seal: RefCell::new(None),
        }
    }

    pub(crate) fn load_spec(&self) -> &LoadSpec {
        &self.spec
    }

    pub(crate) fn verified_digest(&self, cancel: &mlx_gen::CancelFlag) -> Result<[u8; 32]> {
        let mut seal = self.seal.borrow_mut();
        if seal.is_none() {
            self.verify_loaded()?;
            let primary = self.spec.weights.as_path();
            *seal = Some(seal_weights_with_cancel(
                &self.spec,
                &[("mlx_ltx23", primary)],
                cancel,
            )?);
            self.verify_loaded()?;
        }
        let seal = seal.as_ref().expect("carry seal resolved");
        seal.verify_unchanged()?;
        Ok(seal.digest())
    }

    pub(crate) fn verify_loaded(&self) -> Result<()> {
        for (path, before) in &self.loaded {
            let current = std::fs::metadata(path).ok();
            let matches = match (before, current) {
                (Some(before), Some(current)) => same_file(before, &current),
                (None, None) => true,
                _ => false,
            };
            if !matches {
                return Err(Error::Unsupported(format!(
                    "LTX-2.3 carry weight changed since loading: {}; reload the model",
                    path.display()
                )));
            }
        }
        Ok(())
    }
}

fn same_file(a: &Metadata, b: &Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        a.dev() == b.dev()
            && a.ino() == b.ino()
            && a.size() == b.size()
            && a.mtime() == b.mtime()
            && a.mtime_nsec() == b.mtime_nsec()
            && a.ctime() == b.ctime()
            && a.ctime_nsec() == b.ctime_nsec()
    }
    #[cfg(not(unix))]
    {
        a.len() == b.len()
            && a.modified().ok() == b.modified().ok()
            && a.created().ok() == b.created().ok()
    }
}

/// Direct renders can bypass a prepared execution handle. Charge the same incremental
/// allocation against the currently available unified memory before staging model work.
pub(crate) fn live_unified_budget() -> Result<mlx_gen::gen_core::MemoryBudget> {
    let limit = mlx_rs::memory::get_memory_limit() as u64;
    let recommended = mlx_gen::memory::recommended_working_set_bytes().unwrap_or(limit);
    let total = if limit > 0 {
        limit.min(recommended)
    } else {
        recommended
    };
    let mut budget = mlx_gen::memory::training_budget(total);
    budget.committed_bytes = mlx_rs::memory::get_active_memory() as u64;
    if total == 0 {
        return Err(Error::Unsupported(
            "LTX-2.3 requires a reported unified-memory capacity".into(),
        ));
    }
    Ok(budget)
}

/// The NAG workspace is live alongside carry during denoising. This is a physical-availability
/// check, independent of the caller's prepared memory budget.
pub(crate) fn check_live_headroom(
    plan: &LtxCarryPlan,
    nag_bytes: u64,
    budget: mlx_gen::gen_core::MemoryBudget,
) -> Result<()> {
    let needed = plan
        .memory()?
        .unified_bytes()
        .checked_add(nag_bytes)
        .ok_or_else(|| Error::Unsupported("LTX-2.3 carry and NAG memory size overflows".into()))?;
    if !budget.fits(needed) {
        let route = if nag_bytes == 0 {
            "LTX-2.3 carry requires"
        } else {
            "LTX-2.3 carry and NAG require"
        };
        return Err(Error::Unsupported(format!(
            "{route} {needed} extra unified-memory bytes; {} are available",
            budget.effective_bytes()
        )));
    }
    Ok(())
}
