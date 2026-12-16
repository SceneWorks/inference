//! Request validation, tile-grid planning, and execution-identity reporting for
//! Kandinsky ImageSR 2.0.

use std::collections::BTreeMap;

use gen_core::generator::{
    ExecutionFact, ExecutionIdentity, ExecutionRandomness, ExecutionReplaySupport,
    ExecutionUnavailable, ResolvedExecutionIdentity, EXECUTION_IDENTITY_VERSION,
};
use gen_core::media::Image;
use gen_core::transform::{TargetSize, TransformRequest};
use gen_core::{Error, Result};
use serde_json::{json, Value};

use crate::config::{ModelIndexConfig, TransformerConfig};
use crate::constants::{
    estimate_working_memory_bytes, CREATIVITY_TIMESTEPS_X1, CREATIVITY_TIMESTEPS_X2,
    CREATIVITY_TIMESTEPS_X4, DEFAULT_SCALE, DEFAULT_TILE_BATCH_SIZE,
    LEGACY_X1_CREATIVITY_TIMESTEPS, MAX_CREATIVITY, MAX_OUTPUT_DIMENSION, MAX_OUTPUT_PIXELS,
    MAX_OVERLAP, MAX_TILE_COUNT, MODEL_ID,
};
use crate::tiling::tile_positions;

/// Width × height in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Dims {
    pub width: u32,
    pub height: u32,
}

impl Dims {
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

/// Complete, validated execution plan for one Kandinsky ImageSR 2.0 request.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageSrPlan {
    /// Original input image dimensions.
    pub source: Dims,
    /// Exact scaled output dimensions (`source * upscale_factor`).
    pub output: Dims,
    /// Resolved integer upscale factor (`1`, `2`, or `4`).
    pub upscale_factor: u32,
    /// Requested creativity preset (`0..=8`), if selected via `creativity`.
    pub creativity: Option<u8>,
    /// Exact baked flow timestep in `(0.0, 1.0)`.
    pub timestep: f32,
    /// Index of [`Self::timestep`] inside `transformer.baked_timesteps`.
    pub timestep_index: usize,
    /// Output tile side in pixels (e.g. `1024`).
    pub tile_size: u32,
    /// Low-quality tile overlap fraction in `[0.0, 1.0)`.
    pub overlap: f32,
    /// Number of tiles evaluated together per model call (`>= 1`).
    pub tile_batch_size: usize,
    /// Low-quality tile side (`tile_size / upscale_factor`).
    pub lq_tile: usize,
    /// Low-quality tile stride (`max(1, floor(lq_tile * (1 - overlap)))`).
    pub stride: usize,
    /// Padded low-quality input height (`max(source.height, lq_tile)`).
    pub padded_h: usize,
    /// Padded low-quality input width (`max(source.width, lq_tile)`).
    pub padded_w: usize,
    /// Row start offsets in padded low-quality coordinates.
    pub tops: Vec<usize>,
    /// Column start offsets in padded low-quality coordinates.
    pub lefts: Vec<usize>,
    /// Row-major `(row_idx, col_idx)` tile grid cells.
    pub cells: Vec<(usize, usize)>,
}

impl ImageSrPlan {
    /// Validate `req` against `model_index` and `transformer` and build the complete tiled plan.
    pub fn from_request(
        req: &TransformRequest,
        model_index: &ModelIndexConfig,
        transformer: &TransformerConfig,
    ) -> Result<Self> {
        model_index.validate()?;
        transformer.validate()?;

        // 1. Validate source image dimensions and RGB buffer length.
        let in_w = req.image.width;
        let in_h = req.image.height;
        if in_w == 0 || in_h == 0 {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: input image must be non-empty, got {in_w}x{in_h}"
            )));
        }
        let expected_bytes = usize::try_from(in_w)
            .ok()
            .and_then(|w| usize::try_from(in_h).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|px| px.checked_mul(Image::CHANNELS))
            .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: input image byte count overflow")))?;
        if req.image.pixels.len() != expected_bytes {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: a {in_w}x{in_h} RGB image needs {expected_bytes} bytes, got {}",
                req.image.pixels.len()
            )));
        }

        // 2. Reject unsupported generic TransformRequest knobs. `seed` is ignored (deterministic).
        if req.strength.is_some() {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: `strength` is not supported — use `kandinsky_imagesr.creativity` or \
                 `kandinsky_imagesr.one_step_t` instead"
            )));
        }
        if req.steps.is_some() {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: `steps` is not supported — Kandinsky ImageSR 2.0 is a fixed one-step model"
            )));
        }
        if req.color_fix.is_some() {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: `color_fix` is not supported by Kandinsky ImageSR 2.0"
            )));
        }

        // 3. Resolve TargetSize -> exact integer upscale factor in {1, 2, 4} allowed by bundle.
        let upscale_factor = match req.target {
            TargetSize::ModelDefault => DEFAULT_SCALE as u32,
            TargetSize::Scale(scale) => {
                let rounded = scale.round();
                if !scale.is_finite()
                    || (scale - rounded).abs() > 1e-5
                    || !(rounded == 1.0 || rounded == 2.0 || rounded == 4.0)
                {
                    return Err(Error::Unsupported(format!(
                        "{MODEL_ID}: unsupported scale factor {scale} — supported factors are 1, 2, or 4"
                    )));
                }
                rounded as u32
            }
            TargetSize::MinEdge(_) | TargetSize::Resolution { .. } => {
                return Err(Error::Unsupported(format!(
                    "{MODEL_ID}: only TargetSize::ModelDefault or TargetSize::Scale(1|2|4) is supported"
                )));
            }
        };
        if !model_index.upscale_factors.contains(&upscale_factor) {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: this bundle supports upscale_factors {:?}, got {upscale_factor}",
                model_index.upscale_factors
            )));
        }

        // 4. Resolve creativity vs one_step_t -> exact baked (timestep, timestep_index).
        let opts = req.kandinsky_imagesr.clone().unwrap_or_default();
        if opts.creativity.is_some() && opts.one_step_t.is_some() {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: `creativity` and `one_step_t` are mutually exclusive"
            )));
        }
        let raw_timestep = if let Some(creativity) = opts.creativity {
            if creativity > MAX_CREATIVITY {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: creativity must be in 0..={MAX_CREATIVITY}, got {creativity}"
                )));
            }
            let table = match upscale_factor {
                1 if model_index.uses_legacy_x1_creativity() => &LEGACY_X1_CREATIVITY_TIMESTEPS,
                1 => &CREATIVITY_TIMESTEPS_X1,
                2 => &CREATIVITY_TIMESTEPS_X2,
                4 => &CREATIVITY_TIMESTEPS_X4,
                _ => {
                    return Err(Error::Unsupported(format!(
                        "{MODEL_ID}: creativity presets are available only for x1, x2, and x4"
                    )));
                }
            };
            table[creativity as usize]
        } else if let Some(t) = opts.one_step_t {
            t
        } else {
            model_index.default_timestep(upscale_factor)?
        };
        let (timestep, timestep_index) = transformer.find_baked_timestep_index(raw_timestep)?;

        // 5. Validate tile_size, overlap, tile_batch_size.
        let tile_size = opts.tile_size.unwrap_or(model_index.tile_size);
        if tile_size == 0 || !tile_size.is_multiple_of(upscale_factor) {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: tile_size ({tile_size}) must be positive and divisible by upscale_factor ({upscale_factor})"
            )));
        }
        if let Some(baked_tile) = transformer.baked_tile_size() {
            if tile_size != baked_tile {
                return Err(Error::Unsupported(format!(
                    "{MODEL_ID}: this baked model requires tile_size={baked_tile}, got {tile_size}"
                )));
            }
        }

        let overlap = opts.overlap.unwrap_or(model_index.overlap);
        if !(overlap.is_finite() && (0.0..=MAX_OVERLAP).contains(&overlap)) {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: overlap must be finite and lie in [0, {MAX_OVERLAP}], got {overlap}"
            )));
        }

        let tile_batch_size_u32 = opts.tile_batch_size.unwrap_or(DEFAULT_TILE_BATCH_SIZE);
        if tile_batch_size_u32 < 1 {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: tile_batch_size must be at least 1, got {tile_batch_size_u32}"
            )));
        }
        let tile_batch_size = usize::try_from(tile_batch_size_u32)
            .map_err(|_| Error::Msg(format!("{MODEL_ID}: tile_batch_size overflow")))?;

        // 6. Validate exact scaled output dimensions against checked memory/canvas limits.
        let out_w = in_w.checked_mul(upscale_factor).ok_or_else(|| {
            Error::Unsupported(format!(
                "{MODEL_ID}: output width overflows u32 ({in_w} * {upscale_factor})"
            ))
        })?;
        let out_h = in_h.checked_mul(upscale_factor).ok_or_else(|| {
            Error::Unsupported(format!(
                "{MODEL_ID}: output height overflows u32 ({in_h} * {upscale_factor})"
            ))
        })?;
        if out_w > MAX_OUTPUT_DIMENSION || out_h > MAX_OUTPUT_DIMENSION {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: scaled output {out_w}x{out_h} exceeds MAX_OUTPUT_DIMENSION ({MAX_OUTPUT_DIMENSION})"
            )));
        }
        let out_pixels = u64::from(out_w) * u64::from(out_h);
        if out_pixels > MAX_OUTPUT_PIXELS {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: scaled output {out_w}x{out_h} ({out_pixels} px) exceeds MAX_OUTPUT_PIXELS ({MAX_OUTPUT_PIXELS})"
            )));
        }
        if estimate_working_memory_bytes(out_w, out_h, tile_size, tile_batch_size_u32).is_none() {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: working memory estimate overflows for {out_w}x{out_h} \
                 (tile_size={tile_size}, tile_batch_size={tile_batch_size_u32})"
            )));
        }

        // 7. Compute LQ tile geometry and row-major cell grid.
        let lq_tile = (tile_size / upscale_factor) as usize;
        let stride = ((lq_tile as f64) * (1.0 - overlap as f64)).floor().max(1.0) as usize;
        let padded_h = (in_h as usize).max(lq_tile);
        let padded_w = (in_w as usize).max(lq_tile);
        let tops = tile_positions(padded_h, lq_tile, stride);
        let lefts = tile_positions(padded_w, lq_tile, stride);
        let tile_count = tops.len().checked_mul(lefts.len()).ok_or_else(|| {
            Error::Unsupported(format!(
                "{MODEL_ID}: planned tile grid {}x{} overflows tile budget",
                tops.len(),
                lefts.len()
            ))
        })?;
        if tile_count > MAX_TILE_COUNT {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: planned tile count {tile_count} ({}x{}) exceeds MAX_TILE_COUNT ({MAX_TILE_COUNT})",
                tops.len(),
                lefts.len()
            )));
        }
        let mut cells = Vec::with_capacity(tile_count);
        for row in 0..tops.len() {
            for col in 0..lefts.len() {
                cells.push((row, col));
            }
        }

        Ok(Self {
            source: Dims::new(in_w, in_h),
            output: Dims::new(out_w, out_h),
            upscale_factor,
            creativity: opts.creativity,
            timestep,
            timestep_index,
            tile_size,
            overlap,
            tile_batch_size,
            lq_tile,
            stride,
            padded_h,
            padded_w,
            tops,
            lefts,
            cells,
        })
    }

    /// Total number of tiles in the planned grid.
    pub fn tile_count(&self) -> usize {
        self.cells.len()
    }

    /// Total number of batched model calls (`ceil(tile_count / tile_batch_size)`).
    pub fn chunk_count(&self) -> usize {
        self.cells.len().div_ceil(self.tile_batch_size)
    }

    /// Scaled model timestep (`timestep * 1000.0`), matching upstream `pipeline.py`.
    pub fn model_timestep(&self) -> f32 {
        self.timestep * 1000.0
    }

    /// Padded high-resolution canvas height (`padded_h * upscale_factor`).
    pub fn padded_output_h(&self) -> usize {
        self.padded_h * self.upscale_factor as usize
    }

    /// Padded high-resolution canvas width (`padded_w * upscale_factor`).
    pub fn padded_output_w(&self) -> usize {
        self.padded_w * self.upscale_factor as usize
    }
}

/// Build the observed [`ExecutionIdentity`] for a completed Kandinsky ImageSR 2.0 transform.
///
/// Follows the same contract as `gen_core_iris::restoration::completed_execution_identity`:
/// the provider passes its observed numeric policy (including a non-empty `"device"` string),
/// and bitwise replay across backends remains unclaimed.
pub fn completed_execution_identity(
    plan: &ImageSrPlan,
    image: &Image,
    backend: &str,
    runtime_id: &str,
    numeric_policy: Value,
) -> Result<ExecutionIdentity> {
    if image.width != plan.output.width || image.height != plan.output.height {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: completed output {}x{} differs from planned {}x{}",
            image.width, image.height, plan.output.width, plan.output.height
        )));
    }
    let model_t = plan.model_timestep();
    if !plan.timestep.is_finite()
        || !model_t.is_finite()
        || numeric_policy
            .as_object()
            .is_none_or(|policy| policy.is_empty())
    {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: completed execution numeric facts are unavailable"
        )));
    }
    if numeric_policy
        .get("device")
        .and_then(Value::as_str)
        .is_none_or(str::is_empty)
    {
        return Ok(ExecutionIdentity::unavailable(ExecutionUnavailable {
            code: "kandinsky_imagesr_device_unavailable".into(),
            detail: "The selected execution device was not observed".into(),
            missing_facts: vec!["selected_execution_device".into()],
        }));
    }

    let identity = ResolvedExecutionIdentity {
        version: EXECUTION_IDENTITY_VERSION,
        provider_id: MODEL_ID.into(),
        backend: backend.into(),
        runtime_id: runtime_id.into(),
        sampling: ExecutionFact::resolved(json!({
            "method": "one_step_flow",
            "tiles": plan.tile_count(),
            "tile_batch_size": plan.tile_batch_size,
        })),
        schedule: ExecutionFact::f32_bits(model_t)?,
        estimator: ExecutionFact::resolved(json!("flow_lq_minus_t_pred")),
        randomness: ExecutionRandomness::NoDraws {
            reason: "Kandinsky ImageSR 2.0 runs one deterministic flow step per tile and uses no RNG"
                .into(),
        },
        deterministic_replay: ExecutionReplaySupport::NonDeterministic {
            reason: "bitwise replay across backend, device and floating-point runtime has not been qualified"
                .into(),
        },
        geometry: ExecutionFact::resolved(json!({
            "source": [plan.source.width, plan.source.height],
            "padded_input": [plan.padded_w, plan.padded_h],
            "output": [image.width, image.height],
            "upscale_factor": plan.upscale_factor,
            "tile_size": plan.tile_size,
            "lq_tile": plan.lq_tile,
            "stride": plan.stride,
            "tile_rows": plan.tops.len(),
            "tile_cols": plan.lefts.len(),
        })),
        quality_policy: ExecutionFact::resolved(json!({
            "upscale_factor": plan.upscale_factor,
            "creativity": plan.creativity,
            "timestep_f32_bits": format!("f32:{:08x}", plan.timestep.to_bits()),
            "timestep_index": plan.timestep_index,
            "tile_size": plan.tile_size,
            "overlap_f32_bits": format!("f32:{:08x}", plan.overlap.to_bits()),
            "tile_batch_size": plan.tile_batch_size,
            "numeric": numeric_policy,
        })),
        output_policy: ExecutionFact::resolved(json!({
            "format": "rgb8",
            "channels": Image::CHANNELS,
        })),
        provider_choices: BTreeMap::new(),
        output_units: 1,
        adapter_digest: None,
    };

    let execution = ExecutionIdentity::Resolved {
        identity: Box::new(identity),
    };
    execution.validate(MODEL_ID, backend, 1)?;
    Ok(execution)
}
