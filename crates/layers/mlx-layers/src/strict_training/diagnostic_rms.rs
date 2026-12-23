//! Dedicated native-training experiment. The two arms share the exact
//! vectorized FP32 reduction; only the (native or saved-source) VJP differs.
//! No evaluation is performed during a custom transform. Scalar observations
//! are flushed at the existing staged layer boundaries.
use super::{apply_many, failure, read, respond};
use crate::{exec_policy::MlxExecPolicy, norm, Error, KernelLaunch, Result};
use core_llm::glimmer as g;
use gen_core::exec_policy::ExecPolicy;
use mlx_rs::{
    fast::MetalKernel,
    ops::{add, multiply, zeros_like},
    transforms::fallible_vjp,
    Array, Dtype, Stream,
};
use mlx_sys::mlx_vector_array;
use serde_json::{json, Value};
use std::cell::{OnceCell, RefCell};

const GROUPS: [&str; 4] = ["hidden32", "hidden64", "hidden512", "head32"];

#[derive(Clone, Copy)]
struct Geometry {
    width: i32,
    rows: i32,
    lanes: i32,
    group: usize,
}

// PyTorch v2.11 Reduce.cuh setReduceConfig + set_block_dimension:
// FP32 max 512 threads, vector length four, one fastest-moving dimension.
// At these exact input geometries values_per_thread < warp_split_threshold,
// so neither split-input across block.y nor a global reduction is needed.
fn geometry(width: i32, rows: i32) -> Option<Geometry> {
    if rows <= 0 || !matches!(width, 6656 | 128) {
        return None;
    }
    if (width == 6656 && rows > 512) || (width == 128 && rows > 512 * g::NUM_HEADS as i32) {
        return None;
    }
    let floor_pow2 = |n: i32| 1_i32 << (31 - n.leading_zeros());
    let height = floor_pow2(rows).min(16);
    let lanes = floor_pow2(width / 4).min(512 / height);
    let group = match (width, lanes) {
        (6656, 32) => 0,
        (6656, 64) => 1,
        (6656, 512) => 2,
        (128, 32) => 3,
        _ => return None, // only the exact frozen numerical geometries
    };
    Some(Geometry {
        width,
        rows,
        lanes,
        group,
    })
}

fn shape(x: &Array) -> Result<Geometry> {
    let width = x.shape().last().copied().unwrap_or_default();
    if x.dtype() != Dtype::Bfloat16 || width == 0 {
        return Err(failure());
    }
    let rows = i32::try_from(x.size()).map_err(|_| failure())? / width;
    geometry(width, rows).ok_or_else(failure)
}

// One group per row, four independently accumulated components, serial fold,
// then descending shared-memory and SIMD shuffle offsets as in Reduce.cuh.
// `SCALE` produces the saved FP32 rsqrt; otherwise reduce a prepared FP32
// product for the derivative of the broadcast multiply.
const BODY: &str = r#"
    const int lane = int(thread_position_in_threadgroup.x);
    const int row = int(threadgroup_position_in_grid.y);
    const int at = row * WIDTH;
    float4 acc = float4(0.0f);
    for (int i = 4 * lane; i < WIDTH; i += 4 * LANES) {
        float4 v = float4(x[at+i], x[at+i+1], x[at+i+2], x[at+i+3]);
        acc += SCALE ? v*v : v;
    }
    float sum = ((acc.x + acc.y) + acc.z) + acc.w;
    threadgroup float partial[LANES];
    partial[lane] = sum;
    for (int offset = LANES/2; offset >= 32; offset >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < offset) {
            sum += partial[lane+offset];
            partial[lane] = sum;
        }
    }
    if (lane < 32) {
        for (ushort offset = 16; offset > 0; offset >>= 1) {
            sum += simd_shuffle_down(sum, offset);
        }
        if (lane == 0) {
            result[row] = SCALE ? metal::precise::rsqrt(sum * reciprocal + eps) : sum;
        }
    }
"#;

fn reduce(x: &Array, geom: Geometry, eps: f32, scale: bool) -> Result<Array> {
    thread_local! {
        static KERNEL: OnceCell<std::result::Result<MetalKernel, String>> = const { OnceCell::new() };
    }
    let stream = Stream::task_local_or_default();
    if x.dtype() != Dtype::Float32 || !crate::prism::stream_is_gpu(&stream) {
        return Err(failure());
    }
    // Rank-zero inputs bind as constant float references in Metal.
    let eps = Array::from_f32(eps);
    let reciprocal = Array::from_f32(1.0 / geom.width as f32);
    mlx_rs::transforms::compile::prepare_retained_compilation_thread();
    KERNEL.with(|cell| {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    "glimmer_training_rms_reduce",
                    &["x", "eps", "reciprocal"],
                    &["result"],
                    BODY,
                    // MLX prepends this verbatim before the generated template.
                    "#pragma clang fp contract(off)\n",
                    true,
                    false,
                )
                .map_err(|error| error.to_string())
            })
            .as_ref()
            .map_err(|error| Error::Msg(error.clone()))?;
        let mut outputs = kernel
            .apply()
            .inputs([x, &eps, &reciprocal])
            .output_shape([geom.rows, 1], Dtype::Float32)
            .template_arg("WIDTH", geom.width)
            .template_arg("LANES", geom.lanes)
            .template_arg("SCALE", scale)
            .launch(
                "glimmer_training_rms_reduce",
                &[x],
                [geom.lanes, geom.rows, 1],
                [geom.lanes, 1, 1],
            )?
            .run_device(&stream)?;
        outputs.pop().ok_or_else(failure)
    })
}

fn epsilon<const POST: bool>() -> f32 {
    if POST {
        g::POST_NORM_EPS as f32
    } else {
        g::RMS_NORM_EPS as f32
    }
}

fn weight_ok(w: &Array, geom: Geometry) -> bool {
    w.shape() == [geom.width] && matches!(w.dtype(), Dtype::Float32 | Dtype::Bfloat16)
}

fn stock(x: &Array, w: &Array, eps: f32) -> Result<Array> {
    if w.dtype() == Dtype::Float32 {
        norm::rms_norm_f32(x, w, eps)
    } else {
        norm::rms_norm(x, w, eps)
    }
}

fn source_forward(x: &Array, w: &Array, eps: f32) -> Result<[Array; 2]> {
    let geom = shape(x)?;
    if !weight_ok(w, geom) {
        return Err(failure());
    }
    let xf = x
        .as_dtype(Dtype::Float32)?
        .reshape(&[geom.rows, geom.width])?;
    let scale = reduce(&xf, geom, eps, true)?;
    let mut normalized = multiply(&xf, &scale)?;
    if w.dtype() == Dtype::Float32 {
        normalized = multiply(&normalized, w)?;
    }
    Ok([normalized.as_dtype(x.dtype())?.reshape(x.shape())?, scale])
}

// v2.11 derivatives.yaml rsqrt and FunctionsManual.cpp pow_backward /
// mean_backward. Keep each FP32 multiplication, reduction and add separate.
fn source_backward(
    x: &Array,
    w: &Array,
    dy: &Array,
    scale: &Array,
    geom: Geometry,
) -> Result<Array> {
    if dy.dtype() != x.dtype()
        || dy.shape() != x.shape()
        || scale.dtype() != Dtype::Float32
        || scale.shape() != [geom.rows, 1]
    {
        return Err(failure());
    }
    let xf = x
        .as_dtype(Dtype::Float32)?
        .reshape(&[geom.rows, geom.width])?;
    let mut grad = dy
        .as_dtype(Dtype::Float32)?
        .reshape(&[geom.rows, geom.width])?;
    if w.dtype() == Dtype::Float32 {
        grad = multiply(&grad, w)?;
    }
    let direct = multiply(&grad, scale)?;
    let sum = reduce(&multiply(&grad, &xf)?, geom, 0.0, false)?;
    let scale3 = multiply(&multiply(scale, scale)?, scale)?;
    let denominator_grad = multiply(multiply(&sum, Array::from_f32(-0.5))?, &scale3)?;
    let mean_grad = multiply(&denominator_grad, Array::from_f32(1.0 / geom.width as f32))?;
    let square_grad = multiply(&mean_grad, multiply(&xf, Array::from_f32(2.0))?)?;
    Ok(add(&direct, &square_grad)?
        .as_dtype(x.dtype())?
        .reshape(x.shape())?)
}

#[derive(Default)]
struct Counts {
    rows: u64,
    outputs_changed: u64,
    backward_rows: u64,
    cotangents_changed: u64,
}
impl Counts {
    fn json(&self) -> Value {
        json!({"rows":self.rows,"outputs_changed":self.outputs_changed,
        "backward_rows":self.backward_rows,"cotangents_changed":self.cotangents_changed})
    }
}
struct Pending {
    geom: Geometry,
    outputs: Array,
    cotangents: Option<Array>,
}
#[derive(Default)]
struct Audit {
    saved: bool,
    counts: [Counts; 4],
    pending: Vec<Pending>,
}
thread_local! { static AUDIT: RefCell<Option<Audit>> = const { RefCell::new(None) }; }

fn changed(a: &Array, b: &Array) -> Result<Array> {
    if a.shape() != b.shape() || a.dtype() != b.dtype() {
        return Err(failure());
    }
    Ok(a.ne(b)?.as_dtype(Dtype::Uint32)?.sum(None)?)
}

fn observe(geom: Geometry, outputs: Array, cotangents: Option<Array>) -> Result<bool> {
    AUDIT.with(|slot| {
        let mut slot = slot.borrow_mut();
        let audit = slot.as_mut().ok_or_else(failure)?;
        // At most six block norms, a prior tail or embedding, plus slack.
        if audit.pending.len() >= 16 {
            return Err(failure());
        }
        audit.pending.push(Pending {
            geom,
            outputs,
            cotangents,
        });
        Ok(audit.saved)
    })
}

/// Call only outside the VJP, before staging another layer or dropping a pass.
/// Materialize all scalar counts and release the associated layer graph.
pub fn flush() -> Result<()> {
    AUDIT.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(audit) = slot.as_mut() else {
            return Ok(());
        };
        for row in std::mem::take(&mut audit.pending) {
            let counts = &mut audit.counts[row.geom.group];
            counts.rows += row.geom.rows as u64;
            MlxExecPolicy::new().materialize(&row.outputs)?;
            counts.outputs_changed += u64::from(row.outputs.item::<u32>());
            if let Some(cotangents) = row.cotangents {
                MlxExecPolicy::new().materialize(&cotangents)?;
                counts.backward_rows += row.geom.rows as u64;
                counts.cotangents_changed += u64::from(cotangents.item::<u32>());
            }
        }
        Ok(())
    })
}

pub fn measure(saved: bool, run: impl FnOnce()) -> Result<(Value, bool)> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            AUDIT.with(|slot| {
                slot.take();
            });
        }
    }
    AUDIT.with(|slot| {
        assert!(slot
            .replace(Some(Audit {
                saved,
                ..Audit::default()
            }))
            .is_none())
    });
    let _reset = Reset;
    run();
    flush()?;
    let audit = AUDIT.with(|slot| slot.take().unwrap());
    let differs = audit.counts.iter().any(|c| c.cotangents_changed != 0);
    let mut result = json!({"saved":saved});
    for (name, counts) in GROUPS.iter().zip(audit.counts) {
        result[*name] = counts.json();
    }
    Ok((result, differs))
}

extern "C" fn forward<const POST: bool>(
    out: *mut mlx_vector_array,
    inputs: mlx_vector_array,
) -> i32 {
    respond(out, || {
        let [x, w] = read::<2>(inputs)?;
        source_forward(&x, &w, epsilon::<POST>())
    })
}
extern "C" fn backward<const POST: bool>(
    out: *mut mlx_vector_array,
    inputs: mlx_vector_array,
    cotangents: mlx_vector_array,
    outputs: mlx_vector_array,
) -> i32 {
    respond(out, || {
        let [x, w] = read::<2>(inputs)?;
        let [dy, _unused_scale] = read::<2>(cotangents)?;
        let [y, scale] = read::<2>(outputs)?;
        let geom = shape(&x)?;
        let eps = epsilon::<POST>();
        // A genuine native fused VJP on the same actual input and incoming
        // cotangent, not an analytic approximation to the old kernel.
        let (mut y_old, mut dx_old) = fallible_vjp(
            |xs| {
                stock(&xs[0], &w, eps)
                    .map(|v| vec![v])
                    .map_err(|error| mlx_rs::error::Exception::custom(error.to_string()))
            },
            std::slice::from_ref(&x),
            std::slice::from_ref(&dy),
        )?;
        let y_old = y_old.pop().ok_or_else(failure)?;
        let dx_old = dx_old.pop().ok_or_else(failure)?;
        let dx = source_backward(&x, &w, &dy, &scale, geom)?;
        let saved = observe(geom, changed(&y, &y_old)?, Some(changed(&dx, &dx_old)?))?;
        Ok([if saved { dx } else { dx_old }, zeros_like(&w)?])
    })
}

/// Only the ignored numerical proof installs the diagnostic scope. Untracked
/// embedding has no cotangent; all differentiation sites capture comparisons
/// in the custom backward, on the very same input and incoming cotangent.
pub fn normalize(
    x: &Array,
    weight: Option<&Array>,
    eps: f32,
    embedding: bool,
) -> Result<Option<Array>> {
    if !AUDIT.with(|slot| slot.borrow().is_some()) {
        return Ok(None);
    }
    let geom = shape(x)?;
    // The final learned scale can be stored in BF16, while sandwich
    // scales are already FP32. Any supplied gamma is learned and promoted;
    // only the explicitly unscaled norm uses a BF16 unit placeholder.
    let w = match weight {
        Some(gamma) => gamma.as_dtype(Dtype::Float32)?,
        None => mlx_rs::ops::ones_dtype(&[geom.width], x.dtype())?,
    };
    let w = &w;
    if embedding {
        let [y, _scale] = source_forward(x, w, eps)?;
        observe(geom, changed(&y, &stock(x, w, eps)?)?, None)?;
        return Ok(Some(y));
    }
    let [value, _scale] = if eps == epsilon::<false>() {
        apply_many([x, w], forward::<false>, backward::<false>)?
    } else if eps == epsilon::<true>() {
        apply_many([x, w], forward::<true>, backward::<true>)?
    } else {
        return Err(failure());
    };
    Ok(Some(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frozen_reduction_geometry() {
        for (width, rows, lanes, group) in [
            (6656, 169, 32, 0),
            (6656, 159, 32, 0),
            (6656, 15, 64, 1),
            (6656, 1, 512, 2),
            (128, 169 * 32, 32, 3),
            (128, 159 * 2, 32, 3),
        ] {
            let got = geometry(width, rows).unwrap();
            assert_eq!((got.lanes, got.group), (lanes, group));
        }
        assert!(geometry(6656, 2).is_none());
        assert!(geometry(6656, 513).is_none());
        assert!(geometry(16, 169).is_none());
    }
}
