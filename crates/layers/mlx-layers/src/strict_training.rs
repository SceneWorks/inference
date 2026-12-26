//! Glimmer training primitives with explicit saved-output and FP32 adjoints.
//! DFlash2 serving also uses `matmul_fp32`.
//!
//! The pinned Metal GEMM uses TF32 for FP32 inputs on NAX hardware. Batched
//! matrix-vector products use the ordinary FP32 GEMV kernel instead. A custom
//! VJP is needed because the default matmul adjoint can dispatch a GEMM even
//! when the forward product used GEMV.
use crate::{Error, Result};
use mlx_rs::{
    ops::{multiply, sigmoid, subtract},
    Array, Dtype,
};
use mlx_sys::{mlx_array, mlx_closure, mlx_closure_custom, mlx_vector_array};
use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(feature = "model-inference-proof")]
pub mod diagnostic_rms;

struct Vector(mlx_vector_array);
struct Closure(mlx_closure);
struct Adjoint(mlx_closure_custom);

impl Drop for Vector {
    fn drop(&mut self) {
        // SAFETY: this wrapper owns the C vector, never the borrowed callback arguments.
        unsafe { mlx_sys::mlx_vector_array_free(self.0) };
    }
}
impl Drop for Closure {
    fn drop(&mut self) {
        // SAFETY: the C custom transform clones the closure before this wrapper drops.
        unsafe { mlx_sys::mlx_closure_free(self.0) };
    }
}
impl Drop for Adjoint {
    fn drop(&mut self) {
        // SAFETY: as with Closure, the custom transform holds its own C++ copy.
        unsafe { mlx_sys::mlx_closure_custom_free(self.0) };
    }
}

fn failure() -> Error {
    Error::Msg("strict FP32 custom transform failed".into())
}

fn read<const N: usize>(vector: mlx_vector_array) -> Result<[Array; N]> {
    if vector.ctx.is_null() || unsafe { mlx_sys::mlx_vector_array_size(vector) } != N {
        return Err(failure());
    }
    let mut arrays = Vec::with_capacity(N);
    for i in 0..N {
        // SAFETY: vector is live throughout this callback. The get routine copies
        // the C++ array into an owned handle, which Rust then frees with Array::drop.
        let mut raw: mlx_array = unsafe { mlx_sys::mlx_array_new() };
        if unsafe { mlx_sys::mlx_vector_array_get(&mut raw, vector, i) } != 0 || raw.ctx.is_null() {
            unsafe { mlx_sys::mlx_array_free(raw) };
            return Err(failure());
        }
        arrays.push(unsafe { Array::from_ptr(raw) });
    }
    arrays.try_into().map_err(|_| failure())
}

fn respond<const N: usize>(
    output: *mut mlx_vector_array,
    calculate: impl FnOnce() -> Result<[Array; N]>,
) -> i32 {
    // An exception or panic must never unwind through a C callback.
    match catch_unwind(AssertUnwindSafe(|| -> Result<()> {
        if output.is_null() {
            return Err(failure());
        }
        let arrays = calculate()?;
        let handles = arrays.each_ref().map(Array::as_ptr);
        // SAFETY: mlx_vector_array_set_data copies every live array handle into
        // the callback-owned vector before arrays are dropped.
        if unsafe { mlx_sys::mlx_vector_array_set_data(output, handles.as_ptr(), N) } != 0 {
            return Err(failure());
        }
        Ok(())
    })) {
        Ok(Ok(())) => 0,
        _ => 1,
    }
}

type Forward = unsafe extern "C" fn(*mut mlx_vector_array, mlx_vector_array) -> i32;
type Backward = unsafe extern "C" fn(
    *mut mlx_vector_array,
    mlx_vector_array,
    mlx_vector_array,
    mlx_vector_array,
) -> i32;

fn apply_many<const N: usize, const O: usize>(
    inputs: [&Array; N],
    forward: Forward,
    backward: Backward,
) -> Result<[Array; O]> {
    let handles = inputs.map(Array::as_ptr);
    // SAFETY: all source handles are live; the C constructors copy them. The
    // callback function pointers are static and do not capture Rust references.
    let (input, forward, backward, custom, mut result) = unsafe {
        (
            Vector(mlx_sys::mlx_vector_array_new_data(handles.as_ptr(), N)),
            Closure(mlx_sys::mlx_closure_new_func(Some(forward))),
            Adjoint(mlx_sys::mlx_closure_custom_new_func(Some(backward))),
            Closure(mlx_sys::mlx_closure_new()),
            Vector(mlx_sys::mlx_vector_array_new()),
        )
    };
    let mut custom = custom;
    if input.0.ctx.is_null()
        || forward.0.ctx.is_null()
        || backward.0.ctx.is_null()
        || result.0.ctx.is_null()
    {
        return Err(failure());
    }
    // SAFETY: C owns the custom primitive and all vectors through the call;
    // the resulting graph retains copies of its inputs and callbacks.
    if unsafe { mlx_sys::mlx_custom_vjp(&mut custom.0, forward.0, backward.0) } != 0
        || custom.0.ctx.is_null()
        || unsafe { mlx_sys::mlx_closure_apply(&mut result.0, custom.0, input.0) } != 0
    {
        return Err(failure());
    }
    read::<O>(result.0)
}

fn apply<const N: usize>(
    inputs: [&Array; N],
    forward: Forward,
    backward: Backward,
) -> Result<Array> {
    let [only] = apply_many(inputs, forward, backward)?;
    Ok(only)
}

/// Same-rank F32 matrices with identical batch geometry (or unbatched).
/// Choose the shorter row/column axis as the independent vector batch; the
/// matrix broadcasts by a zero stride and is never expanded per vector.
fn gemv_product(a: &Array, b: &Array) -> Result<Array> {
    let ash = a.shape();
    let bsh = b.shape();
    let len = ash.len();
    if len < 2
        || len != bsh.len()
        || a.dtype() != Dtype::Float32
        || b.dtype() != Dtype::Float32
        || ash[..len - 2] != bsh[..len - 2]
        || ash[len - 1] != bsh[len - 2]
        || ash.iter().chain(bsh).any(|&d| d <= 0)
    {
        return Err(Error::Msg("invalid FP32 training matrix geometry".into()));
    }
    let bt = b.swap_axes(-1, -2)?;
    // Make the matrix/vector last two strides suitable for Metal's GEMV
    // *before* introducing the broadcast batch axis. If a copy is needed it
    // therefore covers only the original operand, not all independent vectors.
    if ash[len - 2] <= bsh[len - 1] {
        let matrix = crate::contiguous_weight(&bt)?.expand_dims(-3)?;
        let vectors = crate::contiguous_weight(a)?.expand_dims(-1)?;
        Ok(matrix.matmul(&vectors)?.squeeze_axes(&[-1])?)
    } else {
        let matrix = crate::contiguous_weight(a)?.expand_dims(-3)?;
        let vectors = crate::contiguous_weight(&bt)?.expand_dims(-1)?;
        Ok(matrix
            .matmul(&vectors)?
            .squeeze_axes(&[-1])?
            .swap_axes(-1, -2)?)
    }
}

extern "C" fn matmul_forward(out: *mut mlx_vector_array, inputs: mlx_vector_array) -> i32 {
    respond(out, || {
        let [a, b] = read::<2>(inputs)?;
        Ok([gemv_product(&a, &b)?])
    })
}

extern "C" fn matmul_backward(
    out: *mut mlx_vector_array,
    inputs: mlx_vector_array,
    cotangents: mlx_vector_array,
    outputs: mlx_vector_array,
) -> i32 {
    respond(out, || {
        let [a, b] = read::<2>(inputs)?;
        let [dy] = read::<1>(cotangents)?;
        let [y] = read::<1>(outputs)?;
        if dy.shape() != y.shape() || dy.dtype() != Dtype::Float32 {
            return Err(failure());
        }
        // All products, including both gradients, stay in FP32 GEMV.
        Ok([
            gemv_product(&dy, &b.swap_axes(-1, -2)?)?,
            gemv_product(&a.swap_axes(-1, -2)?, &dy)?,
        ])
    })
}

/// Matmul with strict FP32 forward and reverse products on Metal, without
/// changing the process's TF32 setting or an inference projection.
pub fn matmul_fp32(a: &Array, b: &Array) -> Result<Array> {
    apply([a, b], matmul_forward, matmul_backward)
}

/// Ordinary training saves BF16. Only a proof build can widen the activations,
/// and it keeps this same saved-output adjoint.
fn saves(dtype: Dtype) -> bool {
    dtype == Dtype::Bfloat16 || (cfg!(feature = "model-inference-proof") && dtype == Dtype::Float32)
}

extern "C" fn sigmoid_forward(out: *mut mlx_vector_array, inputs: mlx_vector_array) -> i32 {
    respond(out, || {
        let [x] = read::<1>(inputs)?;
        if !saves(x.dtype()) {
            return Err(failure());
        }
        Ok([sigmoid(x.as_dtype(Dtype::Float32)?)?.as_dtype(x.dtype())?])
    })
}

extern "C" fn sigmoid_backward(
    out: *mut mlx_vector_array,
    inputs: mlx_vector_array,
    cotangents: mlx_vector_array,
    outputs: mlx_vector_array,
) -> i32 {
    respond(out, || {
        let [x] = read::<1>(inputs)?;
        let [dy] = read::<1>(cotangents)?;
        let [saved] = read::<1>(outputs)?;
        if !saves(dy.dtype())
            || saved.dtype() != dy.dtype()
            || x.shape() != saved.shape()
            || dy.shape() != saved.shape()
        {
            return Err(failure());
        }
        // The frozen CUDA sigmoid backward saves its rounded BF16 output
        // and evaluates (dy * (1 - saved)) * saved, crossing BF16 each time.
        let one = Array::from_f32(1.).as_dtype(saved.dtype())?;
        Ok([multiply(&multiply(&dy, subtract(&one, &saved)?)?, &saved)?])
    })
}

pub fn sigmoid_bf16(x: &Array) -> Result<Array> {
    apply([x], sigmoid_forward, sigmoid_backward)
}

/// Original-input FP32 PEFT residual for one admitted Glimmer sequence.
pub(crate) fn lora_residual(x: &Array, a: &Array, b: &Array, scale: f32) -> Result<Array> {
    let shape = x.shape();
    if shape.len() != 3 || shape[0] != 1 || x.dtype() != Dtype::Float32 {
        return Err(Error::Msg(
            "Glimmer training PEFT requires one FP32 sequence".into(),
        ));
    }
    let x = x.reshape(&[shape[1], shape[2]])?;
    let product = matmul_fp32(&x, a)?;
    let residual = multiply(&matmul_fp32(&product, b)?, Array::from_f32(scale))?;
    #[cfg(feature = "model-inference-proof")]
    {
        use core_llm::math_record::{note, LORA_PRODUCT, LORA_RESIDUAL};
        note(LORA_PRODUCT, None, product.dtype());
        note(LORA_RESIDUAL, None, residual.dtype());
    }
    Ok(residual.expand_dims(0)?)
}
