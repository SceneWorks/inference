//! Publisher rounding boundaries and packed Metal dispatch.

use core_llm::nemochonk::BLOCK_SIZE;
use mlx_rs::{ops, Array, Dtype, Stream};

/// Dynamic A8 quantization for 32-lane linear blocks and 128-lane attention
/// groups. Round the positive F32 bit pattern up to the next exponent exactly,
/// including exact powers of two and the zero sentinel.
pub(crate) fn e4m3(x: &Array, group: i32) -> core_llm::Result<Array> {
    check_blocks(x.shape(), group)?;
    round_blocks(x, group, None).map_err(crate::error::to_core)
}

pub(super) fn check_blocks(shape: &[i32], group: i32) -> core_llm::Result<()> {
    let width = shape.last().copied().unwrap_or(0);
    if group <= 0 || width <= 0 || width % group != 0 {
        return Err(core_llm::Error::Load("invalid NemoChonk FP8 block".into()));
    }
    Ok(())
}

pub(super) fn round_weight(w: &Array, scales: &Array) -> crate::Result<Array> {
    round_blocks(w, BLOCK_SIZE as i32, Some(scales))
}

fn round_blocks(x: &Array, group: i32, scales: Option<&Array>) -> crate::Result<Array> {
    let values = x.as_dtype(Dtype::Float32)?.reshape(&[-1, group])?;
    let scale = match scales {
        Some(s) => s.reshape(&[-1, 1])?,
        None => {
            let raw = values
                .abs()?
                .max_axis(-1, true)?
                .divide(Array::from_f32(448.0))?;
            let unit = Array::from_int(1 << 23);
            let exponent = raw
                .view::<i32>()?
                .add(Array::from_int(0x7f_ffff))?
                .floor_divide(&unit)?;
            ops::minimum(exponent, Array::from_int(254))?
                .multiply(&unit)?
                .view::<f32>()?
        }
    };
    let denominator = ops::r#where(
        scale.eq(Array::from_f32(0.0))?,
        Array::from_f32(1.0),
        &scale,
    )?;
    let normalized = values.divide(&denominator)?;
    let clipped = ops::maximum(
        ops::minimum(normalized, Array::from_f32(448.0))?,
        Array::from_f32(-448.0),
    )?;
    let rounded = clipped.to_fp8()?.from_fp8(Dtype::Float32)?;
    Ok(rounded
        .multiply(&scale)?
        .reshape(x.shape())?
        .as_dtype(x.dtype())?)
}

/// Both the transport and MLX use little-endian, low-nibble-first E2M1.
/// Zero UE8M0 denotes a zero block here. MLX decodes byte 0 as 2^-127,
/// so zero the four packed words belonging to that scale before dispatch.
pub(super) fn packed_words(bytes: &Array, scales: &Array) -> crate::Result<Array> {
    let words = bytes.view::<u32>()?;
    let groups = words.reshape(&[-1, BLOCK_SIZE as i32 / 8])?;
    let live = scales
        .reshape(&[-1, 1])?
        .ne(Array::from_slice(&[0u8], &[]))?;
    Ok(ops::r#where(live, groups, Array::from_slice(&[0u32], &[]))?.reshape(words.shape())?)
}

/// mlx-rs's gather_qmm wrapper selects affine quantization unconditionally.
/// Use the same MLX primitive with its native MXFP4 mode and no affine bias.
/// The missing lhs indices enumerate the leading dimensions of x. For W1
/// these are [tokens,1] and for W2 they are [tokens,active_experts].
pub(super) fn gather_mxfp4(
    x: &Array,
    words: &Array,
    scales: &Array,
    ids: &Array,
) -> core_llm::Result<Array> {
    let stream = Stream::task_local_or_default();
    super::super::decoder::admit_device()?;
    let some = |value| mlx_sys::mlx_optional_int {
        value,
        has_value: true,
    };
    // SAFETY: the borrowed input arrays and stream live through submission.
    // MLX owns the returned graph. Transfer the only output handle on success
    // and release it on error. mlx_array_new() is the null optional handle.
    unsafe {
        let mut out = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_gather_qmm(
            &mut out,
            x.as_ptr(),
            words.as_ptr(),
            scales.as_ptr(),
            mlx_sys::mlx_array_new(),
            mlx_sys::mlx_array_new(),
            ids.as_ptr(),
            true,
            some(BLOCK_SIZE as i32),
            some(4),
            c"mxfp4".as_ptr(),
            false,
            stream.as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(out);
            return Err(core_llm::Error::Load("MLX MXFP4 gather_qmm failed".into()));
        }
        Ok(Array::from_ptr(out))
    }
}
