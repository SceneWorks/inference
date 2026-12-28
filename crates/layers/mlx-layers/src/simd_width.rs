//! The SIMD width that Glimmer's kernels assume (SW-7683).
//!
//! `block_gemv`, `glimmer_attention` and `prompt_attention` give each of 32 lanes its own values. A device
//! with another width would give wrong results without an error, so a load asks for the width first.

use mlx_rs::{fast::MetalKernel, Array, Dtype, Stream};

use crate::{Error, KernelLaunch, Result};

const LANES: u32 = 32;

/// Refuse a GPU whose SIMD groups do not have 32 lanes. The CPU runs none of these kernels. MLX does not
/// give the width of a kernel's own pipeline, so this is the width of a small kernel on the same device.
pub fn check_simd_width() -> Result<()> {
    let stream = Stream::task_local_or_default();
    if !crate::prism::stream_is_gpu(&stream) {
        return Ok(());
    }
    let name = "sceneworks_simd_width";
    let zero = Array::from_slice(&[0u32], &[1]);
    let width = MetalKernel::with_options(
        name,
        &["zero"],
        &["out"],
        "out[thread_position_in_grid.x] = zero[0] + threads_per_simdgroup;",
        "",
        false,
        false,
    )?
    .apply()
    .inputs([&zero])
    .output_shape(vec![LANES as i32], Dtype::Uint32)
    .launch(name, &[&zero], [LANES as i32, 1, 1], [LANES as i32, 1, 1])?
    .run_device(stream)?
    .pop()
    .ok_or_else(|| Error::Msg(format!("{name}: no output")))?;
    width.eval()?;
    expect_lanes(width.as_slice::<u32>())
}

fn expect_lanes(widths: &[u32]) -> Result<()> {
    match widths.iter().find(|&&width| width != LANES) {
        None if !widths.is_empty() => Ok(()),
        other => Err(Error::Unsupported(format!(
            "Muse Glimmer needs a GPU with {LANES} lanes in a SIMD group; this one has {}",
            other.copied().unwrap_or(0)
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_32_lanes_are_accepted() {
        assert!(expect_lanes(&[32; 32]).is_ok());
        for widths in [&[16u32; 32][..], &[64; 32], &[32, 32, 16], &[]] {
            assert!(expect_lanes(widths).is_err(), "{widths:?}");
        }
    }
}
