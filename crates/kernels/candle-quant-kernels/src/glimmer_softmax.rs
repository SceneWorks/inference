//! Glimmer FP32 attention probabilities. Keep the fixed Candle warp sum,
//! then divide each exponential by that sum (ATen v2.11.0 CUDA
//! PersistentSoftmax.cuh:194 and SoftMax.cu:65). Multiplying by the
//! rounded reciprocal changes the probabilities even on the same scores.

#[cfg(any(feature = "cuda", test))]
use candle_core::DType;
use candle_core::{Result, Tensor};

pub const SOURCE: crate::KernelSource = crate::KernelSource {
    name: "candle_quant_kernels_glimmer_softmax",
    #[cfg(not(feature = "model-inference-proof"))]
    src: include_str!("glimmer_softmax.cu"),
    #[cfg(feature = "model-inference-proof")]
    src: concat!(
        include_str!("glimmer_softmax.cu"),
        r#"
extern "C" __global__ void glimmer_softmax_operands(
    const float *x, float *dst, unsigned rows, unsigned k
) {
    glimmer_row<true>(x, dst, rows, k);
}
"#
    ),
    cc_floor: (8, 0),
};

#[cfg(any(test, feature = "cuda"))]
fn geometry(dims: &[usize], dtype: DType, record: bool) -> Result<(u32, u32, usize)> {
    let Some((&width, dims)) = dims.split_last() else {
        candle_core::bail!("expected Glimmer attention scores")
    };
    let rows = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    // Both input and output offsets fit even on the last lane. The bound
    // leaves room for the final stride of 32 in each CUDA column loop.
    let Some((rows, count)) = rows.and_then(|rows| {
        let count = rows.checked_mul(width.checked_add(usize::from(record))?)?;
        (rows > 0 && width > 0 && count <= i32::MAX as usize).then_some((rows, count))
    }) else {
        candle_core::bail!("invalid Glimmer attention tile")
    };
    if dtype != DType::F32 {
        candle_core::bail!("expected FP32 Glimmer attention scores")
    }
    Ok((rows as u32, width as u32, count))
}

/// The explicit training adjoint also uses this on detached score tiles.
pub fn probabilities(scores: &Tensor) -> Result<Tensor> {
    run(scores, false)
}

/// Sample only the already selected head in the dedicated manual proof.
#[cfg(feature = "model-inference-proof")]
pub fn diagnostic_operands(scores: &Tensor) -> Result<Tensor> {
    run(scores, true)
}

#[cfg(not(feature = "cuda"))]
fn run(_: &Tensor, _: bool) -> Result<Tensor> {
    candle_core::bail!("Glimmer FP32 softmax requires CUDA")
}

/// Resolve the production function at admission, before opening any shards.
#[cfg(feature = "cuda")]
pub fn require(dev: &candle_core::CudaDevice) -> Result<()> {
    function(dev, false).map(|_| ())
}

#[cfg(feature = "cuda")]
fn function(
    dev: &candle_core::CudaDevice,
    record: bool,
) -> Result<candle_core::cuda_backend::cudarc::driver::CudaFunction> {
    use candle_core::cuda_backend::cudarc::driver::CudaFunction;
    use std::{
        collections::HashMap,
        sync::{Mutex, OnceLock},
    };

    // As in Glimmer RMS, avoid a CUDA symbol lookup on every decoder layer.
    type Table = Mutex<HashMap<(usize, bool), CudaFunction>>;
    static FUNCTIONS: OnceLock<Table> = OnceLock::new();
    let table = FUNCTIONS.get_or_init(Default::default);
    let key = (dev.cuda_stream().context().ordinal(), record);
    if let Some(found) = crate::lock_recover(table).get(&key) {
        return Ok(found.clone());
    }
    let name = if record {
        "glimmer_softmax_operands"
    } else {
        "glimmer_softmax"
    };
    let f = SOURCE
        .compiled(dev)
        .map_err(candle_core::Error::wrap)?
        .function(name)
        .map_err(candle_core::Error::wrap)?;
    Ok(crate::lock_recover(table).entry(key).or_insert(f).clone())
}

#[cfg(feature = "cuda")]
fn run(scores: &Tensor, record: bool) -> Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::{op::BackpropOp, CudaStorage, Device, Storage};

    let Device::Cuda(dev) = scores.device() else {
        candle_core::bail!("expected CUDA Glimmer attention scores")
    };
    if !scores.is_contiguous() || scores.track_op() {
        candle_core::bail!("Glimmer softmax requires a contiguous untracked score tile")
    }
    let (rows, k, count) = geometry(scores.dims(), scores.dtype(), record)?;
    let function = function(dev, record)?;
    let (xs, layout) = scores.storage_and_layout();
    let Storage::Cuda(xs) = &*xs else {
        candle_core::bail!("expected CUDA Glimmer score storage")
    };
    let values = xs.as_cuda_slice::<f32>()?.slice(layout.start_offset()..);
    // One warp initializes a complete output row. The proof-only entry
    // writes one extra scalar (the sum) at the end of each row.
    let mut out = unsafe { dev.alloc::<f32>(count) }?;
    unsafe {
        dev.cuda_stream()
            .launch_builder(&function)
            .arg(&values)
            .arg(&mut out)
            .arg(&rows)
            .arg(&k)
            .launch(LaunchConfig {
                grid_dim: (rows.div_ceil(4), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
    }
    .map_err(candle_core::Error::wrap)?;
    let mut dims = scores.dims().to_vec();
    if record {
        *dims.last_mut().unwrap() += 1;
    }
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        dims,
        BackpropOp::none(),
        false,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_softmax_uses_exact_output_extent() {
        for k in [1, 7, 31, 32, 33, 2048, 2049, 2303, 1 << 20] {
            assert_eq!(
                geometry(&[1, 2, 16, k], DType::F32, false).unwrap(),
                (32, k as u32, 32 * k)
            );
            assert_eq!(
                geometry(&[3, k], DType::F32, true).unwrap(),
                (3, k as u32, 3 * (k + 1))
            );
        }
        for dims in [
            &[][..],
            &[0, 1],
            &[1, 0],
            &[usize::MAX, 2],
            &[2, usize::MAX],
            &[1 << 16, 1 << 15],
        ] {
            assert!(geometry(dims, DType::F32, false).is_err());
        }
        assert!(geometry(&[i32::MAX as usize], DType::F32, true).is_err());
        assert!(geometry(&[1, 32], DType::BF16, false).is_err());
    }

    #[test]
    fn glimmer_softmax_divides_by_the_warp_sum() {
        let numerator = 0.1875f32;
        let sum = 1.0 + numerator + 0.4375;
        assert_ne!(numerator / sum, numerator * sum.recip());
        assert!(crate::NVRTC_SOURCES.contains(&SOURCE));
        assert!(SOURCE.src.contains("__fadd_rn(sum, __shfl_xor_sync"));
        assert!(SOURCE.src.contains("__fdiv_rn(dst[j], sum)"));
        assert_eq!(
            SOURCE.src.contains("void glimmer_softmax_operands("),
            cfg!(feature = "model-inference-proof")
        );
    }
}
