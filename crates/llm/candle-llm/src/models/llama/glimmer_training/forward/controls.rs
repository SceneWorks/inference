//! Detached CUDA controls on the unadapted first block's actual operands.
//! Neither the normalization nor the projection output is fed to the model.
use super::super::super::{CausalLm, LlamaAttention, Projection, QkvWeights};
use super::{layer_zero, record, write_bf16, ACTIVE};
use candle_core::{DType, Storage, Tensor};
use half::bf16;
use std::{fs::File, io::Write, path::Path};

const ROWS: usize = 159;
const HIDDEN: usize = 6656;

// The stock denominator is the actual differentiable reduction, before
// powf(-0.5). Compare against the serving kernel's vector rsqrtf reduction.
pub(crate) fn rms(x: &Tensor, weight: &Tensor, xf: &Tensor, denom: &Tensor, eps: f64) {
    use candle_quant_kernels::glimmer_rms::{diagnostic_scales, normalize};
    ACTIVE.with_borrow(|slot| {
        let Some(trace) = slot.as_ref().filter(|t| t.layer_zero) else {
            return;
        };
        let (name, width) = match x.dims().last().copied() {
            Some(HIDDEN) => (
                ["norm", "post_attn", "pre_ff", "post_ff"][trace.weighted],
                HIDDEN,
            ),
            Some(128) => [("q_norm", 4096), ("k_norm", 256)][trace.unscaled],
            _ => panic!("unexpected RMS width"),
        };
        assert_eq!(x.elem_count(), ROWS * width);
        let path = |field: &str| trace.root.join(format!("base.rms.{name}.{field}"));
        let weight = weight.detach().to_dtype(DType::F32).unwrap();
        let xf = xf.detach();
        let save = |field: &str, tensor: &Tensor| {
            let values = tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|v| {
                    assert!(v.is_finite());
                    v.to_le_bytes()
                })
                .collect();
            File::create_new(path(field))
                .unwrap()
                .write_all(&bytes)
                .unwrap();
        };
        for (key, scale) in [
            ("stock", denom.detach().powf(-0.5).unwrap()),
            ("vector", diagnostic_scales(&xf, eps).unwrap()),
        ] {
            let weighted = xf
                .broadcast_mul(&scale)
                .unwrap()
                .broadcast_mul(&weight)
                .unwrap();
            save(&format!("{key}.scale"), &scale);
            save(&format!("{key}.weighted"), &weighted);
        }
        let vector = normalize(&x.detach(), &weight, eps).unwrap();
        record(
            &path("vector.bf16"),
            &vector.reshape((ROWS, width)).unwrap(),
            ROWS,
            width,
        );
    });
}

// Same column-major OP_T/N, FP32 accumulation, BF16 store and algorithm
// as the pinned CUDA teacher's dense linear call. Only the API differs
// from Candle's batch-one gemm_strided_batched_ex.
fn single(model: &CausalLm, x: &Tensor, w: &Tensor, width: usize, path: &Path) {
    use candle_core::cuda_backend::cudarc::{
        cublas::{
            result,
            sys::{
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T},
                cudaDataType_t::CUDA_R_16BF,
            },
        },
        driver::{DevicePtr, DevicePtrMut},
    };
    let dev = model.device().as_cuda_device().unwrap();
    let stream = dev.cuda_stream();
    assert!(matches!(width, 4096 | 256));
    assert_eq!(x.dims(), &[1, ROWS, HIDDEN]);
    assert_eq!(w.dims(), &[width, HIDDEN]);
    for op in [x, w] {
        assert_eq!(op.dtype(), DType::BF16);
        let device = op.device().as_cuda_device().unwrap();
        assert!(std::sync::Arc::ptr_eq(&stream, &device.cuda_stream()));
        assert_eq!(
            dev.cublas_handle().handle(),
            device.cublas_handle().handle()
        );
    }
    let (xs, xl) = x.storage_and_layout();
    let (ws, wl) = w.storage_and_layout();
    let (Storage::Cuda(xs), Storage::Cuda(ws)) = (&*xs, &*ws) else {
        panic!("Glimmer projections must be on CUDA")
    };
    let (x0, x1) = xl.contiguous_offsets().unwrap();
    let (w0, w1) = wl.contiguous_offsets().unwrap();
    let x = xs.as_cuda_slice::<bf16>().unwrap().slice(x0..x1);
    let w = ws.as_cuda_slice::<bf16>().unwrap().slice(w0..w1);
    let mut out = stream.alloc_zeros::<bf16>(ROWS * width).unwrap();
    {
        let (a, _a) = w.device_ptr(&stream);
        let (b, _b) = x.device_ptr(&stream);
        let (c, _c) = out.device_ptr_mut(&stream);
        let (one, zero) = (1f32, 0f32);
        let (m, n, k) = (width as i32, ROWS as i32, HIDDEN as i32);
        // SAFETY: checked contiguous m*k and n*k BF16 slices, fresh m*n
        // output, owned strict handle and live pointer guards on its stream.
        unsafe {
            result::gemm_ex(
                *dev.cublas_handle().handle(),
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                m,
                n,
                k,
                std::ptr::from_ref(&one).cast(),
                a as *const _,
                CUDA_R_16BF,
                k,
                b as *const _,
                CUDA_R_16BF,
                k,
                std::ptr::from_ref(&zero).cast(),
                c as *mut _,
                CUDA_R_16BF,
                m,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .unwrap();
    }
    write_bf16(path, &stream.clone_dtoh(&out).unwrap());
}

pub(in super::super) fn projections(model: &CausalLm, a: &LlamaAttention, x: &Tensor) {
    layer_zero(|root| {
        assert!(!candle_core::cuda_backend::gemm_reduced_precision_bf16());
        let QkvWeights::Separate(q, Some(kv)) = &a.qkv else {
            panic!("expected separate Glimmer projections")
        };
        let gate = a.glimmer_gate.as_ref().unwrap();
        let x = x.detach();
        let state = crate::provider::training_workspace(model, |arm| {
            let (k, v) = a.kv_forward(kv, &x).unwrap();
            for (name, p, y, width) in [
                ("q", q, a.proj_forward(q, &x).unwrap(), 4096),
                ("k", kv.key(), k, 256),
                ("v", kv.value().unwrap(), v, 256),
                ("gate", gate, a.proj_forward(gate, &x).unwrap(), 4096),
            ] {
                let Projection::Dense(linear) = p else {
                    panic!("expected resident BF16 projection")
                };
                assert!(!linear.is_native() && linear.bias().is_none());
                let path = |api| root.join(format!("base.gemm.{arm}.{api}.{name}"));
                record(&path("strided"), &y, ROWS, width);
                single(model, &x, linear.weight(), width, &path("single"));
            }
        });
        File::create_new(root.join("base.handle.json"))
            .unwrap()
            .write_all(&serde_json::to_vec(&state).unwrap())
            .unwrap();
    });
}
