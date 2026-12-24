//! Nonqualifying, single-threaded A/B/A experiment on the freshly loaded
//! provider's own CUDA stream. Never accepts an external or pooled handle.
use super::{Case, CausalLm};
use crate::models::llama::glimmer_components as components;
use std::cell::RefCell;
use std::path::{Path, PathBuf};

thread_local! {
    static ARM: RefCell<Option<(PathBuf, &'static str)>> = const { RefCell::new(None) };
}

pub(super) fn record(case: &Case, logits: &[f32], taps: [usize; 5], rows: &[Vec<f32>; 5]) -> bool {
    let Some((folder, arm)) = ARM.take() else {
        return false;
    };
    let save = |name: &str, width: usize, values: &[f32]| {
        use std::io::Write;
        assert_eq!(values.len(), (1 + case.forced_ids.len()) * width);
        assert!(values.iter().all(|v| v.is_finite()));
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let file = folder.join(format!("{arm}.{}.{name}.f32le", case.name));
        std::fs::File::create_new(file)
            .unwrap()
            .write_all(&data)
            .unwrap();
    };
    save("logits", 202048, logits);
    for (index, tap) in taps.into_iter().zip(rows) {
        save(&format!("tap{index}"), 6656, tap);
    }
    // For the stock window also retain the original full component trace.
    !components::active()
}

pub(super) fn run(root: &Path, case: &Case, model: &CausalLm, forward: impl Fn()) {
    let shape = match case.name.as_str() {
        "short" => (156, 5),
        "window" => (2361, 6),
        "tool" => (724, 5),
        _ => panic!("unexpected workspace case"),
    };
    assert_eq!((case.input_ids.len(), case.forced_ids.len()), shape);
    assert!(case.media.is_empty());
    let run = |arm: &'static str| {
        assert!(ARM.replace(Some((root.to_owned(), arm))).is_none());
        if case.name == "window" && arm == "stock" {
            components::run_w8a16(root, &forward);
        } else {
            forward();
        }
        assert!(ARM.take().is_none());
        if case.name == "window" {
            components::replay_window_projections(model, root, arm);
        }
    };
    let state = experiment(model, run);
    std::fs::write(
        root.join(format!("{}.handle.json", case.name)),
        serde_json::to_vec(&state).unwrap(),
    )
    .unwrap();
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn experiment(_: &CausalLm, _: impl Fn(&'static str)) -> serde_json::Value {
    panic!("CUDA required")
}

#[cfg(feature = "cuda")]
pub(crate) fn experiment(model: &CausalLm, run: impl Fn(&'static str)) -> serde_json::Value {
    use candle_core::cuda_backend::{
        cudarc::{
            cublas::sys,
            driver::{CudaSlice, CudaStream, DevicePtr},
        },
        proof_pool,
    };
    const BYTES: usize = 32 << 20;

    // Only the ignored proof test creates and uses this model. All clones
    // share the freshly constructed handle and no other work runs on it.
    let dev = model.device().as_cuda_device().unwrap();
    assert_eq!(
        dev.matmul_workspace_bytes(),
        0,
        "historical A/B/A requires the original unbound matmul handle"
    );
    let stream = dev.cuda_stream();
    stream.context().bind_to_thread().unwrap();
    assert!(proof_pool::snapshot(stream.context().ordinal())
        .unwrap()
        .is_none());
    let blas = dev.cublas_handle();
    let handle = *blas.handle();
    let check = || {
        crate::device::require_glimmer_math(model.device()).unwrap();
        assert_eq!(*dev.cublas_handle().handle(), handle);
        let mut actual = std::ptr::null_mut();
        let mut version = 0;
        // SAFETY: live provider, bound context and valid out-parameters.
        unsafe {
            sys::cublasGetStream_v2(handle, &mut actual)
                .result()
                .unwrap();
            sys::cublasGetVersion_v2(handle, &mut version)
                .result()
                .unwrap();
        }
        assert!((120000..130000).contains(&version) && !actual.is_null());
        assert_eq!(actual, stream.cu_stream().cast());
        version
    };
    // Even during unwinding, storage cannot be freed if queued operations
    // might use it or if the handle could still point to it.
    struct Workspace<'a> {
        handle: sys::cublasHandle_t,
        stream: &'a CudaStream,
        allocation: Option<CudaSlice<u8>>,
    }
    impl Workspace<'_> {
        fn restore(&mut self) -> bool {
            let Some(buf) = self.allocation.take() else {
                return true;
            };
            let buf = std::mem::ManuallyDrop::new(buf);
            // SAFETY: this is the same live handle and its original stream.
            // SetStream always resets cuBLAS to its library-managed pool.
            if self.stream.synchronize().is_err()
                || unsafe {
                    sys::cublasSetStream_v2(self.handle, self.stream.cu_stream().cast()).result()
                }
                .is_err()
            {
                return false;
            }
            drop(std::mem::ManuallyDrop::into_inner(buf));
            true
        }
    }
    impl Drop for Workspace<'_> {
        fn drop(&mut self) {
            let _ = self.restore();
        }
    }
    let allowed = |key: &str, expected: &'static str| {
        std::env::var_os(key).map(|value| {
            assert!(value == expected);
            expected
        })
    };
    let config = allowed("CUBLAS_WORKSPACE_CONFIG", ":4096:8");
    let tf32 = allowed("NVIDIA_TF32_OVERRIDE", "0");
    let version = check();
    run("stock");
    stream.synchronize().unwrap();
    assert_eq!(check(), version);
    let mut workspace = Workspace {
        handle,
        stream: &stream,
        allocation: Some(stream.alloc_zeros::<u8>(BYTES).unwrap()),
    };
    {
        let (ptr, _sync) = workspace.allocation.as_ref().unwrap().device_ptr(&stream);
        assert_ne!(ptr, 0);
        assert_eq!(ptr % 256, 0);
        // SAFETY: live 256-byte aligned device storage on the handle's
        // exact stream, retained through the final GEMM and reset.
        unsafe {
            sys::cublasSetWorkspace_v2(handle, ptr as *mut _, BYTES)
                .result()
                .unwrap();
        }
    }
    assert_eq!(check(), version);
    run("workspace");
    assert_eq!(check(), version);
    assert!(workspace.restore());
    assert_eq!(check(), version);
    run("restored");
    stream.synchronize().unwrap();
    assert_eq!(check(), version);
    serde_json::json!({"version":version,"math":16,"stream":"own","proof_pool":false,
        "config":config,"tf32_override":tf32,"workspace_bytes":BYTES,"restored":true})
}
