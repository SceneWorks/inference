//! Whether the CUDA pool gives up the memory that it holds beyond the live peak of a request once
//! it cannot grow. This measures and compares bits. It sets nothing in the product.
//!
//! Every run is a process of its own. It runs its case once, trims the pool, takes [`BALLAST`]
//! from it, and measures a second run of the case. `free-<case>` does so in the ordinary pool.
//! `capped-<case>.<steps>.<round>` does so in a pool that cannot hold more than `<steps>` steps of
//! 32 MiB beside the ballast, with what was in use before the request included. The ballast leaves
//! the first run its room, and the pool is in the state of the free run when the request begins.
//!
//! [`CAPS`] are in the steps of run 51821555763, which ran every case four times. They are one
//! and two steps below the lowest peak of the pool there, and one step above the live peak in
//! whole steps. A cap below the live peak cannot work and is left out. For the prompts of 156 and
//! 256 tokens with a draft this leaves none: their pool held the live peak in whole steps already.
//!
//! These rules were written before the run.
//!
//! 1. A cap works if both of its runs complete at the first attempt, leave the bits of resident
//!    layers, and never hold more than the cap.
//! 2. The excess of the pool is optional if a cap works for every case that has one below the peak
//!    of its free runs, at least two steps below its price, and at least one step above its live
//!    peak in whole steps. Then the idle memory of the pool is usable, as admission counts it.
//!    Otherwise the test fails, and its output has every cap that does not work.
//! 3. The prompts of 156 and 256 tokens have no such cap, except the adapted one of 256. Their
//!    caps are the live peak in whole steps, are reported and decide nothing.
//!
//! A run that fails waits for the device, trims the pool and tries once more. A second attempt
//! that completes shows that a retry helps. It does not make the cap work.
use super::*;
use candle_core::cuda_backend::cudarc::driver::{sys, CudaContext};
use candle_quant_kernels::cuda_mempool::MemPool;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::process::Command;

/// The directory of the weights and results, for the child processes.
const DIRECTORY: &str = "GLIMMER_POOL_DIRECTORY";
const CHILD: &str = "GLIMMER_POOL_CHILD";
/// The step in which the pool grew in every earlier run.
const STEP: u64 = 32 << 20;
const BALLAST: u64 = 1 << 30;
const ROUNDS: usize = 2;
/// The caps of each case, and whether they decide.
const CAPS: [(&str, &[u64], bool); 13] = [
    ("156", &[35], false),
    ("256", &[36], false),
    ("7387", &[54, 53, 51], true),
    ("7387-draft", &[54, 53, 52], true),
    ("17161-draft-captures", &[59, 58, 54], true),
    ("17161-draft-restored", &[58, 57, 55], true),
    ("156-adapted", &[36], false),
    ("256-adapted", &[38, 37], true),
    ("7387-adapted", &[53, 52, 51], true),
    ("7387-draft-adapted", &[56, 55, 52], true),
    ("17161-draft-adapted", &[57, 56, 54], true),
    ("7387-draft-adapted-packed", &[49, 48, 47], true),
    ("17161-draft-captures-adapted-packed", &[52, 51, 48], true),
];

/// Make a pool of at most `bytes` the current one of the device. It lives as long as the process.
fn cap_pool(bytes: u64) {
    let context = CudaContext::new(0).unwrap();
    context.bind_to_thread().unwrap();
    // SAFETY: the context is bound, the properties are zeroed as the driver asks, and the pool is
    // never destroyed.
    unsafe {
        let mut properties: sys::CUmemPoolProps = std::mem::zeroed();
        properties.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.handleTypes = sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE;
        properties.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        properties.location.id = context.cu_device();
        properties.maxSize = bytes as usize;
        let mut pool = std::ptr::null_mut();
        sys::cuMemPoolCreate(&mut pool, &properties)
            .result()
            .unwrap();
        sys::cuDeviceSetMemPool(context.cu_device(), pool)
            .result()
            .unwrap();
    }
    std::mem::forget(context);
}

/// Run `f`. If it panics, this is the message.
fn attempt<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f))
        .map_err(|panic| panic.downcast_ref::<String>().cloned().unwrap_or_default())
}

/// Run `case` twice and measure the second run, in a pool of at most `cap` steps.
fn measured(case: Case, cap: Option<u64>, directory: &Path) -> serde_json::Value {
    if let Some(cap) = cap {
        cap_pool(cap * STEP + BALLAST);
    }
    let device = crate::device::new_cuda_for_test().unwrap();
    let path = directory.join("model.safetensors");
    let mut model = streamed_from(&path, &full_width_config(), &device);
    let full = FullWidth::new(&device);
    prepare(&mut model, case, false);
    let (price, planned) = full.price(&model, case);
    let mut kept = full.kept(&model, case);
    full.run(&model, case, &mut kept);
    crate::device::release_idle_memory(&device);
    let pool = MemPool::device_current(0).unwrap();
    let held = pool.reserved().unwrap();
    let _ballast = Tensor::zeros(BALLAST as usize, DType::U8, &device).unwrap();
    // This is the size of the ballast if it has steps of its own and took no idle memory.
    let ballast = pool.reserved().unwrap() - held;
    let seen = model.stream_observation().unwrap();
    let mut failed = Vec::new();
    let measured = loop {
        let before = seen.passes();
        match attempt(|| full.measure(&model, case, &mut kept)) {
            Ok(measured) => {
                assert_eq!(seen.passes() - before, planned);
                break measured;
            }
            Err(error) => {
                let peak = pool.reserved_high().unwrap() - ballast;
                device.synchronize().unwrap();
                assert!(pool.trim());
                failed.push(
                    serde_json::json!({"error": error, "passes": seen.passes() - before,
                    "pool_peak_steps": peak as f64 / STEP as f64,
                    "reserved_after_trim_bytes": pool.reserved().unwrap() - ballast,
                    "used_after_trim_bytes": pool.used().unwrap() - BALLAST}),
                );
                if failed.len() == 2 {
                    return serde_json::json!({"price_bytes": price, "failed": failed});
                }
            }
        }
    };
    let bits = full.left(measured.ran).concat();
    let reference = std::fs::read(directory.join(format!("{}.bits", case.name()))).unwrap();
    serde_json::json!({"price_bytes": price, "used_before_bytes": measured.used - BALLAST,
        "reserved_before_bytes": measured.reserved - ballast,
        "pool_peak_steps": (measured.reserved_peak - ballast) as f64 / STEP as f64,
        "live_peak_bytes": measured.live_peak, "ballast_reserved_bytes": ballast, "ms": measured.ms,
        "same_bits": bits == reference, "failed": failed})
}

/// One process of the experiment. A run that fails, as at its cap, is a result too.
fn child(id: &str, directory: &Path) {
    if id == "reference" {
        let device = crate::device::new_cuda_for_test().unwrap();
        let full = FullWidth::new(&device);
        let (cfg, tensors) = full_width_weights();
        for_each_case(&mut resident(cfg, &tensors, &device), |model, case, _| {
            let mut kept = full.kept(model, case);
            let left = full.left(full.run(model, case, &mut kept));
            let name = format!("{}.bits", case.name());
            std::fs::write(directory.join(name), left.concat()).unwrap();
        });
        return;
    }
    let (_, run) = id.split_once('-').unwrap();
    let mut parts = run.split('.');
    let name = parts.next().unwrap();
    let cap = parts.next().map(|cap| cap.parse().unwrap());
    let mut cases = full_width_cases().into_iter().map(|(case, _)| case);
    let case = cases.find(|case| case.name() == name).unwrap();
    let ran = attempt(|| measured(case, cap, directory));
    let mut result = ran.unwrap_or_else(|error| serde_json::json!({"error": error}));
    result["run"] = id.into();
    std::fs::write(directory.join(format!("{id}.json")), result.to_string()).unwrap();
    println!("\nGLIMMER_POOL_RUN {result}");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_prefill_fits_a_capped_pool_on_cuda() {
    if let Ok(id) = std::env::var(CHILD) {
        child(&id, Path::new(&std::env::var_os(DIRECTORY).unwrap()));
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::pool::glimmer_streamed_prefill_fits_a_capped_pool_on_cuda#child={id}");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let (_, tensors) = full_width_weights();
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    drop(tensors);
    let test = std::thread::current().name().unwrap().to_owned();
    // The result of a run, which is empty if its process ended without one.
    let run = |id: &str| -> serde_json::Value {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", &test, "--nocapture", "--include-ignored"])
            .env(CHILD, id)
            .env(DIRECTORY, dir.path())
            .env_remove(candle_core::cuda_backend::proof_pool::ENV);
        if cfg!(feature = "model-inference-proof") {
            child.env("MODEL_INFERENCE_CASE_FQN", format!("{test}#child={id}"));
        }
        child.status().unwrap();
        let result = std::fs::read(dir.path().join(format!("{id}.json")));
        result.map_or(serde_json::Value::Null, |r| {
            serde_json::from_slice(&r).unwrap()
        })
    };
    let works = |result: &serde_json::Value, cap: u64| {
        let within = result["pool_peak_steps"].as_f64();
        within.is_some_and(|peak| peak <= cap as f64)
            && result["same_bits"] == true
            && result["failed"].as_array().is_some_and(Vec::is_empty)
    };
    run("reference");
    for (case, _) in full_width_cases() {
        run(&format!("free-{}", case.name()));
    }
    let mut failed = std::collections::BTreeSet::new();
    for round in 1..=ROUNDS {
        for (name, caps, _) in CAPS {
            for &cap in caps {
                if !works(&run(&format!("capped-{name}.{cap}.{round}")), cap) {
                    failed.insert((name, cap));
                }
            }
        }
    }
    let refused = CAPS.iter().filter(|(name, caps, decides)| {
        *decides && caps.iter().all(|&cap| failed.contains(&(*name, cap)))
    });
    let refused: Vec<_> = refused.map(|(name, ..)| *name).collect();
    println!(
        "\nGLIMMER_POOL_VERDICT {}",
        serde_json::json!({"optional": refused.is_empty(), "refused": refused,
            "caps_that_do_not_work": failed})
    );
    assert!(refused.is_empty(), "no cap works for {refused:?}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_PARENT_COMPLETED provider::glimmer::tests::streamed::pool::glimmer_streamed_prefill_fits_a_capped_pool_on_cuda");
}
