//! Whether every case of the strict check fits in a CUDA pool that cannot hold more than its price.
//! This measures and compares bits. It sets nothing in the product.
//!
//! Every run is a process of its own. "Price" is the price of the request and "in use" what the
//! pool had in use right before the request. No run binds a workspace for cuBLAS.
//!
//! - `reference` leaves the bits of resident layers.
//! - `free-*` runs a case once in the ordinary pool, which shows what is in use before it.
//! - `capped-*` runs it three times in a pool that is capped from the start of the process at what
//!   is in use plus the price. The rounds take the cases in turn.
//! - `own-*` runs it once in a new pool for this request alone. CUDA fixes the size of a pool when
//!   it makes the pool, so the product could cap a request only like this. The idle memory of the
//!   ordinary pool, which blocks with weights hold back, then comes on top.
//!
//! The driver may round a cap up, so the caps are rounded down to 32 MiB, the step in which the
//! pool grew in every earlier run.
//!
//! These rules were written before the run.
//!
//! 1. `capped` accepts if all three runs of every case complete, leave the bits of the reference
//!    and hold no more than the price beyond what was in use. Then the excess of the ordinary pool
//!    is optional. One other result refuses, and the test fails.
//! 2. `own` accepts if every case completes with the bits of the reference, and what its pool held
//!    plus the idle memory of the ordinary pool is at most the price. One run cannot accept a cap
//!    for the product, but one failure refuses it. The test does not fail for it.
use super::*;
use candle_core::cuda_backend::cudarc::driver::{sys, CudaContext};
use candle_quant_kernels::cuda_mempool::MemPool;
use std::process::Command;

/// The directory of the weights and results, for the child processes.
const DIRECTORY: &str = "GLIMMER_POOL_DIRECTORY";
const CHILD: &str = "GLIMMER_POOL_CHILD";
/// The size of the pool of a `capped` run.
const CAP: &str = "GLIMMER_POOL_CAP";
const STEP: u64 = 32 << 20;
const ROUNDS: usize = 3;

/// Make a pool of at most `bytes`, rounded down to a whole step, the current one of the device. It
/// lives as long as the process.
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
        properties.maxSize = (bytes / STEP * STEP) as usize;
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

/// Run `case` twice and measure the second run. Its result has what the first rule needs.
fn measured(kind: &str, case: Case, directory: &Path) -> serde_json::Value {
    if let Ok(cap) = std::env::var(CAP) {
        cap_pool(cap.parse().unwrap());
    }
    let device = crate::device::new_cuda_for_test().unwrap();
    let path = directory.join("model.safetensors");
    let mut model = streamed_from(&path, &full_width_config(), &device);
    let full = FullWidth::new(&device);
    prepare(&mut model, case, false);
    let (price, planned) = full.price(&model, case);
    let mut kept = full.kept(&model, case);
    full.run(&model, case, &mut kept);
    let mut idle = 0;
    if kind == "own" {
        let context = case.drafted.then(|| full.context().resident_bytes());
        crate::device::release_idle_memory(&device);
        let pool = MemPool::device_current(0).unwrap();
        idle = pool.reserved().unwrap() - pool.used().unwrap();
        // The context is in use before the request in every run.
        cap_pool(price + context.unwrap_or(0));
    }
    let seen = model.stream_observation().unwrap();
    let before = seen.passes();
    let measured = full.measure(&model, case, &mut kept);
    assert_eq!(seen.passes() - before, planned);
    let bits = full.left(measured.ran).concat();
    let reference = std::fs::read(directory.join(format!("{}.bits", case.name()))).unwrap();
    serde_json::json!({"price_bytes": price, "used_before_bytes": measured.used,
        "reserved_before_bytes": measured.reserved,
        "pool_peak_bytes": measured.reserved_peak - measured.used,
        "live_peak_bytes": measured.live_peak, "idle_elsewhere_bytes": idle,
        "ms": measured.ms, "same_bits": bits == reference})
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
    let (kind, name) = id.split_once('-').unwrap();
    let name = name.split_once('.').map_or(name, |(name, _)| name);
    let mut cases = full_width_cases().into_iter().map(|(case, _)| case);
    let case = cases.find(|case| case.name() == name).unwrap();
    let ran = std::panic::catch_unwind(|| measured(kind, case, directory));
    let mut result = ran.unwrap_or_else(|panic| {
        let text = panic.downcast_ref::<String>().cloned();
        serde_json::json!({"error": text.unwrap_or_default()})
    });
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
    let run = |id: &str, cap: Option<u64>| -> serde_json::Value {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", &test, "--nocapture", "--include-ignored"])
            .env(CHILD, id)
            .env(DIRECTORY, dir.path())
            .env_remove(candle_core::cuda_backend::proof_pool::ENV)
            .envs(cap.map(|cap| (CAP, cap.to_string())));
        if cfg!(feature = "model-inference-proof") {
            child.env("MODEL_INFERENCE_CASE_FQN", format!("{test}#child={id}"));
        }
        child.status().unwrap();
        let result = std::fs::read(dir.path().join(format!("{id}.json")));
        result.map_or(serde_json::Value::Null, |r| {
            serde_json::from_slice(&r).unwrap()
        })
    };
    let fits = |result: &serde_json::Value| {
        let bytes = |field: &str| result[field].as_u64();
        let held = bytes("pool_peak_bytes").zip(bytes("idle_elsewhere_bytes"));
        let within = held.is_some_and(|(peak, idle)| peak + idle <= bytes("price_bytes").unwrap());
        within && result["same_bits"] == true
    };
    run("reference", None);
    let cases = full_width_cases().map(|(case, _)| case.name());
    let caps = cases.each_ref().map(|name| {
        let free = run(&format!("free-{name}"), None);
        let bytes = |field: &str| free[field].as_u64();
        let (used, price) = bytes("used_before_bytes").zip(bytes("price_bytes"))?;
        Some(used + price)
    });
    let mut refused = Vec::new();
    for round in 1..=ROUNDS {
        for (name, cap) in cases.iter().zip(caps) {
            let id = format!("capped-{name}.{round}");
            if cap.is_none() || !fits(&run(&id, cap)) {
                refused.push(id);
            }
        }
    }
    let own = cases.iter().map(|name| format!("own-{name}"));
    let own: Vec<_> = own.filter(|id| !fits(&run(id, None))).collect();
    for (rule, refused) in [("capped", &refused), ("own", &own)] {
        println!(
            "\nGLIMMER_POOL_VERDICT {}",
            serde_json::json!({"rule": rule, "accepted": refused.is_empty(), "refused": refused})
        );
    }
    assert!(refused.is_empty(), "refused at the cap: {refused:?}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_PARENT_COMPLETED provider::glimmer::tests::streamed::pool::glimmer_streamed_prefill_fits_a_capped_pool_on_cuda");
}
