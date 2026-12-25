//! Whether simple changes keep the CUDA pool of a streamed prefill inside the price of the request,
//! and whether the bits depend on the pool. This measures and compares bits. The strict check of
//! the reserve against the price stays in
//! [`super::glimmer_streamed_prefill_matches_resident_layers_on_cuda`].
//!
//! Every run is a process of its own. "Reserve" is the peak that the pool held, counted from what
//! was in use before the request. "Reference" are the bits of resident layers. A pass keeps the
//! rows that a draft reads and its other rows either in shared buffers or in tensors of their own
//! ("apart").
//!
//! These rules were written before the run.
//!
//! 1. Bits, 156 tokens. `bits-normal` uses the ordinary pool, `bits-workspace` that pool and a
//!    workspace of 32 MiB for cuBLAS, `bits-capped` a pool capped at the price without a workspace,
//!    and `bits-capped-workspace` the proof pool, which has both.
//!    - If `bits-normal` differs from the reference, the reference cannot be repeated.
//!    - If `bits-workspace` and `bits-capped-workspace` agree with each other and differ from the
//!      reference, the workspace alone changes the bits. If they disagree, it is not the whole
//!      cause.
//!    - If `bits-capped` differs from the reference, the result depends on the pool. That is a
//!      defect of the product, and the experiment stops there.
//! 2. Leftover, 156 tokens. `used` first runs the K/V formats, as the strict test does, then hands
//!    idle memory back as the product does before it loads a model, and then loads the decoder.
//!    This works if the reserve is at or below the price.
//! 3. Buffers, a drafted prompt of two passes. `buffers-*` run it three times with shared buffers
//!    and three times apart. Keep the shared buffers only if every run with them has a lower
//!    reserve than every run apart. Otherwise remove them.
//! 4. Price. `prices` starts as `used` does and runs every case of the strict check with the
//!    setting that rule 3 keeps. If every reserve is at or below its price, the simple changes are
//!    enough. No remainder is small enough to ignore.
use super::*;
use candle_core::cuda_backend::cudarc::driver::{sys, CudaContext};
use candle_core::cuda_backend::{proof_pool, trim_retry};
use std::process::Command;

/// The directory of the weights and results, for the child processes.
const DIRECTORY: &str = "GLIMMER_POOL_DIRECTORY";
const CHILD: &str = "GLIMMER_POOL_CHILD";
/// Whether a run keeps its rows apart.
const APART: &str = "GLIMMER_POOL_APART";
/// The size of the capped pool of `bits-capped`.
const CAP: &str = "GLIMMER_POOL_CAP";

const WORKSPACE: usize = 32 << 20;
const SHORT: Case = Case::new(156, false);

fn drafted() -> Case {
    Case::new(beyond_one_pass(), true)
}

/// The result of one run, printed and stored as soon as it is known.
fn report(directory: &Path, id: &str, result: serde_json::Value) {
    let mut line = serde_json::json!({"run": id});
    let fields = line.as_object_mut().unwrap();
    fields.extend(result.as_object().unwrap().clone());
    std::fs::write(directory.join(format!("{id}.json")), line.to_string()).unwrap();
    println!("\nGLIMMER_POOL_RUN {line}");
}

/// Measure `case` after a first run of it, store its bits and compare them with the reference.
fn measured(full: &FullWidth, model: &CausalLm, directory: &Path, id: &str, case: Case) -> bool {
    let (price, planned) = full.price(model, case);
    let seen = model.stream_observation().unwrap();
    let retries =
        || trim_retry::recovered() + proof_pool::successful_recoveries(0).unwrap().unwrap_or(0);
    let mut recovered = retries();
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        full.run(model, case);
        recovered = retries();
        let before = seen.passes();
        let measured = full.measure(model, case);
        assert_eq!(seen.passes() - before, planned);
        measured
    }));
    let mut result = serde_json::json!({"case": case.name(), "price_bytes": price,
        "passes": planned, "rows_apart": crate::models::llama::ROWS_APART.get(),
        "retries_that_fit": retries() - recovered, "completed": ran.is_ok()});
    let fields = result.as_object_mut().unwrap();
    let mut same = false;
    match ran {
        Ok(ran) => {
            let bits = full.left(ran.ran).concat();
            let reference = directory.join(format!("{}.bits", case.name()));
            same = bits == std::fs::read(reference).unwrap();
            std::fs::write(directory.join(format!("{id}.out")), bits).unwrap();
            let reserve = ran.reserved_peak - ran.used;
            let counted = serde_json::json!({"used_before_bytes": ran.used,
                "reserved_after_trim_bytes": ran.reserved,
                "pool_peak_bytes": reserve, "live_peak_bytes": ran.live_peak,
                "over_price_bytes": reserve.saturating_sub(price),
                "ms": ran.ms, "same_bits": same});
            fields.extend(counted.as_object().unwrap().clone());
        }
        Err(panic) => {
            let text = panic.downcast_ref::<String>().cloned();
            fields.insert("error".into(), text.into());
        }
    }
    report(directory, id, result);
    same
}

/// Make a pool of at most `bytes` the current one of the device, before anything uses it. Unlike
/// the proof pool this brings no workspace for cuBLAS. It lives as long as the process.
fn cap_pool(bytes: usize) {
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
        properties.maxSize = bytes;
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

/// What the product does before it loads a model, and how long that takes.
fn release_before_load(directory: &Path, id: &str, device: &Device) {
    use candle_quant_kernels::cuda_mempool::MemPool;
    let pool = MemPool::device_current(0).unwrap();
    let before = [pool.used().unwrap(), pool.reserved().unwrap()];
    let started = std::time::Instant::now();
    crate::device::release_idle_memory(device);
    let us = started.elapsed().as_micros() as u64;
    let result = serde_json::json!({"microseconds": us, "used_before_bytes": before[0],
        "reserved_before_bytes": before[1], "used_after_bytes": pool.used().unwrap(),
        "reserved_after_bytes": pool.reserved().unwrap()});
    report(directory, &format!("{id}-release"), result);
}

/// One process of the experiment.
fn child(id: &str, directory: &Path) {
    if let Ok(cap) = std::env::var(CAP) {
        cap_pool(cap.parse().unwrap());
    }
    let mut device = crate::device::new_cuda_for_test().unwrap();
    if id == "bits-workspace" {
        let Device::Cuda(cuda) = &mut device else {
            panic!("expected CUDA")
        };
        cuda.install_matmul_workspace(WORKSPACE, |_| Ok(()))
            .unwrap();
    }
    crate::models::llama::ROWS_APART.set(std::env::var_os(APART).is_some());
    let path = directory.join("model.safetensors");
    let cfg = full_width_config();
    if id == "reference" {
        let full = FullWidth::new(&device);
        let weights = Weights::from_file(&path, &device).unwrap();
        let mut model = CausalLm::from_weights_dtype(&weights, "", cfg, None, DType::BF16).unwrap();
        for_each_case(&mut model, |model, case, _| {
            let left = full.left(full.run(model, case));
            let name = format!("{}.bits", case.name());
            std::fs::write(directory.join(name), left.concat()).unwrap();
        });
        return;
    }
    if id == "used" || id == "prices" {
        every_kv_format_matches(&device);
        release_before_load(directory, id, &device);
    }
    let trunk =
        Weights::from_shards_without(vec![path.clone()], &device, &|key| key.contains(".layers."));
    let mut model = streamed_from(&path, &cfg, &trunk.unwrap());
    let full = FullWidth::new(&device);
    if id == "prices" {
        let mut different = Vec::new();
        for_each_case(&mut model, |model, case, _| {
            let id = format!("prices-{}", case.name());
            if !measured(&full, model, directory, &id, case) {
                different.push(id);
            }
        });
        assert!(different.is_empty(), "{different:?}");
        return;
    }
    let case = if id.starts_with("buffers") {
        drafted()
    } else {
        SHORT
    };
    let same = measured(&full, &model, directory, id, case);
    // A workspace is expected to change the bits. The parent compares those runs.
    let finished = directory.join(format!("{id}.out")).exists();
    assert!(finished && (same || id.ends_with("workspace")), "{id}");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_pool_reserve_experiment_on_cuda() {
    if let Ok(id) = std::env::var(CHILD) {
        child(&id, Path::new(&std::env::var_os(DIRECTORY).unwrap()));
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::pool::glimmer_pool_reserve_experiment_on_cuda#child={id}");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let (_, tensors) = full_width_weights();
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    drop(tensors);
    let test = std::thread::current().name().unwrap().to_owned();
    let mut failed = Vec::new();
    // A failed run does not end the experiment.
    let mut spawn = |id: &str, settings: &[(&str, String)]| {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", &test, "--nocapture", "--include-ignored"])
            .env(CHILD, id)
            .env(DIRECTORY, dir.path())
            .env_remove(proof_pool::ENV)
            .envs(settings.iter().cloned());
        if cfg!(feature = "model-inference-proof") {
            child.env("MODEL_INFERENCE_CASE_FQN", format!("{test}#child={id}"));
        }
        if !child.status().unwrap().success() {
            failed.push(id.to_owned());
        }
    };
    let result = |id: &str| -> serde_json::Value {
        let result = std::fs::read(dir.path().join(format!("{id}.json")));
        result.map_or(serde_json::Value::Null, |r| {
            serde_json::from_slice(&r).unwrap()
        })
    };
    let bytes = |id: &str, field: &str| result(id)[field].as_u64();
    let verdict = |rule: &str, verdict: serde_json::Value| {
        println!(
            "\nGLIMMER_POOL_VERDICT {}",
            serde_json::json!({"rule": rule, "verdict": verdict})
        );
    };

    spawn("reference", &[]);
    spawn("bits-normal", &[]);
    spawn("bits-workspace", &[]);
    // The pool counts from zero, so the cap is what is in use before the request plus its price.
    let used = bytes("bits-normal", "used_before_bytes").expect("the first run of 156 tokens");
    let cap = used + bytes("bits-normal", "price_bytes").unwrap();
    spawn("bits-capped", &[(CAP, cap.to_string())]);
    let cap = cap + WORKSPACE as u64;
    spawn(
        "bits-capped-workspace",
        &[(proof_pool::ENV, cap.to_string())],
    );
    let out = |id: &str| std::fs::read(dir.path().join(format!("{id}.out"))).ok();
    let workspace = out("bits-workspace");
    let agree = workspace.is_some() && workspace == out("bits-capped-workspace");
    let same = |id: &str| result(id)["same_bits"].clone();
    verdict(
        "bits",
        serde_json::json!({"normal_is_the_reference": same("bits-normal"),
            "capped_is_the_reference": same("bits-capped"),
            "workspace_is_the_reference": same("bits-workspace"),
            "both_workspaces_agree": agree}),
    );
    for id in ["bits-normal", "bits-capped"] {
        assert_ne!(same(id), false, "the bits of {id} are not the reference");
    }

    spawn("used", &[]);
    let over = bytes("used", "over_price_bytes");
    verdict("leftover", serde_json::json!({"over_price_bytes": over}));

    // Every round begins with the other setting.
    let apart = |apart| if apart { "apart" } else { "shared" };
    for round in 1..=3 {
        for setting in [round % 2 == 0, round % 2 == 1] {
            let settings = [(APART, "1".to_owned())];
            let id = format!("buffers-{round}-{}", apart(setting));
            spawn(&id, &settings[..usize::from(setting)]);
        }
    }
    let peaks = |setting| -> Vec<Option<u64>> {
        let id = |round| format!("buffers-{round}-{}", apart(setting));
        (1..=3)
            .map(|round| bytes(&id(round), "pool_peak_bytes"))
            .collect()
    };
    let (shared, own) = (peaks(false), peaks(true));
    let complete = shared.iter().chain(&own).all(Option::is_some);
    let keep = complete && shared.iter().max() < own.iter().min();
    verdict(
        "buffers",
        serde_json::json!({"keep_shared_buffers": keep, "every_run_completed": complete,
            "shared_peak_bytes": shared, "apart_peak_bytes": own}),
    );

    let settings = [(APART, "1".to_owned())];
    spawn("prices", &settings[..usize::from(!keep)]);
    let over: serde_json::Map<_, _> = full_width_cases()
        .into_iter()
        .map(|(case, _)| {
            let over = bytes(&format!("prices-{}", case.name()), "over_price_bytes");
            (case.name(), over.into())
        })
        .collect();
    verdict("price", serde_json::json!({"over_price_bytes": over}));
    assert!(failed.is_empty(), "failed runs: {failed:?}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_PARENT_COMPLETED provider::glimmer::tests::streamed::pool::glimmer_pool_reserve_experiment_on_cuda");
}
