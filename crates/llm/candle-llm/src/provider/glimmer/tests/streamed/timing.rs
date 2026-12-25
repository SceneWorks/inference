//! Two experiments on the growth of the CUDA pool in a streamed prefill. They set nothing in the
//! product. In the repeats of run 51844823612 the live peak of a case was the same in every
//! process, and the peak of the pool was not: once it was above the price.
//!
//! Every run is a process of its own on the device that a Glimmer load selects. It runs a case
//! once and measures a second run. The bits are compared with those of resident layers.
//!
//! These rules were written before the run.
//!
//! **Edge of admission.** Admission accepts a request whose price is at most the memory that is
//! free for the driver or idle in the pool. A pool that cannot hold more than what is in use
//! before the request plus its price is the least that an accepted request has. Every one of the
//! [`ROUNDS`] runs of both cases in such a pool must finish with the right bits. One run that does
//! not fails the test. A pass is evidence and no guarantee: 30 runs of a case miss a failure of one
//! run in ten about 4% of the time. The cap is rounded down to 32 MiB, the step in which the pool grows.
//! This does not replace the rule that the pool stays within the price.
//!
//! **Cause of the spread.** [`SETTINGS`] each run both cases in [`REPEATS`] processes, in
//! alternating order. Each is the product but for one thing. The test fails only for a missing
//! result, other bits or a setup that is not the one of the setting.
//! - `product` is the product. A Glimmer load turns CUDA graphs off and so gets the NULL stream of
//!   the device. With one peak per case it does not show the spread, and the other settings then
//!   say nothing.
//! - `own` gives the model a stream of its own (`CANDLE_LLM_CUDA_STREAM=own`).
//! - `blocking` makes every launch wait for the GPU (`CUDA_LAUNCH_BLOCKING=1`). If it has one peak
//!   per case and `product` has several, the spread comes from how far the GPU is behind the host. If
//!   it has several too, something else varies between the processes.
//! - `ordered` turns off the three ways in which the pool reuses memory that was freed on another
//!   stream. One peak per case blames them.
//! - `waiting` waits for the GPU after every tile of a layer. It is a possible change of the
//!   product if every peak is within the price; its times say what it costs.
use super::*;
use candle_core::cuda_backend::cudarc::cublas::sys::cublasGetMathMode;
use candle_core::cuda_backend::cudarc::driver::{sys, CudaContext};
use candle_core::cuda_backend::proof_pool;
use candle_quant_kernels::cuda_mempool::MemPool;
use std::process::Command;

/// The directory of the weights and results, for the child processes.
const DIRECTORY: &str = "GLIMMER_TIMING_DIRECTORY";
const CHILD: &str = "GLIMMER_TIMING_CHILD";
/// The size of the pool of a capped run.
const CAP: &str = "GLIMMER_TIMING_CAP";
const STREAM: &str = "CANDLE_LLM_CUDA_STREAM";
const BLOCKING: &str = "CUDA_LAUNCH_BLOCKING";
const STEP: u64 = POOL_STEP as u64;
const ROUNDS: usize = 30;
const REPEATS: usize = 8;
const SETTINGS: [&str; 5] = ["product", "own", "blocking", "ordered", "waiting"];
const CASES: [&str; 2] = [
    "17161-draft-restored",
    "17161-draft-captures-adapted-packed",
];

fn case(name: &str) -> Case {
    let mut cases = full_width_cases().into_iter().map(|(case, _)| case);
    cases.find(|case| case.name() == name).unwrap()
}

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

/// The ways in which a pool reuses memory that was freed on another stream.
const REUSE: [sys::CUmemPool_attribute; 3] = [
    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES,
    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC,
    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES,
];

/// Turn off every way of [`REUSE`] for the current pool of the device.
fn reuse_in_order(pool: &MemPool) {
    for which in REUSE {
        let mut off = 0i32;
        // SAFETY: the pool is live, and these attributes are one `int`.
        unsafe { sys::cuMemPoolSetAttribute(pool.raw(), which, (&mut off as *mut i32).cast()) }
            .result()
            .unwrap();
    }
}

/// What a run really has, read back from the driver and cuBLAS: every setting is the product but
/// for the one thing that it names.
fn setup(device: &Device, setting: &str) -> serde_json::Value {
    let Device::Cuda(cuda) = device else {
        panic!("expected CUDA")
    };
    let pool = MemPool::device_current(0).unwrap();
    let reuse = REUSE.map(|which| {
        let mut on = 0i32;
        // SAFETY: as in [`reuse_in_order`].
        unsafe { sys::cuMemPoolGetAttribute(pool.raw(), which, (&mut on as *mut i32).cast()) }
            .result()
            .unwrap();
        i32::from(on != 0)
    });
    let mut mode = u32::MAX;
    // SAFETY: the live handle writes one `u32` of flags.
    unsafe {
        cublasGetMathMode(
            *cuda.cublas_handle().handle(),
            (&mut mode as *mut u32).cast(),
        )
    }
    .result()
    .unwrap();
    let null = cuda.cuda_stream().cu_stream().is_null();
    let is = |name: &str| setting == name;
    let found = serde_json::json!({"stream": if null { "legacy" } else { "own" },
        "cublas_mode": mode, "reuse": reuse,
        "launch_blocking": std::env::var(BLOCKING).ok(),
        "waits": crate::glimmer_phases::waits_after_tiles()});
    let reused = [i32::from(!is("ordered")); 3];
    let expected = serde_json::json!({"stream": if is("own") { "own" } else { "legacy" },
        "cublas_mode": 16, "reuse": reused,
        "launch_blocking": is("blocking").then_some("1"), "waits": is("waiting")});
    assert_eq!(found, expected, "not the setup of {setting}");
    found
}

/// Run `case` twice and measure the second run.
fn measured(device: &Device, case: Case, directory: &Path) -> serde_json::Value {
    crate::device::release_idle_memory(device);
    let path = directory.join("model.safetensors");
    let mut model = streamed_from(&path, &full_width_config(), device);
    let full = FullWidth::new(device);
    prepare(&mut model, case, false);
    let (price, planned) = full.price(&model, case);
    let mut kept = full.kept(&model, case);
    full.run(&model, case, &mut kept);
    let seen = model.stream_observation().unwrap();
    let before = seen.passes();
    let measured = full.measure(&model, case, &mut kept);
    assert_eq!(seen.passes() - before, planned);
    let bits = full.left(measured.ran).concat();
    let reference = std::fs::read(directory.join(format!("{}.bits", case.name()))).unwrap();
    let held = measured.reserved_peak - measured.used;
    serde_json::json!({"case": case.name(), "price_bytes": price,
        "used_before_bytes": measured.used, "reserved_before_bytes": measured.reserved,
        "pool_peak_bytes": held, "live_peak_bytes": measured.live_peak,
        "margin_bytes": price as i64 - held as i64, "ms": measured.ms,
        "same_bits": bits == reference})
}

/// One process. A run without memory is a result too.
fn child(id: &str, directory: &Path) {
    if let Ok(cap) = std::env::var(CAP) {
        cap_pool(cap.parse().unwrap());
    }
    // As a Glimmer load and its requests have it.
    let _graphs = crate::decode::cuda_graphs_scope(Some(false));
    let device = crate::device::select_glimmer_device().unwrap();
    if id == "reference" {
        setup(&device, "product");
        let full = FullWidth::new(&device);
        let (cfg, tensors) = full_width_weights();
        for name in CASES {
            let mut model = resident(cfg.clone(), &tensors, &device);
            prepare(&mut model, case(name), false);
            let mut kept = full.kept(&model, case(name));
            let left = full.left(full.run(&model, case(name), &mut kept));
            std::fs::write(directory.join(format!("{name}.bits")), left.concat()).unwrap();
        }
        return;
    }
    let (setting, which) = id.split_once('-').unwrap();
    if setting == "ordered" {
        reuse_in_order(&MemPool::device_current(0).unwrap());
    }
    let _waiting = (setting == "waiting").then(crate::glimmer_phases::wait_after_tiles);
    let setup = setup(&device, setting);
    let names = match which.parse::<usize>() {
        Ok(run) if run % 2 == 0 => CASES.to_vec(),
        Ok(_) => CASES.iter().rev().copied().collect(),
        Err(_) => vec![which.split('.').next().unwrap()],
    };
    let results: Vec<_> = names
        .into_iter()
        .map(|name| {
            let ran = std::panic::catch_unwind(|| measured(&device, case(name), directory));
            let mut result = ran.unwrap_or_else(|panic| {
                let text = panic.downcast_ref::<String>().cloned();
                serde_json::json!({"case": name, "error": text.unwrap_or_default()})
            });
            result["run"] = id.into();
            result["setup"] = setup.clone();
            println!("\nGLIMMER_TIMING_RUN {result}");
            result
        })
        .collect();
    let results = serde_json::to_vec(&results).unwrap();
    std::fs::write(directory.join(format!("{id}.json")), results).unwrap();
}

/// The process that starts the others.
struct Parent {
    directory: tempfile::TempDir,
    test: String,
}

impl Parent {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let (_, tensors) = full_width_weights();
        let path = directory.path().join("model.safetensors");
        candle_core::safetensors::save(&tensors, path).unwrap();
        let test = std::thread::current().name().unwrap().to_owned();
        let parent = Self { directory, test };
        parent.run("reference", None);
        parent
    }

    /// The process `id`, in a pool of at most `cap` bytes.
    fn command(&self, id: &str, cap: Option<u64>) -> Command {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", &self.test, "--nocapture", "--include-ignored"])
            .env(CHILD, id)
            .env(DIRECTORY, self.directory.path());
        set_up(&mut child, id.split('-').next().unwrap(), cap);
        if cfg!(feature = "model-inference-proof") {
            let name = format!("{}#child={id}", self.test);
            child.env("MODEL_INFERENCE_CASE_FQN", name);
        }
        child
    }

    /// The results of a process, which are none if it ended without them.
    fn run(&self, id: &str, cap: Option<u64>) -> Vec<serde_json::Value> {
        self.command(id, cap).status().unwrap();
        let results = std::fs::read(self.directory.path().join(format!("{id}.json")));
        results.map_or(Vec::new(), |r| serde_json::from_slice(&r).unwrap())
    }
}

/// Give `child` the environment of a setting. Nothing that this process inherited may change it.
fn set_up(child: &mut Command, setting: &str, cap: Option<u64>) {
    for inherited in [CAP, STREAM, BLOCKING, proof_pool::ENV] {
        child.env_remove(inherited);
    }
    if setting == "own" {
        child.env(STREAM, "own");
    }
    if setting == "blocking" {
        child.env(BLOCKING, "1");
    }
    if let Some(cap) = cap {
        child.env(CAP, cap.to_string());
    }
}

#[test]
fn every_setting_reaches_its_process() {
    let run = |setting, cap| {
        let mut child = Command::new("child");
        // As if inherited.
        for name in [CAP, STREAM, BLOCKING, proof_pool::ENV] {
            child.env(name, "inherited");
        }
        set_up(&mut child, setting, cap);
        [CAP, STREAM, BLOCKING, proof_pool::ENV].map(|name| {
            let (_, value) = child.get_envs().find(|(key, _)| *key == name).unwrap();
            value.map(|value| value.to_str().unwrap().to_owned())
        })
    };
    let is = |value: &str| Some(value.to_owned());
    for setting in SETTINGS {
        let expected = match setting {
            "own" => [None, is("own"), None, None],
            "blocking" => [None, None, is("1"), None],
            _ => [None, None, None, None],
        };
        assert_eq!(run(setting, None), expected, "{setting}");
    }
    assert_eq!(run("capped", Some(64)), [is("64"), None, None, None]);
}

/// The child process that this one is, if any.
fn is_child() -> Option<String> {
    let id = std::env::var(CHILD).ok()?;
    child(&id, Path::new(&std::env::var_os(DIRECTORY).unwrap()));
    Some(id)
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_prefill_fits_the_edge_of_admission_on_cuda() {
    if let Some(id) = is_child() {
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::timing::glimmer_streamed_prefill_fits_the_edge_of_admission_on_cuda#child={id}");
        return;
    }
    let parent = Parent::new();
    let caps = CASES.map(|name| {
        let free = parent.run(&format!("free-{name}"), None);
        let bytes = |field: &str| free.first()?[field].as_u64();
        let (used, price) = bytes("used_before_bytes").zip(bytes("price_bytes"))?;
        Some((used + price) / STEP * STEP)
    });
    let mut refused = Vec::new();
    for round in 1..=ROUNDS {
        // The cases take turns, and every other round begins with the second one.
        let mut turns = CASES.iter().zip(caps).collect::<Vec<_>>();
        turns.rotate_left(round % 2);
        for (name, cap) in turns {
            let id = format!("capped-{name}.{round}");
            let fits = cap.is_some() && parent.run(&id, cap).iter().any(|r| r["same_bits"] == true);
            if !fits {
                refused.push(id);
            }
        }
    }
    println!(
        "\nGLIMMER_TIMING_EDGE {}",
        serde_json::json!({"caps_bytes": caps, "runs": ROUNDS * CASES.len(), "refused": refused})
    );
    assert!(refused.is_empty(), "refused at the edge: {refused:?}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_PARENT_COMPLETED provider::glimmer::tests::streamed::timing::glimmer_streamed_prefill_fits_the_edge_of_admission_on_cuda");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_pool_growth_under_five_settings_on_cuda() {
    if let Some(id) = is_child() {
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::timing::glimmer_streamed_pool_growth_under_five_settings_on_cuda#child={id}");
        return;
    }
    let parent = Parent::new();
    let (mut margins, mut ms) = (
        std::collections::BTreeMap::new(),
        std::collections::BTreeMap::new(),
    );
    let mut wrong = Vec::new();
    // Every setting has a turn before the next repeat, so that a slow change of the machine meets
    // all of them.
    for run in 0..REPEATS {
        for setting in SETTINGS {
            let id = format!("{setting}-{run}");
            let results = parent.run(&id, None);
            if results.len() != CASES.len() || results.iter().any(|r| r["same_bits"] != true) {
                wrong.push(id);
            }
            for result in &results {
                let key = format!("{setting} {}", result["case"].as_str().unwrap());
                let seen = result["margin_bytes"].as_i64().zip(result["ms"].as_u64());
                let Some((margin, time)) = seen else { continue };
                margins
                    .entry(key.clone())
                    .or_insert(Vec::new())
                    .push(margin);
                ms.entry(key).or_insert(Vec::new()).push(time);
            }
        }
    }
    println!(
        "\nGLIMMER_TIMING_SPREAD {}",
        serde_json::json!({"margin_bytes": margins, "ms": ms, "without_result_or_bits": wrong})
    );
    assert!(wrong.is_empty(), "no result or other bits: {wrong:?}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_PARENT_COMPLETED provider::glimmer::tests::streamed::timing::glimmer_streamed_pool_growth_under_five_settings_on_cuda");
}
