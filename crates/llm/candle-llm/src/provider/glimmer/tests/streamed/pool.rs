//! Why the CUDA pool reserves more than live memory needs in a streamed prefill, and what
//! prevents it. This measures and compares bits. The strict check of the reserve against the price
//! stays in [`super::glimmer_streamed_prefill_matches_resident_layers_on_cuda`].
//!
//! Two cases, 156 tokens without a draft and a prompt of two passes with one, run with the rows
//! and tables of a pass in shared buffers and in tensors of their own ("apart"). A pass of one
//! tile has no shared buffers, so those two runs of 156 tokens differ in nothing.
//!
//! - Part A, `history`: one process that first runs the K/V formats, as the strict test does.
//!   Each layer loads its weights in the random order of a hash map. Four runs in three orders.
//! - Part B, `fresh-*`: a new process for each run, weights in file order, three times each.
//! - Part C, `capped-*`: as B, with the pool capped at the memory in use before the request plus
//!   the price of the request. Only that proof pool trims and tries once more when an allocation
//!   does not fit.
//!
//! These rules were written before the run. "Reserve" is the peak that the pool held.
//!
//! 1. Leftover memory is a cause if, in A, runs of the same case and buffers with a higher reserve
//!    after the trim also have a higher peak, and the peaks of that case agree in B. It is not if
//!    the reserve after the trim is the same in all runs of a case in A while their peaks differ.
//! 2. The load order is a cause if, in A, peaks of the same case and buffers differ at the same
//!    reserve after the trim, and the three peaks in B are equal. If the three peaks in B differ,
//!    something else varies too, and neither cause explains the reserve alone.
//! 3. Keep the shared buffers only if every drafted run with them in B has a lower peak than every
//!    drafted run without. Otherwise remove them.
//! 4. The cap works if all four runs in C finish with the bits of resident layers. It does not if
//!    one of them runs out of memory or changes a bit.
use super::*;
use candle_core::cuda_backend::proof_pool;
use std::process::Command;

/// The directory of the weights and results, for the child processes.
const DIRECTORY: &str = "GLIMMER_POOL_DIRECTORY";
const CHILD: &str = "GLIMMER_POOL_CHILD";

/// The proof pool also holds the workspace of cuBLAS, which is otherwise outside of any pool.
const PROOF_WORKSPACE: u64 = 32 << 20;

/// (prompt, whether a draft reads it, whether a pass shares buffers)
type Case = (usize, bool, bool);

fn cases() -> [Case; 4] {
    let beyond = beyond_one_pass();
    [
        (156, false, true),
        (beyond, true, true),
        (156, false, false),
        (beyond, true, false),
    ]
}

/// The name of a run, without its part.
fn name((prompt, drafted, shared): Case) -> String {
    let draft = if drafted { "-draft" } else { "" };
    let buffers = if shared { "shared" } else { "apart" };
    format!("{prompt}{draft}-{buffers}")
}

/// The tensors that each layer loaded, in order. A layer is on the device alone, so its number
/// begins a new load.
fn loads(names: &[String]) -> Vec<String> {
    let mut loads: Vec<String> = Vec::new();
    let mut last = "";
    for name in names {
        let (_, name) = name.split_once(".layers.").unwrap();
        let (layer, tensor) = name.split_once('.').unwrap();
        if layer != last {
            loads.push(layer.to_owned());
            last = layer;
        }
        let tensor = tensor.trim_end_matches(".weight");
        let load = loads.last_mut().unwrap();
        load.push(' ');
        load.push_str(tensor);
    }
    loads
}

/// The result of one run, printed and stored as soon as it is known.
fn report(directory: &Path, id: &str, sequence: usize, result: serde_json::Value) {
    let mut line = serde_json::json!({"run": id, "sequence": sequence});
    let fields = line.as_object_mut().unwrap();
    fields.extend(result.as_object().unwrap().clone());
    std::fs::write(directory.join(format!("{id}.json")), line.to_string()).unwrap();
    println!("\nGLIMMER_POOL_RUN {line}");
}

/// The bits that resident layers leave for a prompt.
fn reference(directory: &Path, prompt: usize) -> std::path::PathBuf {
    directory.join(format!("{prompt}.bits"))
}

/// Measure `case` after a first run of it, and compare its bits with those of resident layers.
fn measured(full: &FullWidth, model: &CausalLm, directory: &Path, case: Case) -> serde_json::Value {
    let (prompt, drafted, shared) = case;
    crate::models::llama::ROWS_APART.set(!shared);
    let (price, planned) = full.price(model, prompt, drafted);
    let seen = model.stream_observation().unwrap();
    // Leave out the weights that stay on the device.
    load_order::take();
    let retries = || proof_pool::successful_recoveries(0).unwrap().unwrap_or(0);
    let mut recovered = retries();
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        full.run(model, prompt, drafted);
        load_order::take();
        recovered = retries();
        let before = seen.passes();
        let measured = full.measure(model, prompt, drafted);
        assert_eq!(seen.passes() - before, planned);
        measured
    }));
    let loads = loads(&load_order::take());
    let retried = retries() - recovered;
    let cap = proof_pool::snapshot(0).unwrap().map(|pool| pool.cap_bytes);
    let mut result = serde_json::json!({"prompt_tokens": prompt, "drafted": drafted,
        "shared_buffers": shared, "price_bytes": price, "passes": planned, "cap_bytes": cap,
        "retries_that_fit": retried, "completed": ran.is_ok(), "loads": loads});
    let fields = result.as_object_mut().unwrap();
    match ran {
        Ok(ran) => {
            let same =
                full.left(ran.ran).concat() == std::fs::read(reference(directory, prompt)).unwrap();
            let counted = serde_json::json!({"used_before_bytes": ran.used,
                "reserved_after_trim_bytes": ran.reserved,
                "reserved_peak_bytes": ran.reserved_peak,
                "pool_peak_bytes": ran.reserved_peak - ran.used,
                "live_peak_bytes": ran.live_peak, "ms": ran.ms, "same_bits": same});
            fields.extend(counted.as_object().unwrap().clone());
        }
        Err(panic) => {
            let text = panic.downcast_ref::<String>().cloned();
            fields.insert("error".into(), text.into());
        }
    }
    result
}

/// Whether a run finished with the bits of resident layers.
fn passed(result: &serde_json::Value) -> bool {
    result["same_bits"] == true
}

/// One process of the experiment.
fn child(id: &str, directory: &Path) {
    let device = crate::device::new_cuda_for_test().unwrap();
    let path = directory.join("model.safetensors");
    let cfg = full_width_config();
    if id == "reference" {
        let full = FullWidth::new(&device);
        let weights = Weights::from_file(&path, &device).unwrap();
        let model = CausalLm::from_weights_dtype(&weights, "", cfg, None, DType::BF16).unwrap();
        for (prompt, drafted, _) in &cases()[..2] {
            let left = full.left(full.run(&model, *prompt, *drafted));
            std::fs::write(reference(directory, *prompt), left.concat()).unwrap();
        }
        return;
    }
    let history = id == "history";
    load_order::set_hashed(history);
    if history {
        every_kv_format_matches(&device);
    }
    let trunk =
        Weights::from_shards_without(vec![path.clone()], &device, &|key| key.contains(".layers."));
    let model = streamed_from(&path, &cfg, &trunk.unwrap());
    let full = FullWidth::new(&device);
    let mut all_passed = true;
    if history {
        let orders = [[0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2]];
        for (sequence, i) in orders.into_iter().flatten().enumerate() {
            let case = cases()[i];
            let result = measured(&full, &model, directory, case);
            all_passed &= passed(&result);
            let run = format!("history-{}-{}", sequence / 4 + 1, name(case));
            report(directory, &run, sequence, result);
        }
    } else {
        let case = cases().into_iter().find(|&c| id.ends_with(&name(c)));
        let result = measured(&full, &model, directory, case.unwrap());
        all_passed = passed(&result);
        report(directory, id, 0, result);
    }
    assert!(all_passed, "{id}");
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
    let mut spawn = |id: &str, cap: Option<u64>| {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", &test, "--nocapture", "--include-ignored"])
            .env(CHILD, id)
            .env(DIRECTORY, dir.path())
            .env_remove(proof_pool::ENV)
            .envs(cap.map(|cap| (proof_pool::ENV, cap.to_string())));
        if cfg!(feature = "model-inference-proof") {
            child.env("MODEL_INFERENCE_CASE_FQN", format!("{test}#child={id}"));
        }
        if !child.status().unwrap().success() {
            failed.push(id.to_owned());
        }
    };
    spawn("reference", None);
    // Every round begins with another run.
    for round in 0..3 {
        let mut cases = cases();
        cases.rotate_left(round);
        for case in cases {
            spawn(&format!("fresh-{}-{}", round + 1, name(case)), None);
        }
    }
    for case in cases() {
        let fresh = dir.path().join(format!("fresh-1-{}.json", name(case)));
        let Ok(fresh) = std::fs::read(fresh) else {
            continue;
        };
        let fresh: serde_json::Value = serde_json::from_slice(&fresh).unwrap();
        let Some(used) = fresh["used_before_bytes"].as_u64() else {
            continue;
        };
        let cap = used + PROOF_WORKSPACE + fresh["price_bytes"].as_u64().unwrap();
        spawn(&format!("capped-{}", name(case)), Some(cap));
    }
    spawn("history", None);
    assert!(failed.is_empty(), "failed runs: {failed:?}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_PARENT_COMPLETED provider::glimmer::tests::streamed::pool::glimmer_pool_reserve_experiment_on_cuda");
}
