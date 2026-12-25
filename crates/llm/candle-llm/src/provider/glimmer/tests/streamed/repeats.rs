//! The strict check of the price again, in new processes, for the cases that came closest to it.
//!
//! The rule was written before the run. In each of ten processes, which take the five cases in
//! different orders, what the pool held beyond what was in use before the request is at most the
//! price of the request. One case above its price, or without a result, fails the proof. The
//! smallest margin is a measurement and no bound.
use super::*;
use std::process::Command;

/// The directory of the weights and results, for the child processes.
const DIRECTORY: &str = "GLIMMER_REPEATS_DIRECTORY";
const CHILD: &str = "GLIMMER_REPEATS_CHILD";
const RUNS: usize = 10;
const TIGHTEST: [&str; 5] = [
    "156",
    "17161-draft-captures",
    "17161-draft-restored",
    "17161-draft-captures-second",
    "17161-draft-captures-adapted-packed",
];

/// The cases in the order of process `run`: another one of the 120 orders in each.
fn order(run: usize) -> Vec<&'static str> {
    let (mut left, mut code) = (TIGHTEST.to_vec(), run * 37 % 120);
    (1..=left.len())
        .rev()
        .map(|n| {
            let next = left.remove(code % n);
            code /= n;
            next
        })
        .collect()
}

#[test]
fn every_process_has_its_own_order_of_all_cases() {
    let orders: std::collections::BTreeSet<_> = (0..RUNS).map(order).collect();
    assert_eq!(orders.len(), RUNS);
    let names = full_width_cases().map(|(case, _)| case.name());
    for order in orders {
        assert_eq!(
            std::collections::BTreeSet::from_iter(&order).len(),
            TIGHTEST.len()
        );
        assert!(order.iter().all(|&case| names.iter().any(|n| n == case)));
    }
}

/// One process: each case twice on a decoder of its own, and the second run measured.
fn child(run: usize, directory: &Path, device: &Device) {
    let full = FullWidth::new(device);
    let margins: Vec<_> = order(run)
        .into_iter()
        .map(|name| {
            let mut cases = full_width_cases().into_iter().map(|(case, _)| case);
            let case = cases.find(|case| case.name() == name).unwrap();
            crate::device::release_idle_memory(device);
            let path = directory.join("model.safetensors");
            let mut model = streamed_from(&path, &full_width_config(), device);
            prepare(&mut model, case, false);
            let (price, _) = full.price(&model, case);
            let mut kept = full.warm(&model, case);
            let measured = full.measure(&model, case, &mut kept);
            let held = measured.reserved_peak - measured.used;
            println!(
                "\nGLIMMER_STREAMED_REPEAT {}",
                serde_json::json!({"run": run, "case": name, "price_bytes": price,
                    "pool_peak_bytes": held, "live_peak_bytes": measured.live_peak,
                    "ms": measured.ms})
            );
            (name, price as i64 - held as i64)
        })
        .collect();
    let result = serde_json::to_vec(&margins).unwrap();
    std::fs::write(directory.join(format!("{run}.json")), result).unwrap();
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_prefill_repeats_inside_its_price_on_cuda() {
    if let Ok(id) = std::env::var(CHILD) {
        let directory = std::env::var_os(DIRECTORY).unwrap();
        on_loaded_device(|device| child(id.parse().unwrap(), Path::new(&directory), device));
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::repeats::glimmer_streamed_prefill_repeats_inside_its_price_on_cuda#child={id}");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let (_, tensors) = full_width_weights();
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    drop(tensors);
    let test = std::thread::current().name().unwrap().to_owned();
    let mut smallest = std::collections::BTreeMap::new();
    let mut failed = Vec::new();
    for run in 0..RUNS {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", &test, "--nocapture", "--include-ignored"])
            .env(CHILD, run.to_string())
            .env(DIRECTORY, dir.path());
        if cfg!(feature = "model-inference-proof") {
            child.env("MODEL_INFERENCE_CASE_FQN", format!("{test}#child={run}"));
        }
        if !child.status().unwrap().success() {
            failed.push(run);
            continue;
        }
        let result = std::fs::read(dir.path().join(format!("{run}.json"))).unwrap();
        let margins: Vec<(String, i64)> = serde_json::from_slice(&result).unwrap();
        for (case, margin) in margins {
            let least = smallest.entry(case).or_insert(margin);
            *least = margin.min(*least);
        }
    }
    let least = smallest.values().min().copied();
    println!(
        "\nGLIMMER_STREAMED_MARGIN {}",
        serde_json::json!({"runs": RUNS, "failed_runs": failed, "smallest_bytes": smallest,
            "smallest_steps": least.map(|bytes| bytes as f64 / POOL_STEP as f64)})
    );
    assert!(failed.is_empty(), "no result from {failed:?}");
    assert_eq!(smallest.len(), TIGHTEST.len());
    assert!(least.unwrap() >= 0, "above the price: {smallest:?}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_PARENT_COMPLETED provider::glimmer::tests::streamed::repeats::glimmer_streamed_prefill_repeats_inside_its_price_on_cuda");
}
