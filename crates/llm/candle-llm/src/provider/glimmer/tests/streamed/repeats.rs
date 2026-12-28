//! The strict check of the price again, in new processes, for the cases that came closest to it.
//!
//! The rule was written before the run. In each of five processes, which take the five cases in
//! different orders, the pool takes at most the price of the request from the driver. One case above
//! its price, or without a result, fails the proof. Without opportunistic reuse every process should
//! have the same margins; a case whose margins vary is named, but does not fail. The smallest margin
//! is a measurement and no bound. Requests that overlap do not repeat, and [`super::stored`] measures
//! those.
use super::*;
use std::process::Command;

/// The directory of the weights and results, for the child processes.
const DIRECTORY: &str = "GLIMMER_REPEATS_DIRECTORY";
const CHILD: &str = "GLIMMER_REPEATS_CHILD";
const RUNS: usize = 5;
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
            let taken = measured.reserved_peak - measured.reserved;
            let with_idle = measured.reserved_peak - measured.used;
            println!(
                "\nGLIMMER_STREAMED_REPEAT {}",
                serde_json::json!({"run": run, "case": name, "price_bytes": price,
                    "pool_growth_bytes": taken, "live_peak_bytes": measured.live_peak,
                    "margin_with_idle_bytes": price as i64 - with_idle as i64,
                    "ms": measured.ms})
            );
            (name, price as i64 - taken as i64)
        })
        .collect();
    report(run, directory, &margins);
}

/// The process `id` of the current test, which has `directory` for its results.
pub(super) fn again(id: &str, directory: &Path) -> Command {
    let test = std::thread::current().name().unwrap().to_owned();
    let mut child = Command::new(std::env::current_exe().unwrap());
    child
        .args(["--exact", &test, "--nocapture", "--include-ignored"])
        .env(CHILD, id)
        .env(DIRECTORY, directory);
    if cfg!(feature = "model-inference-proof") {
        child.env("MODEL_INFERENCE_CASE_FQN", format!("{test}#child={id}"));
    }
    child
}

/// What [`again`] gave this process, if it started it.
pub(super) fn this_process() -> Option<(String, std::path::PathBuf)> {
    let id = std::env::var(CHILD).ok()?;
    Some((id, std::env::var_os(DIRECTORY).unwrap().into()))
}

/// The run that this process is and the directory of its results, if it is one of [`repeat`].
fn this_run() -> Option<(usize, std::path::PathBuf)> {
    this_process().map(|(run, directory)| (run.parse().unwrap(), directory))
}

/// Leave the margins of a run for [`repeat`]: by case, price less the growth of the pool.
fn report(run: usize, directory: &Path, margins: &[(&str, i64)]) {
    let result = serde_json::to_vec(margins).unwrap();
    std::fs::write(directory.join(format!("{run}.json")), result).unwrap();
}

/// Run this test again in `runs` processes, one after the other. Every one must report `cases`
/// cases, and none above its price.
fn repeat(runs: usize, cases: usize, directory: &Path) {
    let mut seen = std::collections::BTreeMap::<String, Vec<i64>>::new();
    let mut failed = Vec::new();
    for run in 0..runs {
        let status = again(&run.to_string(), directory).status();
        if !status.unwrap().success() {
            failed.push(run);
            continue;
        }
        let result = std::fs::read(directory.join(format!("{run}.json"))).unwrap();
        let margins: Vec<(String, i64)> = serde_json::from_slice(&result).unwrap();
        assert_eq!(margins.len(), cases);
        for (case, margin) in margins {
            seen.entry(case).or_default().push(margin);
        }
    }
    let least = seen.values().flatten().min().copied();
    let varying = seen.iter().filter(|(_, m)| m.iter().any(|x| *x != m[0]));
    let varying: Vec<_> = varying.map(|(case, _)| case).collect();
    println!(
        "\nGLIMMER_STREAMED_MARGIN {}",
        serde_json::json!({"runs": runs, "failed_runs": failed, "margin_bytes": seen,
            "varying": varying,
            "smallest_steps": least.map(|bytes| bytes as f64 / POOL_STEP as f64)})
    );
    assert!(failed.is_empty(), "no result from {failed:?}");
    assert_eq!(seen.len(), cases);
    assert!(least.unwrap() >= 0, "above the price: {seen:?}");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_prefill_repeats_inside_its_price_on_cuda() {
    if let Some((run, directory)) = this_run() {
        on_loaded_device(|device| child(run, &directory, device));
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::repeats::glimmer_streamed_prefill_repeats_inside_its_price_on_cuda#child={run}");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let (_, tensors) = full_width_weights();
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    drop(tensors);
    repeat(RUNS, TIGHTEST.len(), dir.path());

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_PARENT_COMPLETED provider::glimmer::tests::streamed::repeats::glimmer_streamed_prefill_repeats_inside_its_price_on_cuda");
}
