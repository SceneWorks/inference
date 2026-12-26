//! Whether a request that admission accepts gets the memory that it needs.
//!
//! Admission accepts a request whose price is at most the memory that is free for the driver or idle
//! in the pool. The least that such a request can have is a pool that holds no more than what is in
//! use before it and its price. Each process has such a pool, less what the pool of the stored prefixes
//! needs and rounded down to the step in which the pool grows, and runs one of [`CASES`] twice in it,
//! with the requests before it.
//!
//! The rule was written before the run: every process finishes, and its last request leaves the bits
//! of resident layers. Before requests turned opportunistic reuse off, 2 of 30 processes with the
//! restored prefix ran out of memory (run 51852281173). Run 51859915177 then named that reuse as the
//! cause of the varying peaks of two of these cases. Without it equal processes had equal peaks, so a
//! few processes of each case show what the others would. A pass is evidence and no guarantee: at a
//! rate of 2 in 30 the 10 processes of a case would miss a failure half of the time.
use super::repeats::{again, this_process};
use super::*;
use candle_quant_kernels::cuda_mempool::MemPool;

/// The cases with the least room, and the processes of each.
const CASES: [(&str, usize); 3] = [
    ("17161-draft-restored", 10),
    ("17161-draft-captures-adapted-packed", 10),
    ("17161-draft-captures-second", 10),
];

fn case(name: &str) -> Case {
    let mut cases = full_width_cases().into_iter().map(|(case, _)| case);
    cases.find(|case| case.name() == name).unwrap()
}

/// The processes in their order: the cases take turns, so that a slow change of the machine meets
/// all of them.
fn processes() -> Vec<String> {
    let rounds = CASES.iter().map(|(_, rounds)| *rounds).max().unwrap();
    let turns = (0..rounds).flat_map(|round| {
        let left = CASES.iter().filter(move |(_, rounds)| round < *rounds);
        left.map(move |(name, _)| format!("{name}.{round}"))
    });
    turns.collect()
}

#[test]
fn every_case_has_all_its_processes() {
    let ids = processes();
    let unique: std::collections::BTreeSet<_> = ids.iter().collect();
    assert_eq!(unique.len(), 30);
    for (name, rounds) in CASES {
        assert_eq!(case(name).name(), name);
        let of_case = ids.iter().filter(|id| id.split('.').next() == Some(name));
        assert_eq!(of_case.count(), rounds);
    }
}

/// Leave the bits of `name` with resident layers in `directory`.
fn reference(name: &str, directory: &Path, device: &Device) {
    let full = FullWidth::new(device);
    let (cfg, tensors) = full_width_weights();
    let mut model = resident(cfg, &tensors, device);
    prepare(&mut model, case(name), false);
    let mut kept = full.kept(&model, case(name));
    let left = full.left(full.run(&model, case(name), &mut kept));
    std::fs::write(directory.join(format!("{name}.bits")), left.concat()).unwrap();
}

/// Run `name` twice, check the bits of the second run, and return the least that the pool of the device
/// can hold when admission accepts that run.
fn twice(name: &str, directory: &Path, device: &Device) -> u64 {
    let full = FullWidth::new(device);
    let path = directory.join("model.safetensors");
    let mut model = streamed_from(&path, &full_width_config(), device);
    prepare(&mut model, case(name), false);
    let (price, _) = full.price(&model, case(name));
    let mut kept = full.warm(&model, case(name));
    println!("\nGLIMMER_STREAMED_EDGE_WARM {name}");
    let measured = full.measure(&model, case(name), &mut kept);
    let margin = price as i64 - (measured.reserved_peak - measured.used) as i64;
    println!("\nGLIMMER_STREAMED_EDGE_MARGIN {name} {margin}");
    let bits = full.left(measured.ran).concat();
    let expected = std::fs::read(directory.join(format!("{name}.bits"))).unwrap();
    assert!(bits == expected, "{name}: other bits");
    measured.used + price - measured.lasting_peak
}

/// One process with a capped pool. It prints the pool if the case did not finish.
fn at_the_edge(id: &str, directory: &Path) {
    let name = id.split('.').next().unwrap();
    let cap = std::fs::read_to_string(directory.join(format!("{name}.cap"))).unwrap();
    let cap = cap.parse().unwrap();
    cap_pool(cap);
    on_loaded_device(|device| {
        let ran = std::panic::catch_unwind(|| twice(name, directory, device));
        let pool = MemPool::device_current(0).unwrap();
        let peak = pool.reserved_high().unwrap();
        assert!(
            peak <= cap,
            "a pool of {peak} bytes beyond its cap of {cap}"
        );
        if let Err(panic) = ran {
            let line = serde_json::json!({"run": id, "cap_bytes": cap,
                "pool_peak_bytes": peak, "live_peak_bytes": pool.used_high()});
            println!("\nGLIMMER_STREAMED_EDGE_FAILED {line}");
            std::panic::resume_unwind(panic);
        }
    });
}

/// Leave the size of the pool of [`at_the_edge`], from a process like it whose pool has no cap.
fn uncapped(name: &str, directory: &Path, device: &Device) {
    let step = POOL_STEP as u64;
    let cap = twice(name, directory, device) / step * step;
    std::fs::write(directory.join(format!("{name}.cap")), cap.to_string()).unwrap();
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_prefill_fits_the_edge_of_admission_on_cuda() {
    if let Some((id, directory)) = this_process() {
        match id.split_once('-').unwrap() {
            ("reference", name) => on_loaded_device(|device| reference(name, &directory, device)),
            ("uncapped", name) => on_loaded_device(|device| uncapped(name, &directory, device)),
            _ => at_the_edge(&id, &directory),
        }
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::edge::glimmer_streamed_prefill_fits_the_edge_of_admission_on_cuda#child={id}");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let (_, tensors) = full_width_weights();
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    drop(tensors);
    for step in ["reference", "uncapped"] {
        for (name, _) in CASES {
            let status = again(&format!("{step}-{name}"), dir.path()).status();
            assert!(status.unwrap().success(), "{step} {name}");
        }
    }
    let mut ids = processes();
    let runs = ids.len();
    ids.retain(|id| !again(id, dir.path()).status().unwrap().success());
    let line = serde_json::json!({"runs": runs, "failed": ids});
    println!("\nGLIMMER_STREAMED_EDGE {line}");
    assert!(ids.is_empty(), "failed at the edge: {ids:?}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_PARENT_COMPLETED provider::glimmer::tests::streamed::edge::glimmer_streamed_prefill_fits_the_edge_of_admission_on_cuda");
}
