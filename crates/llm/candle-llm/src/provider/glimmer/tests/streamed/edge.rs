//! Whether a request that admission accepts gets the memory that it needs.
//!
//! Admission accepts a request whose price is at most what the driver has after the pool has handed
//! back the idle memory that it can. The least that such a request can have is a pool that can grow by
//! its price. Each process has a pool that ends there, rounded down to the step in which it grows,
//! and runs one of [`CASES`] twice in it, with the requests before it. The prefix that a case restores
//! or that an earlier prompt stored is in the pool before its last request.
//!
//! The rule was written before the run: every process finishes, and its last request leaves the bits
//! of resident layers. Before requests turned opportunistic reuse off, 2 of 30 processes with the
//! restored prefix ran out of memory (run 51852281173). Run 51859915177 then named that reuse as the
//! cause of the varying peaks of two of these cases. At a rate of 2 in 30 the 60 processes miss a
//! failure 1.6% of the time, so a pass is evidence and no guarantee.
use super::repeats::{again, this_process};
use super::*;
use candle_quant_kernels::cuda_mempool::MemPool;

/// The cases with the least room, and the processes of each.
const CASES: [(&str, usize); 3] = [
    ("17161-draft-restored", 60),
    ("17161-draft-captures-adapted-packed", 30),
    ("17161-draft-captures-second", 30),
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
    assert_eq!(unique.len(), 120);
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

/// Run `name` twice, check the bits of the second run, and return the size at which the pool held its
/// price more than before it. A pool of `cap` bytes must leave it no more than that.
fn twice(name: &str, cap: Option<u64>, directory: &Path, device: &Device) -> u64 {
    let full = FullWidth::new(device);
    let path = directory.join("model.safetensors");
    let mut model = streamed_from(&path, &full_width_config(), device);
    prepare(&mut model, case(name), false);
    let (price, _) = full.price(&model, case(name));
    let mut kept = full.warm(&model, case(name));
    // As `FullWidth::measure` does it: the price does not cover the context of the draft.
    let context = case(name)
        .drafted
        .then(|| full.context_from(case(name), &kept));
    crate::device::release_idle_memory(device);
    let held = MemPool::device_current(0).unwrap().reserved().unwrap();
    let room = cap.map(|cap| cap - held);
    let line = serde_json::json!({"case": name, "price_bytes": price, "room_bytes": room});
    println!("\nGLIMMER_STREAMED_EDGE_WARM {line}");
    assert!(
        room <= Some(price),
        "{name}: more room than admission asks for"
    );
    let measured = full.window(|| full.run_in(&model, case(name), context, &mut kept));
    assert_eq!(measured.reserved, held);
    let margin = |from| price as i64 - (measured.reserved_peak - from) as i64;
    let line = serde_json::json!({"case": name, "margin_bytes": margin(held),
        "margin_with_idle_bytes": margin(measured.used)});
    println!("\nGLIMMER_STREAMED_EDGE_MARGIN {line}");
    let bits = full.left(measured.ran).concat();
    let expected = std::fs::read(directory.join(format!("{name}.bits"))).unwrap();
    assert!(bits == expected, "{name}: other bits");
    held + price
}

/// One process with a capped pool. It prints the pool if the case did not finish.
fn at_the_edge(id: &str, directory: &Path) {
    let name = id.split('.').next().unwrap();
    let cap = std::fs::read_to_string(directory.join(format!("{name}.cap"))).unwrap();
    let cap = cap.parse().unwrap();
    cap_pool(cap);
    on_loaded_device(|device| {
        let ran = std::panic::catch_unwind(|| twice(name, Some(cap), directory, device));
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
    let cap = twice(name, None, directory, device) / step * step;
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
