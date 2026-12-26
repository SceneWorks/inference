//! Whether a request stays inside its price beside the prefixes of several earlier ones.
//!
//! The rule was written before the run, and it is the one of admission: beyond what is in use before a
//! request and not evicted for it, the pools hold at most the price of the request. Two requests that
//! run at the same time may hold the sum of their prices. One case above its price fails the proof.
use super::*;

/// The prompts after each other. The cache has room for the prefixes of three, so later ones evict.
const IN_TURN: usize = PROMPTS - 2;

/// Where the tensors of each prefix that a request stored lie: its bytes, the 32 MiB blocks that
/// it touches, and its ranges of addresses.
pub(in super::super) fn places(stored: &[Vec<(usize, usize)>]) -> serde_json::Value {
    let step = POOL_STEP as usize;
    let place = |tensors: &Vec<(usize, usize)>| {
        let mut tensors = tensors.clone();
        tensors.sort_unstable();
        let mut ranges = Vec::<(usize, usize)>::new();
        for &(at, bytes) in &tensors {
            match ranges.last_mut() {
                Some((from, held)) if *from + *held == at => *held += bytes,
                _ => ranges.push((at, bytes)),
            }
        }
        let blocks = ranges
            .iter()
            .flat_map(|&(at, bytes)| at / step..=(at + bytes - 1) / step);
        let blocks: std::collections::BTreeSet<_> = blocks.collect();
        serde_json::json!({"bytes": tensors.iter().map(|(_, bytes)| bytes).sum::<usize>(),
            "blocks": blocks, "ranges": ranges})
    };
    stored.iter().map(place).collect()
}

/// Three variants, with a decoder of its own each because factors stay on it.
fn variants() -> [Case; 3] {
    let captures = |drafted| Case {
        captures: &[1024, 16_896],
        ..Case::new(17_161, drafted)
    };
    [
        captures(false),
        captures(true),
        Case {
            adapted: true,
            packed: true,
            ..captures(true)
        },
    ]
}

/// Admit `cases` one after the other, run them at the same time, and store their prefixes. Return
/// what the pool held beyond the sum of their prices, if anything.
fn judge(full: &FullWidth, model: &CausalLm, cases: &[Case], prefix: &mut PrefixCache) -> u64 {
    let (mut price, mut evicted) = (0, 0);
    // What nothing else can have before the first admission.
    full.device.synchronize().unwrap();
    let lasting = full.lasting.counters();
    let before = full.pool().used().unwrap() + lasting.reserved().unwrap();
    for &case in cases {
        let captured = full.captured(model, case);
        let whole = full.price(model, case).0;
        let required = whole - captured.iter().map(|(_, bytes)| bytes).sum::<u64>();
        let room = 1 << 40;
        let admitted = prefix.admit_planned_for(required, &captured, room, Default::default());
        assert_eq!(admitted.kept.len(), captured.len());
        price += whole;
        evicted += admitted.admission.available - room;
    }
    let earlier = prefix.resident_bytes();
    let measured = full.window(|| {
        std::thread::scope(|scope| {
            let runs = cases.iter().map(|&case| {
                scope.spawn(move || {
                    // As every request has it.
                    let _graphs = crate::decode::cuda_graphs_scope(Some(false));
                    let ran = full.run(model, case, &mut None);
                    (ran.prefixes, ran.contexts)
                })
            });
            let runs: Vec<_> = runs.collect();
            let ran = runs.into_iter().map(|run| run.join().unwrap());
            ran.collect::<Vec<_>>()
        })
    });
    let ((), seen) = crate::glimmer_witness::capture(|| {
        for (&case, (prefixes, contexts)) in cases.iter().zip(measured.ran) {
            prefix.store_boundary_snapshots_for_adapter_with_draft(
                None,
                full.ids(case),
                crate::decode::FinishReason::MaxTokens,
                prefixes,
                &[],
                &contexts,
                None,
            );
        }
    });
    let captures = cases.iter().map(|case| case.captures.len()).sum::<usize>();
    assert_eq!(seen.stored.len(), captures);
    assert!(prefix.resident_bytes() > earlier);
    // An evicted prefix has left the pool of the prefixes, and all others are in it.
    let (used, resident) = (lasting.used().unwrap(), prefix.resident_bytes());
    assert!(used.abs_diff(resident) < 1 << 20, "{used} for {resident}");
    let held = measured.reserved_peak - (before - evicted);
    println!(
        "\nGLIMMER_STREAMED_STORED {}",
        serde_json::json!({"case": cases[0].name(),
            "prompts": cases.iter().map(|case| case.nth).collect::<Vec<_>>(),
            "earlier_prefix_bytes": earlier, "evicted_bytes": evicted,
            "price_bytes": price, "pool_peak_bytes": held,
            "margin_bytes": price as i64 - held as i64,
            "used_before_bytes": before, "idle_before_bytes": measured.reserved - measured.used,
            "prefix_pool_bytes": lasting.reserved(), "prefix_pool_peak_bytes": measured.lasting_peak,
            "new_blocks": (measured.reserved_peak - measured.reserved) as f64 / POOL_STEP as f64,
            "live_peak_bytes": measured.live_peak, "ms": measured.ms,
            "stored": places(&seen.stored)})
    );
    held.saturating_sub(price)
}

/// Several prompts of 17,161 tokens after each other and two at the same time, on five layers of
/// the full width.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_prefill_beside_stored_prefixes_stays_inside_its_price_on_cuda() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    let (_, tensors) = full_width_weights();
    candle_core::safetensors::save(&tensors, &path).unwrap();
    drop(tensors);
    let mut over = Vec::new();
    on_loaded_device(|device| {
        let full = FullWidth::new(device);
        for case in variants() {
            crate::device::release_idle_memory(device);
            let mut model = streamed_from(&path, &full_width_config(), device);
            prepare(&mut model, case, false);
            // Compile the kernels and read the file into memory.
            drop(full.run(&model, case, &mut None));
            let captured = full.captured(&model, case);
            let captured: u64 = captured.iter().map(|(_, bytes)| bytes).sum();
            let mut prefix = PrefixCache::with_budget(3 * captured);
            let prompt = |nth| Case { nth, ..case };
            let alone = (0..IN_TURN).map(|nth| vec![prompt(nth)]);
            let together = (IN_TURN..PROMPTS).map(prompt).collect();
            for cases in alone.chain([together]) {
                let bytes = judge(&full, &model, &cases, &mut prefix);
                if bytes > 0 {
                    over.push((case.name(), cases[0].nth, bytes));
                }
            }
            assert!(prefix.stats().evicted > 0);
        }
    });
    assert!(
        over.is_empty(),
        "the pool held more than the price: {over:?}"
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::stored::glimmer_streamed_prefill_beside_stored_prefixes_stays_inside_its_price_on_cuda");
}
