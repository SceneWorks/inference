//! Whether a request stays inside its price beside the prefixes of several earlier ones.
//!
//! The rule was written before the run, and it is the one of admission: after the evictions for a
//! request, the pool takes at most the price of the request from the driver. Two requests that run at
//! the same time may take the sum of their prices. One case above its price fails the proof.
//! Another request starts one block short on a card that has no more memory. It has to evict, and
//! then stays within that card.
//! `margin_with_idle_bytes` counts the idle memory that the pool still held as taken by the request,
//! as admission did before.
use super::*;
use candle_quant_kernels::cuda_mempool::MemPool;

/// How often two plain prompts run at the same time. What two threads take together depends on how
/// their calls mix, so one reading says little. If all 30 stay within their price, the rate at which
/// such a pair takes more is below 10% at 95% confidence. That does not show that it never does, and
/// it says nothing about other prompts, a draft or the 30B builds.
const PAIRS: usize = 30;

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
/// what the pool took from the driver beyond the sum of their prices, if anything.
fn judge(full: &FullWidth, model: &CausalLm, cases: &[Case], prefix: &mut PrefixCache) -> u64 {
    let (mut price, mut evicted) = (0, 0);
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
    let taken = measured.reserved_peak - measured.reserved;
    let with_idle = measured.reserved_peak - measured.used;
    println!(
        "\nGLIMMER_STREAMED_STORED {}",
        serde_json::json!({"case": cases[0].name(),
            "prompts": cases.iter().map(|case| case.nth).collect::<Vec<_>>(),
            "earlier_prefix_bytes": earlier, "evicted_bytes": evicted,
            "price_bytes": price, "pool_growth_bytes": taken,
            "margin_bytes": price as i64 - taken as i64,
            "margin_with_idle_bytes": price as i64 - with_idle as i64,
            "used_before_bytes": measured.used, "idle_before_bytes": measured.reserved - measured.used,
            "new_blocks": taken as f64 / POOL_STEP as f64,
            "live_peak_bytes": measured.live_peak, "ms": measured.ms,
            "stored": places(&seen.stored)})
    );
    taken.saturating_sub(price)
}

/// Admit and run `case` on a card so small that the driver has a block less than the request needs
/// without storing its prefixes.
fn starts_short(full: &FullWidth, model: &CausalLm, case: Case, prefix: &mut PrefixCache) {
    let snapshots = full.captured(model, case);
    let bytes = |(_, bytes): &(PlannedBoundary, u64)| *bytes;
    let required = full.price(model, case).0 - snapshots.iter().map(bytes).sum::<u64>();
    crate::device::release_idle_memory(&full.device);
    let pool = MemPool::device_current(0).unwrap();
    let card = pool.reserved().unwrap() + required - POOL_STEP as u64;
    let earlier = prefix.resident_bytes();
    let prefix = std::cell::RefCell::new(prefix);
    let admit = |available, evict| {
        let given_up = gives_up(evict, required, &snapshots, available);
        let planned = if given_up { &[] } else { &snapshots[..] };
        let mut prefix = prefix.borrow_mut();
        let admission = prefix.admit_planned_for(required, planned, available, Default::default());
        Ok((Default::default(), planned.to_vec(), admission))
    };
    let drop_all = || prefix.borrow_mut().clear();
    let measure = || {
        let stored = prefix.borrow().resident_bytes();
        driver_memory(std::slice::from_ref(&full.device), stored)
    };
    let (admitted, seen) = crate::glimmer_witness::capture(|| {
        with_small_card(card, || admit_measured(required, admit, drop_all, measure))
    });
    let (.., admitted) = admitted.unwrap();
    let readings: Vec<_> = seen.readings.iter().map(|(bytes, _)| *bytes).collect();
    let kept = snapshots.iter().filter(|(b, _)| admitted.kept.contains(b));
    let needed = required + kept.map(bytes).sum::<u64>();
    let captures = if admitted.kept.len() == snapshots.len() {
        case.captures
    } else {
        &[]
    };
    let ran = full.window(|| full.run(model, Case { captures, ..case }, &mut None));
    let left = prefix.borrow().resident_bytes();
    println!(
        "\nGLIMMER_STREAMED_SHORT {}",
        serde_json::json!({"case": case.name(), "card_bytes": card, "needed_bytes": needed,
            "readings": readings, "earlier_prefix_bytes": earlier, "left_prefix_bytes": left,
            "stores": admitted.kept.len(), "held_before_bytes": ran.reserved,
            "pool_peak_bytes": ran.reserved_peak,
            "margin_bytes": card as i64 - ran.reserved_peak as i64})
    );
    assert_eq!(readings[0], required - POOL_STEP as u64);
    assert!(left < earlier, "nothing was evicted");
    assert!(*readings.last().unwrap() >= needed, "{readings:?}");
    assert!(ran.reserved_peak <= card, "more than the card has");
}

/// Several prompts of 17,161 tokens after each other and pairs at the same time, on five layers of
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
            // The cache never holds the prefixes of the next pair, which ran seven prompts ago.
            let pairs = if case.drafted { 1 } else { PAIRS };
            let together = (0..pairs).map(|pair| {
                let first = IN_TURN + 2 * pair;
                vec![prompt(first % PROMPTS), prompt((first + 1) % PROMPTS)]
            });
            for cases in alone.chain(together) {
                let bytes = judge(&full, &model, &cases, &mut prefix);
                if bytes > 0 {
                    over.push((case.name(), cases[0].nth, bytes));
                }
            }
            assert!(prefix.stats().evicted > 0);
            starts_short(&full, &model, prompt(0), &mut prefix);
        }
    });
    assert!(
        over.is_empty(),
        "the pool took more than the price: {over:?}"
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::stored::glimmer_streamed_prefill_beside_stored_prefixes_stays_inside_its_price_on_cuda");
}
