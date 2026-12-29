use super::*;
use crate::decode::StepRequest;

#[cfg(unix)]
#[path = "../../../../test-support/glimmer_draft_source.rs"]
mod draft_source;

// `check-workspace.py` recognizes a test module by the `cfg(test)` directly above it.
#[cfg(feature = "model-inference-proof")]
#[cfg(test)]
mod lora_layers;
mod streamed;
#[cfg(feature = "cuda")]
mod streamed_price;

fn config() -> ModelConfig {
    ModelConfig::from_json(
        &serde_json::from_str(include_str!(
            "../../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap(),
    )
    .unwrap()
}

/// Reads the source, because it takes a CUDA device. A load gives back idle memory before it reads
/// any weight, so the device that it selects has already done that.
#[test]
fn glimmer_loads_give_idle_memory_back_first() {
    let source = include_str!("../../device.rs");
    let select = "pub(crate) fn select_glimmer_device() -> Result<Device> {";
    let body = source.split_once(select).unwrap().1;
    let body = body.split_once("\n}\n").unwrap().0;
    assert_eq!(body.matches("release_idle_memory(&device);").count(), 1);
    let loads = include_str!("../../provider.rs");
    assert_eq!(loads.matches("select_glimmer_device()").count(), 1);
}

/// Prefixes of 14 units lie two to a block of 33, so the device gets less back than admission counts
/// after the first eviction, and more after the last. Admission evicts, then gives up the snapshot,
/// and refuses only what an empty cache would not hold. It evicts nothing when that cannot help.
#[test]
fn admission_measures_what_an_eviction_gives_back() {
    use core_llm::prefix::{PrefixReuse, PrefixStore};
    const BLOCK: u64 = 33;
    let boundary = PlannedBoundary {
        position: 256,
        kind: PrefixKind::Conversation,
        protected: false,
    };
    let snapshot = [(boundary, 14)];
    let none = &snapshot[..0];
    let one = &snapshot[..];
    // What the reading cannot rise above: nothing, another request that runs, or a budget.
    #[derive(Clone, Copy, PartialEq)]
    enum Limit {
        None,
        Running,
        Budget(u64),
    }
    use Limit::{Budget, Running};
    // (needed, taken by another process after the first reading, prefixes, snapshots, limit,
    // prefixes left, available, whether the snapshot stays)
    for (required, taken, held, items, limit, left, available, kept) in [
        (90, 0, 2, none, Limit::None, 2, 100, false),
        (110, 0, 2, none, Limit::None, 0, 114, false),
        (104, 20, 1, none, Limit::None, 0, 113, false),
        (110, 0, 3, none, Limit::None, 2, 114, false),
        // The first eviction leaves the reading as it is, and the second one raises it.
        (110, 0, 4, none, Limit::None, 2, 114, false),
        (86, 0, 1, one, Limit::None, 1, 100, true),
        (90, 0, 2, one, Limit::None, 0, 114, true),
        (100, 25, 1, one, Limit::None, 0, 108, false),
        (130, 0, 2, none, Limit::None, 0, 133, false),
        (125, 0, 2, one, Limit::None, 0, 128, false),
        (140, 0, 2, one, Limit::None, 2, 100, false),
        // The reading never rises.
        (90, 0, 2, one, Running, 2, 100, false),
        (86, 0, 2, one, Running, 2, 100, true),
        (110, 0, 4, one, Running, 4, 100, false),
        (90, 0, 2, one, Budget(95), 2, 95, false),
        (110, 0, 4, one, Budget(105), 4, 100, false),
        // It rises to the budget, which has no room for the snapshot.
        (104, 0, 4, one, Budget(110), 2, 110, false),
    ] {
        let store = std::cell::RefCell::new(PrefixStore::new(1000));
        for i in 0..held {
            let stored = store
                .borrow_mut()
                .insert(vec![i; 256], PrefixReuse::WholeEntry, 14, ());
            assert!(stored.stored);
        }
        let blocks = |prefixes: usize| BLOCK * prefixes.div_ceil(2) as u64;
        let all = 100 + blocks(held as usize);
        let taken = std::cell::Cell::new((0, taken));
        let budget = match limit {
            Budget(bytes) => Some(bytes),
            _ => None,
        };
        let measure = || {
            let (now, later) = taken.get();
            taken.set((later, later));
            let stored = store.borrow().resident_bytes();
            let usable = all - now - stored;
            let free = if limit == Running {
                100
            } else {
                all - now - blocks(store.borrow().len())
            };
            DriverMemory::new(free, usable, limit != Running, stored, budget)
        };
        let admit = |available, evict| {
            let given_up = gives_up(evict, required, items, available);
            let items = if given_up { none } else { items };
            let admission = store.borrow_mut().admit_planned(required, items, available);
            Ok((Default::default(), items.to_vec(), admission))
        };
        let drop_all = || store.borrow_mut().clear();
        let (.., admission) = admit_measured(required, admit, drop_all, measure).unwrap();
        let got = (
            store.borrow().len(),
            admission.admission.available,
            admission.admission.snapshot,
        );
        assert_eq!(got, (left, available, kept), "{required} beside {held}");
        // What admission relies on after an eviction is there.
        assert!(left == held as usize || available <= measure().unwrap().available);
    }
}

/// Idle memory counts for what an eviction can bring, and never for what is available now.
#[test]
fn a_request_counts_on_the_memory_of_the_driver_alone() {
    let read = |released, stored, budget| {
        let memory = DriverMemory::new(100, 130, released, stored, budget).unwrap();
        (memory.available, memory.most, memory.rises)
    };
    assert_eq!(read(true, 50, None), (100, 180, true));
    assert_eq!(read(true, 0, None), (100, 100, true));
    assert_eq!(read(false, 50, None), (100, 100, false));
    assert_eq!(read(true, 50, Some(120)), (100, 120, false));
    assert_eq!(read(true, 50, Some(90)), (90, 90, false));
    // Counters that contradict each other say that nothing is usable.
    let memory = DriverMemory::new(100, 0, true, 50, None).unwrap();
    assert_eq!((memory.available, memory.most), (100, 150));
}

/// Reads the source, because it takes a CUDA device. Every admission of a Glimmer request reads the
/// memory through `request_memory` or `admit_glimmer`, which leave idle memory out.
#[test]
fn glimmer_requests_count_only_what_the_driver_has() {
    let glimmer = include_str!("../glimmer.rs");
    let rule = "if self.architecture == Architecture::Glimmer && self.model.device().is_cuda() {
            return driver_memory(&devices, 0)";
    assert!(glimmer.contains(rule));
    assert!(
        glimmer.contains("let measure = || driver_memory(&self.model.all_devices(), stored());")
    );
    for (source, direct, admitted) in [(glimmer, 1, 1), (include_str!("../generate.rs"), 0, 1)] {
        assert_eq!(source.matches("request_available_memory").count(), direct);
        assert_eq!(source.matches("self.admit_glimmer(").count(), admitted);
    }
}

/// Reads the source, because opening the scope for real takes a CUDA device and a model. Each entry
/// must bind the scope to a name before its prefill: `let _ =` would end it at once.
#[test]
fn glimmer_requests_keep_their_memory_from_before_the_prefill() {
    let source = include_str!("../generate.rs");
    for (entry, condition, prefill) in [
        (
            "    fn generate_resolving(",
            "let _pool = glimmer .is_some() .then(||",
            "self.glimmer_prefill(",
        ),
        (
            "    fn generate_embedded_batch<",
            "let is_glimmer = self.architecture == Architecture::Glimmer; let _pool = is_glimmer.then(||",
            "self.glimmer_wave_prefill(",
        ),
    ] {
        let body = source.split_once(entry).unwrap().1;
        let body = body.split_once("\n    }\n").unwrap().0;
        let (before, _) = body.split_once(prefill).unwrap();
        let words = before.split_whitespace().collect::<Vec<_>>().join(" ");
        let scope = format!("{condition} glimmer::keep_pool(self.model.device()));");
        assert_eq!(words.matches(&scope).count(), 1, "{entry}");
        assert!(!words.contains("drop(_pool"), "{entry}");
    }
    // No other place prefills a request.
    assert_eq!(source.matches("self.glimmer_prefill(").count(), 1);
    assert_eq!(source.matches("self.glimmer_wave_prefill(").count(), 1);
    // Except for the logits of a prompt, which one function admits and runs.
    let inspection = include_str!("../glimmer.rs");
    let inspection = inspection
        .split_once("fn glimmer_inspection<T>(")
        .unwrap()
        .1;
    let inspection = inspection.split_once("\n    }\n").unwrap().0;
    let (_, run) = inspection.split_once("admit_request_memory").unwrap();
    let words = run.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(words.contains("let _pool = keep_pool(model.device()); run().map_err(|error|"));
    for (source, work) in [
        (include_str!("../../provider.rs"), "self.glimmer_prefill("),
        (
            include_str!("../sequence_logits.rs"),
            "self.glimmer_embeds(",
        ),
    ] {
        let (before, after) = source.split_once("self.glimmer_inspection(").unwrap();
        assert!(!before.contains(work) && after.contains(work), "{work}");
        assert!(!after.contains("self.glimmer_inspection("));
    }
}

#[test]
fn glimmer_streamed_window_is_admitted_once_per_wave() {
    for lanes in [1, 4] {
        let old = wave_bytes(1000, lanes, 1200, None).unwrap();
        let required = wave_bytes(1000, lanes, 1200, Some(1)).unwrap();
        assert_eq!(required - old, 967_888_896 + 5 * 4 * 6656);
        assert_eq!(
            wave_bytes(1000, lanes, 1200, Some(2)),
            Some(required + (required - old))
        );
        let admit = |available| {
            core_llm::admit_request_memory_with_geometry(
                16,
                8,
                g::MAX_POSITION_EMBEDDINGS,
                required,
                available,
            )
        };
        assert!(matches!(
            admit(required - 1),
            Err(CoreError::RequestResourceExhausted(_))
        ));
        assert!(admit(required).is_ok());
    }
}

/// Every state read from the draft context is the one a full prefill leaves.
/// Its rows are synthetic ring writes here: no draft layer runs.
#[test]
fn glimmer_prefill_skips_only_the_draft_rows_nothing_reads() {
    use crate::models::{block_draft::tests::tiny_config, BlockDraftContext};
    let cpu = &candle_core::Device::Cpu;
    let mut cfg = tiny_config(core_llm::BlockDraftFormat::DFlash2);
    cfg.sliding_window = Some(g::SLIDING_WINDOW);
    let keep = cfg.context_rows().unwrap();
    assert_eq!(keep, 2047);
    let append = |ctx: &mut BlockDraftContext, n: usize| {
        let first = ctx.next_position() as usize;
        let shape = (cfg.num_key_value_heads, cfg.head_dim);
        let side = |sign: f32| {
            let rows = (first..first + n)
                .map(|p| sign * (p + 1) as f32)
                .collect::<Vec<_>>();
            let rows = Tensor::from_vec(rows, (1, 1, n, 1), cpu).unwrap();
            vec![rows.broadcast_as((1, shape.0, n, shape.1)).unwrap(); cfg.num_hidden_layers]
        };
        ctx.seed_ring_rows_for_test(&side(1.), &side(-1.)).unwrap();
    };
    let state = |ctx: &BlockDraftContext| {
        let rows = ctx
            .tensors()
            .map(|t| t.flatten_all().unwrap().to_vec1::<f32>().unwrap())
            .collect::<Vec<_>>();
        (ctx.next_position(), ctx.ring_cursor_for_test(), rows)
    };
    // (captures, first media token, prompt, restored prefix, computed rows)
    for (captures, first, prompt, restored, computed) in [
        // Tiles end at multiples of 256; the first that reaches past
        // 17161 - 2047 starts at 59 * 256.
        (&[][..], 17161, 17161, 0, 17161 - 59 * 256),
        (&[], 2303, 2303, 0, 2303 - 256),
        (&[], 2302, 2302, 0, 2302),
        (&[], 2047, 2047, 0, 2047),
        // Each capture reads its own window, and later tiles start from it.
        (
            &[6000],
            9000,
            9000,
            0,
            6000 - 15 * 256 + 9000 - 6000 - 3 * 256,
        ),
        // A boundary past the first media token is not captured.
        (&[6000], 5000, 9000, 0, 9000 - 27 * 256),
        (&[], 9000, 9000, 6500, 9000 - 6500 - 256),
    ] {
        let planned = captures
            .iter()
            .map(|&position| PlannedBoundary {
                position,
                kind: core_llm::PrefixKind::NearTail,
                protected: false,
            })
            .collect::<Vec<_>>();
        let [mut full, mut live] =
            [0; 2].map(|_| BlockDraftContext::new_ring(&cfg, cpu, DType::F32, 0).unwrap());
        for ctx in [&mut full, &mut live] {
            for start in (0..restored).step_by(GLIMMER_BLOCK) {
                append(ctx, GLIMMER_BLOCK.min(restored - start));
            }
        }
        let (mut cursor, mut seen) = (restored, 0);
        while cursor < prompt {
            let end = captures
                .iter()
                .copied()
                .filter(|&p| p > cursor && p <= first)
                .chain([prompt, cursor + GLIMMER_BLOCK])
                .min()
                .unwrap();
            append(&mut full, end - cursor);
            let read_at = draft_read_at(&planned, first, end, prompt);
            if !live.skip_unread(end - cursor, Some(keep), read_at) {
                append(&mut live, end - cursor);
                seen += end - cursor;
            }
            cursor = end;
            assert_eq!(live.next_position(), full.next_position());
            if cursor == prompt || (cursor <= first && captures.contains(&cursor)) {
                assert_eq!(state(&live), state(&full), "prompt {prompt} at {cursor}");
            }
        }
        assert_eq!(seen, computed, "prompt {prompt}, captures {captures:?}");
        // Committed blocks continue from the same ring cursor.
        for ctx in [&mut full, &mut live] {
            append(ctx, 5);
        }
        assert_eq!(state(&live), state(&full), "prompt {prompt} after a commit");
        // Without a window every row stays readable.
        assert!(!live.skip_unread(1, None, usize::MAX));
    }
}

/// [`prefill`] itself, over a target, media tower and draft context side whose
/// operands hold no weights: skipping leaves every state read from the draft
/// context as it is when each tile is appended.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_prefill_leaves_the_draft_context_of_a_prefill_without_skips() {
    use crate::models::{block_draft::tests as fixture, llama, BlockDraftContext};
    let cpu = &candle_core::Device::Cpu;
    let vocab = fixture::TINY_VOCAB;
    let model = llama::tests::recorder_target(vocab, 3).unwrap();
    let tower = crate::models::glimmer_vision::tests::position_tower();
    let rows = fixture::ProductRows::default();
    // The context keeps 299 rows: more than a tile, fewer than two.
    let draft = fixture::context_recorder_draft(300, &rows);
    let proposer = || {
        let context = BlockDraftContext::new_ring(draft.config(), cpu, DType::F32, 0).unwrap();
        let mut proposer = BlockDraftProposer::for_causal(&draft, &model);
        proposer.begin_with_context_for_test(context);
        proposer
    };
    let state = |ctx: &BlockDraftContext| {
        let tensors = ctx
            .tensors()
            .map(|t| t.flatten_all().unwrap().to_vec1::<f32>().unwrap())
            .collect::<Vec<_>>();
        (ctx.next_position(), ctx.ring_cursor_for_test(), tensors)
    };
    let grid = g::Grid::new(24 * 14, 24 * 14, false).unwrap();
    let image = core_llm::ImageRef::new(1, 1, vec![9, 80, 200]).unwrap();
    // 144 image tokens at 700, then 576 at 900.
    let large = g::Grid::new(48 * 14, 48 * 14, false).unwrap();
    assert_eq!((grid.tokens(), large.tokens()), (144, 576));
    let media = [(grid, 700..844), (large, 900..1476)].map(|(grid, tokens)| g::Media {
        grid,
        frames: [&image, &image],
        tokens,
    });
    // (media, captures, prompt, end of each tile, appended tiles)
    for (media, captures, prompt, ends, appended) in [
        (
            &[][..],
            &[][..],
            1000,
            &[256, 512, 768, 1000][..],
            &[2, 3][..],
        ),
        // The tile after a capture is judged by the next read, not by that capture.
        (
            &[],
            &[600],
            1200,
            &[256, 512, 600, 856, 1112, 1200],
            &[1, 2, 4, 5],
        ),
        // The prompt ends in media tiles. No boundary past the first is captured.
        (
            &media[..],
            &[700, 1000],
            1476,
            &[256, 512, 700, 844, 900, 1156, 1412, 1476],
            &[1, 2, 6, 7],
        ),
        (
            &media[..],
            &[600],
            1600,
            &[256, 512, 600, 700, 844, 900, 1156, 1412, 1476, 1600],
            &[1, 2, 7, 8, 9],
        ),
    ] {
        let ids = (0..prompt)
            .map(|i| (i * i + i / 7) as i32 % vocab as i32)
            .collect::<Vec<_>>();
        let planned = captures
            .iter()
            .map(|&position| PlannedBoundary {
                position,
                kind: core_llm::PrefixKind::NearTail,
                protected: false,
            })
            .collect::<Vec<_>>();
        let (mut live, mut full) = (proposer(), proposer());
        let mut features = Vec::new();
        rows.lock().unwrap().clear();
        let (_, _, boundaries, _) = prefill(
            &model,
            &mut model.new_step_cache(),
            0,
            &ids,
            media,
            Some(&tower),
            &planned,
            false,
            Some(&mut features),
            Some(&mut live),
        )
        .unwrap();
        let starts = [&[0], &ends[..ends.len() - 1]].concat();
        let tiles = appended.iter().map(|&i| ends[i] - starts[i]);
        assert_eq!(*rows.lock().unwrap(), tiles.collect::<Vec<_>>(), "{ends:?}");

        // The same tiles, each read at its own end, so none can be skipped.
        let embeds = model
            .embed(&crate::primitives::input_ids(&ids, cpu).unwrap())
            .unwrap();
        let mut parts = Vec::new();
        let mut cursor = 0;
        for (m, features) in media.iter().zip(&features) {
            parts.push(embeds.narrow(1, cursor, m.tokens.start - cursor).unwrap());
            parts.push(features.unsqueeze(0).unwrap());
            cursor = m.tokens.end;
        }
        parts.push(embeds.narrow(1, cursor, prompt - cursor).unwrap());
        let embeds = Tensor::cat(&parts, 1).unwrap();
        let mut cache = model.new_step_cache();
        let mut captured = Vec::new();
        for (&start, &end) in starts.iter().zip(ends) {
            let tile = embeds.narrow(1, start, end - start).unwrap();
            let (_, taps) = model
                .prefill_tapped_tile(&tile, &mut cache, full.tap_layers())
                .unwrap();
            full.append_glimmer_tile(start..end, Some(&taps), end)
                .unwrap();
            let first = media.first().map_or(prompt, |m| m.tokens.start);
            if end <= first && captures.contains(&end) {
                full.capture_glimmer_boundary().unwrap();
                captured.push(end);
            }
        }
        assert_eq!(boundaries.len(), captured.len());
        let snapshots = [&mut live, &mut full].map(|p| {
            p.take_captured_all()
                .iter()
                .map(|snap| {
                    assert_eq!(snap.rows(), 299);
                    state(&draft.restore_context(snap).unwrap())
                })
                .collect::<Vec<_>>()
        });
        assert_eq!(snapshots[0].len(), captured.len());
        assert!(snapshots[0] == snapshots[1], "captures of {ends:?}");
        let same = |live: &BlockDraftProposer<'_>, full: &BlockDraftProposer<'_>| {
            state(live.context().unwrap()) == state(full.context().unwrap())
        };
        assert!(same(&live, &full), "prompt end of {ends:?}");
        // A verified block's rows continue both contexts from the same slot.
        let width = draft.config().tap_width();
        let kept = (0..5 * width).map(|i| (i as f32 * 0.3).cos());
        let kept = Tensor::from_iter(kept, cpu)
            .unwrap()
            .reshape((1, 5, width))
            .unwrap();
        for proposer in [&mut live, &mut full] {
            proposer
                .commit(0, &[], Some(&kept), prompt as i32 + 1)
                .unwrap();
        }
        assert!(same(&live, &full), "commit after {ends:?}");
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::glimmer_prefill_leaves_the_draft_context_of_a_prefill_without_skips");
}

/// Snapshots stay between whole tiles, and none that a multi-turn chat relies on is lost.
#[test]
fn glimmer_snapshots_stay_on_the_tile_grid() {
    let candidates = BoundaryCandidates {
        document: Some(700),
        shared_root: Some(300),
        prev_message: Some(255),
        conversation_end: Some(1190),
        conversation_lasts: true,
    };
    let on_grid = tile_boundaries(candidates);
    assert_eq!(on_grid.document, Some(512));
    assert_eq!(on_grid.shared_root, Some(256));
    assert_eq!(on_grid.prev_message, None);
    assert_eq!(on_grid.conversation_end, Some(1024));
    assert!(on_grid.conversation_lasts);

    let plan = |prompt: usize, policy, root: Option<usize>, end: usize| {
        let candidates = tile_boundaries(BoundaryCandidates {
            shared_root: root,
            conversation_end: Some(end),
            ..Default::default()
        });
        let plan = core_llm::plan_prefix_boundaries_with_exact(
            prompt,
            0,
            PrefixReuse::WholeEntry,
            policy,
            candidates,
            TILE_NEAR_TAIL,
            |_| false,
        );
        let captures = plan.captures.iter();
        captures
            .map(|b| (b.position, b.kind, b.protected))
            .collect::<Vec<_>>()
    };
    use core_llm::PrefixKind::{Conversation, NearTail, SharedRoot};
    let (auto, off) = (
        PrefixCheckpointPolicy::auto(),
        PrefixCheckpointPolicy::off(),
    );
    assert_eq!(plan(1200, off, None, 1190), [(1024, Conversation, false)]);
    assert_eq!(plan(200, auto, Some(100), 190), []);
    // A system prompt in the tile where the conversation ends keeps its protection.
    assert_eq!(
        plan(1200, auto, Some(1100), 1190),
        [(1024, SharedRoot, true)]
    );
    // The only message of a request is no shared root.
    assert_eq!(
        plan(1200, auto, Some(1190), 1190),
        [(1024, Conversation, false)]
    );
    // The snapshot near the end of a long new message.
    assert_eq!(
        plan(3000, auto, Some(300), 700),
        [
            (256, SharedRoot, true),
            (512, Conversation, false),
            (2816, NearTail, false)
        ]
    );
}

/// What the reuse checks of the proofs expect of their recorded prompts.
#[test]
fn glimmer_reference_prompts_have_the_expected_whole_tiles() {
    let inputs: Value = serde_json::from_str(include_str!(
        "../../../../testdata/glimmer/reference_inputs.json"
    ))
    .unwrap();
    for (name, reuse) in [
        ("short", None),
        ("image", None),
        ("window", Some(WINDOW_REUSE)),
    ] {
        let mut cases = inputs.as_array().unwrap().iter();
        let case = cases.find(|c| c["name"] == name).unwrap();
        let ids: Vec<u32> = serde_json::from_value(case["input_ids"].clone()).unwrap();
        // The conversation ends before the header of the answer.
        let answer = ids.iter().rposition(|&id| id == g::START).unwrap();
        let candidates = tile_boundaries(BoundaryCandidates {
            conversation_end: Some(answer),
            ..Default::default()
        });
        for policy in [
            PrefixCheckpointPolicy::auto(),
            PrefixCheckpointPolicy::off(),
        ] {
            let plan = core_llm::plan_prefix_boundaries_with_exact(
                ids.len(),
                0,
                PrefixReuse::WholeEntry,
                policy,
                candidates,
                TILE_NEAR_TAIL,
                |_| false,
            );
            let captures = plan.captures.iter().map(|b| b.position);
            assert_eq!(
                captures.collect::<Vec<_>>(),
                Vec::from_iter(reuse),
                "{name}"
            );
        }
    }
}

/// Restore `snapshot` of the prompt `ids` through a prefix cache, and return the tokens reused.
fn restore(ids: &[i32], snapshot: Boundary, cache: &mut StepKvCache) -> usize {
    let mut prefix = PrefixCache::with_budget(1 << 30);
    let stop = crate::decode::FinishReason::MaxTokens;
    let kept = vec![snapshot];
    prefix.store_boundary_snapshots_for_adapter_with_draft(None, ids, stop, kept, &[], &[], None);
    let restored = prefix.restore_into(cache, ids, false).unwrap();
    restored.map_or(0, |r| r.reused)
}

/// A prompt ends its tiles at the same positions whether its prefill starts empty, takes
/// snapshots, continues any of them or feeds a draft. That holds for every tile after an
/// image too.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_tiles_do_not_depend_on_the_prefix_cache() {
    use crate::models::block_draft::{tests as fixture, BlockDraftContext};
    use crate::models::llama::tests as llama;
    let calls = llama::Calls::default();
    let model = llama::glimmer_recorder(&calls, 3).unwrap();
    let tower = crate::models::glimmer_vision::tests::position_tower();
    let draft = fixture::context_recorder_draft(300, &Default::default());
    let image = core_llm::ImageRef::new(1, 1, vec![9, 80, 200]).unwrap();
    let media = [g::Media {
        grid: g::Grid::new(48 * 14, 48 * 14, false).unwrap(),
        frames: [&image, &image],
        tokens: 700..1276,
    }];
    for (prompt, media, sizes) in [
        (512, &[][..], &[256, 256][..]),
        (700, &[], &[256, 256, 188]),
        (1600, &media, &[256, 256, 188, 256, 256, 64, 256, 68]),
    ] {
        let ids = (0..prompt).map(|i| i % 31).collect::<Vec<i32>>();
        let on_grid = tile_boundaries(BoundaryCandidates {
            shared_root: Some(300),
            conversation_end: Some(ids.len().min(700) - 1),
            ..Default::default()
        });
        let planned = [on_grid.shared_root, on_grid.conversation_end]
            .into_iter()
            .flatten()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|position| PlannedBoundary {
                position,
                kind: core_llm::PrefixKind::Conversation,
                protected: false,
            })
            .collect::<Vec<_>>();
        let run = |cache: &mut StepKvCache, at, planned: &[PlannedBoundary], drafted: bool| {
            let context = BlockDraftContext::new_ring(
                draft.config(),
                &candle_core::Device::Cpu,
                DType::F32,
                0,
            );
            let mut proposer = BlockDraftProposer::for_causal(&draft, &model);
            proposer.begin_with_context_for_test(context.unwrap());
            let (_, _, kept, _) = prefill(
                &model,
                cache,
                at,
                &ids,
                media,
                Some(&tower),
                planned,
                false,
                None,
                drafted.then_some(&mut proposer),
            )
            .unwrap();
            assert_eq!(cache.offset(), prompt);
            assert_eq!(kept.len(), planned.len());
            let rows = llama::recorded_rows(&calls);
            assert_eq!(rows[8], ("head", vec![1]));
            // Each tile passes three layers.
            let tiles: Vec<_> = rows[0].1.chunks(3).map(|t| t[0]).collect();
            (tiles, kept)
        };
        let new = || model.new_step_cache();
        assert_eq!(run(&mut new(), 0, &[], false).0, sizes, "{prompt} cold");
        assert_eq!(run(&mut new(), 0, &[], true).0, sizes, "{prompt} drafted");
        let (tiles, kept) = run(&mut new(), 0, &planned, false);
        assert_eq!(tiles, sizes, "{prompt} with snapshots");
        for snapshot in kept {
            let (at, mut warm) = (snapshot.len(), new());
            assert_eq!(restore(&ids, snapshot, &mut warm), at);
            let (tiles, _) = run(&mut warm, at, &[], false);
            assert_eq!(tiles, sizes[at / GLIMMER_BLOCK..], "{prompt} from {at}");
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::glimmer_tiles_do_not_depend_on_the_prefix_cache");
}

/// The first layers of the shipped model, but with this window. The fourth is global.
fn first_layers(count: usize, window: usize) -> ModelConfig {
    let mut cfg = config();
    cfg.num_layers = count;
    let mut types = vec!["sliding_attention"; count];
    types[3] = "full_attention";
    let schedule = serde_json::json!({"sliding_window": window, "layer_types": types});
    cfg.uniform_sliding = core_llm::model_config::UniformSlidingAttention::from_json(
        &schedule,
        Architecture::Glimmer,
        count,
    )
    .unwrap()
    .map(Box::new);
    cfg
}

/// The shape and random weights of a small Glimmer decoder: three local layers, whose window of 40
/// tokens wraps on a long prompt, and a global one.
fn synthetic() -> (ModelConfig, std::collections::HashMap<String, Tensor>) {
    let mut cfg = first_layers(4, 40);
    cfg.num_heads = 4;
    cfg.head_dim = 16;
    cfg.hidden_size = 64;
    let tensors = synthetic_weights(&mut cfg);
    (cfg, tensors)
}

/// Random weights for the layers and heads of `cfg`, which gets a narrow MLP and a small
/// vocabulary.
fn synthetic_weights(cfg: &mut ModelConfig) -> std::collections::HashMap<String, Tensor> {
    use crate::primitives::sampler::{SplitMix64, TokenRng};
    cfg.intermediate_size = 96;
    cfg.vocab_size = 128;
    let mut rng = SplitMix64::new(7689);
    weights_of(cfg, |dims, scale| {
        let values = (0..dims.iter().product()).map(|_| (2. * rng.next_f32() - 1.) * scale);
        let values = Tensor::from_iter(values, &candle_core::Device::Cpu).unwrap();
        values.reshape(dims).unwrap()
    })
}

/// The decoder tensors of `cfg`, each from `make(shape, scale)`.
fn weights_of(
    cfg: &ModelConfig,
    mut make: impl FnMut(&[usize], f32) -> Tensor,
) -> std::collections::HashMap<String, Tensor> {
    let [h, inter, vocab] =
        [cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size].map(|n| n as usize);
    let mut tensors = std::collections::HashMap::from([
        (
            "model.language_model.embed_tokens.weight".into(),
            make(&[vocab, h], 1.),
        ),
        ("model.language_model.norm.weight".into(), make(&[h], 0.1)),
        ("lm_head.weight".into(), make(&[vocab, h], 0.5)),
    ]);
    let [q, kv] = [cfg.num_heads, cfg.num_kv_heads].map(|heads| (heads * cfg.head_dim) as usize);
    for layer in 0..cfg.num_layers {
        for (name, dims) in [
            ("input_layernorm", &[h][..]),
            ("post_attention_layernorm", &[h]),
            ("pre_feedforward_layernorm", &[h]),
            ("post_feedforward_layernorm", &[h]),
            ("self_attn.q_proj", &[q, h]),
            ("self_attn.k_proj", &[kv, h]),
            ("self_attn.v_proj", &[kv, h]),
            ("self_attn.gate_proj", &[q, h]),
            ("self_attn.o_proj", &[h, q]),
            ("mlp.gate_proj", &[inter, h]),
            ("mlp.up_proj", &[inter, h]),
            ("mlp.down_proj", &[h, inter]),
        ] {
            let key = format!("model.language_model.layers.{layer}.{name}.weight");
            tensors.insert(key, make(dims, 0.3));
        }
    }
    tensors
}

/// On a small model of random weights in the BF16 mode, computed in FP32 because the CPU has
/// no BF16 product, a sequence of a wave gets the cached keys and values, the first logits
/// and the sampled tokens of its single request, whichever sequences join it, retire before
/// it or fail to prefill. So does a request that continues a cached prefix.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_synthetic_waves_match_single_requests() {
    use crate::decode::{batch::PrefilledWave, BatchRequest, CancelFlag};
    use crate::primitives::sampler::{sample, SplitMix64};
    let cpu = &candle_core::Device::Cpu;
    let (cfg, tensors) = synthetic();
    let weights = Weights::from_map(tensors, cpu.clone());
    let model = CausalLm::from_weights_dtype(&weights, "", cfg, None, DType::F32).unwrap();
    assert!(model.decodes_waves_in_fixed_order());
    let tower = crate::models::glimmer_vision::tests::position_tower();

    let image = core_llm::ImageRef::new(1, 1, vec![9, 80, 200]).unwrap();
    let late = [g::Media {
        grid: g::Grid::new(24 * 14, 24 * 14, false).unwrap(),
        frames: [&image, &image],
        tokens: 300..444,
    }];
    // (prompt tokens, media, cached prefixes, budget)
    let cases = [
        (620, &[][..], &[256, 512][..], 9),
        (90, &[], &[], 12),
        (690, &late, &[256], 5),
    ];
    let requests = cases.map(|(tokens, _, _, budget)| BatchRequest {
        prompt_ids: (0..tokens)
            .map(|i| (i * i + i / 7 + tokens) % 128)
            .collect(),
        sampling: SamplingParams {
            temperature: 1.,
            ..Default::default()
        },
        seed: Some(tokens as u64),
        max_new_tokens: budget,
        stop_tokens: Vec::new(),
    });
    let values = |t: &Tensor| {
        let t = t.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
        t.to_vec1::<f32>().unwrap()
    };
    // All that a prefill leaves behind.
    let left = |logits: &Tensor, cache: &StepKvCache, prompt: usize| {
        let mut left = vec![values(logits)];
        for layer in 0..4 {
            let (k, v) = cache.layer_kv(layer).unwrap().unwrap();
            // A sequence of a wave may hold padding before its own keys.
            let n = k.dim(2).unwrap();
            let own = n.min(prompt);
            let [k, v] = [k, v].map(|t| t.narrow(2, n - own, own).unwrap());
            left.extend([values(&k), values(&v)]);
        }
        left
    };
    // The prefill of one request from position `at` on, with a snapshot at each of `planned`.
    let run = |case: usize, cache: &mut StepKvCache, at, planned: &[usize]| {
        let planned = planned.iter().map(|&position| PlannedBoundary {
            position,
            kind: core_llm::PrefixKind::Conversation,
            protected: false,
        });
        let (logits, _, snapshots, _) = prefill(
            &model,
            cache,
            at,
            &requests[case].prompt_ids,
            cases[case].1,
            Some(&tower),
            &planned.collect::<Vec<_>>(),
            false,
            None,
            None,
        )
        .unwrap();
        let left = left(&logits, cache, requests[case].prompt_ids.len());
        (logits, left, snapshots)
    };
    let single = [0, 1, 2].map(|case| {
        let request = &requests[case];
        let mut cache = model.new_static_cache(700).unwrap();
        let (mut logits, left, _) = run(case, &mut cache, 0, &[]);
        let mut storing = model.new_static_cache(700).unwrap();
        let (_, stored, snapshots) = run(case, &mut storing, 0, cases[case].2);
        assert!(stored == left, "{case} with snapshots");
        assert_eq!(snapshots.len(), cases[case].2.len());
        for snapshot in snapshots {
            let (at, mut warm) = (snapshot.len(), model.new_static_cache(700).unwrap());
            assert_eq!(restore(&request.prompt_ids, snapshot, &mut warm), at);
            assert!(run(case, &mut warm, at, &[]).1 == left, "{case} from {at}");
        }
        let mut history = request.prompt_ids.clone();
        let params = request.sampling.for_prompt(history.len());
        let mut rng = SplitMix64::new(request.seed.unwrap());
        for step in 1.. {
            let token = sample(&logits, &history, &params, &mut rng, None).unwrap();
            history.push(token);
            if step == request.max_new_tokens {
                break;
            }
            let next = StepRequest::last(&history[history.len() - 1..]);
            logits = model.forward_step(&mut cache, next).unwrap().logits;
        }
        (left, history.split_off(request.prompt_ids.len()))
    });
    // The sequences of each wave, and the one that fails to prefill.
    for (wave, fails) in [
        (&[0, 1, 2][..], None),
        (&[2, 1], None),
        (&[1], None),
        (&[1, 0, 2, 1], Some(2)),
    ] {
        let lanes: Vec<_> = wave.iter().map(|&case| requests[case].clone()).collect();
        let cancel = CancelFlag::new();
        let mut tiles = wave
            .iter()
            .map(|&case| Tiles::new(&requests[case].prompt_ids, cases[case].1, 0).unwrap())
            .collect::<Vec<_>>();
        let mut next = |i: usize, start: usize| {
            if fails == Some(i) && start > 0 {
                return Ok(None);
            }
            Ok(tiles[i].next(&model, Some(&tower), &[], None).unwrap())
        };
        let prefilled = PrefilledWave::new(&model, &lanes, &mut next, &[], &cancel).unwrap();
        for (i, &case) in wave.iter().enumerate().filter(|(i, _)| fails != Some(*i)) {
            let (logits, own) = prefilled.lane_for_test(i);
            let own = left(logits, &own, requests[case].prompt_ids.len());
            assert!(own == single[case].0, "prefill {i} of {wave:?}");
        }
        let outcome = prefilled
            .decode(&model, &[], &cancel, &mut |_, _| {}, &mut [])
            .unwrap();
        for (i, (&case, out)) in wave.iter().zip(&outcome.outputs).enumerate() {
            let tokens = if fails == Some(i) {
                &[][..]
            } else {
                &single[case].1
            };
            assert_eq!(out.tokens, tokens, "sequence {i} of {wave:?}");
        }
    }
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::glimmer_synthetic_waves_match_single_requests");
}

#[test]
fn glimmer_keeps_drafts_within_context_and_local_block() {
    let lookup = |drafts| DecodeRoute::Engine {
        proposer: ProposerKind::PromptLookup,
        drafts,
    };
    let fit = |room| fit_decode_route(lookup(5), 9, g::MAX_POSITION_EMBEDDINGS - 32 - room, 32);
    assert_eq!(fit(0), (DecodeRoute::PLAIN_ENGINE, 0));
    assert_eq!(fit(2), (lookup(2), 2));
    assert_eq!(fit(7), (lookup(5), 7));
    assert_eq!(fit(9), (lookup(5), 9));
    let block = GLIMMER_BLOCK as u32;
    assert_eq!(
        fit_decode_route(lookup(block), block, 1, 32),
        (lookup(block - 1), block - 1)
    );
}

/// Only `auto`'s prompt lookup is withdrawn, and only for want of memory. An explicit proposer keeps
/// its refusal.
#[test]
fn glimmer_auto_goes_on_without_prompt_lookup_that_does_not_fit() {
    use core_llm::{BlockDraftFamily as Family, Speculative};
    let refused = core_llm::admit_request_memory_with_geometry(8, 8, 4096, 2, 1).unwrap_err();
    let withdraws = |mode, route, error: &CoreError| {
        withdraws_auto_prompt_lookup(Family::Glimmer, mode, route, error)
    };
    let (auto, lookup) = (Speculative::Auto, ProposerKind::PromptLookup);
    assert!(withdraws(auto, lookup, &refused));
    let asked = |proposer| Speculative::proposer(proposer, 4);
    let explicit = asked(SpeculativeProposer::PromptLookup);
    assert!(!withdraws(explicit, lookup, &refused));
    let explicit = asked(SpeculativeProposer::BlockDraft);
    assert!(!withdraws(explicit, ProposerKind::BlockDraft, &refused));
    assert!(!withdraws(auto, ProposerKind::None, &refused));
    let other = CoreError::InvalidRequest("context".into());
    assert!(!withdraws(auto, lookup, &other));
    let family = |family| withdraws_auto_prompt_lookup(family, auto, lookup, &refused);
    assert!(family(Family::Qwen4) && family(Family::Gemma4));
    assert!(!family(Family::Qwen35));
}

#[test]
fn glimmer_published_layout_and_block_capacity() {
    let cfg = config();
    assert_eq!(cfg.architecture, Architecture::Glimmer);
    assert_eq!(cfg.num_layers, 52);
    assert_eq!(cfg.num_heads, 32);
    assert_eq!((cfg.num_kv_heads, cfg.head_dim), (2, 128));
    assert_eq!(cfg.rope_theta, g::ROPE_THETA as f32);
    assert_eq!(cfg.final_logit_softcap, Some(20.));
    assert!(!cfg.tie_word_embeddings);
    let ctx = 1 << 20;
    assert_eq!(cfg.max_position_embeddings, ctx as i32);
    let layout =
        crate::models::llama::kv_layout_for_config(&cfg, DType::BF16, &vec![Device::Cpu; 52]);
    for (i, layer) in layout.layers.iter().enumerate() {
        assert_eq!(
            layer.as_ref().unwrap().retention,
            (i % 4 != 3).then_some((2048, GLIMMER_BLOCK))
        );
    }
    assert_eq!(layout.static_bytes(2048), 52 * 2048 * 1024);
    assert_eq!(
        layout.static_bytes(ctx),
        (13 * ctx + 39 * (2047 + GLIMMER_BLOCK)) * 1024
    );
    let desc = descriptor_for(&cfg, &Device::Cpu);
    let cap = desc.capabilities;
    assert!(
        cap.supports_vision
            && cap.supports_video
            && cap.supports_tools
            && cap.always_on_reasoning
            && cap.supports_reasoning_effort
            && !cap.supports_thinking
    );
    assert_eq!(cap.max_context_tokens, ctx);
    assert!(!cap.supports_lora_adapter);
}

#[test]
fn glimmer_strict_headers_and_sequential_staging_use_the_same_tensor_set() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let config: Value = serde_json::from_str(include_str!(
        "../../../../../contracts/core-llm/src/glimmer/config.json"
    ))
    .unwrap();
    for (name, text) in [
        (
            "config.json",
            include_str!("../../../../../contracts/core-llm/src/glimmer/config.json"),
        ),
        (
            "generation_config.json",
            include_str!("../../../../../contracts/core-llm/src/glimmer/generation_config.json"),
        ),
        (
            "processor_config.json",
            include_str!("../../../../../contracts/core-llm/src/glimmer/processor_config.json"),
        ),
    ] {
        std::fs::write(dir.join(name), text).unwrap();
    }
    let load = LoadSpec::dense(dir.display().to_string())
        .with_adapter_spec(core_llm::LlmAdapterSpec::from_source("unused"));
    assert!(matches!(
        admission::validated_adapter_for_load(&load),
        Err(CoreError::Load(message)) if message.contains("adapter source") && message.contains("does not exist")
    ));
    let streamed = load
        .clone()
        .with_layer_residency(core_llm::LayerResidency::Sequential);
    admission::validate_sequential_layer_residency(&streamed).unwrap();
    assert!(
        matches!(admission::validated_adapter_for_load(&streamed),Err(CoreError::Load(message)) if message.contains("adapter source"))
    );
    let write_header = |name: &str, header: &Value| {
        let mut bytes = serde_json::to_vec(header).unwrap();
        let mut data = (bytes.len() as u64).to_le_bytes().to_vec();
        data.append(&mut bytes);
        std::fs::write(dir.join(name), data).unwrap();
    };
    let mut header = serde_json::Map::new();
    let (mut offset, mut vision, mut trunk, mut layer) = (0u64, 0u64, 0u64, 0u64);
    for (name, (dtype, shape)) in g::Config::parse(&config).unwrap().tensors() {
        let bytes = shape.iter().product::<usize>() as u64 * 2;
        if crate::models::glimmer_vision::is_vision(&name) {
            vision += bytes;
        } else if name.starts_with("model.language_model.layers.0.") {
            layer += bytes;
        } else if !name.contains(".layers.") {
            trunk += bytes;
        }
        header.insert(
            name,
            serde_json::json!({"dtype":dtype,"shape":shape,"data_offsets":[offset,offset+bytes]}),
        );
        offset += bytes;
    }
    assert_eq!(offset, 59_553_253_376);
    assert_eq!(LAYER_BYTES as u64, layer);
    assert_eq!(offset, vision + trunk + 52 * layer);
    let mut header = Value::Object(header);
    write_header("model.safetensors", &header);
    assert!(validate_snapshot(&config, dir, true, false).is_ok());
    assert!(matches!(
        validate_snapshot(&config, dir, false, false),
        Err(CoreError::Unsupported(_))
    ));
    assert!(matches!(
        validate_snapshot(&config, dir, true, true),
        Err(CoreError::Unsupported(_))
    ));
    let (resident, staging) = admission::window_bytes_filtered(
        &admission::snapshot_shards(dir).unwrap(),
        true,
        false,
        1,
        crate::models::glimmer_vision::is_vision,
    )
    .unwrap();
    assert_eq!(resident, trunk + layer);
    assert_eq!(staging, trunk.max(layer));
    let gate = "model.language_model.layers.0.self_attn.gate_proj.weight";
    write_header(
        "unexpected.safetensors",
        &serde_json::json!({gate:header[gate]}),
    );
    let error = validate_snapshot(&config, dir, true, false).unwrap_err();
    assert!(error.to_string().contains("duplicate tensor"));
    std::fs::remove_file(dir.join("unexpected.safetensors")).unwrap();
    header[gate]["shape"] = serde_json::json!([32, 6656]);
    write_header("model.safetensors", &header);
    assert!(validate_snapshot(&config, dir, true, false).is_err());
}

#[path = "../../../../test-support/glimmer_native.rs"]
mod glimmer_native;
mod native;
#[path = "../../../../test-support/glimmer_quant_native.rs"]
mod quant_native;
#[path = "../../../../test-support/glimmer_reference.rs"]
mod reference;
#[cfg(feature = "model-inference-proof")]
mod softmax;
#[cfg(feature = "model-inference-proof")]
pub(super) mod workspace;
use crate::models::glimmer_vision::Vision;
use reference::{Case, Reference};

fn verify_forward(case: &Case, model: &CausalLm, vision: &Vision, p: &g::Prompt<'_>) {
    verify_rows(case, model, vision, p, None)
}

fn verify_rows(
    case: &Case,
    model: &CausalLm,
    vision: &Vision,
    p: &g::Prompt<'_>,
    proof: Option<native::Rows<'_>>,
) {
    #[cfg(feature = "cuda")]
    {
        crate::device::require_glimmer_math(model.device()).unwrap();
        let expected = if model.glimmer_mode() == GlimmerMode::CandleQ8W8A16 {
            crate::device::W8A16_WORKSPACE_BYTES
        } else {
            0
        };
        let cuda = model.device().as_cuda_device().unwrap().clone();
        assert_eq!(cuda.matmul_workspace_bytes(), expected);
    }
    const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
    let mut tapped: [Vec<f32>; 5] = Default::default();
    let mut observe = |hidden: Tensor| {
        assert!(hidden.device().is_cuda());
        assert_eq!(hidden.dims(), [1, 1, TAPS.len() * g::HIDDEN_SIZE]);
        for (i, rows) in tapped.iter_mut().enumerate() {
            rows.extend(
                sequence_logits::values(
                    &hidden
                        .narrow(2, i * g::HIDDEN_SIZE, g::HIDDEN_SIZE)
                        .unwrap(),
                )
                .unwrap(),
            );
        }
    };
    let ids = p.ids.iter().map(|&id| id as i32).collect::<Vec<_>>();
    let n = ids.len() + case.forced_ids.len();
    let mut cache = model.new_static_cache(n).unwrap();
    let mut features = Vec::new();
    let ranges = p
        .media
        .iter()
        .map(|m| [m.tokens.start, m.tokens.end])
        .collect::<Vec<_>>();
    let mut positions = Vec::with_capacity(n);
    // Retain exactly the last natural text chunk for the tapped forward.
    // The preceding text and media run through ordinary bounded prefill.
    let split = if proof.is_some() {
        let first = p.media.last().map_or(0, |m| m.tokens.end);
        assert!(first < ids.len());
        first + (ids.len() - first - 1) / GLIMMER_BLOCK * GLIMMER_BLOCK
    } else {
        ids.len()
    };
    let prefix = (split != 0).then(|| {
        prefill(
            model,
            &mut cache,
            0,
            &ids[..split],
            &p.media,
            Some(vision),
            &[],
            false,
            Some(&mut features),
            None,
        )
        .unwrap()
        .0
    });
    let logits = if proof.is_some() {
        assert_eq!(
            cache.glimmer_packed_tier(),
            model.packed_glimmer_cache().map(|c| c.tier())
        );
        let step = model
            .forward_step_tapped(
                &mut cache,
                StepRequest::last(&ids[split..])
                    .as_prefill()
                    .with_hidden(true),
                Some((&TAPS, Some(1))),
            )
            .unwrap();
        observe(step.hidden.unwrap());
        step.logits
    } else {
        prefix.unwrap()
    };
    assert_eq!(cache.offset() as usize, ids.len());
    positions.extend(0..cache.offset() as u32);
    let row = |t: &Tensor| {
        assert_eq!(t.dims(), [1, model.config().vocab_size as usize]);
        assert!(t.device().is_cuda());
        sequence_logits::values(t).unwrap()
    };
    let mut observed = row(&logits);
    for &id in &case.forced_ids {
        positions.push(cache.offset() as u32);
        let token = [id as i32];
        let req = StepRequest::last(&token);
        let step = if proof.is_some() {
            let step = model
                .forward_step_tapped(&mut cache, req.with_hidden(true), Some((&TAPS, Some(1))))
                .unwrap();
            observe(step.hidden.clone().unwrap());
            step
        } else {
            model.forward_step(&mut cache, req).unwrap()
        };
        observed.extend(row(&step.logits));
    }
    assert_eq!(cache.offset() as usize, n);
    case.verify_inputs(&p.ids, &positions, &ranges).unwrap();
    #[cfg(feature = "model-inference-proof")]
    if crate::models::llama::glimmer_components::record_w4a16(&observed, TAPS, &tapped)
        || workspace::record(case, &observed, TAPS, &tapped)
        || softmax::record(case, &observed, TAPS, &tapped)
        || crate::glimmer_witness::w8_adapter::record(&case.name, &observed, TAPS, &tapped)
    {
        return;
    }
    #[cfg(feature = "model-inference-proof")]
    if crate::models::llama::glimmer_components::active() {
        crate::models::llama::glimmer_components::capture_logits(&observed);
        return;
    }
    let mut projected = Vec::new();
    for tensor in features {
        assert!(tensor.device().is_cuda());
        assert_eq!(tensor.dims()[1], model.config().hidden_size as usize);
        projected.extend(sequence_logits::values(&tensor).unwrap());
    }
    if let Some(proof) = proof {
        proof
            .record_inputs(case, &p.ids, &positions, &ranges)
            .unwrap();
        proof.write_rows(case, "logits", &observed).unwrap();
        if !projected.is_empty() {
            proof.write_rows(case, "projection", &projected).unwrap();
        }
        for (tap, rows) in TAPS.into_iter().zip(tapped) {
            proof.write_rows(case, &format!("tap{tap}"), &rows).unwrap();
        }
    } else {
        case.verify_projection(&projected).unwrap();
        case.verify_logits(&observed).unwrap();
    }
}

// The synthetic checkpoint intentionally has no tokenizer. Use the same
// frame-pair and patch processing with reserved IDs in its 256-token vocabulary.
fn check_tiny(dir: &Path, device: &Device) {
    let reference = Reference::load(dir, dir).unwrap();
    let mut cfg = config();
    cfg.num_layers = 4;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 16;
    cfg.hidden_size = 96;
    cfg.intermediate_size = 192;
    cfg.vocab_size = 256;
    let weights = Weights::from_dir(dir, device).unwrap();
    let model = CausalLm::from_weights_dtype(&weights, "", cfg, None, DType::BF16).unwrap();
    let tower = Vision::from_weights(&weights, 2, &[false, false, false, true]).unwrap();
    for case in &reference.cases {
        let attachments = case
            .media
            .iter()
            .map(|m| m.content().unwrap())
            .collect::<Vec<_>>();
        let mut p = g::Prompt {
            ids: case.input_ids.clone(),
            media: Vec::new(),
        };
        for content in &attachments {
            let (frames, video) = match content {
                Content::Image(img) => (std::slice::from_ref(img), false),
                Content::Video(video) => (video.frames.as_slice(), true),
                _ => panic!("unexpected oracle input"),
            };
            let id = if video { 255 } else { 254 };
            let mut cursor = 0;
            for pair in frames.chunks(2) {
                let first = &pair[0];
                let grid = g::Grid::new(first.height, first.width, video).unwrap();
                let start = cursor + p.ids[cursor..].iter().position(|&x| x == id).unwrap();
                cursor = start + grid.tokens();
                assert!(p.ids[start..cursor].iter().all(|&x| x == id));
                p.media.push(g::Media {
                    grid,
                    frames: [first, pair.get(1).unwrap_or(first)],
                    tokens: start..cursor,
                });
            }
        }
        verify_forward(case, &model, &tower, &p);
    }
}

fn request(case: &Case) -> TextLlmRequest {
    let mut req = case.request().unwrap();
    req.sampling = core_llm::Sampling::greedy();
    req.speculative = Some(core_llm::Speculative::Off);
    req.seed = Some(7);
    req.max_new_tokens = 1024;
    req
}

// Same incremental replay criterion as Candle Qwen3.8 policy_trace_proofs
// and primitives::sampler. Compare to the unrounded f64 score.
fn matches_processed_score(recorded: f32, expected: f64) -> bool {
    recorded.is_finite()
        && recorded <= 0.
        && expected.is_finite()
        && expected <= 0.
        && (f64::from(recorded) - expected).abs() < 1e-5
}

#[test]
fn glimmer_processed_score_requires_valid_probabilities_and_incremental_precision() {
    let score = -0.8f64;
    assert!(matches_processed_score(score as f32, score));
    assert!(matches_processed_score(-0.8, score + 1e-6));
    assert!(!matches_processed_score(0., -1e-5));
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e-8] {
        assert!(!matches_processed_score(invalid, 0.));
        assert!(!matches_processed_score(0., f64::from(invalid)));
    }
}

fn check_sampled_trace(provider: &LlamaProvider, case: &Case) {
    use crate::primitives::{SplitMix64, TokenRng};
    use core_llm::training::{processed_token_logprob_f64, sample_processed_with_logprob};
    let mut req = request(case);
    req.capture_policy_trace = true;
    req.prefix_checkpoints = Some(core_llm::PrefixCheckpointPolicy::off());
    // Run a day later than the reference. The pinned renderer, logits,
    // sampled IDs and policy observation must still describe the same date.
    let template = core_llm::TemplateIdentity::official_glimmer(&case.current_date).unwrap();
    assert_ne!(g::Chat::new().date(), case.current_date);
    req.policy_trace_context = Some(core_llm::PolicyTraceContext {
        template: Some(template.clone()),
        ..Default::default()
    });
    req.sampling = core_llm::Sampling {
        temperature: 0.9,
        top_k: 8,
        top_p: 1.0,
        ..Default::default()
    };
    provider.clear_prefix_cache();
    let out = provider.generate(&req, &mut |_| {}).unwrap();
    let trace = out.policy_trace.unwrap();
    let replay_identity = provider
        .observed_policy_identity(None, Some(&template))
        .unwrap();
    assert_eq!(trace.policy_identity.as_ref(), Some(&replay_identity));
    assert_eq!(replay_identity.template, template);
    assert_eq!(trace.prompt_token_ids, case.input_ids);
    assert_eq!(
        trace.sampling_support,
        core_llm::SamplingSupport::from_sampling(&req.sampling, None)
    );
    assert_eq!(
        trace.sampled_token_ids.len(),
        trace.processed_logprobs.len()
    );
    assert_eq!(out.finish_reason, Some(CoreFinish::Stop));
    assert_eq!(
        trace.action_mask,
        core_llm::build_action_mask(case.input_ids.len(), trace.sampled_token_ids.len())
    );
    assert_eq!(
        trace.sampling_support.support_kind,
        core_llm::SamplingSupportKind::TopKTopPFiltered
    );
    assert!(trace
        .sampled_token_ids
        .last()
        .is_some_and(|id| g::EOS_IDS.contains(id)));
    // Independently teacher-force every observed ID, including the stop,
    // then reconstruct ln P(id) in f64 using the contract's reference scorer.
    let Decoder::Causal(model) = &provider.model else {
        unreachable!()
    };
    let mut history = case
        .input_ids
        .iter()
        .map(|&id| id as i32)
        .collect::<Vec<_>>();
    // The prompt has less than one tile, so serving prefills it in one step
    // and saves no snapshot of it.
    let report = out.decode.unwrap();
    assert_eq!(report.prefix_hit_tokens, 0);
    let checkpoints = report.prefix_checkpoints.unwrap();
    assert_eq!(checkpoints.policy, "off");
    assert_eq!(checkpoints.checkpoints_captured, 0);
    // An independent prefill for the first row.
    let (ids, first) = provider.step0_logits(&req).unwrap();
    assert_eq!(ids, history);
    let one_shot = processed_token_logprob_f64(
        &first,
        trace.sampled_token_ids[0],
        &history,
        &req.sampling,
        history.len(),
        None,
    )
    .unwrap();
    let recorded = trace.processed_logprobs[0];
    println!(
        "Glimmer cold prefill {}, draw 0 recorded {recorded} one-shot {one_shot}",
        history.len()
    );
    assert!(matches_processed_score(recorded, one_shot));
    let mut inspected = 0;
    let inputs = provider
        .sequence_logits(&req, &[], &mut |_| inspected += 1)
        .unwrap();
    assert_eq!(inspected, history.len());
    assert_eq!(inputs.ids, history);
    let mut cache = model
        .new_static_cache(history.len() + req.max_new_tokens as usize)
        .unwrap();
    let mut rng = SplitMix64::new(req.seed.unwrap());
    let mut max_error = 0f64;
    let mut distinguishable = 0;
    for (i, (&id, &lp)) in trace
        .sampled_token_ids
        .iter()
        .zip(&trace.processed_logprobs)
        .enumerate()
    {
        let step = if i == 0 {
            StepRequest::last(&history).as_prefill()
        } else {
            StepRequest::last(&history[history.len() - 1..])
        };
        let row = model.forward_step(&mut cache, step).unwrap().logits;
        let raw = sequence_logits::values(&row).unwrap();
        let (draw, replay_lp) = sample_processed_with_logprob(
            &raw,
            &history,
            &req.sampling,
            case.input_ids.len(),
            None,
            || rng.next_f32(),
        )
        .unwrap();
        assert_eq!(draw, id, "seeded token at draw {i}");
        let expected = processed_token_logprob_f64(
            &raw,
            id,
            &history,
            &req.sampling,
            case.input_ids.len(),
            None,
        )
        .unwrap();
        // The two scorer calls see the identical row. The trace came
        // from an independent model execution on a separate cache.
        assert_eq!(replay_lp, expected as f32, "same-row score at draw {i}");
        assert!(
            matches_processed_score(lp, expected),
            "draw {i} token {id} recorded {lp} replay {expected}"
        );
        max_error = max_error.max((f64::from(lp) - expected).abs());
        // At least one draw must exclude a greedy zero at this precision.
        distinguishable +=
            usize::from(!matches_processed_score(0., expected) && !matches_processed_score(lp, 0.));
        if i == 0 {
            println!(
                "Glimmer draw 0 replay {expected} one-shot delta {}",
                (expected - one_shot).abs()
            );
        }
        history.push(id as i32);
    }
    assert!(
        distinguishable > 0,
        "trace indistinguishable from greedy logprobs"
    );
    println!(
        "Glimmer sampled {} draws with seed 7, temperature 0.9, top-k 8, {distinguishable} logprobs distinguishable from zero, max incremental error {max_error}",
        trace.sampled_token_ids.len()
    );
}

fn check_tool_generation(provider: &LlamaProvider, case: &Case) {
    // Remove the fixture's recorded answer and tool result. The normal
    // provider must generate the call from the actual user request.
    let mut single = request(case);
    let expected = single.messages[1].tool_calls.clone();
    assert_eq!(expected.len(), 1);
    single.messages.truncate(1);
    let called = provider.generate(&single, &mut |_| {}).unwrap();
    assert_eq!(called.finish_reason, Some(CoreFinish::Stop));
    assert_eq!(called.tool_calls, expected);

    // Continue the generated turn with the fixture result, then ask for
    // two new IDs so replay of the example cannot satisfy this assertion.
    let mut parallel = request(case);
    let result = parallel.messages.pop().unwrap();
    parallel.messages.truncate(1);
    parallel.messages.extend(called.assistant_messages);
    parallel.messages.push(result);
    let answered = provider.generate(&parallel, &mut |_| {}).unwrap();
    assert_eq!(answered.finish_reason, Some(CoreFinish::Stop));
    assert!(answered.text.contains("42"));
    parallel.messages.extend(answered.assistant_messages);
    parallel.messages.push(Message::user("Now look up records 8 and 9. First send a brief progress update to commentary. Then make both lookup calls in parallel, one per record, before waiting for any results."));
    parallel.messages.insert(0, Message::system("For each lookup task, always send a short update to the commentary recipient before calling lookup. Use one separate tool call for each requested integer id."));
    let mut updates = String::new();
    let out = provider
        .generate(&parallel, &mut |event| {
            if let CoreEvent::Token {
                channel: Channel::Commentary,
                text,
                ..
            } = event
            {
                updates.push_str(&text);
            }
        })
        .unwrap();
    assert_eq!(out.finish_reason, Some(CoreFinish::Stop));
    assert!(!updates.trim().is_empty());
    assert_eq!(out.commentary.as_deref(), Some(updates.as_str()));
    let update = out
        .assistant_messages
        .iter()
        .position(|m| m.role == core_llm::Role::Commentary)
        .unwrap();
    let first = out
        .assistant_messages
        .iter()
        .position(|m| !m.tool_calls.is_empty())
        .unwrap();
    assert!(update < first);
    let mut ids = out
        .tool_calls
        .iter()
        .map(|call| {
            assert_eq!(call.name, "lookup");
            assert_eq!(call.arguments.len(), 1);
            call.arguments["id"].as_u64().unwrap()
        })
        .collect::<Vec<_>>();
    ids.sort_unstable();
    assert_eq!(ids, [8, 9]);
    println!(
        "Glimmer generated lookup(7) and two parallel calls {ids:?} with {} bytes of commentary",
        updates.len()
    );
}

fn check_active_cancel(provider: &LlamaProvider, case: &Case) {
    let mut req = request(case);
    req.messages = vec![Message::user(
        "Write the names of the numbers from one to one hundred, one per line.",
    )];
    let mut emitted = 0;
    let result = provider.generate_with_execution_report(&req, &mut |event| {
        if matches!(event, CoreEvent::Token { .. }) {
            emitted += 1;
            req.cancel.cancel();
        }
    });
    assert_eq!(emitted, 1);
    assert!(matches!(result, Err(CoreError::Canceled)));

    for all in [false, true] {
        let reqs = [request(case), request(case)];
        let mut active = false;
        let outputs = provider.generate_batch(&reqs, &mut |i, event| {
            if i == 0 && matches!(event, CoreEvent::Token { .. }) {
                active = true;
                reqs[0].cancel.cancel();
                if all {
                    reqs[1].cancel.cancel();
                }
            }
        });
        assert!(active);
        assert!(matches!(outputs[0], Err(CoreError::Canceled)));
        if all {
            assert!(matches!(outputs[1], Err(CoreError::Canceled)));
        } else {
            let survivor = outputs[1].as_ref().unwrap();
            assert_eq!(survivor.decode.as_ref().unwrap().path, "batched");
            assert_eq!(survivor.finish_reason, Some(CoreFinish::Stop));
            assert!(!survivor.text.trim().is_empty());
        }
    }
    println!("Glimmer canceled active single, mixed and full batch requests");
}

/// Tokens of the `window` prompt that its repeat reuses in the BF16 and W8A16 modes: every
/// whole tile of its conversation. The `image` prompt has less than one tile.
const WINDOW_REUSE: usize = 9 * GLIMMER_BLOCK;

/// The repeat of a prompt reuses exactly `reuse` tokens and gives the same new tokens.
fn check_repeat(provider: &LlamaProvider, mut req: TextLlmRequest, reuse: usize) {
    req.capture_policy_trace = true;
    req.max_new_tokens = 8;
    provider.clear_prefix_cache();
    let [first, repeated] = [0, reuse].map(|hits| {
        let out = provider.generate(&req, &mut |_| {}).unwrap();
        assert_eq!(out.decode.unwrap().prefix_hit_tokens as usize, hits);
        out.policy_trace.unwrap().sampled_token_ids
    });
    assert!(!first.is_empty());
    assert_eq!(repeated, first);
}

fn check_generation(provider: &LlamaProvider, reference: &Reference) {
    let short = reference.case("short").unwrap();
    let image = reference.case("image").unwrap();
    let canceled = request(short);
    canceled.cancel.cancel();
    assert!(matches!(
        provider.generate(&canceled, &mut |_| panic!(
            "canceled request emitted an event"
        )),
        Err(CoreError::Canceled)
    ));
    for case in [short, image] {
        let mut req = request(case);
        req.capture_policy_trace = true;
        let mut channels = [String::new(), String::new(), String::new()];
        let mut done = 0;
        let mut events = 0;
        let out = provider
            .generate(&req, &mut |e| match e {
                CoreEvent::Token {
                    channel,
                    text,
                    index,
                    ..
                } => {
                    assert_eq!(done, 0);
                    assert_eq!(index, events);
                    events += 1;
                    channels[match channel {
                        Channel::Content => 0,
                        Channel::Thinking => 1,
                        Channel::Commentary => 2,
                    }]
                    .push_str(&text);
                }
                CoreEvent::Done { .. } => done += 1,
            })
            .unwrap();
        assert_eq!(done, 1);
        assert_eq!(out.finish_reason, Some(CoreFinish::Stop));
        assert!(!out.text.trim().is_empty());
        assert_eq!(channels[0], out.text);
        assert_eq!(channels[1], out.thinking.as_deref().unwrap_or_default());
        assert_eq!(channels[2], out.commentary.as_deref().unwrap_or_default());
        let trace = out.policy_trace.unwrap();
        let observed = provider.observed_policy_identity(None, None).unwrap();
        let policy = trace.policy_identity.as_ref().unwrap();
        assert_eq!(policy.base_family, core_llm::TrainingBaseFamily::Glimmer);
        assert_eq!(policy.base_model_repo, g::Tier::Bf16.repository());
        assert_eq!(policy.base_model_revision, g::Tier::Bf16.revision());
        assert_eq!(
            policy.base_config_sha256,
            provider
                .glimmer_vision
                .as_ref()
                .unwrap()
                .base()
                .config_sha256()
        );
        assert!(policy.adapter_digest.is_none());
        assert_eq!(
            policy.template,
            core_llm::TemplateIdentity::official_glimmer(&case.current_date).unwrap()
        );
        let converted = trace.to_rollout_turn(
            0,
            0,
            format!("glimmer-{}", case.name),
            Vec::new(),
            Some(&observed),
        );
        if case.media.is_empty() {
            let turn = converted.unwrap();
            assert_eq!(turn.sampled_token_ids, trace.sampled_token_ids);
            assert_eq!(turn.processed_logprobs, trace.processed_logprobs);
        } else {
            // The trace includes every expanded media placeholder. The v1
            // training format cannot bind those IDs to their RGB inputs.
            assert!(matches!(converted,
                Err(core_llm::TrainingContractError::InvalidRolloutTurn { reason, .. })
                    if reason.contains("unbound Glimmer media")));
        }
        assert_eq!(trace.prompt_token_ids, case.input_ids);
        assert!(trace
            .sampled_token_ids
            .last()
            .is_some_and(|id| g::EOS_IDS.contains(id)));
        assert_eq!(
            trace.sampled_token_ids.len(),
            trace.processed_logprobs.len()
        );
        assert!(trace
            .processed_logprobs
            .iter()
            .all(|&p| p.is_finite() && p <= 0.));
        assert_eq!(
            trace.action_mask,
            core_llm::build_action_mask(
                trace.prompt_token_ids.len(),
                trace.sampled_token_ids.len()
            )
        );
        println!("Glimmer {} generated {} policy draws including stop {:?} with seed 7, greedy, prompt {}",case.name,trace.sampled_token_ids.len(),trace.sampled_token_ids.last(),trace.prompt_token_ids.len());
    }
    check_repeat(provider, request(image), 0);
    let window = reference.case("window").unwrap();
    check_repeat(provider, request(window), WINDOW_REUSE);
    core_llm::template::with_template_clock(1788307200 + 86400, || {
        check_sampled_trace(provider, short)
    });
    check_tool_generation(provider, reference.case("tool").unwrap());
    check_active_cancel(provider, short);
    let reqs = [
        request(short),
        request(reference.case("schema").unwrap()),
        request(reference.case("video").unwrap()),
    ];
    let mut done = [0; 3];
    let outputs = provider.generate_batch(&reqs, &mut |i, e| {
        if matches!(e, CoreEvent::Done { .. }) {
            done[i] += 1;
        }
    });
    assert_eq!(outputs.len(), 3);
    for (i, out) in outputs.into_iter().enumerate() {
        let out = out.unwrap();
        assert_eq!(done[i], 1);
        let report = out.decode.unwrap();
        assert_eq!(report.path, "batched");
        assert_eq!(report.kv_cache, "static");
        assert!(!report.cuda_graphs.enabled);
        assert!(!out.text.trim().is_empty());
        if i == 1 {
            let _: Value = serde_json::from_str(&out.text).unwrap();
        }
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_bf16_cuda_reference() {
    core_llm::template::with_template_clock(1788307200, || {
        let dir = std::path::PathBuf::from(
            std::env::var_os("GLIMMER_BF16_DIR").expect("required publisher snapshot"),
        );
        let root = std::path::PathBuf::from(
            std::env::var_os("GLIMMER_REFERENCE_DIR").expect("required independent reference"),
        );
        {
            let device = crate::device::select_glimmer_device().unwrap();
            assert!(device.is_cuda(), "CUDA is mandatory");
            crate::models::glimmer_vision::verify_opmath(&device).unwrap();
            check_tiny(&root.join("tiny"), &device);
            sync_device(&device).unwrap();
        }
        let reference = Reference::load(&root, &dir).unwrap();
        let mut spec = LoadSpec::from_weights_source(core_llm::WeightsSource::from_path(&dir));
        spec.prefix_cache_bytes = Some(256 << 20);
        let mut provider = LlamaProvider::load(&spec).unwrap();
        provider.set_prefix_checkpoints_default(PrefixCheckpointMode::Auto);
        let Decoder::Causal(model) = &provider.model else {
            panic!("wrong decoder")
        };
        assert!(model.device().is_cuda());
        assert_eq!(model.compute_dtype(), DType::BF16);
        let tower = provider.glimmer_vision.as_ref().unwrap();
        let base = tower.base();
        base.ensure_unchanged().unwrap();
        assert_eq!(base.variant(), core_llm::adapter::glimmer::Variant::Bf16);
        assert_eq!(base.revision(), g::Tier::Bf16.revision());
        println!(
            "Glimmer CUDA {:?}, dtype BF16, {}@{}, config {}, context {}, static KV bytes {}",
            model.device(),
            base.repository(),
            base.revision(),
            base.config_sha256(),
            model.config().max_position_embeddings,
            model.static_kv_bytes(g::MAX_POSITION_EMBEDDINGS)
        );
        let vision = tower.get_glimmer().unwrap();
        for case in &reference.cases {
            let req = case.request().unwrap();
            provider.validate(&req).unwrap();
            let prompt = g::Chat::for_request(&req)
                .unwrap()
                .encode(&req, &provider.tokenizer)
                .unwrap();
            verify_forward(case, model, &vision, &prompt);
        }
        drop(vision);
        check_generation(&provider, &reference);
        provider.synchronize_before_release().unwrap();
        base.ensure_unchanged().unwrap();
    });
    reference::require_limits().unwrap();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::glimmer_bf16_cuda_reference"
    );
}

fn native_modes() -> [(&'static str, &'static str, GlimmerMode, &'static str); 7] {
    use g::int4::Execution::{W4A16, W4A8};
    use g::source::Kv;
    [
        (
            "candle_q8",
            "w8a16-bf16kv",
            GlimmerMode::CandleQ8W8A16,
            "w8a16",
        ),
        (
            "int4",
            "w4a8-q4kv",
            GlimmerMode::Int4 {
                activation: W4A8,
                kv: Kv::Int4,
            },
            "w4a8",
        ),
        (
            "int4",
            "w4a8-bf16kv",
            GlimmerMode::Int4 {
                activation: W4A8,
                kv: Kv::Bf16,
            },
            "w4a8",
        ),
        (
            "int4",
            "w4a16-q4kv",
            GlimmerMode::Int4 {
                activation: W4A16,
                kv: Kv::Int4,
            },
            "w4a16",
        ),
        (
            "int4",
            "w4a16-bf16kv",
            GlimmerMode::Int4 {
                activation: W4A16,
                kv: Kv::Bf16,
            },
            "w4a16",
        ),
        (
            "nvfp4",
            "mixed-bf16kv",
            GlimmerMode::Nvfp4 { kv: Kv::Bf16 },
            "mixed",
        ),
        (
            "nvfp4",
            "mixed-nvfp4kv",
            GlimmerMode::Nvfp4 { kv: Kv::Nvfp4 },
            "mixed",
        ),
    ]
}

#[test]
fn glimmer_admission_binds_exact_mode_draft_and_adapter_before_weights() {
    let fixture: Value =
        serde_json::from_str(include_str!("../../../../testdata/glimmer/geometry.json")).unwrap();
    let target = tempfile::tempdir().unwrap();
    let backend = core_llm::DecodeBackend::CandleCuda;
    let mut modes = native_modes().to_vec();
    modes.push(("bf16", "native-bf16kv", GlimmerMode::Bf16, "native"));
    for (build, _, mode, _) in modes {
        let tier = if build == "candle_q8" { "bf16" } else { build };
        let mut raw = fixture["publisher"][tier]["config"].clone();
        if build == "candle_q8" {
            raw["quantization"] = serde_json::json!({"bits":8,"storage":"ggml"});
        }
        let default = GlimmerPackage::parse(&raw)
            .unwrap()
            .select(backend, None)
            .unwrap();
        std::fs::write(target.path().join("config.json"), raw.to_string()).unwrap();
        let draft = tempfile::tempdir().unwrap();
        let assistant = draft.path().to_str().unwrap();
        #[cfg(unix)]
        draft_source::write_metadata(
            draft.path(),
            DraftTier::for_target(GlimmerPackage::parse(&raw).unwrap().variant(), backend).unwrap(),
        );
        for source in 0..=2 {
            for adapter in [false, true] {
                let spec = LoadSpec::from_weights_source(core_llm::WeightsSource::from_path(
                    target.path(),
                ));
                let mut spec = match source {
                    0 => spec,
                    1 => spec.with_draft(assistant),
                    _ => spec.with_block_draft(assistant),
                };
                if adapter {
                    spec = spec.with_adapter(format!(
                        "{}/../testdata/glimmer/peft/{tier}",
                        env!("CARGO_MANIFEST_DIR")
                    ));
                }
                let expected = g::qualification::require(backend, mode, source != 0, adapter);
                let release = crate::models::glimmer_source::qualified_mode(
                    &spec,
                    GlimmerPackage::parse(&raw).unwrap(),
                    Some(mode),
                );
                assert_eq!(release.ok(), expected.is_ok().then_some(mode));
                let admitted = expected.is_ok() && (source == 0 || cfg!(unix));
                let result = preflight(&spec, &raw, Some(mode));
                assert_eq!(
                    result.as_ref().ok().map(|(_, m, _)| *m),
                    admitted.then_some(mode)
                );
                if let Ok((_, _, draft)) = result {
                    assert_eq!(draft.is_some(), source != 0);
                }
                if default == mode {
                    let probe = cfg!(feature = "cuda") && admitted;
                    assert_eq!(can_load(&spec), probe);
                    assert_eq!(can_load_vision(&spec), probe);
                }
                // Exercise loader refusals only. No learned payload is present.
                if let Err(reason) = expected {
                    let message = reason.to_string();
                    let price = LlamaProvider::glimmer_load_memory_estimate(&spec, mode, true);
                    assert_eq!(price.unwrap_err().to_string(), message);
                    assert_eq!(
                        LlamaProvider::load_glimmer(&spec, mode)
                            .err()
                            .unwrap()
                            .to_string(),
                        message
                    );
                    if default == mode {
                        assert_eq!(
                            LlamaProvider::load_memory_estimate(&spec, true)
                                .unwrap_err()
                                .to_string(),
                            message
                        );
                        assert_eq!(
                            LlamaProvider::load(&spec).err().unwrap().to_string(),
                            message
                        );
                    }
                }
            }
        }
    }
}

/// The attention of BF16 and W8A16 continuations holds the partial softmax of at most eight
/// queries. It reads K and V in place.
#[test]
fn glimmer_byte_plan_covers_the_fixed_order_attention() {
    for keys in [1, 63, 2303, 17_161, 131_072, 1 << 20] {
        for rows in [1, 2, 8, GLIMMER_BLOCK] {
            // The first held position can lie anywhere in its chunk.
            let chunk = candle_quant_kernels::decode_attention::DECODE_ATTN_CHUNK;
            let partials = candle_quant_kernels::decode_attention_workspace_bytes(
                1,
                g::NUM_HEADS,
                rows.min(candle_quant_kernels::block_gemv::MAX_ROWS),
                keys + chunk - 1,
                g::HEAD_DIM,
            );
            let layer = rows
                * (12 * g::HIDDEN_SIZE + 5 * g::INTERMEDIATE_SIZE + 6 * g::NUM_HEADS * g::HEAD_DIM)
                * 4;
            let planned = attention_bytes(rows, keys, keys).unwrap() + layer;
            assert!(partials <= planned, "{rows} rows, {keys} keys");
        }
    }
}

/// A packed step holds 130 floats for every query, head and chunk of 64 keys, of at most eight
/// queries at once.
#[test]
fn glimmer_byte_plan_covers_packed_attention() {
    for total in [1, 64, 17_161, 131_072] {
        for (step, launched) in [(1, 1), (4, 4), (8, 8), (13, 8)] {
            let chunks = (total + 63_usize).div_ceil(64);
            let partials = launched * g::NUM_HEADS * chunks * (g::HEAD_DIM + 2) * 4;
            assert_eq!(
                packed_step_bytes(step, total),
                Some(partials),
                "{step} rows, {total} positions"
            );
            // A short prompt with a long budget needs more for its steps than for its prompt.
            for rows in [step, GLIMMER_BLOCK] {
                let tile = attention_bytes(rows, total.min(2303), total).unwrap();
                let planned = packed_attention_bytes(rows, step, total);
                assert_eq!(planned, Some(tile.max(partials)));
            }
        }
    }
    assert_eq!(packed_step_bytes(1, usize::MAX), None);
    // A prompt scores no more keys at once than the local window that the plan above prices.
    const { assert!(crate::primitives::step_kv_cache::PROMPT_KV_TILE <= 2303) };
}

#[test]
fn glimmer_w8a16_prices_resident_blocks_and_bounds_one_staged_layer() {
    let projections = 2 * g::NUM_LAYERS;
    let values = g::HIDDEN_SIZE * g::INTERMEDIATE_SIZE;
    let packed = values / 32 * 34;
    assert_eq!(projections * packed, 14_686_224_384);
    assert_eq!(w8a16_overhead(projections), 56_576);
    assert_eq!(w8a16_resident_overhead(0), 33_554_432);
    assert_eq!(w8a16_resident_overhead(projections), 33_611_008);
    for n in [0, projections] {
        let bound = |extra| {
            let working = LoadWorkingSet::resident_payload((1_u64 << 30) + extra, 0, 0, false);
            load_memory_requirements(1 << 30, 0, 0, true, working)
                .unwrap()
                .1
                .unwrap()
        };
        let required = bound(w8a16_resident_overhead(n));
        assert_eq!(required - bound(w8a16_overhead(n)), 40 << 20);
        assert!(core_llm::admit_load_memory(required, required - 1).is_err());
        core_llm::admit_load_memory(required, required).unwrap();
    }
    assert!(matches!(
        crate::device::install_w8a16_workspace(&mut Device::Cpu),
        Err(crate::Error::Unsupported(_))
    ));
    let staged = LAYER_BYTES - 4 * values + 2 * packed + w8a16_overhead(2) as usize;
    assert!(staged < LAYER_BYTES);
    let (_, name, mode, activation) = native_modes()
        .into_iter()
        .find(|(build, ..)| *build == "candle_q8")
        .unwrap();
    assert_eq!(
        (name, mode, activation),
        ("w8a16-bf16kv", GlimmerMode::CandleQ8W8A16, "w8a16")
    );
}

#[test]
fn glimmer_packed_recipes_bypass_generic_repacking() {
    let fixture: Value =
        serde_json::from_str(include_str!("../../../../testdata/glimmer/geometry.json")).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let mut spec = LoadSpec::from_weights_source(core_llm::WeightsSource::from_path(tmp.path()));
    for (build, _, mode, _) in native_modes() {
        let mut raw = fixture["publisher"][build]["config"].clone();
        if build == "candle_q8" {
            raw = fixture["publisher"]["bf16"]["config"].clone();
            raw["quantization"] = serde_json::json!({"bits":8,"storage":"ggml"});
        }
        let cfg = ModelConfig::from_json(&raw).unwrap();
        assert_eq!(cfg.architecture, Architecture::Glimmer);
        assert!(cfg.quantization.is_none() && cfg.stored_overrides.is_empty());
        let selected = GlimmerPackage::parse(&raw)
            .unwrap()
            .select(core_llm::DecodeBackend::CandleCuda, Some(mode))
            .unwrap();
        assert_eq!(selected, mode);
        spec.quantize = Some(Quantize::Q8);
        assert!(matches!(
            PackedGlimmer::prepare(&spec, &raw, Some(mode), true, None),
            Err(CoreError::Unsupported(_))
        ));
        spec.quantize = None;
        assert!(PackedGlimmer::prepare(&spec, &raw, Some(mode), true, None).is_err());
    }
}

#[test]
fn glimmer_packed_rejects_cpu_and_wrong_package_before_weights() {
    let raw = serde_json::from_str(include_str!(
        "../../../../../contracts/core-llm/src/glimmer/config.json"
    ))
    .unwrap();
    let bf = GlimmerPackage::parse(&raw).unwrap();
    for (_, _, mode, _) in native_modes() {
        assert!(matches!(
            crate::models::glimmer_source::check_device(mode, &Device::Cpu),
            Err(CoreError::Unsupported(_))
        ));
        assert!(bf
            .select(core_llm::DecodeBackend::CandleCuda, Some(mode))
            .is_err());
        assert_eq!(mode.kv(g::Attention::Local), g::source::Kv::Bf16);
    }
}

fn native_generation(provider: &LlamaProvider, reference: &Reference) -> Value {
    let mut req = request(reference.case("short").unwrap());
    req.capture_policy_trace = true;
    let mut done = 0;
    let out = provider
        .generate(&req, &mut |event| {
            if matches!(event, CoreEvent::Done { .. }) {
                done += 1;
            }
        })
        .unwrap();
    assert_eq!(done, 1);
    assert_eq!(out.finish_reason, Some(CoreFinish::Stop));
    assert!(!out.text.trim().is_empty());
    let trace = out.policy_trace.unwrap();
    assert_eq!(
        trace.sampled_token_ids.len(),
        out.usage.generated_tokens as usize
    );
    let report = out.decode.unwrap();
    assert!(!report.cuda_graphs.enabled);
    assert!(report.target_forwards > 0);
    // Real ordinary generation beyond SWA and over a padded media batch,
    // in addition to the independent teacher-forced row comparisons.
    let long = reference.case("long").unwrap();
    let result = provider.generate(&request(long), &mut |_| {}).unwrap();
    assert_eq!(result.usage.prompt_tokens as usize, long.input_ids.len());
    assert!(long.input_ids.len() > g::SLIDING_WINDOW);
    assert_eq!(result.finish_reason, Some(CoreFinish::Stop));
    assert!(!result.text.trim().is_empty() && result.usage.generated_tokens > 0);
    check_tool_generation(provider, reference.case("tool").unwrap());
    let media = ["image", "video", "schema"].map(|name| request(reference.case(name).unwrap()));
    let mut terminal = [0; 3];
    let rows = provider.generate_batch(&media, &mut |i, event| {
        if matches!(event, CoreEvent::Done { .. }) {
            terminal[i] += 1;
        }
    });
    assert_eq!(rows.len(), media.len());
    assert_eq!(terminal, [1; 3]);
    for (i, row) in rows.into_iter().enumerate() {
        let row = row.unwrap();
        let decode = row.decode.unwrap();
        assert_eq!(decode.path, "batched");
        assert_eq!(decode.kv_cache, "static");
        assert!(!row.text.trim().is_empty());
        if i == 2 {
            let _: Value = serde_json::from_str(&row.text).unwrap();
        }
    }
    serde_json::json!({"case":"short","text":out.text,"token_ids":trace.sampled_token_ids,
        "finish_reason":"stop","done_events":done,"prompt_tokens":out.usage.prompt_tokens,
        "generated_tokens":out.usage.generated_tokens,"target_forwards":report.target_forwards,
        "long_prompt_tokens":result.usage.prompt_tokens,"long_generated_tokens":result.usage.generated_tokens,
        "long_text":result.text,"long_finish_reason":"stop"})
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_packed_native_provider() {
    core_llm::template::with_template_clock(1788307200, || {
        let proof = quant_native::NativeProof::load("candle-cuda").unwrap();
        let w8a16_diagnostic = proof.request["policy"] == "glimmer-w8a16-components-gpu1-v3";
        let softmax_diagnostic = proof.request["policy"] == "glimmer-w8a16-softmax-gpu1-v2";
        let w4a16_diagnostic = proof.request["policy"] == "glimmer-w4a16-components-gpu0-v1";
        let w4a16_q4_diagnostic = proof.request["policy"] == "glimmer-w4a16-q4-components-gpu1-v1";
        if w8a16_diagnostic || softmax_diagnostic || w4a16_diagnostic || w4a16_q4_diagnostic {
            assert_eq!(
                std::env::var("CANDLE_LLM_CUDA_STREAM").as_deref(),
                Ok("own")
            );
            assert!(std::env::var_os("SCENEWORKS_CUDA_PROOF_POOL_BYTES").is_none());
        }
        let (_, _, requested, _) = native_modes()
            .into_iter()
            .find(|(build, mode, _, _)| {
                proof.request["build"] == *build && proof.request["mode"] == *mode
            })
            .expect("unsupported Candle mode");
        let mut spec =
            LoadSpec::from_weights_source(core_llm::WeightsSource::from_path(&proof.model_path));
        spec.layer_residency = match proof.request["layer_residency"].as_str() {
            Some("sequential") => core_llm::LayerResidency::Sequential,
            Some("resident") => core_llm::LayerResidency::Resident,
            _ => panic!("invalid layer policy"),
        };
        spec.offload_policy = match proof.request["offload_policy"].as_str() {
            Some("sequential") => core_llm::OffloadPolicy::Sequential,
            Some("resident") => core_llm::OffloadPolicy::Resident,
            _ => panic!("invalid vision policy"),
        };
        let visibility = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
        assert_eq!(proof.plan["policy"]["cudaDeviceUuid"], visibility);
        let estimate = LlamaProvider::glimmer_load_memory_estimate(&spec, requested, true).unwrap();
        let policy = &proof.plan["policy"];
        assert!(estimate.host_required_bytes <= policy["childFootprintCapBytes"].as_u64().unwrap());
        assert!(
            estimate.device_required_bytes.unwrap() <= policy["childGpuCapBytes"].as_u64().unwrap()
        );
        if w4a16_diagnostic || w4a16_q4_diagnostic {
            // The F32 reference tiles are at most 1024 x 19968. Charge
            // 512 MiB of additional transient headroom for decoding,
            // widening, and the bounded same-input witness before loading.
            const EXTRA: u64 = 512 << 20;
            assert!(
                estimate
                    .device_required_bytes
                    .unwrap()
                    .checked_add(EXTRA)
                    .unwrap()
                    <= policy["childGpuCapBytes"].as_u64().unwrap()
            );
            assert!(
                estimate.host_required_bytes.checked_add(EXTRA).unwrap()
                    <= policy["childFootprintCapBytes"].as_u64().unwrap()
            );
            #[cfg(feature = "cuda")]
            assert!(!candle_core::cuda::gemm_reduced_precision_f32());
        }
        let provider = LlamaProvider::load_glimmer(&spec, requested).unwrap();
        let Decoder::Causal(model) = &provider.model else {
            panic!("wrong decoder")
        };
        assert!(model.device().is_cuda());
        assert_eq!(model.compute_dtype(), DType::BF16);
        let candle_core::DeviceLocation::Cuda { gpu_id } = model.device().location() else {
            panic!("expected CUDA")
        };
        assert_eq!(gpu_id, 0);
        let actual = provider.glimmer_mode().unwrap();
        assert_eq!(actual, requested);
        let (build, mode, _, activation) = native_modes()
            .into_iter()
            .find(|(_, _, m, _)| *m == actual)
            .unwrap();
        let (layers, vision) = provider.glimmer_residency().unwrap();
        assert_eq!(
            (layers, vision),
            (spec.layer_residency, spec.offload_policy)
        );
        assert_eq!(
            provider.vision_encoder_loaded(),
            Some(!vision.is_sequential())
        );
        let tower = provider.glimmer_vision.as_ref().unwrap();
        let base = tower.base();
        let w4a8_diagnostic = matches!(
            proof.request["policy"].as_str(),
            Some("glimmer-w4a8-components-gpu0-v1" | "glimmer-w4a8-components-gpu1-v1")
        );
        let nvfp4_diagnostic = matches!(
            proof.request["policy"].as_str(),
            Some("glimmer-nvfp4-components-gpu0-v1" | "glimmer-nvfp4-components-gpu1-v1")
        );
        let diagnostic = w4a8_diagnostic
            || nvfp4_diagnostic
            || w8a16_diagnostic
            || softmax_diagnostic
            || w4a16_diagnostic
            || w4a16_q4_diagnostic;
        assert!(!diagnostic || cfg!(feature = "model-inference-proof"));
        if diagnostic {
            assert_eq!(
                (build, mode),
                if w8a16_diagnostic || softmax_diagnostic {
                    ("candle_q8", "w8a16-bf16kv")
                } else if nvfp4_diagnostic {
                    ("nvfp4", "mixed-bf16kv")
                } else if w4a16_diagnostic {
                    ("int4", "w4a16-bf16kv")
                } else if w4a16_q4_diagnostic {
                    ("int4", "w4a16-q4kv")
                } else {
                    ("int4", "w4a8-bf16kv")
                }
            );
            assert!(!layers.is_sequential() && !vision.is_sequential());
        }
        for case in &proof.reference.cases {
            if w4a8_diagnostic && !matches!(case.name.as_str(), "short" | "image" | "tool") {
                continue;
            }
            if ((softmax_diagnostic || w8a16_diagnostic)
                && !matches!(case.name.as_str(), "short" | "window" | "tool"))
                || (nvfp4_diagnostic && case.name != "schema")
                || (w4a16_diagnostic && case.name != "tool")
                || (w4a16_q4_diagnostic && case.name != "short")
            {
                continue;
            }
            let req = case.request().unwrap();
            provider.validate(&req).unwrap();
            let prompt = g::Chat::for_request(&req)
                .unwrap()
                .encode(&req, &provider.tokenizer)
                .unwrap();
            let _guard = vision
                .is_sequential()
                .then(|| tower.release_guard(model.device()));
            let encoder = tower.get_glimmer().unwrap();
            let run = || {
                verify_rows(
                    case,
                    model,
                    &encoder,
                    &prompt,
                    Some(native::Rows::Quant(&proof)),
                )
            };
            #[cfg(feature = "model-inference-proof")]
            if w4a16_q4_diagnostic {
                assert_eq!((case.input_ids.len(), case.forced_ids.len()), (156, 5));
                assert!(case.media.is_empty());
                crate::models::llama::glimmer_components::run_w4a16_q4(&proof.output, run);
                continue;
            }
            #[cfg(feature = "model-inference-proof")]
            if w4a16_diagnostic {
                assert_eq!((case.input_ids.len(), case.forced_ids.len()), (724, 5));
                assert!(case.media.is_empty());
                crate::models::llama::glimmer_components::run_w4a16(&proof.output, run);
                continue;
            }
            #[cfg(feature = "model-inference-proof")]
            if softmax_diagnostic {
                softmax::run_w8a16(&proof.output, case, run);
                continue;
            }
            #[cfg(feature = "model-inference-proof")]
            if w8a16_diagnostic {
                workspace::run(&proof.output, case, model, run);
                continue;
            }
            #[cfg(feature = "model-inference-proof")]
            if nvfp4_diagnostic {
                assert_eq!((case.input_ids.len(), case.forced_ids.len()), (206, 9));
                assert!(case.media.is_empty());
                crate::models::llama::glimmer_components::run_nvfp4(&proof.output, run);
                continue;
            }
            #[cfg(feature = "model-inference-proof")]
            if w4a8_diagnostic {
                for candidate in [false, true] {
                    crate::models::llama::glimmer_components::run(
                        &proof.output,
                        &case.name,
                        candidate,
                        run,
                    );
                }
                continue;
            }
            run();
        }
        let generation = (!diagnostic).then(|| native_generation(&provider, &proof.reference));
        provider.synchronize_before_release().unwrap();
        base.ensure_unchanged().unwrap();
        let cache = model.new_step_cache();
        let global = match cache.glimmer_packed_tier() {
            None => "bf16",
            Some(g::Tier::Int4) => "q4",
            Some(g::Tier::Nvfp4) => "nvfp4",
            _ => panic!("unexpected packed cache"),
        };
        let policy = |staged| if staged { "sequential" } else { "resident" };
        let runtime = serde_json::json!({"build":build,"mode":mode,"repo":base.repository(),"revision":base.revision(),
            "config_sha256":base.config_sha256(),"device":"candle-cuda","local_kv":"bf16","global_kv":global,
            "cuda_ordinal":gpu_id,"cuda_visibility":visibility,"host_required_bytes":estimate.host_required_bytes,"device_required_bytes":estimate.device_required_bytes.unwrap(),
            "activation":activation,"layer_residency":policy(layers.is_sequential()),"offload_policy":policy(vision.is_sequential())});
        #[cfg(feature = "cuda")]
        let runtime = if softmax_diagnostic {
            let mut observed = runtime;
            let cuda = model.device().as_cuda_device().unwrap();
            observed["workspace_bytes"] = serde_json::json!(cuda.matmul_workspace_bytes());
            observed
        } else {
            runtime
        };
        if let Some(generation) = generation {
            proof.finish(runtime, generation).unwrap();
        } else {
            std::fs::write(
                proof.output.join("runtime.json"),
                serde_json::to_vec(&runtime).unwrap(),
            )
            .unwrap();
        }
    });
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::glimmer_packed_native_provider"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_dflash_native_provider() {
    native::run("glimmer-draft-native");
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::glimmer_dflash_native_provider"
    );
}

/// The native capture of the NVFP4 LoRA layer check. The controller grades it in PyTorch.
#[cfg(feature = "model-inference-proof")]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_nvfp4_lora_layers() {
    lora_layers::run();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::glimmer_nvfp4_lora_layers"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_adapter_native_provider() {
    native::run("glimmer-adapter-native");
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::glimmer_adapter_native_provider");
}

#[test]
fn glimmer_requested_estimate_adds_draft_once_without_another_prefix_budget() {
    let target = LoadMemoryEstimate {
        payload_bytes: 11,
        host_required_bytes: 12,
        device_required_bytes: Some(13),
        source_bytes: 14,
        cast_copy_bytes: 15,
        quantized_copy_bytes: 16,
        graph_param_cache_bytes: 0,
        prefix_cache_bytes: 17,
    };
    assert_eq!(requested_estimate(target, None).unwrap(), target);
    let plan = DraftPlan::new(
        core_llm::adapter::glimmer::Variant::Nvfp4,
        core_llm::DecodeBackend::CandleCuda,
        DraftTier::Nvfp4,
        &serde_json::from_str(include_str!(
            "../../../../../contracts/core-llm/src/glimmer/draft/nvfp4.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let draft = draft_price(&plan).unwrap();
    let expected = LoadMemoryEstimate {
        payload_bytes: target.payload_bytes + plan.payload_bytes(),
        host_required_bytes: target.host_required_bytes + plan.load_bytes(),
        device_required_bytes: Some(
            13 + plan.load_bytes() + crate::modelopt::glimmer::WORKSPACE_BYTES as u64,
        ),
        source_bytes: target.source_bytes + plan.payload_bytes(),
        ..target
    };
    assert_eq!(requested_estimate(target, Some(draft)).unwrap(), expected);
    for invalid in [
        LoadMemoryEstimate {
            host_required_bytes: u64::MAX,
            ..target
        },
        LoadMemoryEstimate {
            device_required_bytes: Some(u64::MAX),
            ..target
        },
        LoadMemoryEstimate {
            device_required_bytes: None,
            ..target
        },
    ] {
        assert!(requested_estimate(invalid, Some(draft)).is_err());
    }
}

#[test]
fn glimmer_invalid_draft_is_not_a_capacity_fallback() {
    let target = tempfile::tempdir().unwrap();
    let assistant = tempfile::tempdir().unwrap();
    std::fs::write(
        target.path().join("config.json"),
        include_str!("../../../../../contracts/core-llm/src/glimmer/config.json"),
    )
    .unwrap();
    let spec = LoadSpec::dense(target.path().display().to_string())
        .with_draft(assistant.path().display().to_string());
    let price = || LlamaProvider::admit_draft(&spec, true, (1, 1), Some((1, 1)), None);
    let config = assistant.path().join("config.json");
    std::fs::write(
        &config,
        include_str!("../../../../../contracts/core-llm/src/glimmer/draft/int4.json"),
    )
    .unwrap();
    assert!(matches!(price(), Err(CoreError::Load(_))));
    std::fs::write(
        &config,
        include_str!("../../../../../contracts/core-llm/src/glimmer/draft/bf16.json"),
    )
    .unwrap();
    let weights = assistant.path().join("model.safetensors");
    assert!(price().is_err(), "a matching config alone cannot fall back");
    assert!(!can_load(&spec) && !can_load_vision(&spec));
    assert!(LlamaProvider::load_memory_estimate(&spec, true).is_err());
    std::fs::write(&weights, b"truncated").unwrap();
    assert!(matches!(price(), Err(CoreError::Load(_))));
    #[cfg(unix)]
    {
        use std::io::{Seek, Write};
        draft_source::write_metadata(assistant.path(), DraftTier::Bf16);
        assert!(matches!(price(), Ok(Some((_, Err(reason)))) if !reason.is_empty()));
        let mut file = std::fs::File::options().write(true).open(&weights).unwrap();
        file.seek(std::io::SeekFrom::Start(8)).unwrap();
        file.write_all(b"!").unwrap();
        assert!(matches!(price(), Err(CoreError::Load(reason)) if reason.contains("header")));
    }
}

#[test]
fn glimmer_draft_admission_requires_matching_original_config_and_prices_workspace() {
    let fixture: Value =
        serde_json::from_str(include_str!("../../../../testdata/glimmer/geometry.json")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let spec = LoadSpec::dense("unused").with_block_draft(dir.path().to_str().unwrap());
    let bf16 = include_str!("../../../../../contracts/core-llm/src/glimmer/draft/bf16.json");
    let int4 = include_str!("../../../../../contracts/core-llm/src/glimmer/draft/int4.json");
    let nvfp4 = include_str!("../../../../../contracts/core-llm/src/glimmer/draft/nvfp4.json");
    for (build, config) in [
        ("bf16", bf16),
        ("int4", int4),
        ("nvfp4", nvfp4),
        ("candle_q8", bf16),
    ] {
        let mut target = fixture["publisher"][build]["config"].clone();
        if build == "candle_q8" {
            target = fixture["publisher"]["bf16"]["config"].clone();
            target["quantization"] = serde_json::json!({"bits":8,"storage":"ggml"});
        }
        std::fs::write(dir.path().join("config.json"), config).unwrap();
        assert!(draft_estimate(&spec, dir.path(), &target, true).is_err());
        let backend = core_llm::DecodeBackend::CandleCuda;
        let variant = GlimmerPackage::parse(&target).unwrap().variant();
        let tier = DraftTier::for_target(variant, backend).unwrap();
        let plan = DraftPlan::new(
            variant,
            backend,
            tier,
            &serde_json::from_str(config).unwrap(),
        )
        .unwrap();
        let estimate = draft_price(&plan).unwrap();
        #[cfg(unix)]
        {
            let source = tempfile::tempdir().unwrap();
            draft_source::write_metadata(source.path(), tier);
            for path in [
                source.path().to_owned(),
                source.path().join("model.safetensors"),
            ] {
                let spec = LoadSpec::dense("unused").with_block_draft(path.to_str().unwrap());
                let actual = draft_estimate(&spec, &path, &target, true).unwrap();
                assert_eq!(actual.host_required_bytes, estimate.host_required_bytes);
                assert_eq!(actual.device_required_bytes, estimate.device_required_bytes);
            }
        }
        let host = estimate.host_required_bytes;
        assert!(host > estimate.payload_bytes && estimate.payload_bytes > 0);
        let workspace = if build == "nvfp4" {
            crate::modelopt::glimmer::WORKSPACE_BYTES as u64
        } else {
            0
        };
        assert_eq!(estimate.device_required_bytes, Some(host + workspace));
        assert!(draft_estimate(&spec, dir.path(), &target, false).is_err());
        for invalid in [
            spec.clone().with_draft_quantize(Quantize::Q8),
            spec.clone().with_draft_lm_head_quantize(Quantize::Q4),
            spec.clone().with_draft("duplicate"),
        ] {
            assert!(matches!(
                draft_estimate(&invalid, dir.path(), &target, true),
                Err(CoreError::Unsupported(_))
            ));
        }
        std::fs::write(
            dir.path().join("config.json"),
            if config == bf16 { int4 } else { bf16 },
        )
        .unwrap();
        assert!(matches!(
            draft_estimate(&spec, dir.path(), &target, true),
            Err(CoreError::Load(_))
        ));
    }
}
