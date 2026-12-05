//! The tiny DFlash2 draft of `testdata/qwen4/tiny_dflash2` over the tiny Qwen4 checkpoint. The draft
//! has the config and the tensors of `RadixArk/Qwen4-35B-A3B-Dflash2` at a small size.

use core_llm::BlockDraftConfig;

use super::*;
use crate::decode::step::LogitsScope;
use crate::decode::{BlockDraftProposer, TappedQwen35};
use crate::models::{BlockDraft, DraftSource};

fn draft_config() -> BlockDraftConfig {
    let config = std::fs::read_to_string(fixtures().join("tiny_dflash2/config.json")).unwrap();
    BlockDraftConfig::from_json(&serde_json::from_str(&config).unwrap()).unwrap()
}

/// The draft with its weights as they are stored, next to a target that computes in `dtype`.
fn draft(device: &Device, dtype: DType) -> BlockDraft {
    let source = DraftSource::open(&fixtures().join("tiny_dflash2")).unwrap();
    BlockDraft::from_source(&source, draft_config(), None, device, dtype).unwrap()
}

/// What the draft is fed for `ids`: the last `keep` rows, or all of them.
fn taps(model: &Qwen35Model, draft: &BlockDraft, ids: &[i32], keep: Option<usize>) -> Tensor {
    let ids = input_ids(ids, model.device()).unwrap();
    let layers = &draft.config().target_layer_ids;
    let mut cache = model.new_cache();
    model
        .forward_tapped(&ids, &mut cache, 0, layers, keep, LogitsScope::Last)
        .unwrap()
        .1
}

/// The draft's inputs, its candidates, their scores and the tokens it picks are SGLang's.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_dflash2_draft_matches_sglang() {
    let (_guard, device) = proof_device();
    let model = tiny(&device, DType::F32);
    let draft = draft(&device, DType::F32);
    let reference = candle_core::safetensors::load(
        fixtures().join("tiny_dflash2_reference.safetensors"),
        &Device::Cpu,
    )
    .unwrap();
    let prompt: Vec<i32> = ids_of(&super::reference(), "long")
        .into_iter()
        .map(|id| id as i32)
        .collect();
    let ints =
        |name: &str| -> Vec<i32> { reference[name].flatten_all().unwrap().to_vec1().unwrap() };

    // Every row, then what a request keeps of them: the window's.
    let kept = draft.config().context_rows().unwrap();
    let distance = gap(&taps(&model, &draft, &prompt, None), &reference["taps"]);
    println!("taps: {distance:e}");
    assert!(distance < TOLERANCE, "{distance}");
    let rows = taps(&model, &draft, &prompt, Some(kept));
    let last = reference["taps"].narrow(0, prompt.len() - kept, kept);
    assert!(gap(&rows, &last.unwrap()) < TOLERANCE);

    let mut context = draft.new_context((prompt.len() - kept) as i32);
    draft.append_context(&mut context, &rows).unwrap();
    let block = ints("block_ids");
    let depth = block.len() - 1;
    let embeds = model
        .embed_input_ids(&input_ids(&block, &device).unwrap())
        .unwrap();
    let (candidates, scores) = draft
        .propose(&context, &embeds, depth, block[0], &model)
        .unwrap();
    // SGLang orders the candidates by their score, this runtime by their id.
    let (theirs, their_scores) = (ints("candidates"), &reference["scores"]);
    let their_scores: Vec<f32> = their_scores.flatten_all().unwrap().to_vec1().unwrap();
    let k = candidates[0].len();
    let mut largest = 0f32;
    for (row, ours) in candidates.iter().enumerate() {
        let theirs_at = |row: usize, id: i32| {
            let of_row = &theirs[row * k..][..k];
            of_row
                .iter()
                .position(|&other| other == id)
                .unwrap_or_else(|| panic!("{row}: {id}"))
        };
        for from in 0..k {
            // The first row's previous token is the same one whatever the column.
            let their_from = if row == 0 {
                from
            } else {
                theirs_at(row - 1, candidates[row - 1][from])
            };
            for (to, &id) in ours.iter().enumerate() {
                let score = scores[(row * k + from) * k + to];
                let their = their_scores[(row * k + their_from) * k + theirs_at(row, id)];
                largest = largest.max((score - their).abs());
            }
        }
    }
    println!("scores: {largest:e}");
    assert!(largest < DRAFT_TOLERANCE, "{largest}");

    let anchor = input_ids(&block[..1], &device).unwrap();
    let path = draft
        .propose_device(&context, &embeds, depth, &anchor, block[0], &model)
        .unwrap();
    let path: Vec<u32> = path.flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(
        path.iter().map(|&id| id as i32).collect::<Vec<_>>(),
        ints("path")
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::dflash2::a_dflash2_draft_matches_sglang");
}

/// For scores of about 10 in size.
const DRAFT_TOLERANCE: f32 = 2e-3;

/// What the draft proposed at each of `proposed` is what it proposes when it is fed nothing but the
/// tokens of `truth` before it.
fn assert_draft_saw_only(
    truth: &[i32],
    model: &Qwen35Model,
    draft: &BlockDraft,
    proposed: &[(usize, Vec<i32>)],
    what: &str,
) {
    for (at, proposed) in proposed {
        let anchor = truth[at - 1];
        let mut context = draft.new_context(0);
        let rows = taps(model, draft, &truth[..at - 1], None);
        draft.append_context(&mut context, &rows).unwrap();
        let mut block = vec![anchor];
        block.resize(proposed.len() + 1, draft.config().mask_token_id as i32);
        let embeds = model
            .embed_input_ids(&input_ids(&block, model.device()).unwrap())
            .unwrap();
        let (candidates, scores) = draft
            .propose(&context, &embeds, proposed.len(), anchor, model)
            .unwrap();
        let k = candidates[0].len();
        let mut from = 0;
        for (row, token) in proposed.iter().enumerate() {
            let what = format!("{what}: draft {row} at {at}");
            let scores = &scores[(row * k + from) * k..][..k];
            let best = scores.iter().copied().fold(f32::MIN, f32::max);
            let found = candidates[row].iter().position(|id| id == token);
            from = found.expect(&what);
            assert!(scores[from] > best - 2.0 * DRAFT_TOLERANCE, "{what}");
        }
    }
}

/// As with the MTP head: whatever number of drafts is accepted, wherever that happens, the reply
/// stays the plain one, and what the draft proposes next is what one proposes that was fed nothing but
/// the accepted tokens.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn rejected_block_drafts_leave_no_trace_in_the_model_or_the_draft() {
    let (_guard, device) = proof_device();
    let tokens: Vec<i32> = ids_of(&reference(), "long")
        .into_iter()
        .map(|id| id as i32)
        .collect();
    let end_of_text = tokens[37];
    let draft = draft(&device, DType::F32);
    for (budget, stepping) in [(12, false), (2048, false), (12, true), (2048, true)] {
        let (mut model, _) = with_head(&device, DType::F32, budget);
        model.set_device_positions(stepping);
        let target = TappedQwen35::for_draft(&model, &draft);
        let mut rejected_after = std::collections::BTreeSet::new();
        for length in [1, 9, 10, 11, 12, 36, 37, 38, 39, 40, 64] {
            let prompt = &tokens[..length];
            let greedy = config(40, SamplingParams::default(), 0);
            let cancel = CancelFlag::new();
            let (plain, _) =
                generate_step(&model, prompt, &greedy, &cancel, &mut |_| {}, None).unwrap();
            let truth = [prompt, &plain.tokens].concat();
            let own = generate_speculative(
                &target,
                &mut BlockDraftProposer::new(&draft, &model),
                SpeculativePrompt::Tokens(prompt),
                &greedy,
                7,
                &cancel,
                &mut |_| {},
                None,
            )
            .unwrap();
            assert_eq!(own.output.tokens, plain.tokens, "{budget}, {length} tokens");
            let mut proposer = Corrected {
                proposer: BlockDraftProposer::new(&draft, &model),
                truth: &truth,
                wrong: end_of_text,
                right_from: usize::MAX,
                proposed: Vec::new(),
            };
            let run = generate_speculative(
                &target,
                &mut proposer,
                SpeculativePrompt::Tokens(prompt),
                &greedy,
                7,
                &cancel,
                &mut |_| {},
                None,
            )
            .unwrap();
            assert_eq!(run.output.tokens, plain.tokens, "{budget}, {length} tokens");
            assert!(run.record.accepted_tokens > 0);
            for (step, (at, proposed)) in proposer.proposed.iter().enumerate() {
                rejected_after.insert((at + step % (proposed.len() + 1)) % 4);
            }
            let what = format!("{budget}, {length} tokens");
            assert_draft_saw_only(&truth, &model, &draft, &proposer.proposed, &what);
        }
        assert_eq!(rejected_after.len(), 4, "{rejected_after:?}");
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::dflash2::rejected_block_drafts_leave_no_trace_in_the_model_or_the_draft");
}

/// As with the MTP head: the plain steps of a pause return the draft's rows, and the draft gets them
/// before it proposes again.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_pause_loses_none_of_the_rows_its_draft_needs() {
    let (_guard, device) = proof_device();
    let tokens: Vec<i32> = ids_of(&reference(), "long")
        .into_iter()
        .map(|id| id as i32)
        .collect();
    let prompt = &tokens[..38];
    let greedy = config(160, SamplingParams::default(), 0);
    let draft = draft(&device, DType::F32);
    for (budget, stepping) in [(12, false), (2048, false), (12, true), (2048, true)] {
        let what = format!("{budget} tokens attended, {stepping}");
        let (mut model, _) = with_head(&device, DType::F32, budget);
        model.set_device_positions(stepping);
        let cancel = CancelFlag::new();
        let (plain, _) =
            generate_step(&model, prompt, &greedy, &cancel, &mut |_| {}, None).unwrap();
        let truth = [prompt, &plain.tokens].concat();
        let mut proposer = Corrected {
            proposer: BlockDraftProposer::new(&draft, &model),
            truth: &truth,
            wrong: tokens[37],
            right_from: prompt.len() + 60,
            proposed: Vec::new(),
        };
        // A step over drafts costs 3.5 plain ones: the first ones lose, and the right ones gain.
        let target = TappedQwen35::for_draft(&model, &draft);
        let runner = GraphRunner::new(&target);
        let run = timed_run_from(&runner, &mut proposer, prompt, &greedy, 3, 3.5);
        assert_eq!(run.output.tokens, plain.tokens, "{what}");
        assert_eq!(run.record.speculative_demoted_at, None, "{what}");
        let at: Vec<usize> = proposer.proposed.iter().map(|(at, _)| *at).collect();
        assert!(
            at.windows(2).any(|w| w[1] > w[0] + 40),
            "{what}: no pause in {at:?}"
        );
        assert_draft_saw_only(&truth, &model, &draft, &proposer.proposed, &what);
        if device.is_cuda() {
            // Recorded and replayed graphs, and why the draft stopped using them.
            let graphs = draft.draft_graph_stats(proposer.proposer.context().unwrap());
            println!("{what}: the draft's own graphs: {graphs:?}");
            assert!(graphs.1 > 0 && graphs.2.is_none(), "{what}: {graphs:?}");
        }
        if device.is_cuda() && stepping {
            // One graph per number of tokens, which returns the draft's rows too. The one forward too
            // long for a graph is the prompt's.
            let graphs = run.record.cuda_graphs;
            println!("{what}: {}", graphs.describe());
            assert_eq!(
                graphs.fallback_reason,
                Some(crate::decode::graph::REASON_SHAPE),
                "{what}"
            );
            assert!(
                (1..=4).contains(&graphs.captured) && graphs.replayed > 48,
                "{what}: {}",
                graphs.describe()
            );
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::dflash2::a_pause_loses_none_of_the_rows_its_draft_needs");
}

/// The tiny model with one direction added to every embedding, which the head rows of a few tokens
/// point along. The draft embeds and scores its block with these two tables, so it prefers the tokens
/// the model prefers, as a trained one does; the random one alone is never right.
fn agreeable(device: &Device) -> (tempfile::TempDir, Qwen35Model) {
    let mut tensors = HashMap::new();
    for shard in 1..=3 {
        let path = fixtures().join(format!("tiny/model-0000{shard}-of-00003.safetensors"));
        tensors.extend(candle_core::safetensors::load(path, &Device::Cpu).unwrap());
    }
    let mut add = |name: &str, strength: &dyn Fn(usize) -> f32| {
        let table = tensors.get_mut(name).unwrap();
        let added: Vec<f32> = (0..256 * 32)
            .map(|i| strength(i / 32) * if i % 2 == 0 { 0.25 } else { -0.25 })
            .collect();
        let added = Tensor::from_vec(added, (256, 32), &Device::Cpu).unwrap();
        *table = (table.to_dtype(DType::F32).unwrap() + added).unwrap();
    };
    add("model.language_model.embed_tokens.weight", &|_| 4.0);
    add("lm_head.weight", &|id| match id {
        100..106 => 1.0 - 0.1 * (id - 100) as f32,
        _ => 0.0,
    });
    let dir = tempfile::tempdir().unwrap();
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    let model = model(&Weights::from_dir(dir.path(), device).unwrap(), DType::F32);
    (dir, model)
}

/// Sampled tokens follow the model's own distribution when the draft proposes them.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn sampled_block_drafts_keep_the_target_distribution() {
    let (_guard, device) = proof_device();
    let (_dir, model) = agreeable(&device);
    let draft = draft(&device, DType::F32);
    sampled_drafts_keep_the_distribution(&model, |prompt, config, depth| {
        generate_speculative(
            &TappedQwen35::for_draft(&model, &draft),
            &mut BlockDraftProposer::new(&draft, &model),
            SpeculativePrompt::Tokens(prompt),
            config,
            depth,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
    });

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::dflash2::sampled_block_drafts_keep_the_target_distribution");
}

/// A prompt longer than a piece, as tokens and as embeddings: the draft is fed what forwards of those
/// pieces would feed it, also where its window reaches back into the piece before the last.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_long_prompt_feeds_the_draft_from_every_piece() {
    let (_guard, device) = proof_device();
    let model = tiny(&device, DType::F32);
    let layers = draft_config().target_layer_ids;
    let length = PREFILL_CHUNK + 7;
    let tokens: Vec<u32> = (0..length as u32).map(|i| (i * i + 7 * i) % 249).collect();
    let tokens = ids(&model, &tokens);
    let mut cache = model.new_cache();
    let mut pieces = Vec::new();
    for (at, n) in [(0, PREFILL_CHUNK), (PREFILL_CHUNK, 7)] {
        let piece = tokens.narrow(1, at, n).unwrap();
        let rows = model
            .forward_tapped(
                &piece,
                &mut cache,
                at as i32,
                &layers,
                None,
                LogitsScope::Last,
            )
            .unwrap()
            .1;
        pieces.push(rows);
    }
    let pieces = Tensor::cat(&pieces, 1).unwrap();
    let embeds = model.embed_input_ids(&tokens).unwrap();
    let positions: Vec<i32> = (0..length as i32).collect();
    for kept in [5, 19, length] {
        let expected = pieces.narrow(1, length - kept, kept).unwrap();
        let expected = expected
            .squeeze(0)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
        let whole = model
            .forward_tapped(
                &tokens,
                &mut model.new_cache(),
                0,
                &layers,
                Some(kept),
                LogitsScope::Last,
            )
            .unwrap()
            .1;
        assert_eq!(gap(&whole, &expected), 0.0, "{kept}");
        let mut cache = model.new_cache();
        let staged: Vec<u32> = tokens.flatten_all().unwrap().to_vec1().unwrap();
        cache.set_prompt_ids(&staged.iter().map(|&id| id as i32).collect::<Vec<_>>());
        let (_, rows) = model
            .prefill_tapped_from_embeds_deepstack(
                &embeds,
                [&positions, &positions, &positions],
                &mut cache,
                &vec![false; length],
                &[],
                &layers,
                Some(kept),
            )
            .unwrap();
        assert_eq!(gap(&rows, &expected), 0.0, "{kept}");
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::dflash2::a_long_prompt_feeds_the_draft_from_every_piece");
}
