//! The tiny DFlash2 draft of `testdata/qwen4/tiny_dflash2` over the tiny Qwen4 checkpoint. The draft
//! has the config and the tensors of `RadixArk/Qwen4-35B-A3B-Dflash2` at a small size.

use core_llm::BlockDraftConfig;

use super::*;
use crate::decode::{BlockDraftProposer, TappedQwen35};
use crate::models::dflash2::DFlash2Draft;
use crate::models::{BlockDraft, BlockDraftContext};
use crate::provider::qwen4_tests::block_draft::{draft_that_agrees, snapshot_a_draft_agrees_with};

/// The draft in `dir` with its weights as they are stored. It computes in BF16.
fn draft(dir: &Path) -> BlockDraft {
    let cfg = BlockDraftConfig::read(dir).unwrap();
    let mut weights = Weights::from_dir(dir).unwrap();
    BlockDraft::DFlash2(DFlash2Draft::from_weights(&mut weights, cfg, None).unwrap())
}

/// What the draft is fed for `ids`: the last `keep` rows, or all of them.
fn taps(model: &Qwen35Model, draft: &BlockDraft, ids: &[i32], keep: Option<usize>) -> Array {
    let layers = &draft.config().target_layer_ids;
    let mut cache = model.new_cache();
    model
        .forward_tapped(&input_ids(ids), &mut cache, 0, layers, keep, false)
        .unwrap()
        .0
}

/// The candidates and scores of the block that starts with `anchor` and proposes `n` tokens.
fn propose(
    model: &Qwen35Model,
    draft: &BlockDraft,
    context: &BlockDraftContext,
    anchor: i32,
    n: usize,
) -> (Vec<i32>, Vec<f32>) {
    let mut block = vec![anchor];
    block.resize(n + 1, draft.config().mask_token_id as i32);
    let embeds = model.embed_input_ids(&input_ids(&block)).unwrap();
    let (candidates, scores) = draft
        .propose(
            context,
            &embeds,
            n,
            anchor,
            &|rows| model.lm_head(rows),
            &|ids| model.lm_head_rows(ids),
        )
        .unwrap();
    (host_ids(&candidates), host(&scores))
}

/// The tokens of a greedy walk over the scores: each one is the best after the one before it.
fn best_path(candidates: &[i32], scores: &[f32], n: usize) -> Vec<i32> {
    let k = candidates.len() / n;
    let mut from = 0;
    let mut path = Vec::new();
    for row in 0..n {
        let scores = &scores[(row * k + from) * k..][..k];
        from = (0..k).fold(0, |best, i| if scores[i] > scores[best] { i } else { best });
        path.push(candidates[row * k + from]);
    }
    path
}

fn host_ids(ids: &Array) -> Vec<i32> {
    let ids = crate::primitives::nn::contiguous(ids).unwrap();
    ids.eval().unwrap();
    ids.as_slice().to_vec()
}

/// What BF16 moves a row of the draft by, whose values reach 3 (measured: 0.033). The reference ran in
/// fp32.
const DRAFT_TOLERANCE: f32 = 0.1;

const HIDDEN: usize = 32;

/// How far the draft's block is from SGLang's when the draft is fed `rows`, the last of the prompt's.
fn distance_of_the_block(
    model: &Qwen35Model,
    draft: &BlockDraft,
    reference: &Reference,
    rows: &Array,
) -> f32 {
    let BlockDraft::DFlash2(dflash2) = draft else {
        unreachable!()
    };
    let prompt = (reference.floats("taps").len() / draft.config().tap_width()) as i32;
    let mut context = draft.new_context(prompt - rows.shape()[1]);
    draft.append_context(&mut context, rows).unwrap();
    let embeds = input_ids(&reference.ids("block_ids"));
    let embeds = model.embed_input_ids(&embeds).unwrap();
    let block = host(&dflash2.block(&context, &embeds).unwrap());
    // SGLang's first row belongs to the anchor and drafts nothing.
    max_difference(&block, &reference.floats("block")[HIDDEN..])
}

/// The draft's inputs and its block are SGLang's. For SGLang's block its candidates, their scores and the
/// tokens it picks are SGLang's too: BF16 alone could swap two close candidates.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_dflash2_draft_matches_sglang() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let model = tiny();
            let draft = draft(&testdata().join("tiny_dflash2"));
            let file = testdata().join("tiny_dflash2_reference.safetensors");
            let reference = Reference(Array::load_safetensors(file).unwrap());
            let prompt = Reference::open().ids("long.input_ids");

            // Every row, then what a request keeps of them: the window's.
            let expected = reference.floats("taps");
            let distance = max_difference(&host(&taps(&model, &draft, &prompt, None)), &expected);
            println!("taps: {distance:e}");
            assert!(distance < TOLERANCE, "{distance}");
            let kept = draft.config().context_rows().unwrap();
            let rows = taps(&model, &draft, &prompt, Some(kept));
            let last = &expected[expected.len() - kept * draft.config().tap_width()..];
            assert!(max_difference(&host(&rows), last) < TOLERANCE);

            let distance = distance_of_the_block(&model, &draft, &reference, &rows);
            println!("block: {distance:e}");
            assert!(distance < DRAFT_TOLERANCE, "{distance}");

            let BlockDraft::DFlash2(dflash2) = &draft else {
                unreachable!()
            };
            let block = reference.ids("block_ids");
            let n = block.len() - 1;
            let expected = &reference.floats("block")[HIDDEN..];
            let rows = Array::from_slice(expected, &[n as i32, HIDDEN as i32]);
            let (candidates, scores) = dflash2
                .table(&rows, block[0], &|rows| model.lm_head(rows))
                .unwrap();
            let (candidates, scores) = (host_ids(&candidates), host(&scores));
            // SGLang orders the candidates by their score, this runtime by their id.
            let (theirs, their_scores) = (reference.ids("candidates"), reference.floats("scores"));
            let k = candidates.len() / n;
            let column = |row: usize, id: i32| {
                let of_row = &theirs[row * k..][..k];
                let found = of_row.iter().position(|&other| other == id);
                found.unwrap_or_else(|| panic!("row {row}: {id} is not in {of_row:?}"))
            };
            let mut largest = 0f32;
            for row in 0..n {
                for from in 0..k {
                    // The first row's previous token is the same one whatever the column.
                    let their_from = match row {
                        0 => from,
                        _ => column(row - 1, candidates[(row - 1) * k + from]),
                    };
                    for to in 0..k {
                        let their_to = column(row, candidates[row * k + to]);
                        let score = scores[(row * k + from) * k + to];
                        let their = their_scores[(row * k + their_from) * k + their_to];
                        largest = largest.max((score - their).abs());
                    }
                }
            }
            println!("scores: {largest:e}");
            assert!(largest < TOLERANCE, "{largest}");

            assert_eq!(best_path(&candidates, &scores, n), reference.ids("path"));
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::dflash2::a_dflash2_draft_matches_sglang");
    });
}

/// On the GPU the draft's convolutions run in a kernel of their own.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn metal_runs_the_block_of_a_dflash2_draft() {
    let draft = draft(&testdata().join("tiny_dflash2"));
    let file = testdata().join("tiny_dflash2_reference.safetensors");
    let reference = Reference(Array::load_safetensors(file).unwrap());
    let (taps, width) = (reference.floats("taps"), draft.config().tap_width());
    let rows = Array::from_slice(&taps, &[1, (taps.len() / width) as i32, width as i32]);
    let distance = distance_of_the_block(&tiny(), &draft, &reference, &rows);
    println!("block: {distance:e}");
    assert!(distance < DRAFT_TOLERANCE, "{distance}");
    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::dflash2::metal_runs_the_block_of_a_dflash2_draft");
}

/// How many of `proposed` the draft does not propose when it is fed nothing but the tokens of `truth`
/// before them. A few, because in BF16 the last bit of a fed row can swap two close candidates.
fn different_after(
    truth: &[i32],
    model: &Qwen35Model,
    draft: &BlockDraft,
    proposed: &[(usize, Vec<i32>)],
) -> usize {
    let differs = |(at, proposed): &&(usize, Vec<i32>)| {
        let mut context = draft.new_context(0);
        let rows = taps(model, draft, &truth[..at - 1], None);
        draft.append_context(&mut context, &rows).unwrap();
        let n = proposed.len();
        let (candidates, scores) = propose(model, draft, &context, truth[at - 1], n);
        best_path(&candidates, &scores, n) != *proposed
    };
    proposed.iter().filter(differs).count()
}

/// As with the MTP head: whatever number of drafts is accepted, wherever that happens, the reply
/// stays the plain one, and what the draft proposes next is what one proposes that was fed nothing but
/// the accepted tokens.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn rejected_block_drafts_leave_no_trace_in_the_model_or_the_draft() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let ids = Reference::open().ids("long.input_ids");
            let end_of_text = ids[37];
            let draft = draft(&testdata().join("tiny_dflash2"));
            let (mut proposals, mut different) = (0, 0);
            for budget in [12, 2048] {
                let model = tiny_with_budget(budget);
                let target = TappedQwen35::for_draft(&model, &draft);
                let mut rejected_after = std::collections::BTreeSet::new();
                for length in [1, 9, 10, 11, 12, 36, 37, 38, 39, 40, 64] {
                    let prompt = &ids[..length];
                    let greedy = config(40, SamplingParams::default(), 0);
                    let plain = generate(&model, prompt, &greedy, &CancelFlag::new(), &mut |_| {});
                    let plain = plain.unwrap().tokens;
                    let what = format!("budget {budget}, {length} tokens");
                    let mut proposer = BlockDraftProposer::new(&draft);
                    let run = speculate(&target, &mut proposer, prompt, &greedy, 7);
                    assert_eq!(run.output.tokens, plain, "{what}");

                    let truth = [prompt, &plain].concat();
                    let mut proposer = Corrected {
                        proposer: BlockDraftProposer::new(&draft),
                        truth: &truth,
                        wrong: end_of_text,
                        right_from: usize::MAX,
                        proposed: Vec::new(),
                    };
                    let run = speculate(&target, &mut proposer, prompt, &greedy, 7);
                    assert_eq!(run.output.tokens, plain, "{what}");
                    assert!(run.stats.accepted > 0 && run.stats.direct_rollbacks > 0);
                    assert_eq!(run.stats.replays, 0);

                    for (step, (at, proposed)) in proposer.proposed.iter().enumerate() {
                        rejected_after.insert((at + step % (proposed.len() + 1)) % 4);
                    }
                    proposals += proposer.proposed.len();
                    different += different_after(&truth, &model, &draft, &proposer.proposed);
                }
                assert_eq!(rejected_after.len(), 4, "{rejected_after:?}");
            }
            println!("{different} of {proposals} proposals differ");
            assert!(different * 20 < proposals);
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::dflash2::rejected_block_drafts_leave_no_trace_in_the_model_or_the_draft");
    });
}

/// As with the MTP head: the plain steps of a pause, pipelined or not, return the draft's rows, and the
/// draft gets them before it proposes again.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_pause_loses_none_of_the_rows_its_draft_needs() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let ids = Reference::open().ids("long.input_ids");
            let prompt = &ids[..38];
            let greedy = config(160, SamplingParams::default(), 0);
            let draft = draft(&testdata().join("tiny_dflash2"));
            for budget in [12, 2048] {
                let model = tiny_with_budget(budget);
                let plain = generate(&model, prompt, &greedy, &CancelFlag::new(), &mut |_| {});
                let plain = plain.unwrap().tokens;
                let truth = [prompt, &plain].concat();
                for pipelining in [Pipelining::Auto, Pipelining::Off] {
                    let what = format!("budget {budget}, {pipelining:?}");
                    let mut proposer = TimedHead(Corrected {
                        proposer: BlockDraftProposer::new(&draft),
                        truth: &truth,
                        wrong: ids[37],
                        right_from: prompt.len() + 60,
                        proposed: Vec::new(),
                    });
                    // A step over drafts costs 3.5 plain ones: the first ones lose, and the right
                    // ones gain.
                    let run = timed_run_as(
                        core_llm::Speculative::Auto,
                        &TappedQwen35::for_draft(&model, &draft),
                        &mut proposer,
                        prompt,
                        &greedy,
                        3,
                        3.5,
                        pipelining,
                    );
                    assert_eq!(run.output.tokens, plain, "{what}");
                    assert_eq!(run.report.speculative_demoted_at, None, "{what}");
                    let pipelined = run.stats.pipelined;
                    assert_eq!(pipelined > 40, pipelining == Pipelining::Auto, "{what}");
                    let proposed = &proposer.0.proposed;
                    let at: Vec<usize> = proposed.iter().map(|(at, _)| *at).collect();
                    assert!(
                        at.windows(2).any(|w| w[1] > w[0] + 40),
                        "{what}: no pause in {at:?}"
                    );
                    let different = different_after(&truth, &model, &draft, proposed);
                    println!("{what}: {different} of {} proposals differ", at.len());
                    assert!(different * 10 < at.len(), "{what}");
                }
            }
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::dflash2::a_pause_loses_none_of_the_rows_its_draft_needs");
    });
}

/// Sampled tokens follow the model's own distribution when the draft proposes them.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn sampled_block_drafts_keep_the_target_distribution() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let snapshot = snapshot_a_draft_agrees_with(12);
            let model = build(&Weights::from_lookup_dir(snapshot.path()).unwrap(), None);
            let draft_dir = draft_that_agrees();
            let draft = draft(draft_dir.path());
            let target = TappedQwen35::for_draft(&model, &draft);
            sampled_drafts_keep_the_distribution(&model, |prompt, config, drafts| {
                let mut proposer = BlockDraftProposer::new(&draft);
                speculate(&target, &mut proposer, prompt, config, drafts)
            });
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::dflash2::sampled_block_drafts_keep_the_target_distribution");
    });
}

/// A prompt longer than a piece, as tokens and as embeddings: the draft is fed what forwards of those
/// pieces would feed it, also where its window reaches back into the piece before the last.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_long_prompt_feeds_the_draft_from_every_piece() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let model = tiny();
            let draft = draft(&testdata().join("tiny_dflash2"));
            let layers = &draft.config().target_layer_ids;
            let length = PREFILL_TOKENS + 7;
            let ids: Vec<i32> = (0..length).map(|i| (i * i + 7 * i) % 249).collect();
            let mut cache = model.new_cache();
            let mut pieces = Vec::new();
            for (at, piece) in [0, PREFILL_TOKENS]
                .into_iter()
                .zip(ids.chunks(PREFILL_TOKENS as usize))
            {
                let (rows, _) = model
                    .forward_tapped(&input_ids(piece), &mut cache, at, layers, None, false)
                    .unwrap();
                pieces.extend(host(&rows));
            }
            let embeds = model.embed_input_ids(&input_ids(&ids)).unwrap();
            let positions: Vec<i32> = (0..length).collect();
            for kept in [5, 19, length as usize] {
                let expected = &pieces[pieces.len() - kept * draft.config().tap_width()..];
                let rows = taps(&model, &draft, &ids, Some(kept));
                assert_eq!(max_difference(&host(&rows), expected), 0.0, "{kept}");
                let (rows, _) = model
                    .prefill_tapped_from_embeds_with_deepstack(
                        &ids,
                        &embeds,
                        [positions.as_slice(); 3],
                        &mut model.new_cache(),
                        &vec![false; length as usize],
                        &[],
                        layers,
                        Some(kept),
                    )
                    .unwrap();
                // The positions of embeddings are roped by another function, which rounds its own way.
                let distance = max_difference(&host(&rows), expected);
                assert!(distance < TOLERANCE, "{kept}: {distance}");
            }
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::dflash2::a_long_prompt_feeds_the_draft_from_every_piece");
    });
}
