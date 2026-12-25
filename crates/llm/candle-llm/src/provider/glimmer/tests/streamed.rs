//! How often a streamed decoder is read for a prefill, and that its bits do not depend on it.
use super::*;
use crate::models::llama::tests as llama;

const LONGEST: usize = g::MAX_POSITION_EMBEDDINGS;

fn planned(positions: &[usize]) -> Vec<PlannedBoundary> {
    let boundary = |&position| PlannedBoundary {
        position,
        kind: core_llm::PrefixKind::Conversation,
        protected: false,
    };
    positions.iter().map(boundary).collect()
}

fn image() -> core_llm::ImageRef {
    core_llm::ImageRef::new(1, 1, vec![9, 80, 200]).unwrap()
}

/// `image` as the 576 tokens from 700 on.
fn one_image(image: &core_llm::ImageRef) -> g::Media<'_> {
    g::Media {
        grid: g::Grid::new(48 * 14, 48 * 14, false).unwrap(),
        frames: [image, image],
        tokens: 700..1276,
    }
}

/// The end of every tile of each pass, from position `at` on. `keep` are the context rows of a
/// draft.
fn passes(
    (prompt, media, at): (usize, &[g::Media<'_>], usize),
    captures: &[usize],
    free: usize,
    keep: Option<usize>,
) -> Vec<Vec<usize>> {
    let captures = planned(captures);
    let mut cuts = Cuts::new(prompt, media, at).unwrap();
    let first = cuts.first;
    let taps = |end| match keep {
        Some(keep) if end + keep > draft_read_at(&captures, first, end, prompt) => 5,
        _ => 0,
    };
    let mut passes = Vec::new();
    loop {
        let count = cuts.pass(&captures, free, taps).unwrap();
        if count == 0 {
            return passes;
        }
        let ends = (0..count).map(|_| cuts.next(&captures).unwrap().unwrap().0);
        passes.push(ends.collect());
    }
}

/// The real prefills over a streamed stack that counts its passes. It has no layers, so nothing
/// learned runs.
#[test]
fn glimmer_streamed_prefill_reads_the_layers_once_for_many_tiles() {
    let model = llama::streamed_without_layers().unwrap();
    let seen = model.stream_observation().unwrap();
    let ids = |n: usize| (0..n).map(|i| i as i32 % 32).collect::<Vec<_>>();
    for (prompt, at, captures, expected) in [
        (156, 0, &[][..], 1),
        (2048, 0, &[], 1),
        // A snapshot inside a pass does not end it.
        (2048, 0, &[1792], 1),
        (17_161, 0, &[], 3),
        (17_161, 0, &[1024, 16_896], 3),
        // After a prefix-cache hit.
        (17_161, 16_896, &[], 1),
    ] {
        let before = seen.passes();
        let mut cache = model.new_step_cache();
        let (logits, _, snapshots, _) = prefill(
            &model,
            &mut cache,
            at,
            &ids(prompt),
            &[],
            None,
            &planned(captures),
            false,
            None,
            None,
        )
        .unwrap();
        assert_eq!(logits.dims(), [1, 32]);
        assert_eq!(seen.passes() - before, expected, "{prompt} from {at}");
        let ends: Vec<_> = snapshots.iter().map(Boundary::len).collect();
        assert_eq!(ends, captures);
    }

    // A group needs as many passes as its longest prompt, and here that is one. The request whose
    // image cannot be encoded, for want of a tower, leaves it before the layers run.
    let image = image();
    let media = [one_image(&image)];
    let lanes = [156, 17_161, 2048, 1600].map(|n| BatchRequest {
        prompt_ids: ids(n),
        sampling: Default::default(),
        seed: None,
        max_new_tokens: 1,
        stop_tokens: Vec::new(),
    });
    let mut failed = [None, None, None, None];
    let mut wave = WavePrompts {
        model: &model,
        tiles: lanes
            .iter()
            .zip([&[][..], &[], &[], &media])
            .map(|(l, media)| Tiles::new(&l.prompt_ids, media, 0).unwrap())
            .collect(),
        vision: &|| Ok(None),
        failed: &mut failed,
        packed_bytes: 2 * g::HIDDEN_SIZE * 17_161,
    };
    let before = seen.passes();
    PrefilledWave::new(&model, &lanes, &mut wave, &[], &Default::default()).unwrap();
    assert_eq!(seen.passes() - before, 1);
    assert_eq!(failed.map(|e| e.is_some()), [false, false, false, true]);
}

/// What a pass holds never needs more than the price of the request has free while a layer runs.
#[test]
fn glimmer_streamed_passes_hold_rows_inside_the_price() {
    // The parts of `row_bytes` that only the attention or only the MLP of a layer uses.
    for drafted in [false, true] {
        let taps = if drafted { 5 } else { 0 };
        for prompt in 1..=16_384 {
            let rows = prompt.min(GLIMMER_BLOCK);
            let held = held_bytes(prompt, taps).min(free_bytes(drafted));
            let tapped = if drafted { rows * TAPPED_ROW_BYTES } else { 0 };
            let mlp = 4 * rows * 5 * g::INTERMEDIATE_SIZE;
            assert!(held <= mlp + tapped, "{prompt} during attention");
            let heads = 4 * rows * 6 * g::NUM_HEADS * g::HEAD_DIM;
            let packed = packed_attention_bytes(rows, 1, prompt).unwrap();
            let dense = attention_bytes(rows, prompt, prompt).unwrap();
            let attention = heads + packed.min(dense);
            assert!(held <= attention + tapped, "{prompt} during the MLP");
            // A group has the packed rows of its prompts too.
            let packed_rows = 2 * g::HIDDEN_SIZE * prompt;
            let held = held_bytes(prompt, 0).min(packed_rows + free_bytes(false));
            assert!(
                held <= packed_rows + mlp.min(attention),
                "{prompt} in a group"
            );
        }
    }

    let image = image();
    let media = [one_image(&image)];
    // (prompt, captures, passes without and with a draft that keeps 2,047 rows)
    for (prompt, captures, plain, drafted) in [
        ((156, &[][..], 0), &[][..], 1, 1),
        ((2048, &[], 0), &[], 1, 2),
        ((17_161, &[], 0), &[], 3, 3),
        ((17_161, &[], 0), &[1024, 16_896], 3, 4),
        ((17_161, &[], 16_896), &[], 1, 1),
        ((1600, &media, 0), &[512], 1, 1),
        ((LONGEST, &[], 0), &[], 152, 112),
    ] {
        for (keep, expected) in [(None, plain), (Some(2047), drafted)] {
            let free = free_bytes(keep.is_some());
            let streamed = passes(prompt, captures, free, keep);
            assert_eq!(streamed.len(), expected, "{} {keep:?}", prompt.0);
            // A resident decoder runs the same tiles, one per pass.
            let resident = passes(prompt, captures, 0, keep);
            assert!(resident.iter().all(|pass| pass.len() == 1));
            assert_eq!(streamed.concat(), resident.concat());
        }
    }
}

/// `synthetic` weights as a resident decoder and as one that streams its layers from `path`.
fn both(
    path: &Path,
    (cfg, tensors): (ModelConfig, std::collections::HashMap<String, Tensor>),
    device: &Device,
    dtype: DType,
) -> [CausalLm; 2] {
    let tensors: std::collections::HashMap<_, _> = tensors
        .into_iter()
        .map(|(key, t)| (key, t.to_dtype(dtype).unwrap()))
        .collect();
    candle_core::safetensors::save(&tensors, path).unwrap();
    let tensors = tensors
        .into_iter()
        .map(|(key, t)| (key, t.to_device(device).unwrap()))
        .collect();
    let weights = Weights::from_map(tensors, device.clone());
    let streamed = CausalLm::from_source_sequential_dtype(
        &weights,
        crate::residency::StreamedWeightsSource::File(path.into()),
        "",
        cfg.clone(),
        None,
        dtype,
        None,
        1,
        &core_llm::EncoderLoadOptions::full(),
    );
    [
        CausalLm::from_weights_dtype(&weights, "", cfg, None, dtype).unwrap(),
        streamed.unwrap(),
    ]
}

/// The bytes of a tensor, so that a comparison sees every bit.
fn bytes(t: &Tensor) -> Vec<u8> {
    let mut out = Vec::new();
    t.flatten_all().unwrap().write_bytes(&mut out).unwrap();
    out
}

/// The last logits and every layer's K/V.
fn left(logits: &Tensor, cache: &StepKvCache) -> Vec<Vec<u8>> {
    let mut left = vec![bytes(logits)];
    for layer in 0..KvCache::num_layers(cache) {
        let (k, v) = cache.layer_kv(layer).unwrap().unwrap();
        left.extend([bytes(&k), bytes(&v)]);
    }
    left
}

/// Tiles that share a pass over streamed layers leave the bits that resident layers leave, which
/// run one tile at a time: with snapshots inside a pass, from each of them on, with an image, for
/// a draft and in a group.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_prefill_matches_resident_layers() {
    use crate::models::block_draft::{tests as fixture, BlockDraftContext};
    let cpu = &candle_core::Device::Cpu;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    let models = both(&path, synthetic(), cpu, DType::F32);
    let seen = models[1].stream_observation().unwrap();
    let tower = crate::models::glimmer_vision::tests::position_tower();
    let image = image();
    let media = [one_image(&image)];
    let ids: Vec<i32> = (0..1600).map(|i| (i * i + i / 7) % 128).collect();
    let captures = planned(&[256, 512]);
    // The context keeps 299 rows, so the draft reads no row of some tiles.
    let draft = fixture::context_recorder_draft(300, &Default::default());
    for media in [&[][..], &media] {
        let run = |model: &CausalLm, at, start: Option<Boundary>, drafted: bool| {
            let mut cache = model.new_static_cache(1600).unwrap();
            if let Some(snapshot) = start {
                assert_eq!(restore(&ids, snapshot, &mut cache), at);
            }
            let context = BlockDraftContext::new_ring(draft.config(), cpu, DType::F32, 0);
            let mut proposer = BlockDraftProposer::for_causal(&draft, model);
            proposer.begin_with_context_for_test(context.unwrap());
            let (logits, hidden, snapshots, _) = prefill(
                model,
                &mut cache,
                at,
                &ids,
                media,
                Some(&tower),
                if at == 0 { &captures } else { &[] },
                !drafted,
                None,
                drafted.then_some(&mut proposer),
            )
            .unwrap();
            assert_eq!(cache.offset(), 1600);
            let mut left = left(&logits, &cache);
            left.extend(hidden.as_ref().map(bytes));
            if drafted {
                for snapshot in proposer.take_captured_all() {
                    let context = draft.restore_context(&snapshot).unwrap();
                    left.extend(context.tensors().map(bytes));
                }
                left.extend(proposer.context().unwrap().tensors().map(bytes));
            }
            (left, snapshots)
        };
        for drafted in [false, true] {
            let before = [seen.passes(), seen.layers_materialized()];
            let [(resident, _), (streamed, snapshots)] =
                models.each_ref().map(|m| run(m, 0, None, drafted));
            assert!(resident == streamed, "drafted {drafted}");
            let after = [seen.passes(), seen.layers_materialized()];
            assert_eq!([after[0] - before[0], after[1] - before[1]], [1, 4]);
            assert_eq!(snapshots.len(), 2);
            if !drafted {
                // All rows after the last layer cover the restored part too.
                let resident = &resident[..resident.len() - 1];
                for snapshot in snapshots {
                    let at = snapshot.len();
                    let (warm, _) = run(&models[1], at, Some(snapshot), false);
                    assert!(resident == &warm[..warm.len() - 1], "from {at}");
                }
            }
        }
    }

    // A group whose prompts differ in length, one of them with the image.
    let lanes = [1600, 90, 620].map(|n| BatchRequest {
        prompt_ids: ids[..n].to_vec(),
        sampling: Default::default(),
        seed: None,
        max_new_tokens: 1,
        stop_tokens: Vec::new(),
    });
    let group = |model: &CausalLm| {
        let mut failed = [None, None, None];
        let mut wave = WavePrompts {
            model,
            tiles: lanes
                .iter()
                .zip([&media[..], &[], &[]])
                .map(|(l, media)| Tiles::new(&l.prompt_ids, media, 0).unwrap())
                .collect(),
            vision: &|| {
                let tower = crate::models::glimmer_vision::tests::position_tower();
                Ok(Some(std::sync::Arc::new(tower)))
            },
            failed: &mut failed,
            packed_bytes: 2 * g::HIDDEN_SIZE * 1600,
        };
        let wave = PrefilledWave::new(model, &lanes, &mut wave, &[], &Default::default()).unwrap();
        [0, 1, 2].map(|i| {
            let (logits, cache) = wave.lane_for_test(i);
            left(logits, &cache)
        })
    };
    let before = seen.passes();
    let [resident, streamed] = models.each_ref().map(group);
    assert!(resident == streamed, "group");
    assert_eq!(seen.passes() - before, 1);

    // A request canceled in the second layer of its pass runs no further tile and loads no
    // further layer.
    let cancel = crate::decode::CancelFlag::new();
    let _scope = crate::decode::cancel::cancel_scope(&cancel);
    let mut cache = models[1].new_static_cache(1600).unwrap();
    let mut ran = Vec::new();
    let mut after = |layer: usize, tile: usize, _: &Tensor, _: &StepKvCache| {
        ran.push((layer, tile));
        if (layer, tile) == (1, 0) {
            cancel.cancel();
        }
        Ok(())
    };
    let tile = Tensor::ones((1, 3, 64), DType::F32, cpu).unwrap();
    let before = seen.layers_materialized();
    let canceled = models[1].prefill_tiles(vec![PromptTiles {
        tiles: vec![tile; 2],
        cache: &mut cache,
        cancel: &cancel,
        after: Some(&mut after),
    }]);
    assert!(matches!(
        canceled.unwrap()[..],
        [Err(crate::Error::Canceled)]
    ));
    assert_eq!(ran, [(0, 0), (0, 1), (1, 0)]);
    assert_eq!(seen.layers_materialized() - before, 2);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::glimmer_streamed_prefill_matches_resident_layers");
}

/// The same with the CUDA operations of every K/V format, on the 52 layers, heads and windows of
/// the shipped model with narrow random weights.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_prefill_matches_resident_layers_on_cuda() {
    use core_llm::glimmer::{
        int4::Execution::W4A16,
        source::{Kv, Mode},
    };
    let device = crate::device::new_cuda_for_test().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    let mut cfg = config();
    let tensors = synthetic_weights(&mut cfg);
    let mut models = both(&path, (cfg, tensors), &device, DType::BF16);
    // The local layers wrap in the tenth tile.
    let ids: Vec<i32> = (0..2600).map(|i| (i * i + i / 7) % 128).collect();
    let captures = planned(&[1024, 2560]);
    for mode in [
        Mode::Bf16,
        Mode::Int4 {
            activation: W4A16,
            kv: Kv::Int4,
        },
        Mode::Nvfp4 { kv: Kv::Nvfp4 },
    ] {
        for model in &mut models {
            llama::set_glimmer_mode(model, mode);
        }
        let run = |model: &CausalLm, at, start: Option<Boundary>| {
            let mut cache = model.new_static_cache(2700).unwrap();
            if let Some(snapshot) = start {
                assert_eq!(restore(&ids, snapshot, &mut cache), at);
            }
            let planned = if at == 0 { &captures[..] } else { &[] };
            let prefilled = __model_proof_output!(
                prefill(
                    model,
                    &mut cache,
                    at,
                    &ids,
                    &[],
                    None,
                    planned,
                    false,
                    None,
                    None
                ),
                first
            );
            let (logits, _, snapshots, _) = prefilled.unwrap();
            (left(&logits, &cache), snapshots)
        };
        let seen = models[1].stream_observation().unwrap();
        let before = [seen.passes(), seen.layers_materialized()];
        let [(resident, _), (streamed, snapshots)] =
            models.each_ref().map(|model| run(model, 0, None));
        let after = [seen.passes(), seen.layers_materialized()];
        assert_eq!([after[0] - before[0], after[1] - before[1]], [1, 52]);
        assert!(resident == streamed, "{mode:?}");
        assert_eq!(snapshots.len(), 2);
        for snapshot in snapshots {
            let at = snapshot.len();
            let (warm, _) = run(&models[1], at, Some(snapshot));
            assert!(resident == warm, "{mode:?} from {at}");
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::glimmer_streamed_prefill_matches_resident_layers_on_cuda");
}
