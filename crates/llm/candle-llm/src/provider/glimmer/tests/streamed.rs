//! How often a streamed decoder is read for a prefill, and that its bits do not depend on it.
use super::*;
use crate::models::llama::tests as llama;
#[cfg(feature = "cuda")]
use crate::primitives::lasting::LastingMemory;
#[cfg(feature = "cuda")]
use candle_quant_kernels::cuda_mempool::MemPool;

#[cfg(feature = "cuda")]
mod edge;
#[cfg(feature = "cuda")]
mod repeats;
mod shortage;
#[cfg(feature = "cuda")]
pub(super) mod stored;

const LONGEST: usize = g::MAX_POSITION_EMBEDDINGS;

/// A captured prefix, and that of the draft.
type Start = (Boundary, Option<crate::models::BlockDraftPrefixSnapshot>);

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

fn lane(prompt_ids: Vec<i32>) -> BatchRequest {
    BatchRequest {
        prompt_ids,
        sampling: Default::default(),
        seed: None,
        max_new_tokens: 1,
        stop_tokens: Vec::new(),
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

/// A prompt with a tile more than the budget of one pass holds the rows of.
fn beyond_one_pass() -> usize {
    free_bytes(false) / held_bytes(1, 0) + GLIMMER_BLOCK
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
        (beyond_one_pass(), 0, &[], 2),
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
    let group = |lengths: &[usize], last: &[g::Media<'_>]| {
        let lanes: Vec<_> = lengths.iter().map(|&n| lane(ids(n))).collect();
        let mut failed: Vec<_> = lengths.iter().map(|_| None).collect();
        let mut wave = WavePrompts {
            model: &model,
            tiles: (1..)
                .zip(&lanes)
                .map(|(i, l)| (l, if i == lengths.len() { last } else { &[] }))
                .map(|(l, media)| Tiles::new(&l.prompt_ids, media, 0).unwrap())
                .collect(),
            vision: &|| Ok(None),
            failed: &mut failed,
            free: free_wave_bytes(17_161),
        };
        let before = seen.passes();
        PrefilledWave::new(&model, &lanes, &mut wave, &[], &Default::default()).unwrap();
        let failed: Vec<_> = failed.iter().map(Option::is_some).collect();
        (failed, seen.passes() - before)
    };
    let failed = |expected: &[bool], passes| (expected.to_vec(), passes);
    assert_eq!(
        group(&[156, 17_161, 2048, 1600], &media),
        failed(&[false, false, false, true], 1)
    );
    // An image that ends past its prompt ends that request alone, after the three tiles before it.
    assert_eq!(group(&[156, 1000], &media), failed(&[false, true], 3));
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
            let mlp = rows * MLP_ROW_BYTES;
            assert!(held <= mlp + tapped, "{prompt} during attention");
            let heads = rows * ATTENTION_ROW_BYTES;
            let packed = packed_attention_bytes(rows, 1, prompt).unwrap();
            let dense = attention_bytes(rows, prompt, prompt).unwrap();
            let attention = heads + packed.min(dense);
            assert!(held <= attention + tapped, "{prompt} during the MLP");
            // A group has the packed rows of its prompts too.
            let packed_rows = 2 * g::HIDDEN_SIZE * prompt;
            let held = held_bytes(prompt, 0).min(free_wave_bytes(prompt));
            assert!(
                held <= packed_rows + mlp.min(attention),
                "{prompt} in a group"
            );
        }
    }

    // The price of 7,000 tokens beside their K/V and attention, which that room is a part of.
    let model = llama::streamed_without_layers().unwrap();
    let price = row_bytes(&model, DecodeRoute::PLAIN_ENGINE, 7000, 1).unwrap();
    let attention = attention_bytes(GLIMMER_BLOCK, 7001, 7001).unwrap() as u64;
    assert_eq!(price - attention, 215_590_144);

    let image = image();
    let media = [one_image(&image)];
    // (prompt, captures, passes without and with a draft that keeps 2,047 rows)
    for (prompt, captures, plain, drafted) in [
        ((156, &[][..], 0), &[][..], 1, 1),
        ((2048, &[], 0), &[], 1, 2),
        ((beyond_one_pass(), &[], 0), &[], 2, 2),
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

type TensorMap = std::collections::HashMap<String, Tensor>;

/// A decoder that streams the layers of `tensors` from `path`, where it stores them.
fn streamed(path: &Path, cfg: &ModelConfig, tensors: &TensorMap, device: &Device) -> CausalLm {
    candle_core::safetensors::save(tensors, path).unwrap();
    streamed_from(path, cfg, device)
}

/// A decoder that streams the layers in the file at `path`. Its other weights are read as the
/// product reads them, in the order of the file.
fn streamed_from(path: &Path, cfg: &ModelConfig, device: &Device) -> CausalLm {
    let layers = |key: &str| key.contains(".layers.");
    let weights = Weights::from_shards_without(vec![path.into()], device, &layers).unwrap();
    CausalLm::from_source_sequential_dtype(
        &weights,
        crate::residency::StreamedWeightsSource::File(path.into()),
        "",
        cfg.clone(),
        None,
        weights.require("lm_head.weight").unwrap().dtype(),
        None,
        1,
        &core_llm::EncoderLoadOptions::full(),
    )
    .unwrap()
}

/// The same decoder with all layers on the device.
fn resident(cfg: ModelConfig, tensors: &TensorMap, device: &Device) -> CausalLm {
    let tensors = tensors
        .iter()
        .map(|(key, t)| (key.clone(), t.to_device(device).unwrap()));
    let weights = Weights::from_map(tensors.collect(), device.clone());
    let dtype = weights.require("lm_head.weight").unwrap().dtype();
    CausalLm::from_weights_dtype(&weights, "", cfg, None, dtype).unwrap()
}

/// The bytes of a tensor, so that a comparison sees every bit.
fn bytes(t: &Tensor) -> Vec<u8> {
    let mut out = Vec::new();
    t.flatten_all().unwrap().write_bytes(&mut out).unwrap();
    out
}

/// The last logits and every layer's K/V. Equal bits of NaN would prove nothing.
fn left(logits: &Tensor, cache: &StepKvCache) -> Vec<Vec<u8>> {
    let values = logits.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(values.iter().all(|value| value.is_finite()));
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
    let (cfg, tensors) = synthetic();
    let streamed = streamed(&path, &cfg, &tensors, cpu);
    let models = [resident(cfg, &tensors, cpu), streamed];
    let seen = models[1].stream_observation().unwrap();
    let tower = crate::models::glimmer_vision::tests::position_tower();
    let image = image();
    let media = [one_image(&image)];
    let ids: Vec<i32> = (0..1600).map(|i| (i * i + i / 7) % 128).collect();
    // Either the whole prompt in one pass, or several passes. Those begin where the caches of the
    // local layers have wrapped, and go on with the context of the draft. It keeps 299 rows, so the
    // draft reads no row of some tiles. In the last case it keeps 599 rows, some of which come from
    // the captured prefix when a request begins there.
    for (media, split, window, captures) in [
        (&[][..], false, 300, [256, 512]),
        (&[], true, 300, [256, 512]),
        (&media, false, 300, [256, 512]),
        (&media, true, 300, [256, 512]),
        (&[], false, 600, [1024, 1280]),
    ] {
        let captures = planned(&captures);
        let draft = fixture::context_recorder_draft(window, &Default::default());
        let free = |drafted| match (split, drafted) {
            (false, _) => free_bytes(drafted),
            (true, false) => held_bytes(768, 0),
            (true, true) => held_bytes(512, 5),
        };
        let run = |model: &CausalLm, at, start: Option<Start>, drafted: bool| {
            let mut cache = model.new_static_cache(1600).unwrap();
            let context = BlockDraftContext::new_ring(draft.config(), cpu, DType::F32, 0);
            let mut proposer = BlockDraftProposer::for_causal(&draft, model);
            proposer.begin_with_context_for_test(context.unwrap());
            if let Some((prefix, context)) = start {
                assert_eq!(restore(&ids, prefix, &mut cache), at);
                if let Some(context) = context {
                    proposer.begin_glimmer_prefill(at, Some(&context)).unwrap();
                }
            }
            let (logits, hidden, snapshots, _) = prefill_within(
                if model.is_sequential() {
                    free(drafted)
                } else {
                    0
                },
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
            let contexts = proposer.take_captured_all();
            if drafted {
                left.extend(proposer.context().unwrap().tensors().map(bytes));
                for snapshot in &contexts {
                    let context = draft.restore_context(snapshot).unwrap();
                    left.extend(context.tensors().map(bytes));
                }
            }
            (left, snapshots, contexts)
        };
        for drafted in [false, true] {
            let before = [seen.passes(), seen.layers_materialized()];
            let [(resident, ..), (streamed, snapshots, contexts)] =
                models.each_ref().map(|m| run(m, 0, None, drafted));
            assert!(resident == streamed, "split {split}, drafted {drafted}");
            let after = [seen.passes(), seen.layers_materialized()];
            let passes = match (split, drafted) {
                (false, _) => 1,
                (true, false) => 3,
                (true, true) => 2,
            };
            let read = [after[0] - before[0], after[1] - before[1]];
            assert_eq!(read, [passes, 4 * passes]);
            assert_eq!(snapshots.len(), 2);
            assert_eq!(contexts.len(), if drafted { 2 } else { 0 });
            let mut contexts = contexts.into_iter();
            for snapshot in snapshots {
                let at = snapshot.len();
                let start = Some((snapshot, contexts.next()));
                let (warm, ..) = run(&models[1], at, start, drafted);
                // Only the first run captures contexts. All rows after the last layer, which only
                // a run without a draft returns, cover the restored part too.
                let same = warm.len() - usize::from(!drafted);
                assert_eq!(same > 1 + 2 * 4, drafted, "the context too");
                assert!(resident[..same] == warm[..same], "from {at}, {drafted}");
            }
        }
    }

    // A group whose prompts differ in length, one of them with the image.
    let lanes = [1600, 90, 620].map(|n| lane(ids[..n].to_vec()));
    let group = |model: &CausalLm, free| {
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
            free,
        };
        let wave = PrefilledWave::new(model, &lanes, &mut wave, &[], &Default::default()).unwrap();
        [0, 1, 2].map(|i| {
            let (logits, cache) = wave.lane_for_test(i);
            left(logits, &cache)
        })
    };
    let resident = group(&models[0], 0);
    for (free, passes) in [(free_wave_bytes(1600), 1), (held_bytes(768, 0), 3)] {
        let before = seen.passes();
        assert!(resident == group(&models[1], free), "group in {passes}");
        assert_eq!(seen.passes() - before, passes);
    }

    // A request canceled in the second layer of its pass runs no further tile and loads no
    // further layer. The last tile of the layer is no exception.
    for (canceled_at, expected) in [
        ((1, 0), &[(0, 0), (0, 1), (1, 0)][..]),
        ((1, 1), &[(0, 0), (0, 1), (1, 0), (1, 1)]),
    ] {
        let cancel = crate::decode::CancelFlag::new();
        let mut cache = models[1].new_static_cache(1600).unwrap();
        let mut ran = Vec::new();
        let mut after = |layer: usize, tile: usize, _: &Tensor, _: &StepKvCache| {
            ran.push((layer, tile));
            if (layer, tile) == canceled_at {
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
        assert_eq!(ran, expected);
        assert_eq!(seen.layers_materialized() - before, 2);
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::glimmer_streamed_prefill_matches_resident_layers");
}

#[cfg(feature = "cuda")]
fn as_bf16(tensors: TensorMap) -> TensorMap {
    let bf16 = |t: Tensor| t.to_dtype(DType::BF16).unwrap();
    tensors.into_iter().map(|(key, t)| (key, bf16(t))).collect()
}

/// Make a pool of at most `bytes` the current one of the device. It lives as long as the process.
#[cfg(feature = "cuda")]
fn cap_pool(bytes: u64) {
    use candle_core::cuda_backend::cudarc::driver::{sys, CudaContext};
    let context = CudaContext::new(0).unwrap();
    context.bind_to_thread().unwrap();
    // SAFETY: the context is bound, the properties are zeroed as the driver asks, and the pool is
    // never destroyed.
    unsafe {
        let mut properties: sys::CUmemPoolProps = std::mem::zeroed();
        properties.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.handleTypes = sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE;
        properties.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        properties.location.id = context.cu_device();
        properties.maxSize = bytes as usize;
        let mut pool = std::ptr::null_mut();
        sys::cuMemPoolCreate(&mut pool, &properties)
            .result()
            .unwrap();
        sys::cuDeviceSetMemPool(context.cu_device(), pool)
            .result()
            .unwrap();
    }
    std::mem::forget(context);
}

/// Run `run` on the device that a Glimmer load selects, set up as it is for the load and for the
/// requests: without CUDA graphs, and so on the NULL stream, and in the strict mode of cuBLAS.
#[cfg(feature = "cuda")]
fn on_loaded_device<T>(run: impl FnOnce(&Device) -> T) -> T {
    let _graphs = crate::decode::cuda_graphs_scope(Some(false));
    let device = crate::device::select_glimmer_device().unwrap();
    let stream = device.as_cuda_device().unwrap().cuda_stream();
    assert!(stream.cu_stream().is_null(), "not the stream of a load");
    crate::device::require_glimmer_math(&device).unwrap();
    run(&device)
}

/// The same with the CUDA operations: every K/V format on 52 narrow layers, then the price
/// on five layers of the full width, with adapter factors and a draft too.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_prefill_matches_resident_layers_on_cuda() {
    on_loaded_device(|device| {
        every_kv_format_matches(device);
        full_width_stays_inside_its_price(device);
    });

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::glimmer_streamed_prefill_matches_resident_layers_on_cuda");
}

/// Print the outcome of a comparison before it can fail, so that the log of a failed run shows the
/// ones before it.
#[cfg(feature = "cuda")]
fn compared(case: &str, resident: &[Vec<u8>], streamed: &[Vec<u8>]) {
    let same = resident == streamed;
    println!("GLIMMER_STREAMED_BITS {case}: same {same}");
    assert!(same, "{case}");
}

/// The 52 layers, heads and windows of the shipped model with narrow random weights leave the bits
/// of resident layers in every K/V format.
#[cfg(feature = "cuda")]
fn every_kv_format_matches(device: &Device) {
    use core_llm::glimmer::{
        int4::Execution::W4A16,
        source::{Kv, Mode},
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    let mut cfg = config();
    // The narrowest rows that the CUDA norm serves. The unit weight of the Q and K norms is a view
    // of the one for these rows, so a head must not be wider.
    cfg.hidden_size = g::HEAD_DIM as i32;
    let tensors = as_bf16(synthetic_weights(&mut cfg));
    let streamed = streamed(&path, &cfg, &tensors, device);
    let mut models = [resident(cfg, &tensors, device), streamed];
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
        let run = |model: &CausalLm, free, at, start: Option<Boundary>| {
            let mut cache = model.new_static_cache(2700).unwrap();
            if let Some(snapshot) = start {
                assert_eq!(restore(&ids, snapshot, &mut cache), at);
            }
            let planned = if at == 0 { &captures[..] } else { &[] };
            let prefilled = __model_proof_output!(
                prefill_within(
                    free,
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
        let (resident, _) = run(&models[0], 0, 0, None);
        // The last of three passes begins where the caches of the local layers have wrapped.
        for (free, passes) in [(free_bytes(false), 1), (held_bytes(1280, 0), 3)] {
            let before = [seen.passes(), seen.layers_materialized()];
            let (streamed, snapshots) = run(&models[1], free, 0, None);
            let after = [seen.passes(), seen.layers_materialized()];
            let read = [after[0] - before[0], after[1] - before[1]];
            compared(
                &format!("{mode:?} in {passes} passes"),
                &resident,
                &streamed,
            );
            assert_eq!(read, [passes, 52 * passes]);
            assert_eq!(snapshots.len(), 2);
            for snapshot in snapshots {
                let at = snapshot.len();
                let (warm, _) = run(&models[1], free, at, Some(snapshot));
                compared(
                    &format!("{mode:?} in {passes} passes, from {at}"),
                    &resident,
                    &warm,
                );
            }
        }
    }
}

/// Five layers of the full width, one of them global, with generated BF16 weights.
#[cfg(feature = "cuda")]
fn full_width_weights() -> (ModelConfig, TensorMap) {
    let cfg = full_width_config();
    // One tensor for each shape, because random values for all of them would take minutes.
    let mut made = std::collections::HashMap::new();
    let tensors = weights_of(&cfg, |dims, scale| {
        let make = || {
            let values = (0..dims.iter().product::<usize>())
                .map(|i| (((i * 7919) % 100_003) as f32 / 50_001.5 - 1.) * scale);
            let values = Tensor::from_iter(values, &Device::Cpu).unwrap();
            values.reshape(dims).unwrap().to_dtype(DType::BF16).unwrap()
        };
        made.entry(dims.to_vec()).or_insert_with(make).clone()
    });
    (cfg, tensors)
}

#[cfg(feature = "cuda")]
fn full_width_config() -> ModelConfig {
    let mut cfg = first_layers(5, g::SLIDING_WINDOW);
    cfg.vocab_size = 128;
    cfg
}

/// The step in which the CUDA pool grew in every run.
#[cfg(feature = "cuda")]
const POOL_STEP: i64 = 32 << 20;

/// Check that the entries of `prefix`, and nothing else, are in their own pool, and that it holds
/// little more than them. A new pool ends in a block that is not full, and an eviction can leave
/// one on either side of a prefix.
#[cfg(feature = "cuda")]
pub(super) fn only_prefixes_are_stored(lasting: &dyn LastingMemory, prefix: &PrefixCache) {
    assert!(lasting.pool().release());
    let held = lasting.pool().bytes().unwrap();
    let blocks = 2 * prefix.len() as u64;
    assert_eq!(held.used, prefix.resident_bytes(), "{held:?}");
    let most = held.used + blocks * POOL_STEP as u64;
    assert!(held.reserved <= most, "{held:?} for {blocks} more blocks");
}

/// Run `run` and return the most that the pool of the device and `lasting` held at one moment, read
/// every millisecond. Their own peaks can lie apart: idle memory of the first goes back to the
/// driver before a prefix takes some of the second.
#[cfg(feature = "cuda")]
pub(super) fn held_together<T>(
    lasting: &[std::sync::Arc<dyn LastingMemory>],
    run: impl FnOnce() -> T,
) -> (T, u64) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    struct End<'a>(&'a AtomicBool);
    impl Drop for End<'_> {
        fn drop(&mut self) {
            self.0.store(true, Relaxed);
        }
    }
    let ended = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let most = scope.spawn(|| {
            let pool = MemPool::device_current(0).unwrap();
            let mut most = 0;
            while !ended.load(Relaxed) {
                let kept = lasting.iter().map(|l| l.pool().bytes().unwrap().reserved);
                most = most.max(kept.sum::<u64>() + pool.reserved().unwrap());
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            most
        });
        let ran = {
            let _end = End(&ended);
            run()
        };
        (ran, most.join().unwrap())
    })
}

/// The prompts of one length that share no prefix.
#[cfg(feature = "cuda")]
const PROMPTS: usize = 7;

/// A prefill of [`full_width_weights`].
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Case {
    prompt: usize,
    drafted: bool,
    /// The positions where a prefix is captured.
    captures: &'static [usize],
    /// The position of the captured prefix that the request starts from, if any.
    restored: &'static [usize],
    /// Which prompt of its length it has. No two of them share a prefix. The second one follows the
    /// first, whose captured prefixes stay.
    nth: usize,
    /// Adapter factors on a local and the global layer.
    adapted: bool,
    /// NVFP4 K/V in the global layer, instead of BF16.
    packed: bool,
}

#[cfg(feature = "cuda")]
impl Case {
    const fn new(prompt: usize, drafted: bool) -> Self {
        Self {
            prompt,
            drafted,
            captures: &[],
            restored: &[],
            nth: 0,
            adapted: false,
            packed: false,
        }
    }

    fn name(&self) -> String {
        let mut name = self.prompt.to_string();
        for (part, holds) in [
            ("-draft", self.drafted),
            ("-captures", !self.captures.is_empty()),
            ("-restored", !self.restored.is_empty()),
            ("-second", self.nth > 0),
            ("-adapted", self.adapted),
            ("-packed", self.packed),
        ] {
            if holds {
                name.push_str(part);
            }
        }
        name
    }
}

/// The cases of the check of the price, and the passes of each. Factors stay on a model, and so
/// does the format of its K/V, so the cases with them come last.
#[cfg(feature = "cuda")]
fn full_width_cases() -> [(Case, usize); 16] {
    let beyond = beyond_one_pass();
    let adapted = |prompt, drafted| Case {
        adapted: true,
        ..Case::new(prompt, drafted)
    };
    [
        (Case::new(156, false), 1),
        (Case::new(256, false), 1),
        (Case::new(beyond, false), 2),
        (Case::new(beyond, true), 2),
        (Case::new(156, true), 1),
        (Case::new(256, true), 1),
        (
            Case {
                captures: &[1024, 16_896],
                ..Case::new(17_161, true)
            },
            4,
        ),
        (
            Case {
                restored: &[4096],
                ..Case::new(17_161, true)
            },
            3,
        ),
        (
            Case {
                captures: &[1024, 16_896],
                nth: 1,
                ..Case::new(17_161, true)
            },
            4,
        ),
        (adapted(156, false), 1),
        (adapted(256, false), 1),
        (adapted(beyond, false), 2),
        (adapted(beyond, true), 2),
        (adapted(17_161, true), 3),
        (
            Case {
                packed: true,
                ..adapted(beyond, true)
            },
            2,
        ),
        (
            Case {
                captures: &[1024, 16_896],
                packed: true,
                ..adapted(17_161, true)
            },
            4,
        ),
    ]
}

/// Run every case on `model`, which has no factors yet.
#[cfg(feature = "cuda")]
fn for_each_case(model: &mut CausalLm, mut run: impl FnMut(&CausalLm, Case, usize)) {
    let mut adapted = false;
    for (case, passes) in full_width_cases() {
        prepare(model, case, adapted);
        adapted = case.adapted;
        run(model, case, passes);
    }
}

/// Give `model` the factors and the K/V format of `case`. It may be `adapted` already.
#[cfg(feature = "cuda")]
fn prepare(model: &mut CausalLm, case: Case, adapted: bool) {
    if case.adapted && !adapted {
        llama::attach_random_glimmer_lora(model, &[1, 3]).unwrap();
    }
    if case.packed {
        use core_llm::glimmer::source::{Kv, Mode};
        llama::set_glimmer_mode(model, Mode::Nvfp4 { kv: Kv::Nvfp4 });
    }
}

/// The prefixes of an earlier request, kept on the device as the product keeps them.
#[cfg(feature = "cuda")]
struct Kept {
    prefix: PrefixCache,
    contexts: Vec<crate::models::BlockDraftPrefixSnapshot>,
}

/// What a prefill leaves: the logits, the K/V, the context of the draft, and the captured
/// prefixes of both.
#[cfg(feature = "cuda")]
struct Ran {
    logits: Tensor,
    cache: StepKvCache,
    context: Vec<Tensor>,
    prefixes: Vec<Boundary>,
    contexts: Vec<crate::models::BlockDraftPrefixSnapshot>,
}

/// The prefills of [`full_width_weights`], and a draft that reads all of its layers.
#[cfg(feature = "cuda")]
struct FullWidth {
    device: Device,
    /// The pool of the captured prefixes.
    lasting: std::sync::Arc<dyn LastingMemory>,
    /// Whether they go there, and not to the pool of the device.
    pooled: bool,
    draft: crate::models::block_draft::BlockDraft,
    ids: Vec<i32>,
}

/// What a prefill took of the pool of the device and of that of the prefixes, in bytes. `reserved` is
/// what they held right before it, after a trim. `used` is what of that nothing else could have: all
/// that the pool of the prefixes held, and what was in use in the other.
#[cfg(feature = "cuda")]
struct Measured<T = Ran> {
    ran: T,
    used: u64,
    reserved: u64,
    reserved_peak: u64,
    /// The part of `reserved_peak` that the pool of the prefixes held.
    lasting_peak: u64,
    /// The most that both pools held at one moment.
    together: u64,
    live_peak: u64,
    ms: u64,
}

#[cfg(feature = "cuda")]
impl FullWidth {
    fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            lasting: PrefixCache::with_budget(0).lasting(device).unwrap(),
            pooled: true,
            draft: crate::models::block_draft::tests::full_width_context_recorder_draft(device),
            ids: (0..17_161 + PROMPTS as i32)
                .map(|i| (i % 997 + i / 7) % 128)
                .collect(),
        }
    }

    /// The tokens of a request.
    fn ids(&self, case: Case) -> &[i32] {
        &self.ids[case.nth..][..case.prompt]
    }

    /// Run the request before `case`, if it has one, and keep its prefixes.
    fn kept(&self, model: &CausalLm, case: Case) -> Option<Kept> {
        let earlier = match case.restored {
            &[_] => Case {
                captures: case.restored,
                restored: &[],
                ..case
            },
            _ if case.nth > 0 => Case { nth: 0, ..case },
            _ => return None,
        };
        let ran = self.run(model, earlier, &mut None);
        let at: Vec<_> = ran.prefixes.iter().map(|prefix| prefix.len()).collect();
        assert_eq!(at, earlier.captures);
        let mut prefix = PrefixCache::with_budget(1 << 30);
        prefix.store_boundary_snapshots_for_adapter_with_draft(
            None,
            self.ids(earlier),
            crate::decode::FinishReason::MaxTokens,
            ran.prefixes,
            &[],
            &[],
            None,
        );
        assert!(prefix.resident_bytes() > 0);
        Some(Kept {
            prefix,
            contexts: ran.contexts,
        })
    }

    /// Run `case` once, and leave what [`Self::measure`] begins with. A second request follows the
    /// first one directly.
    fn warm(&self, model: &CausalLm, case: Case) -> Option<Kept> {
        if case.nth > 0 {
            self.run(model, case, &mut None);
            return self.kept(model, case);
        }
        let mut kept = self.kept(model, case);
        self.run(model, case, &mut kept);
        kept
    }

    fn run(&self, model: &CausalLm, case: Case, kept: &mut Option<Kept>) -> Ran {
        // Every request has this scope.
        #[cfg(feature = "cuda")]
        let _pool = keep_pool(&self.device).unwrap();
        let context = case.drafted.then(|| self.context_from(case, kept));
        self.run_in(model, case, context, kept)
    }

    /// The context of the draft where a request begins.
    fn context_from(
        &self,
        case: Case,
        kept: &Option<Kept>,
    ) -> crate::models::block_draft::BlockDraftContext {
        match kept {
            Some(kept) if !case.restored.is_empty() => {
                self.draft.restore_context(&kept.contexts[0]).unwrap()
            }
            _ => self.context(),
        }
    }

    fn context(&self) -> crate::models::block_draft::BlockDraftContext {
        crate::models::block_draft::BlockDraftContext::new_ring(
            self.draft.config(),
            &self.device,
            crate::device::compute_dtype(&self.device),
            0,
        )
        .unwrap()
    }

    fn run_in(
        &self,
        model: &CausalLm,
        case: Case,
        context: Option<crate::models::block_draft::BlockDraftContext>,
        kept: &mut Option<Kept>,
    ) -> Ran {
        let ids = self.ids(case);
        let mut cache = model.new_static_cache(case.prompt + 2).unwrap();
        cache.keep_snapshots_in(self.pooled.then(|| self.lasting.clone()));
        let at = kept.as_mut().map_or(0, |kept| {
            let restored = kept.prefix.restore_into(&mut cache, ids, false).unwrap();
            restored.map_or(0, |restored| restored.reused)
        });
        assert_eq!(at, case.restored.first().copied().unwrap_or(0));
        let mut proposer = context.map(|context| {
            let mut proposer = BlockDraftProposer::for_causal(&self.draft, model);
            proposer.begin_with_context_for_test(context);
            proposer
        });
        let prefilled = __model_proof_output!(
            prefill(
                model,
                &mut cache,
                at,
                ids,
                &[],
                None,
                &planned(case.captures),
                false,
                None,
                proposer.as_mut()
            ),
            first
        );
        let (logits, _, prefixes, _) = prefilled.unwrap();
        let context = proposer.iter().flat_map(|p| p.context().unwrap().tensors());
        Ran {
            logits,
            cache,
            context: context.cloned().collect(),
            prefixes,
            contexts: proposer.map_or(Vec::new(), |mut p| p.take_captured_all()),
        }
    }

    fn left(&self, ran: Ran) -> Vec<Vec<u8>> {
        let mut left = left(&ran.logits, &ran.cache);
        left.extend(ran.context.iter().map(bytes));
        for prefix in &ran.prefixes {
            left.extend(prefix.tensors_for_test().map(bytes));
        }
        for context in &ran.contexts {
            let context = self.draft.restore_context(context).unwrap();
            left.extend(context.tensors().map(bytes));
        }
        left
    }

    /// The prefixes that `case` captures, and the bytes of each.
    fn captured(&self, model: &CausalLm, case: Case) -> Vec<(PlannedBoundary, u64)> {
        let bytes = |at| {
            let context = self.draft.snapshot_bytes_for_len(at).unwrap();
            model.static_kv_bytes(at) as u64 + if case.drafted { context } else { 0 }
        };
        let captures = planned(case.captures).into_iter();
        captures.map(|b| (b, bytes(b.position))).collect()
    }

    /// The decoder's price of a prompt with its captured prefixes, and the passes that it needs.
    fn price(&self, model: &CausalLm, case: Case) -> (u64, usize) {
        let (route, keep) = if case.drafted {
            let route = DecodeRoute::Engine {
                proposer: ProposerKind::BlockDraft,
                drafts: 1,
            };
            (route, self.draft.config().context_rows())
        } else {
            (DecodeRoute::PLAIN_ENGINE, None)
        };
        let price = request_bytes(model, route, case.prompt, 1, 0).unwrap();
        // The price also has FP32 rows of logits, which are narrower here.
        let logits = 4 * (route.drafts() as usize + 5);
        let free = free_bytes(case.drafted);
        let at = case.restored.first().copied().unwrap_or(0);
        let planned = passes((case.prompt, &[], at), case.captures, free, keep);
        // As the admission of a request adds them.
        let captured: u64 = self
            .captured(model, case)
            .iter()
            .map(|(_, bytes)| bytes)
            .sum();
        let price = price + captured - (logits * (g::VOCAB_SIZE - 128)) as u64;
        (price, planned.len())
    }

    /// Prefill `case` with the pool scope of a request, counted by the driver. An earlier run of
    /// the case has compiled its kernels and read the file into memory.
    fn measure(&self, model: &CausalLm, case: Case, kept: &mut Option<Kept>) -> Measured {
        let context = case.drafted.then(|| self.context_from(case, kept));
        self.window(|| self.run_in(model, case, context, kept))
    }

    /// The pool of the device.
    fn pool(&self) -> MemPool {
        let Device::Cuda(cuda) = &self.device else {
            panic!("expected CUDA")
        };
        MemPool::device_current(cuda.cuda_stream().context().ordinal() as i32).unwrap()
    }

    /// What `run` takes of the pool, in the pool scope of a request.
    fn window<T>(&self, run: impl FnOnce() -> T) -> Measured<T> {
        let pool = self.pool();
        self.device.synchronize().unwrap();
        let retained = keep_pool(&self.device).unwrap();
        assert_eq!(pool.opportunistic_reuse(), Some(false));
        // Give back what earlier work left in the pool.
        assert!(pool.trim());
        let lasting = self.lasting.pool();
        assert!(lasting.release());
        let kept = lasting.bytes().unwrap();
        let used = pool.used().unwrap() + kept.reserved;
        let reserved = pool.reserved().unwrap() + kept.reserved;
        let live = pool.used().unwrap() + kept.used;
        assert!(pool.reset_high_water() && lasting.reset_high_water());
        let started = std::time::Instant::now();
        let (ran, together) = held_together(std::slice::from_ref(&self.lasting), run);
        self.device.synchronize().unwrap();
        let ms = started.elapsed().as_millis() as u64;
        let lasting = lasting.bytes().unwrap();
        let lasting_peak = lasting.reserved_high.max(lasting.reserved);
        let reserved_peak = pool.reserved_high().unwrap().max(pool.reserved().unwrap());
        let reserved_peak = reserved_peak + lasting_peak;
        let live_peak = pool.used_high().unwrap() + lasting.used_high - live;
        drop(retained);
        assert_eq!(pool.opportunistic_reuse(), Some(true));
        Measured {
            ran,
            used,
            reserved,
            reserved_peak,
            lasting_peak,
            together,
            live_peak,
            ms,
        }
    }
}

/// Five layers of the full width, one of them global, prefill the prompts of
/// [`full_width_cases`]: two shorter than the room for the rows of a pass and longer ones that
/// need several passes, without and with a draft that reads all five layers, with prefixes that
/// are captured inside a pass, from such a prefix on, right after another long prompt whose
/// prefixes stay, with adapter factors, and with packed K/V.
/// The bits are those of resident layers.
///
/// Live memory stays within the price of the request, waiting rows and the loaded layer included.
/// So does what the CUDA pool holds, freed memory that it keeps included. That is a measurement of
/// these cases and no bound: the pool of the same case peaks up to two steps of 32 MiB apart. Both
/// count from what was in use before the request, and the driver counts their peaks. The price is
/// the one of the decoder and of the captured prefixes: what else the draft's own price adds is no
/// part of it, and its context cache is made before.
#[cfg(feature = "cuda")]
fn full_width_stays_inside_its_price(device: &Device) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    let (cfg, tensors) = full_width_weights();
    crate::device::release_idle_memory(device);
    let mut streamed = streamed(&path, &cfg, &tensors, device);
    let full = FullWidth::new(device);
    let (mut live_over, mut pool_over) = (Vec::new(), Vec::new());
    let mut results = Vec::new();
    for_each_case(&mut streamed, |streamed, case, expected| {
        let (price, planned) = full.price(streamed, case);
        assert_eq!(planned, expected, "{case:?}");
        let seen = streamed.stream_observation().unwrap();
        let mut kept = full.warm(streamed, case);
        let before = seen.passes();
        let measured = full.measure(streamed, case, &mut kept);
        // Whatever the pool held beyond what was in use before counts for the request.
        let held = measured.reserved_peak - measured.used;
        let live = measured.live_peak;
        let read = seen.passes() - before;
        println!(
            "GLIMMER_STREAMED_POOL {}",
            serde_json::json!({"case": case.name(), "price_bytes": price,
                "pool_peak_bytes": held, "live_peak_bytes": live, "passes": read,
                "margin_steps": (price as i64 - held as i64) / POOL_STEP,
                "used_before_bytes": measured.used,
                "reserved_before_bytes": measured.reserved, "ms": measured.ms})
        );
        // The counters see the layer that is loaded.
        assert!(live > LAYER_BYTES as u64, "{live}");
        assert_eq!(read, planned);
        for (peak, over) in [(live, &mut live_over), (held, &mut pool_over)] {
            if peak > price {
                over.push((case.name(), peak, price));
            }
        }
        results.push((case, full.left(measured.ran)));
    });

    let mut resident = resident(cfg, &tensors, device);
    let mut streamed = results.iter();
    for_each_case(&mut resident, |resident, case, _| {
        compared(
            &format!("full width, {}", case.name()),
            &full.left(full.run(resident, case, &mut full.kept(resident, case))),
            &streamed.next().unwrap().1,
        );
    });
    for (case, adapted) in results.iter().filter(|(case, _)| case.adapted) {
        let plain = Case {
            adapted: false,
            ..*case
        };
        if let Some((_, plain)) = results.iter().find(|(case, _)| *case == plain) {
            assert!(plain != adapted, "the factors changed nothing");
        }
    }
    assert!(live_over.is_empty(), "live memory: {live_over:?}");
    assert!(
        pool_over.is_empty(),
        "the pool held more than the price: {pool_over:?}"
    );
}
