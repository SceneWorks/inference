use std::collections::HashMap;
use std::path::PathBuf;

use super::*;
use crate::models::block_draft::tests::proof_device;

fn fixtures() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/qwen4"))
}

fn tiny_config() -> Qwen35Config {
    let config = std::fs::read_to_string(fixtures().join("tiny/config.json")).unwrap();
    Qwen35Config::from_json(&serde_json::from_str(&config).unwrap()).unwrap()
}

/// The tiny checkpoint on `device`. The reference ran in f32, which a GPU would not choose.
fn tiny(device: &Device, dtype: DType) -> Qwen35Model {
    let weights = Weights::from_dir(fixtures().join("tiny"), device).unwrap();
    model(&weights, dtype)
}

fn model(weights: &Weights, dtype: DType) -> Qwen35Model {
    let prefix = "model.language_model";
    Qwen35Model::from_weights_dtype(weights, prefix, tiny_config(), None, dtype).unwrap()
}

fn reference() -> HashMap<String, Tensor> {
    candle_core::safetensors::load(fixtures().join("tiny_reference.safetensors"), &Device::Cpu)
        .unwrap()
}

fn ids_of(reference: &HashMap<String, Tensor>, case: &str) -> Vec<u32> {
    reference[&format!("{case}.input_ids")]
        .to_dtype(DType::U32)
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn ids(model: &Qwen35Model, tokens: &[u32]) -> Tensor {
    Tensor::from_slice(tokens, (1, tokens.len()), model.device()).unwrap()
}

/// How far `[1, S, n]` on any device is from the reference's unbatched `[S, n]`.
fn differences(ours: &Tensor, theirs: &Tensor) -> Tensor {
    let ours = ours.squeeze(0).unwrap().to_dtype(DType::F32).unwrap();
    assert_eq!(ours.dims(), theirs.dims());
    (ours.to_device(&Device::Cpu).unwrap() - theirs)
        .unwrap()
        .abs()
        .unwrap()
}

/// The largest of them.
fn gap(ours: &Tensor, theirs: &Tensor) -> f32 {
    let largest = differences(ours, theirs).max_all().unwrap();
    largest.to_scalar().unwrap()
}

/// Every position's logits when the tokens run in forwards of the given sizes.
fn run(model: &Qwen35Model, cache: &mut Qwen35Cache, tokens: &[u32], sizes: &[usize]) -> Tensor {
    let mut logits = Vec::new();
    let mut rest = tokens;
    for &size in sizes {
        let (now, later) = rest.split_at(size);
        let at = cache.offset();
        logits.push(model.forward(&ids(model, now), cache, at).unwrap());
        rest = later;
    }
    assert!(rest.is_empty());
    Tensor::cat(&logits, 1).unwrap()
}

/// What the suite accepts between two f32 implementations, for outputs of about 2 in size.
/// Transformers' own one-pass and token-by-token logits of `long` differ by 7e-5, and leaving out
/// any one part of the model moves a logit by more than 0.1.
const TOLERANCE: f32 = 5e-4;

/// Below the attention budget (`text`) and above it (`long`, which also has an end of text in the
/// middle), however the prompt is divided: the sizes put forward boundaries on every place in a
/// group of four tokens, inside the convolution's nine, and around the end of text at 37.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn tiny_logits_match_transformers_in_every_division_of_the_prompt() {
    let reference = reference();
    let (_guard, device) = proof_device();
    let model = tiny(&device, DType::F32);
    let divisions: &[(&str, &[usize])] = &[
        ("text", &[12]),
        ("text", &[5, 7]),
        ("text", &[1; 12]),
        ("long", &[64]),
        ("long", &[1; 64]),
        ("long", &[16, 16, 16, 16]),
        ("long", &[13, 1, 2, 7, 14, 27]),
        ("long", &[38, 26]),
        ("long", &[15, 1, 1, 1, 46]),
        ("long", &[3, 37, 5, 19]),
    ];
    for &(case, sizes) in divisions {
        let tokens = ids_of(&reference, case);
        let expected = &reference[&format!("{case}.logits")];
        for (kind, mut cache) in [
            ("growing", model.new_cache()),
            ("static", model.new_static_cache(tokens.len(), 0).unwrap()),
        ] {
            let gap = gap(&run(&model, &mut cache, &tokens, sizes), expected);
            println!("{case} {kind} {sizes:?}: {gap:e}");
            assert!(gap < TOLERANCE, "{case}, {kind} cache, {sizes:?}: {gap}");
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::tiny_logits_match_transformers_in_every_division_of_the_prompt");
}

/// The compute type of a GPU. In bf16 on the CPU (with a widened matrix product) the logits were
/// 0.014 (`text`) and 0.022 (`long`) from the f32 reference on average, and transformers' own bf16
/// is 0.011 and 0.024 from it; a lookup that adds nothing moves them by 0.35. The CPU has no bf16
/// matrix product of its own, so there f16 stands in and every mix of types runs.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn half_precision_logits_stay_near_the_reference() {
    let (_guard, device) = proof_device();
    let dtype = match device {
        Device::Cpu => DType::F16,
        _ => DType::BF16,
    };
    let reference = reference();
    let model = tiny(&device, dtype);
    for (case, sizes) in [
        ("text", vec![12]),
        ("text", vec![1; 12]),
        ("long", vec![64]),
        ("long", vec![1; 64]),
        ("long", vec![13, 1, 2, 7, 14, 27]),
    ] {
        let tokens = ids_of(&reference, case);
        let mut cache = model.new_static_cache(tokens.len(), 0).unwrap();
        let logits = run(&model, &mut cache, &tokens, &sizes);
        let mean = differences(&logits, &reference[&format!("{case}.logits")]);
        let mean: f32 = mean.mean_all().unwrap().to_scalar().unwrap();
        println!("{case} {dtype:?} {sizes:?}: {mean:e} on average");
        assert!(mean < 0.045, "{case}, {sizes:?}: {mean}");
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::half_precision_logits_stay_near_the_reference");
}

/// The residual streams after every layer, so a difference names the layer it starts in.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn tiny_streams_match_transformers_after_every_layer() {
    let reference = reference();
    let (_guard, device) = proof_device();
    let model = tiny(&device, DType::F32);
    let mut seen = Vec::new();
    let mixed = model
        .forward_hidden_checked(
            &ids(&model, &ids_of(&reference, "long")),
            &mut model.new_cache(),
            0,
            &mut |h| {
                seen.push(h.clone());
                Ok(())
            },
        )
        .unwrap();
    // The callback also sees the ids, every layer's input, and the final mix twice.
    for layer in 0..8 {
        let gap = gap(
            &seen[2 + 2 * layer],
            &reference[&format!("long.streams.{layer}")],
        );
        println!("layer {layer}: {gap:e}");
        assert!(gap < TOLERANCE, "layer {layer}: {gap}");
    }
    let gap = gap(&mixed, &reference["long.last_hidden"]);
    assert!(gap < TOLERANCE, "final mix: {gap}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::tiny_streams_match_transformers_after_every_layer");
}

/// Against picking by a stable sort, with many ties, rows that may select fewer groups than the
/// budget, and more groups than one device sort takes.
#[test]
fn the_best_groups_are_selected_and_the_earliest_wins_a_tie() {
    let (_guard, device) = proof_device();
    for (groups, k, values) in [
        (3, 3, 4),
        (4, 3, 2),
        (9, 3, 1),
        (40, 12, 5),
        (4097, 512, 3),
        (9000, 2048, 1000),
        // Whole pieces, in the first round of sorting and in the second.
        (8191, 512, 900),
        (8192, 512, 900),
        (8193, 512, 900),
        (20_000, 512, 20_000),
        (65_535, 512, 900),
        (65_536, 512, 900),
        (65_537, 512, 900),
    ] {
        // A fixed linear congruence: scores repeat about `groups / values` times.
        let rows = 4;
        let mut seed = 12345u64;
        let scores: Vec<f32> = (0..rows * groups)
            .map(|i| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let open = (i / groups + 1) * groups / rows;
                if i % groups < open {
                    ((seed >> 33) % values) as f32 / 8.0
                } else {
                    -1.0
                }
            })
            .collect();
        let mut expected = vec![0f32; scores.len()];
        for (row, expected) in scores.chunks(groups).zip(expected.chunks_mut(groups)) {
            let mut order: Vec<usize> = (0..groups).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            for &group in order.iter().take(k).filter(|&&g| row[g] >= 0.0) {
                expected[group] = 1.0;
            }
        }
        let scores = Tensor::from_vec(scores, (rows, groups), &device).unwrap();
        let selected = select_groups(&scores, k, &mut Ordinals::default()).unwrap();
        let selected: Vec<f32> = selected.flatten_all().unwrap().to_vec1().unwrap();
        assert!(selected == expected, "{k} of {groups} groups");
    }
}

/// The tiny checkpoint with its tensors changed by `edit`, in one file, as weights read from disk.
fn rewritten(
    device: &Device,
    edit: impl FnOnce(&mut HashMap<String, Tensor>),
) -> (tempfile::TempDir, Weights) {
    let mut tensors = HashMap::new();
    for part in 1..=3 {
        let file = fixtures().join(format!("tiny/model-{part:05}-of-00003.safetensors"));
        tensors.extend(candle_core::safetensors::load(file, &Device::Cpu).unwrap());
    }
    edit(&mut tensors);
    let dir = tempfile::tempdir().unwrap();
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    let weights = Weights::from_dir(dir.path(), device).unwrap();
    (dir, weights)
}

/// What transformers saves of a fine-tuned model: one tensor per expert and projection.
fn one_tensor_per_expert(tensors: &mut HashMap<String, Tensor>) {
    let fused: Vec<String> = tensors
        .keys()
        .filter(|name| name.contains(".mlp.experts."))
        .cloned()
        .collect();
    assert_eq!(fused.len(), 2 * 9);
    for name in fused {
        let tensor = tensors.remove(&name).unwrap();
        let (stem, projection) = name.rsplit_once('.').unwrap();
        for expert in 0..4 {
            let one = tensor.get(expert).unwrap();
            let mut put = |projection: &str, t: Tensor| {
                let name = format!("{stem}.{expert}.{projection}.weight");
                tensors.insert(name, t.force_contiguous().unwrap());
            };
            match projection {
                "down_proj" => put("down_proj", one),
                _ => {
                    put("gate_proj", one.narrow(0, 0, 16).unwrap());
                    put("up_proj", one.narrow(0, 16, 16).unwrap());
                }
            }
        }
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_checkpoint_with_one_tensor_per_expert_is_the_same_model() {
    let (_guard, device) = proof_device();
    let (_dir, weights) = rewritten(&device, one_tensor_per_expert);
    let model = model(&weights, DType::F32);
    let reference = reference();
    let tokens = ids_of(&reference, "long");
    let logits = run(&model, &mut model.new_cache(), &tokens, &[64]);
    let gap = gap(&logits, &reference["long.logits"]);
    println!("one tensor per expert: {gap:e}");
    assert!(gap < TOLERANCE, "{gap}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_checkpoint_with_one_tensor_per_expert_is_the_same_model");
}

/// A token embedding in system memory, as a GPU load of Qwen4 keeps it, gives the rows it gives from
/// the device, bit for bit.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn the_embedding_gives_the_same_rows_from_system_memory() {
    let (_guard, device) = proof_device();
    let weights = Weights::from_dir(fixtures().join("tiny"), &Device::Cpu).unwrap();
    let table = weights
        .require("model.language_model.embed_tokens.weight")
        .unwrap();
    let blocks = candle_core::quantized::QTensor::quantize(
        &table.to_dtype(DType::F32).unwrap(),
        crate::prepare::REMAINING_MATRIX_SPEC.dtype,
    )
    .unwrap();
    let blocks = crate::primitives::quant::to_ggml_block_tensor(&blocks).unwrap();
    let q8 = |device: &Device| {
        let table = crate::primitives::quant::Q8RowEmbedding::from_stored("t", &blocks, device);
        QwenEmbedding::Q8(std::sync::Arc::new(table.unwrap()))
    };
    let dense = |device: &Device| QwenEmbedding::Dense(table.to_device(device).unwrap());
    let ids = Tensor::from_iter(0..256u32, &device).unwrap();
    let ids = ids.reshape((2, 128)).unwrap();
    let mut seen = Vec::new();
    for make in [&q8 as &dyn Fn(&Device) -> QwenEmbedding, &dense] {
        let [here, there] = [&device, &Device::Cpu].map(|at| {
            let rows = make(at).forward(&ids).unwrap();
            assert!(rows.device().same_device(&device));
            let rows = rows.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
            rows.to_vec1::<f32>().unwrap()
        });
        assert!(here == there && here.iter().any(|&x| x != 0.0));
        seen.push(here);
    }
    assert!(seen[0] != seen[1]);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::the_embedding_gives_the_same_rows_from_system_memory");
}

/// The experts are nine tenths of the published checkpoint and the model holds copies of them, so a
/// load frees each layer's once the layer is built.
#[test]
fn a_load_frees_the_expert_tensors_it_copied() {
    let sources = |weights: &Weights| {
        let decoder =
            |name: &&str| name.contains("language_model") && name.contains(".mlp.experts.");
        weights.keys().filter(decoder).count()
    };
    let fused = |_: &mut HashMap<String, Tensor>| {};
    for (per_layer, edit) in [
        (2, &fused as &dyn Fn(&mut HashMap<String, Tensor>)),
        (3 * 4, &one_tensor_per_expert),
    ] {
        let (_dir, mut weights) = rewritten(&Device::Cpu, edit);
        assert_eq!(sources(&weights), 8 * per_layer);
        let prefix = "model.language_model";
        let cfg = tiny_config();
        Qwen35Model::from_weights_format_consuming(&mut weights, prefix, cfg, None).unwrap();
        assert_eq!(sources(&weights), 0);
    }
}

/// Returning to an earlier position restores everything a draft changed: the n-gram history, the
/// convolution's rows, the group a rejected token completed, and the KV and recurrent states.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_rolled_back_or_copied_cache_continues_exactly() {
    let reference = reference();
    let (_guard, device) = proof_device();
    let model = tiny(&device, DType::F32);
    let tokens = ids_of(&reference, "long");
    let expected = &reference["long.logits"];
    let rest = |cache: &mut Qwen35Cache, at: usize| {
        let logits = run(&model, cache, &tokens[at..], &vec![1; 64 - at]);
        gap(&logits, &expected.narrow(0, at, 64 - at).unwrap())
    };
    let drafted = 6;
    for kind in ["growing", "static"] {
        // Every place in a group, before and after the budget fills, and around the end of text.
        for at in (1..=18).chain(35..=42).chain([57]) {
            let mut cache = match kind {
                "growing" => model.new_cache_with_checkpoints(drafted),
                _ => model.new_static_cache(80, drafted).unwrap(),
            };
            run(&model, &mut cache, &tokens[..at], &[at]);
            let mut copy = cache.try_clone().unwrap();
            for kept in [0, 1, drafted] {
                // The draft's first `kept` tokens are the true ones.
                let mut draft = vec![7u32; drafted];
                let accepted = kept.min(64 - at);
                draft[..accepted].copy_from_slice(&tokens[at..at + accepted]);
                let mut trial = cache.try_clone().unwrap();
                run(&model, &mut trial, &draft, &[drafted]);
                trial.rollback_to((at + accepted) as i32).unwrap();
                let gap = rest(&mut trial, at + accepted);
                assert!(gap < TOLERANCE, "{kind}, {accepted} kept at {at}: {gap}");
            }
            // The clones above did not touch what they were made from.
            run(&model, &mut copy, &[9, 9, 9, 9, 9], &[5]);
            let gap = rest(&mut cache, at);
            assert!(gap < TOLERANCE, "{kind}, copied at {at}: {gap}");
        }
    }
    // Further back than the cache keeps is refused, and a reset starts over.
    let mut cache = model.new_cache_with_checkpoints(2);
    run(&model, &mut cache, &tokens, &[60, 1, 1, 1, 1]);
    assert!(matches!(
        cache.rollback_to(40),
        Err(Error::RollbackUnavailable { .. })
    ));
    cache.reset();
    assert!(rest(&mut cache, 0) < TOLERANCE);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_rolled_back_or_copied_cache_continues_exactly");
}

/// A prompt longer than two pieces, as tokens and as embeddings: the pieces run as forwards of their
/// own would, which the divisions above compare with the reference. Every token is a group here, so
/// the second piece ends on exactly two device sorts of groups, as a published model's prompt does
/// at 32,768 tokens.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_long_prompt_runs_in_pieces() {
    let (_guard, device) = proof_device();
    let weights = Weights::from_dir(fixtures().join("tiny"), &device).unwrap();
    let mut config = tiny_config();
    let sparse = &mut config.qwen4.as_mut().unwrap().sparse_attention;
    sparse.group_size = 1;
    assert_eq!(2 * PREFILL_CHUNK, 2 * SORT_WIDTH);
    let prefix = "model.language_model";
    let model = Qwen35Model::from_weights_dtype(&weights, prefix, config, None, DType::F32);
    let model = model.unwrap();
    let length = 2 * PREFILL_CHUNK + 301;
    let tokens: Vec<u32> = (0..length as u32).map(|i| (i * i + 7 * i) % 249).collect();
    let pieces = run(
        &model,
        &mut model.new_cache(),
        &tokens,
        &[PREFILL_CHUNK, PREFILL_CHUNK, 301],
    );
    let pieces = pieces
        .narrow(1, length - 301, 301)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap();
    let last = |logits: Tensor| gap(&logits.narrow(1, length - 301, 301).unwrap(), &pieces);
    let whole = run(&model, &mut model.new_cache(), &tokens, &[length]);
    assert_eq!(last(whole), 0.0);

    let embeds = model.embed_input_ids(&ids(&model, &tokens)).unwrap();
    let positions: Vec<i32> = (0..length as i32).collect();
    let mut cache = model.new_cache();
    let mut from_embeds = |staged: &[u32]| {
        let staged: Vec<i32> = staged.iter().map(|&id| id as i32).collect();
        cache.set_prompt_ids(&staged);
        model.forward_from_embeds_deepstack_with_hidden(
            &embeds,
            [&positions, &positions, &positions],
            &mut cache,
            &vec![false; length],
            &[],
        )
    };
    // Embeddings without the ids they stand for are refused before anything runs.
    assert!(from_embeds(&tokens[1..]).is_err());
    assert_eq!(last(from_embeds(&tokens).unwrap().0), 0.0);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_long_prompt_runs_in_pieces");
}

/// The published config's request price at 2k, 16k and 100k prompt tokens, from the config alone:
/// more than what a request keeps, linear in the context, and far below the memory a card has left
/// beside the weights.
#[test]
fn a_published_request_is_priced_by_what_the_decoder_allocates() {
    let config = std::fs::read_to_string(fixtures().join("config.json")).unwrap();
    let cfg = Qwen35Config::from_json(&serde_json::from_str(&config).unwrap()).unwrap();
    let qwen4 = cfg.qwen4.as_ref().unwrap();
    let moe = cfg.moe.as_ref().unwrap();
    let (slots, inter, hidden) = (
        moe.experts_per_tok,
        moe.moe_intermediate_size as usize,
        cfg.hidden_size as usize,
    );
    // The dense bank on a GPU, where the rows of a decode step may copy their experts.
    let copied =
        crate::primitives::moe::gathered_bytes_per_token(slots, inter, hidden, DType::BF16);
    assert!(copied > 50_000_000);
    let experts = |rows: usize| {
        let grouped = slots * (3 * inter + 2 * hidden) * 2 * rows;
        (grouped as u64).max(copied * rows.min(8) as u64)
    };
    // 30 linear layers, each with the newest state and the one before it: the last 3 rows of the
    // convolution's 8192 channels in bf16, and 32 heads of 128 x 128 in f32.
    let recurrent = 30 * 2 * (3 * 8192 * 2 + 32 * 128 * 128 * 4);
    let price = |prompt: usize, new: usize| {
        let shape = [prompt, prompt + new, 1];
        qwen4::request_bytes(&cfg, qwen4, DType::BF16, shape, recurrent, experts).unwrap()
    };
    // K and V of the 10 attention layers: 2 heads of 256 values in bf16.
    let kv = |positions: u64| positions * 10 * 2 * 2 * 256 * 2;

    let gib = |n: u64| n << 30;
    for (prompt, most) in [(2_048, gib(2)), (16_384, gib(3)), (100_000, gib(9))] {
        let priced = price(prompt, 256);
        let kept = kv(prompt as u64 + 256) + recurrent;
        assert!(priced > kept && priced < most, "{prompt}: {priced}");
        // A token of the prompt is never charged the experts it would copy in a decode step.
        assert!(priced < copied * prompt as u64 / 50, "{prompt}: {priced}");
    }
    // Linear once a prompt fills whole pieces, up to the rounding of the tie-break buffers.
    let step =
        |from: usize, to: usize| (price(to, 256) - price(from, 256)) as f64 / (to - from) as f64;
    let (near, far) = (step(16_384, 100_000), step(100_000, 1_000_000));
    assert!(
        (far / near - 1.0).abs() < 0.01,
        "{near} and {far} per token"
    );
    // A longer reply is paid for too.
    assert!(price(100_000, 8_192) - price(100_000, 256) >= kv(8_192 - 256));
}
