//! The native model against upstream's own modules on a tiny model with the real architecture
//! (`testdata/tiny`, from `native_parity.py tiny`: seeded weights, MERT parent + rank-4 adapters
//! merged the upstream way, 2 Conformer blocks, a 2-layer BART decoder, the real tokenizer and
//! grammar over a 1 s window).
//!
//! Hidden states are compared by max-abs and relative error (max-abs over the reference's max-abs),
//! never by cosine alone; the greedy tokens must match exactly.

use std::collections::HashMap;

use candle_audio::candle_core::{Device, Tensor};

use super::*;
use crate::tokenizer::FULL_TASK_PROMPTS;

pub(crate) fn tiny_reference() -> serde_json::Value {
    serde_json::from_str(include_str!("../../testdata/tiny/reference.json")).unwrap()
}

fn tensors(bytes: &[u8]) -> HashMap<String, Tensor> {
    candle_audio::candle_core::safetensors::load_buffer(bytes, &Device::Cpu).unwrap()
}

pub(crate) fn tiny_model_on(device: &Device) -> SheetSage2Model {
    let reference = tiny_reference();
    let config = &reference["sheetsage2_config"];
    SheetSage2Model::load(
        config,
        &config["backbone_config"],
        Weights::from_map(
            "tiny head",
            tensors(include_bytes!(
                "../../testdata/tiny/sheetsage2_head.safetensors"
            )),
        ),
        Weights::from_map(
            "tiny parent",
            tensors(include_bytes!(
                "../../testdata/tiny/mert_parent.safetensors"
            )),
        ),
        device,
    )
    .unwrap()
}

pub(crate) fn tiny_model() -> SheetSage2Model {
    tiny_model_on(&Device::Cpu)
}

/// `(max_abs, relative)` of `ours − theirs`, relative to the reference's max-abs.
fn error(ours: &Tensor, theirs: &Tensor) -> (f32, f32) {
    assert_eq!(ours.dims(), theirs.dims());
    let a = ours.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let b = theirs.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let max_abs = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let scale = b.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    (max_abs, max_abs / scale.max(f32::MIN_POSITIVE))
}

/// Every encoder state and the decoder memory match upstream within measured float32 tolerances.
///
/// Measured on aarch64 (all ≤ ~3e-6 relative); the thresholds are 1e-4 relative. Mutations that must
/// fail: skip the LoRA merge (relative error ≈ 1), drop the GRN's `+ x` residual, use natural log
/// instead of log10 in the dB step, or reverse `rotate_half`.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn encoder_states_match_upstream() {
    let _serial = crate::test_lock();
    let model = tiny_model();
    let reference = tensors(include_bytes!("../../testdata/tiny/reference.safetensors"));
    let waveform = reference["input.waveform"].to_vec1::<f32>().unwrap();
    let features = model.audio_features(&waveform).unwrap();
    let get = |k: &str| reference[k].unsqueeze(0).unwrap();
    let mut checks = vec![
        ("mel", error(&features.mel, &get("output.mel"))),
        (
            "input_hidden",
            error(&features.input_hidden, &get("output.input_hidden")),
        ),
        ("mixed", error(&features.mixed, &get("output.mixed"))),
        ("memory", error(&features.memory, &get("output.memory"))),
    ];
    for (i, block) in features.blocks.iter().enumerate() {
        checks.push((
            ["block.0", "block.1"][i],
            error(block, &get(&format!("output.block.{i}"))),
        ));
    }
    for (name, (max_abs, relative)) in &checks {
        println!("{name}: max_abs {max_abs:.3e} relative {relative:.3e}");
        assert!(*relative < 1e-4, "{name}: relative error {relative:.3e}");
    }
    // The streamed production path produces the same memory.
    let memory = model.encode(&waveform).unwrap();
    let (max_abs, _) = error(&memory, &features.memory);
    assert_eq!(
        max_abs, 0.0,
        "streamed layer mix must equal the materialized one"
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::encoder_states_match_upstream");
}

/// Greedy decoding under the grammar reproduces upstream's tokens exactly, and **every** step's raw
/// logits agree with upstream's (`output.step_logits`, one row per generated token) within 1e-4
/// relative. The fixture's seed was chosen so the tokens vary (20 distinct ids, no id repeated more
/// than three times in a row), decode strictly, have no near-ties (minimum greedy margin 0.0299), and
/// are well conditioned (upstream's own float32 run drifts at most 4.3e-5 from float64). Measured
/// native worst step: 4.8e-5 on aarch64.
///
/// Mutations that must fail: drop the BART position offset of 2, skip `layernorm_embedding`, use
/// the grammar-unmasked argmax, drop the self-attention KV cache (attend only to the new token), or
/// freeze the positions after the prefix.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn greedy_tokens_and_every_step_match_upstream() {
    let _serial = crate::test_lock();
    let model = tiny_model();
    let reference = tiny_reference();
    let tensors = tensors(include_bytes!("../../testdata/tiny/reference.safetensors"));
    let waveform = tensors["input.waveform"].to_vec1::<f32>().unwrap();
    let memory = model.encode(&waveform).unwrap();
    let prefix = model.tokenizer().prompt_prefix(&FULL_TASK_PROMPTS).unwrap();
    let mut steps: Vec<Vec<f32>> = Vec::new();
    let tokens = model
        .generate(
            &memory,
            &prefix,
            reference["max_sequence_length"].as_u64().unwrap() as usize,
            Some(reference["stop_time_seconds"].as_f64().unwrap()),
            |step| {
                steps.push(step.logits.to_vec());
                Ok(())
            },
        )
        .unwrap();
    let expected: Vec<u32> = reference["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(tokens, expected);
    let distinct: std::collections::BTreeSet<&u32> = expected[prefix.len()..].iter().collect();
    assert!(distinct.len() >= 12, "the oracle must vary: {distinct:?}");
    assert!(reference["greedy_min_margin"].as_f64().unwrap() > 0.01);
    let theirs = &tensors["output.step_logits"];
    assert_eq!(theirs.dim(0).unwrap(), steps.len());
    let mut worst = 0.0f32;
    for (i, ours) in steps.iter().enumerate() {
        let ours = Tensor::new(ours.as_slice(), &Device::Cpu).unwrap();
        let (_, relative) = error(&ours, &theirs.get(i).unwrap());
        worst = worst.max(relative);
        assert!(relative <= 1e-4, "step {i}: relative {relative:.3e}");
    }
    println!("{} steps, worst relative {worst:.3e}", steps.len());

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::greedy_tokens_and_every_step_match_upstream");
}

/// Incremental decoding (cached self-attention K/V, cached cross-attention K/V, positions offset by
/// the cache length) equals a full recompute of the whole sequence at every step, within 5e-5
/// relative (measured worst 8.3e-6; only summation order differs). Native only: it checks the cache
/// against the uncached path, independent of upstream.
///
/// Mutations that must fail: drop the self-attention KV cache, or freeze the positions after the
/// prefix.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn cached_steps_equal_a_full_recompute() {
    let _serial = crate::test_lock();
    let model = tiny_model();
    let reference = tiny_reference();
    let tensors = tensors(include_bytes!("../../testdata/tiny/reference.safetensors"));
    let memory = model
        .encode(&tensors["input.waveform"].to_vec1::<f32>().unwrap())
        .unwrap();
    let tokens: Vec<u32> = reference["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect();
    let prefix_len = model
        .tokenizer()
        .prompt_prefix(&FULL_TASK_PROMPTS)
        .unwrap()
        .len();
    let decoder = &model.decoder;
    let mut cache = decoder.start(&memory).unwrap();
    let mut incremental = vec![decoder.step(&mut cache, &tokens[..prefix_len]).unwrap()];
    for i in prefix_len..tokens.len() - 1 {
        incremental.push(decoder.step(&mut cache, &tokens[i..=i]).unwrap());
    }
    let mut worst = 0.0f32;
    for (k, cached) in incremental.iter().enumerate() {
        let mut fresh = decoder.start(&memory).unwrap();
        let full = decoder.step(&mut fresh, &tokens[..prefix_len + k]).unwrap();
        let (_, relative) = error(cached, &full);
        worst = worst.max(relative);
        assert!(relative <= 5e-5, "step {k}: relative {relative:.3e}");
    }
    println!("{} steps, worst relative {worst:.3e}", incremental.len());

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::cached_steps_equal_a_full_recompute");
}

/// A checkpoint that is not float32, has an extra tensor, or pairs with a different parent
/// architecture is refused at load, never silently accepted.
#[test]
fn load_refuses_mismatched_checkpoints() {
    let _serial = crate::test_lock();
    let reference = tiny_reference();
    let config = &reference["sheetsage2_config"];
    let head = || {
        tensors(include_bytes!(
            "../../testdata/tiny/sheetsage2_head.safetensors"
        ))
    };
    let parent = || {
        tensors(include_bytes!(
            "../../testdata/tiny/mert_parent.safetensors"
        ))
    };

    let mut extra = head();
    extra.insert(
        "stray".into(),
        Tensor::zeros(1, candle_audio::candle_core::DType::F32, &Device::Cpu).unwrap(),
    );
    let err = SheetSage2Model::load(
        config,
        &config["backbone_config"],
        Weights::from_map("h", extra),
        Weights::from_map("p", parent()),
        &Device::Cpu,
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("unexpected tensors"), "{err}");

    let mut missing = parent();
    missing.remove("layers.0.attn.query_proj.bias");
    let err = SheetSage2Model::load(
        config,
        &config["backbone_config"],
        Weights::from_map("h", head()),
        Weights::from_map("p", missing),
        &Device::Cpu,
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("missing tensor"), "{err}");

    let mut other = config["backbone_config"].clone();
    other["rotary_embedding_base"] = serde_json::json!(5000);
    let err = SheetSage2Model::load(
        config,
        &other,
        Weights::from_map("h", head()),
        Weights::from_map("p", parent()),
        &Device::Cpu,
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("architecture mismatch"), "{err}");

    let mut half = head();
    let w = half["layer_weight"]
        .to_dtype(candle_audio::candle_core::DType::F16)
        .unwrap();
    half.insert("layer_weight".into(), w);
    let err = SheetSage2Model::load(
        config,
        &config["backbone_config"],
        Weights::from_map("h", half),
        Weights::from_map("p", parent()),
        &Device::Cpu,
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("float32"), "{err}");
}

/// OPT-21 / SW-7448 AC1: BART `StaticKvCache` (in-place preallocated KV + zero-copy `sdpa_gqa`)
/// matches the reference `Tensor::cat` growing-KV path step-for-step on every logit and token,
/// while keeping every layer's K/V storage addresses constant across the entire decode.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn bart_static_kv_cache_matches_tensor_cat() {
    let _serial = crate::test_lock();
    let model = tiny_model();
    let reference = tiny_reference();
    let ref_tensors = tensors(include_bytes!("../../testdata/tiny/reference.safetensors"));
    let waveform = ref_tensors["input.waveform"].to_vec1::<f32>().unwrap();
    let memory = model.encode(&waveform).unwrap();
    let tokens: Vec<u32> = reference["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect();
    let prefix = model.tokenizer().prompt_prefix(&FULL_TASK_PROMPTS).unwrap();
    let prefix_len = prefix.len();
    let max_len = reference["max_sequence_length"].as_u64().unwrap() as usize;
    let decoder = &model.decoder;
    let num_layers = model.config().decoder_layers;

    // Boundary error checks on the real Decoder: capacity == 0, capacity > max_positions,
    // empty token slice, and past + n > cache.capacity() all return Error::Request without
    // mutating cache.len().
    assert!(matches!(
        decoder.start_with_capacity(&memory, 0).err().unwrap(),
        Error::Request(_)
    ));
    assert!(matches!(
        decoder
            .start_with_capacity(&memory, decoder.max_positions() + 1)
            .err()
            .unwrap(),
        Error::Request(_)
    ));
    {
        let mut tight_cache = decoder.start_with_capacity(&memory, prefix_len).unwrap();
        assert!(matches!(
            decoder.step(&mut tight_cache, &[]).unwrap_err(),
            Error::Request(_)
        ));
        assert_eq!(tight_cache.len(), 0);
        let _ = decoder
            .step(&mut tight_cache, &tokens[..prefix_len])
            .unwrap();
        assert_eq!(tight_cache.len(), prefix_len);
        assert!(matches!(
            decoder.step(&mut tight_cache, &[]).unwrap_err(),
            Error::Request(_)
        ));
        assert_eq!(tight_cache.len(), prefix_len);
        assert!(matches!(
            decoder
                .step(&mut tight_cache, &[tokens[prefix_len]])
                .unwrap_err(),
            Error::Request(_)
        ));
        assert_eq!(tight_cache.len(), prefix_len);
    }

    let mut static_cache = decoder.start_with_capacity(&memory, max_len).unwrap();
    assert_eq!(static_cache.capacity(), max_len);
    assert_eq!(
        static_cache.self_kv_bytes(),
        decoder.static_kv_cache_bytes(max_len)
    );
    let initial_addrs: Vec<(usize, usize)> = (0..num_layers)
        .map(|l| static_cache.self_kv_storage_addresses(l).unwrap())
        .collect();

    let mut cat_cache = decoder.start_cat(&memory).unwrap();

    // Autoregressive single-token steps + grammar-constrained greedy choice parity (matching
    // `SheetSage2Model::generate`'s stop_time -> EOS termination).
    let tokenizer = model.tokenizer();
    let stop_time = reference["stop_time_seconds"].as_f64().unwrap();
    let out_index = prefix.iter().position(|&t| t == OUT).unwrap();
    let mut state = GrammarState::new();
    for &t in &prefix[out_index + 1..] {
        state.update(tokenizer, t).unwrap();
    }
    let mut generated = prefix.clone();
    let mut next_input = tokens[..prefix_len].to_vec();
    let mut step_count = 0usize;
    let mut worst_rel = 0.0f32;
    while generated.len() < max_len {
        let s_logits = decoder.step(&mut static_cache, &next_input).unwrap();
        let c_logits = decoder.step_cat(&mut cat_cache, &next_input).unwrap();
        let (step_abs, step_rel) = error(&s_logits, &c_logits);
        worst_rel = worst_rel.max(step_rel);
        assert!(
            step_rel <= 5e-5,
            "step {step_count}: max_abs {step_abs:.3e} relative {step_rel:.3e}"
        );
        for (layer, &want) in initial_addrs.iter().enumerate() {
            assert_eq!(
                static_cache.self_kv_storage_addresses(layer).unwrap(),
                want,
                "layer {layer} storage address moved at decode step {step_count}"
            );
        }
        let mut s_vec = s_logits.to_vec1::<f32>().unwrap();
        let mut c_vec = c_logits.to_vec1::<f32>().unwrap();
        let allowed = state.allowed(tokenizer);
        mask_logits(&mut s_vec, &allowed);
        mask_logits(&mut c_vec, &allowed);
        let s_tok = argmax_first(&s_vec);
        let c_tok = argmax_first(&c_vec);
        assert_eq!(
            s_tok, c_tok,
            "StaticKvCache vs Tensor::cat token mismatch at step {step_count}"
        );
        generated.push(s_tok);
        step_count += 1;
        let mut finished = state.update(tokenizer, s_tok).unwrap();
        if !finished {
            if let Some(id) = tokenizer.time_id(s_tok) {
                if tokenizer.token_type(s_tok).unwrap() == TokenType::Time
                    && f64::from(id) / f64::from(tokenizer.time_hz()) >= stop_time
                {
                    generated.push(EOS);
                    finished = true;
                }
            }
        }
        if finished {
            break;
        }
        next_input = vec![s_tok];
    }
    if generated.last() != Some(&EOS) {
        generated.push(EOS);
    }
    assert_eq!(generated, tokens);
    println!(
        "{step_count} steps verified (StaticKvCache vs Tensor::cat), worst relative {worst_rel:.3e}"
    );

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED model::tests::bart_static_kv_cache_matches_tensor_cat"
    );
}

#[cfg(any(feature = "metal", feature = "cuda"))]
fn assert_device_parity_with_cpu(device: &Device) {
    crate::provider::check_device(device).unwrap();
    let cpu_model = tiny_model_on(&Device::Cpu);
    let dev_model = tiny_model_on(device);
    let reference = tiny_reference();
    let ref_tensors = tensors(include_bytes!("../../testdata/tiny/reference.safetensors"));
    let waveform = ref_tensors["input.waveform"].to_vec1::<f32>().unwrap();

    let cpu_feat = cpu_model.audio_features(&waveform).unwrap();
    let dev_feat = dev_model.audio_features(&waveform).unwrap();
    let mut checks = vec![
        ("mel", error(&dev_feat.mel, &cpu_feat.mel)),
        (
            "input_hidden",
            error(&dev_feat.input_hidden, &cpu_feat.input_hidden),
        ),
        ("mixed", error(&dev_feat.mixed, &cpu_feat.mixed)),
        ("memory", error(&dev_feat.memory, &cpu_feat.memory)),
    ];
    for (i, (dev_b, cpu_b)) in dev_feat.blocks.iter().zip(&cpu_feat.blocks).enumerate() {
        checks.push((["block.0", "block.1"][i], error(dev_b, cpu_b)));
    }
    for (name, (max_abs, rel)) in &checks {
        println!(
            "{} {name} vs cpu: max_abs {max_abs:.3e} relative {rel:.3e}",
            crate::provider::device_label(device)
        );
        assert!(
            *rel <= 1e-4,
            "{} {name}: relative error {rel:.3e} exceeds 1e-4",
            crate::provider::device_label(device)
        );
    }

    // Streamed encode matches materialized features.memory on the accelerator.
    let dev_memory = dev_model.encode(&waveform).unwrap();
    let (enc_abs, enc_rel) = error(&dev_memory, &dev_feat.memory);
    assert!(
        enc_rel <= 1e-6,
        "streamed encode diverged from audio_features on {}: max_abs {enc_abs:.3e} rel {enc_rel:.3e}",
        crate::provider::device_label(device)
    );

    // Full grammar-constrained greedy decode parity (exercises BART StaticKvCache on `device`).
    let prefix = cpu_model
        .tokenizer()
        .prompt_prefix(&FULL_TASK_PROMPTS)
        .unwrap();
    let max_len = reference["max_sequence_length"].as_u64().unwrap() as usize;
    let stop = Some(reference["stop_time_seconds"].as_f64().unwrap());
    let mut cpu_steps: Vec<Vec<f32>> = Vec::new();
    let cpu_tokens = cpu_model
        .generate(&cpu_feat.memory, &prefix, max_len, stop, |step| {
            cpu_steps.push(step.logits.to_vec());
            Ok(())
        })
        .unwrap();
    let mut dev_steps: Vec<Vec<f32>> = Vec::new();
    let dev_tokens = dev_model
        .generate(&dev_memory, &prefix, max_len, stop, |step| {
            dev_steps.push(step.logits.to_vec());
            Ok(())
        })
        .unwrap();
    assert_eq!(
        dev_tokens,
        cpu_tokens,
        "{} greedy tokens diverged from CPU",
        crate::provider::device_label(device)
    );
    assert_eq!(dev_steps.len(), cpu_steps.len());
    let mut worst_logit_rel = 0.0f32;
    for (i, (d, c)) in dev_steps.iter().zip(&cpu_steps).enumerate() {
        let d_t = Tensor::new(d.as_slice(), &Device::Cpu).unwrap();
        let c_t = Tensor::new(c.as_slice(), &Device::Cpu).unwrap();
        let (_, rel) = error(&d_t, &c_t);
        worst_logit_rel = worst_logit_rel.max(rel);
        assert!(
            rel <= 1e-4,
            "{} step {i} logits vs cpu: relative {rel:.3e} exceeds 1e-4",
            crate::provider::device_label(device)
        );
    }

    // Verify StaticKvCache stays bounded and matches Tensor::cat on the accelerator as well; on
    // CUDA/CPU (where `storage_address` is supported), also assert raw storage pointer stability.
    let mut cache = dev_model
        .decoder
        .start_with_capacity(&dev_memory, max_len)
        .unwrap();
    let expected_kv_bytes = dev_model.decoder_static_kv_bytes(max_len);
    assert_eq!(cache.capacity(), max_len);
    assert_eq!(cache.self_kv_bytes(), expected_kv_bytes);
    let num_layers = dev_model.config().decoder_layers;
    let initial_addrs: Option<Vec<(usize, usize)>> = if !device.is_metal() {
        Some(
            (0..num_layers)
                .map(|l| cache.self_kv_storage_addresses(l).unwrap())
                .collect(),
        )
    } else {
        None
    };
    let mut cat_cache = dev_model.decoder.start_cat(&dev_memory).unwrap();
    let s0 = dev_model.decoder.step(&mut cache, &prefix).unwrap();
    let c0 = dev_model.decoder.step_cat(&mut cat_cache, &prefix).unwrap();
    let (_, r0) = error(&s0, &c0);
    assert!(
        r0 <= 1e-4,
        "accelerator prefix StaticKvCache vs cat: {r0:.3e}"
    );
    let s1 = dev_model
        .decoder
        .step(&mut cache, &[dev_tokens[prefix.len()]])
        .unwrap();
    let c1 = dev_model
        .decoder
        .step_cat(&mut cat_cache, &[dev_tokens[prefix.len()]])
        .unwrap();
    let (_, r1) = error(&s1, &c1);
    assert!(
        r1 <= 1e-4,
        "accelerator step-1 StaticKvCache vs cat: {r1:.3e}"
    );
    assert_eq!(cache.len(), prefix.len() + 1);
    assert_eq!(cache.self_kv_bytes(), expected_kv_bytes);
    if let Some(addrs) = initial_addrs {
        for (l, &want) in addrs.iter().enumerate() {
            assert_eq!(
                cache.self_kv_storage_addresses(l).unwrap(),
                want,
                "layer {l} StaticKvCache storage moved on {}",
                crate::provider::device_label(device)
            );
        }
    }
    println!(
        "{} vs cpu: {} tokens exact, worst step logit relative {worst_logit_rel:.3e}",
        crate::provider::device_label(device),
        dev_tokens.len()
    );
}

#[cfg(feature = "metal")]
mod metal {
    use super::*;

    /// OPT-21 / SW-7448 AC1: SheetSage2 + MERT-v2 running on Metal (bridging only ConvNeXt GRN's
    /// L2 time-reduction through CPU float64, with BART `StaticKvCache`) matches `Device::Cpu`
    /// across every encoder state, every decode logit, and every greedy token.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn metal_grn_bridge_and_decoder_match_cpu() {
        let _serial = crate::test_lock();
        let metal = Device::new_metal(0).expect("a Metal device on a metal build");
        assert_device_parity_with_cpu(&metal);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED model::tests::metal::metal_grn_bridge_and_decoder_match_cpu"
        );
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;

    /// OPT-21 / SW-7448 AC1: SheetSage2 + MERT-v2 running on CUDA (native F64 GRN + BART
    /// `StaticKvCache`) matches `Device::Cpu` across every encoder state, every decode logit, and
    /// every greedy token.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cuda_encoder_and_decoder_match_cpu() {
        let _serial = crate::test_lock();
        let cuda = Device::new_cuda(0).expect("a CUDA device on a cuda build");
        assert_device_parity_with_cpu(&cuda);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED model::tests::cuda::cuda_encoder_and_decoder_match_cpu"
        );
    }
}
