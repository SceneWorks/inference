//! Actual long-context decoder comparison with the shared Transformers fixture.
use mlx_llm::config::ModelConfig;
use mlx_llm::models::CausalLm;
use mlx_llm::primitives::{
    input_ids, CompiledKernelHandle, KvCache, PackedMetalKernel, Weights, PACKED_METAL_B8_IDENTITY,
};
use mlx_rs::{Array, Dtype};
use serde_json::Value;
use std::path::Path;

fn ids(v: &Value) -> Vec<i32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i32)
        .collect()
}

fn assert_reference(actual: &Array, expected: &Value, label: &str) {
    let actual = actual.as_dtype(Dtype::Float32).unwrap();
    let actual = actual.as_slice::<f32>();
    let expected: Vec<_> = expected
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(actual.len(), expected.len());
    let error = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = expected.iter().map(|x| x.abs()).fold(1.0f32, f32::max);
    println!("SLIDING_REFERENCE {label} max_abs={error:.6} scale={scale:.6}");
    assert!(
        error <= 0.035 * scale,
        "{label}: {error} exceeds BF16 tolerance for scale {scale}"
    );
}

fn compare(name: &str, windows: [Option<i32>; 4], config: &str, reference: &str, packed: bool) {
    let cfg = ModelConfig::from_json(&serde_json::from_str(config).unwrap()).unwrap();
    for (i, window) in windows.into_iter().enumerate() {
        assert_eq!(cfg.layer_sliding_window(i), window);
    }
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../testdata/sliding_attention")
        .join(name)
        .join("model.safetensors");
    let reference: Value = serde_json::from_str(reference).unwrap();
    use sha2::{Digest, Sha256};
    let digest = format!("{:x}", Sha256::digest(std::fs::read(&file).unwrap()));
    assert_eq!(digest, reference["weights_sha256"].as_str().unwrap());
    let model = CausalLm::from_weights(&Weights::from_file(file).unwrap(), "", cfg).unwrap();
    assert_eq!(
        model.tree_unsupported(),
        Some("sliding-window attention layers cannot verify a tree exactly")
    );
    assert!(
        reference["full_attention_mutation_max_error"]
            .as_f64()
            .unwrap()
            > 0.5
    );
    let prompt = ids(&reference["prompt"]);
    let decode_steps = ids(&reference["decode_steps"]);
    let mut cache: Box<dyn KvCache> = if packed {
        let reader = PackedMetalKernel::for_identity(PACKED_METAL_B8_IDENTITY).unwrap();
        let reader = CompiledKernelHandle::new(std::sync::Arc::new(reader));
        let selection = model.select_cache_with_packed_reader(reader, 1, prompt.len(), false);
        assert_eq!(
            selection.route(),
            &mlx_llm::primitives::CacheRoute::ExperimentalPacked
        );
        selection.into_cache()
    } else {
        Box::new(model.new_cache())
    };
    let logits = model
        .decode_logits_all(&input_ids(&prompt), cache.as_mut(), 0)
        .unwrap();
    assert_reference(&logits, &reference["prompt_logits"], name);
    for (i, &token) in decode_steps.iter().enumerate() {
        let logits = model
            .decode_logits(
                &input_ids(&[token]),
                cache.as_mut(),
                (prompt.len() + i) as i32,
            )
            .unwrap();
        assert_reference(
            &logits,
            &reference["decode_logits"][i],
            &format!("{name} decode {i}"),
        );
    }
    if packed {
        let evidence = model
            .packed_cache_evidence(cache.as_ref())
            .expect("actual packed cache evidence");
        assert_eq!(
            evidence.accepted_direct_calls,
            windows.len() * (1 + decode_steps.len())
        );
        assert_eq!(evidence.full_cache_dequantizations, 0);
        assert_eq!(evidence.failed_dispatches, 0);
        println!(
            "SLIDING_PACKED_REFERENCE direct_calls={} bits={} full_dequantizations={}",
            evidence.accepted_direct_calls, evidence.bits, evidence.full_cache_dequantizations
        );
    }
    crate::model_inference_device::record_model_inference_device();
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn gemma2_alternating_window_matches_transformers() {
    compare(
        "gemma2",
        [Some(4), None, Some(4), None],
        include_str!("../../testdata/sliding_attention/gemma2/config.json"),
        include_str!("../../testdata/sliding_attention/gemma2/reference.json"),
        false,
    );
    println!("MODEL_INFERENCE_BODY_COMPLETED sliding_attention::gemma2_alternating_window_matches_transformers");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mistral_window_matches_transformers() {
    compare(
        "mistral",
        [Some(4); 4],
        include_str!("../../testdata/sliding_attention/mistral/config.json"),
        include_str!("../../testdata/sliding_attention/mistral/reference.json"),
        false,
    );
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED sliding_attention::mistral_window_matches_transformers"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mistral_packed_window_matches_transformers() {
    mlx_rs::Device::set_default(&mlx_rs::Device::gpu());
    compare(
        "mistral_packed",
        [Some(4); 4],
        include_str!("../../testdata/sliding_attention/mistral_packed/config.json"),
        include_str!("../../testdata/sliding_attention/mistral_packed/reference.json"),
        true,
    );
    println!("MODEL_INFERENCE_BODY_COMPLETED sliding_attention::mistral_packed_window_matches_transformers");
}
