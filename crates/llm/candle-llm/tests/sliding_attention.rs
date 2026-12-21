//! Actual long-context decoder comparison with the shared Transformers fixture.
#[macro_use]
#[path = "../../test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

use candle_core::{DType, Device, Tensor};
use candle_llm::config::ModelConfig;
use candle_llm::models::CausalLm;
use candle_llm::primitives::{input_ids, Weights};
use serde_json::Value;
use std::path::Path;

fn ids(v: &Value) -> Vec<i32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i32)
        .collect()
}

fn assert_reference(actual: &Tensor, expected: &Value, label: &str) {
    let actual = actual
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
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
        error <= 0.0002 * scale,
        "{label}: {error} exceeds F32 tolerance for scale {scale}"
    );
}

fn compare(name: &str, windows: [Option<i32>; 4], config: &str, reference: &str) {
    let cfg = ModelConfig::from_json(&serde_json::from_str(config).unwrap()).unwrap();
    for (i, window) in windows.into_iter().enumerate() {
        assert_eq!(cfg.layer_sliding_window(i), window);
    }
    let device = Device::Cpu;
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../testdata/sliding_attention")
        .join(name)
        .join("model.safetensors");
    let reference: Value = serde_json::from_str(reference).unwrap();
    use sha2::{Digest, Sha256};
    let digest = format!("{:x}", Sha256::digest(std::fs::read(&file).unwrap()));
    assert_eq!(digest, reference["weights_sha256"].as_str().unwrap());
    let model = CausalLm::from_weights_dtype(
        &Weights::from_file(file, &device).unwrap(),
        "",
        cfg,
        None,
        DType::F32,
    )
    .unwrap();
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
    let mut cache = model.new_cache();
    let logits = __model_proof_output!(model.decode_logits_all(
        &input_ids(&prompt, &device).unwrap(),
        &mut cache,
        0
    ))
    .unwrap();
    assert_reference(&logits, &reference["prompt_logits"], name);
    for (i, token) in ids(&reference["decode_steps"]).into_iter().enumerate() {
        let logits = __model_proof_output!(model.decode_logits(
            &input_ids(&[token], &device).unwrap(),
            &mut cache,
            (prompt.len() + i) as i32
        ))
        .unwrap();
        assert_reference(
            &logits,
            &reference["decode_logits"][i],
            &format!("{name} decode {i}"),
        );
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn gemma2_alternating_window_matches_transformers() {
    compare(
        "gemma2",
        [Some(4), None, Some(4), None],
        include_str!("../../testdata/sliding_attention/gemma2/config.json"),
        include_str!("../../testdata/sliding_attention/gemma2/reference.json"),
    );
    println!("MODEL_INFERENCE_BODY_COMPLETED gemma2_alternating_window_matches_transformers");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mistral_window_matches_transformers() {
    compare(
        "mistral",
        [Some(4); 4],
        include_str!("../../testdata/sliding_attention/mistral/config.json"),
        include_str!("../../testdata/sliding_attention/mistral/reference.json"),
    );
    println!("MODEL_INFERENCE_BODY_COMPLETED mistral_window_matches_transformers");
}
