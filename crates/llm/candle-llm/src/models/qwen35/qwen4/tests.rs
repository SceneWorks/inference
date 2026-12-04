use std::collections::HashMap;
use std::path::PathBuf;

use super::*;

fn fixtures() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/qwen4"))
}

fn tiny_config() -> Qwen35Config {
    let config = std::fs::read_to_string(fixtures().join("tiny/config.json")).unwrap();
    Qwen35Config::from_json(&serde_json::from_str(&config).unwrap()).unwrap()
}

fn tiny_weights() -> Weights {
    Weights::from_dir(fixtures().join("tiny"), &Device::Cpu).unwrap()
}

fn tiny(format: Option<&ProjectionFormat>) -> Qwen35Model {
    Qwen35Model::from_weights_format(
        &tiny_weights(),
        "model.language_model",
        tiny_config(),
        format,
    )
    .unwrap()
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

fn ids(tokens: &[u32]) -> Tensor {
    Tensor::from_slice(tokens, (1, tokens.len()), &Device::Cpu).unwrap()
}

/// The largest difference between `[1, S, n]` and the reference's unbatched `[S, n]`.
fn gap(ours: &Tensor, theirs: &Tensor) -> f32 {
    let ours = ours.squeeze(0).unwrap().to_dtype(DType::F32).unwrap();
    assert_eq!(ours.dims(), theirs.dims());
    (ours - theirs)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar()
        .unwrap()
}

/// Every position's logits when the tokens run in forwards of the given sizes.
fn run(model: &Qwen35Model, cache: &mut Qwen35Cache, tokens: &[u32], sizes: &[usize]) -> Tensor {
    let mut logits = Vec::new();
    let mut rest = tokens;
    for &size in sizes {
        let (now, later) = rest.split_at(size);
        let at = cache.offset();
        logits.push(model.forward(&ids(now), cache, at).unwrap());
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
    let model = tiny(None);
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

/// The residual streams after every layer, so a difference names the layer it starts in.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn tiny_streams_match_transformers_after_every_layer() {
    let reference = reference();
    let model = tiny(None);
    let mut seen = Vec::new();
    let mixed = model
        .forward_hidden_checked(
            &ids(&ids_of(&reference, "long")),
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
