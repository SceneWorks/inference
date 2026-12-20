//! Actual long-context decoder comparison with the shared Transformers fixture.
use mlx_llm::config::ModelConfig;
use mlx_llm::models::CausalLm;
use mlx_llm::primitives::{
    group_affine_kernel_fp32_parity_errors_at, input_ids, packed_metal_identity,
    CompiledKernelHandle, KvCache, PackedCodeBits, PackedMetalGpuFamily, PackedMetalKernel,
    Weights,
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

fn assert_reference(actual: &Array, expected: &Value, full_attention: Option<&Value>, label: &str) {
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
    if let Some(full_attention) = full_attention {
        // The packed cache intentionally quantizes K/V. Require a separate, bounded lossy-cache
        // tolerance and the independent full-attention mutant to be decisively worse. The
        // dense BF16 decoder keeps its original 3.5% tolerance.
        let full: Vec<_> = full_attention
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(actual.len(), full.len());
        let full_error = actual
            .iter()
            .zip(full)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("SLIDING_PACKED_CONTROL {label} window_error={error:.6} full_attention_error={full_error:.6}");
        assert!(
            error <= 0.05 * scale,
            "{label}: {error} exceeds packed KV tolerance for scale {scale}"
        );
        assert!(
            full_error > 3.0 * error,
            "{label}: the full-attention mutant is not decisively worse"
        );
    } else {
        assert!(
            error <= 0.035 * scale,
            "{label}: {error} exceeds BF16 tolerance for scale {scale}"
        );
    }
}

fn compare(
    name: &str,
    windows: [Option<i32>; 4],
    config: &str,
    reference: &str,
    packed: Option<PackedCodeBits>,
) {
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
    let label = packed.map_or_else(
        || format!("{name} dense"),
        |bits| format!("{name} B{}", bits.bits()),
    );
    let mut cache: Box<dyn KvCache> = if let Some(bits) = packed {
        assert!(prompt.len() > mlx_llm::primitives::PACKED_METAL_QUANT_GROUP_SIZE);
        let reader = PackedMetalKernel::for_identity_family_and_bits(
            packed_metal_identity(bits),
            PackedMetalGpuFamily::ConservativeUnknownApple,
            bits,
        )
        .unwrap();
        // This test owns its Metal reader on one thread; the cache handle retains it via Arc.
        #[allow(clippy::arc_with_non_send_sync)]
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
    assert_reference(
        &logits,
        &reference["prompt_logits"],
        packed.map(|_| &reference["full_prompt_logits"]),
        &label,
    );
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
            packed.map(|_| &reference["full_decode_logits"][i]),
            &format!("{label} decode {i}"),
        );
    }
    if let Some(bits) = packed {
        let evidence = model
            .packed_cache_evidence(cache.as_ref())
            .expect("actual packed cache evidence");
        assert_eq!(
            evidence.accepted_direct_calls,
            windows.len() * (1 + decode_steps.len())
        );
        assert_eq!(evidence.bits, bits.bits());
        assert!(evidence.retained_device_code_bytes > 0);
        assert!(!evidence.dense_active);
        assert_eq!(evidence.full_cache_dequantizations, 0);
        assert_eq!(evidence.failed_dispatches, 0);
        println!(
            "SLIDING_PACKED_REFERENCE direct_calls={} bits={} full_dequantizations={} retained_code_bytes={}",
            evidence.accepted_direct_calls, evidence.bits, evidence.full_cache_dequantizations, evidence.retained_device_code_bytes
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
        None,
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
        None,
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
        None,
    );
    compare(
        "mistral_packed",
        [Some(4); 4],
        include_str!("../../testdata/sliding_attention/mistral_packed/config.json"),
        include_str!("../../testdata/sliding_attention/mistral_packed/reference.json"),
        Some(PackedCodeBits::Eight),
    );
    // The lower-bit caches are intentionally lossy. Their dispatch semantics are compared to
    // the independent fp32 attention oracle over exactly the dequantized resident K/V, not to
    // an unrealistically lossless dense model. Test every supported code width.
    for bits in PackedCodeBits::ALL {
        let kernel = PackedMetalKernel::for_identity_family_and_bits(
            packed_metal_identity(bits),
            PackedMetalGpuFamily::ConservativeUnknownApple,
            bits,
        )
        .unwrap();
        // The same thread creates, uses and drops the retained Metal kernel.
        #[allow(clippy::arc_with_non_send_sync)]
        let handle = CompiledKernelHandle::new(std::sync::Arc::new(kernel));
        let max_error = group_affine_kernel_fp32_parity_errors_at(&handle, 64)
            .unwrap()
            .into_iter()
            .fold(0.0f64, f64::max);
        println!(
            "SLIDING_PACKED_KERNEL_ORACLE bits={} max_abs={max_error:.8}",
            bits.bits()
        );
        assert!(max_error <= mlx_llm::decode::observe::COMPRESSED_PARITY_MAX_ERROR);
    }
    println!("MODEL_INFERENCE_BODY_COMPLETED sliding_attention::mistral_packed_window_matches_transformers");
}
