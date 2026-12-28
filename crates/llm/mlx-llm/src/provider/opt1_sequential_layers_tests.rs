//! SW-7428 (OPT-1) tests: sequential decoder-layer streaming (`LoadSpec::layer_residency`)
//! across MLX decoders (`Qwen35Model`, `CausalLm`, `StarCoder2`, `GptBigCode`, `LlamaProvider`).
//!
//! Normal CI tests here execute ZERO learned forward/encode/decode compute (only header/pricing
//! admission, fail-closed refusals, and load-time residency metadata). Every tiny synthetic
//! forward/generate parity proof is isolated behind the canonical `#[ignore]` attribute and
//! registered in `scripts/ci/model-inference-proofs.json`.

use std::collections::HashMap;
use std::path::Path;

use core_llm::{
    Content, Error as CoreError, ImageRef, LayerResidency, LoadSpec, Message, OffloadPolicy,
    Quantize, Role, Sampling, Speculative, TextLlm, TextLlmRequest, ThinkingMode,
};
use mlx_rs::Array;
use serde_json::{json, Value};

use super::*;
use crate::models::gpt_bigcode::{GptBigCode, GptBigCodeConfig};
use crate::models::starcoder2::{StarCoder2, StarCoder2Config};
use crate::primitives::nn::to_f32_host;
use crate::primitives::sampler::{SplitMix64, TokenRng};
use crate::residency::WeightsSource;

const TINY_VOCAB: i32 = 50;
const TINY_VISION_START_ID: i32 = 47;
const TINY_IMAGE_TOKEN_ID: i32 = 48;
const TINY_VISION_END_ID: i32 = 49;

fn word_tokenizer_json(vocab: usize, specials: &[(usize, &str)]) -> String {
    let mut entries: Vec<String> = (0..vocab)
        .map(|i| {
            let tok = specials
                .iter()
                .find(|(id, _)| *id == i)
                .map(|(_, s)| (*s).to_string())
                .unwrap_or_else(|| format!("t{i}"));
            format!("\"{tok}\": {i}")
        })
        .collect();
    entries.sort();
    let added: Vec<String> = specials
        .iter()
        .map(|(id, s)| {
            format!(
                r#"{{"id": {id}, "content": "{s}", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}"#
            )
        })
        .collect();
    format!(
        r#"{{ "version": "1.0", "added_tokens": [{}], "normalizer": null,
             "pre_tokenizer": {{ "type": "Whitespace" }}, "post_processor": null,
             "decoder": null,
             "model": {{ "type": "WordLevel", "vocab": {{ {} }}, "unk_token": "t0" }} }}"#,
        added.join(", "),
        entries.join(", ")
    )
}

fn fill_array(rng: &mut SplitMix64, dims: &[i32], ones: bool) -> Array {
    let n: usize = dims.iter().map(|&d| d as usize).product();
    let data: Vec<f32> = (0..n)
        .map(|_| {
            if ones {
                1.0
            } else {
                (rng.next_f32() - 0.5) * 0.2
            }
        })
        .collect();
    Array::from_slice(&data, dims)
}

fn insert_qwen_vision_weights(
    tensors: &mut HashMap<String, Array>,
    rng: &mut SplitMix64,
    vcfg: &Qwen35VisionConfig,
) {
    let p = |leaf: &str| format!("model.visual.{leaf}");
    let h = vcfg.hidden_size;
    let inter = vcfg.intermediate_size;
    let out_h = vcfg.out_hidden_size;
    let patch = vcfg.patch_size;
    let tp = vcfg.temporal_patch_size;
    let merge = vcfg.spatial_merge_size;
    let merged_h = h * merge * merge;

    tensors.insert(
        p("patch_embed.proj.weight"),
        fill_array(rng, &[h, vcfg.in_channels, tp, patch, patch], false),
    );
    tensors.insert(p("patch_embed.proj.bias"), fill_array(rng, &[h], false));
    tensors.insert(
        p("pos_embed.weight"),
        fill_array(rng, &[vcfg.num_position_embeddings, h], false),
    );
    for i in 0..vcfg.depth {
        let b = |leaf: &str| p(&format!("blocks.{i}.{leaf}"));
        tensors.insert(b("norm1.weight"), fill_array(rng, &[h], true));
        tensors.insert(b("norm1.bias"), fill_array(rng, &[h], false));
        tensors.insert(b("norm2.weight"), fill_array(rng, &[h], true));
        tensors.insert(b("norm2.bias"), fill_array(rng, &[h], false));
        tensors.insert(b("attn.qkv.weight"), fill_array(rng, &[3 * h, h], false));
        tensors.insert(b("attn.qkv.bias"), fill_array(rng, &[3 * h], false));
        tensors.insert(b("attn.proj.weight"), fill_array(rng, &[h, h], false));
        tensors.insert(b("attn.proj.bias"), fill_array(rng, &[h], false));
        tensors.insert(
            b("mlp.linear_fc1.weight"),
            fill_array(rng, &[inter, h], false),
        );
        tensors.insert(b("mlp.linear_fc1.bias"), fill_array(rng, &[inter], false));
        tensors.insert(
            b("mlp.linear_fc2.weight"),
            fill_array(rng, &[h, inter], false),
        );
        tensors.insert(b("mlp.linear_fc2.bias"), fill_array(rng, &[h], false));
    }
    let mut mergers = vec!["merger".to_string()];
    for tap in 0..vcfg.deepstack_visual_indexes.len() {
        mergers.push(format!("deepstack_merger_list.{tap}"));
    }
    for m in mergers {
        let k = |leaf: &str| p(&format!("{m}.{leaf}"));
        let norm_w = if m == "merger" { h } else { merged_h };
        tensors.insert(k("norm.weight"), fill_array(rng, &[norm_w], true));
        tensors.insert(k("norm.bias"), fill_array(rng, &[norm_w], false));
        tensors.insert(
            k("linear_fc1.weight"),
            fill_array(rng, &[merged_h, merged_h], false),
        );
        tensors.insert(k("linear_fc1.bias"), fill_array(rng, &[merged_h], false));
        tensors.insert(
            k("linear_fc2.weight"),
            fill_array(rng, &[out_h, merged_h], false),
        );
        tensors.insert(k("linear_fc2.bias"), fill_array(rng, &[out_h], false));
    }
}

fn tiny_qwen35_4layer_config() -> Value {
    json!({
        "model_type": "qwen3_5",
        "image_token_id": TINY_IMAGE_TOKEN_ID,
        "vision_start_token_id": TINY_VISION_START_ID,
        "vision_end_token_id": TINY_VISION_END_ID,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": TINY_VOCAB,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": true
            },
            "max_position_embeddings": 256,
            "tie_word_embeddings": false,
            "full_attention_interval": 2,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4
        },
        "vision_config": {
            "model_type": "qwen3_5",
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "out_hidden_size": 64,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0]
        }
    })
}

fn write_qwen35_4layer_snapshot() -> tempfile::TempDir {
    let dir = tempfile::Builder::new()
        .prefix("mlx-opt1-qwen35-4l-")
        .tempdir()
        .unwrap();
    let cfg_val = tiny_qwen35_4layer_config();
    std::fs::write(dir.path().join("config.json"), cfg_val.to_string()).unwrap();
    let tok = word_tokenizer_json(
        TINY_VOCAB as usize,
        &[
            (TINY_VISION_START_ID as usize, "<|vision_start|>"),
            (TINY_IMAGE_TOKEN_ID as usize, "<|image_pad|>"),
            (TINY_VISION_END_ID as usize, "<|vision_end|>"),
        ],
    );
    std::fs::write(dir.path().join("tokenizer.json"), tok).unwrap();

    let qcfg = Qwen35Config::from_json(&cfg_val).unwrap();
    let vcfg = Qwen35VisionConfig::from_json(&cfg_val).unwrap();
    let base = crate::models::qwen35::tests::synthetic_weights(&qcfg);
    let mut tensors: HashMap<String, Array> = base
        .keys()
        .map(|k| (k.to_owned(), base.require(k).unwrap().clone()))
        .collect();
    let mut rng = SplitMix64::new(0x7428_3501);
    insert_qwen_vision_weights(&mut tensors, &mut rng, &vcfg);
    Array::save_safetensors(
        tensors.iter().map(|(k, v)| (k.as_str(), v)),
        None,
        dir.path().join("model.safetensors"),
    )
    .unwrap();
    dir
}

fn tiny_qwen3vl_4layer_config() -> Value {
    json!({
        "model_type": "qwen3_vl",
        "image_token_id": TINY_IMAGE_TOKEN_ID,
        "vision_start_token_id": TINY_VISION_START_ID,
        "vision_end_token_id": TINY_VISION_END_ID,
        "text_config": {
            "model_type": "qwen3_vl_text",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": TINY_VOCAB,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [4, 2, 2],
                "mrope_interleaved": true
            },
            "max_position_embeddings": 256,
            "tie_word_embeddings": false
        },
        "vision_config": {
            "model_type": "qwen3_vl",
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "out_hidden_size": 64,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0]
        }
    })
}

fn write_qwen3vl_4layer_snapshot() -> tempfile::TempDir {
    let dir = tempfile::Builder::new()
        .prefix("mlx-opt1-qwen3vl-4l-")
        .tempdir()
        .unwrap();
    let cfg_val = tiny_qwen3vl_4layer_config();
    std::fs::write(dir.path().join("config.json"), cfg_val.to_string()).unwrap();
    let tok = word_tokenizer_json(
        TINY_VOCAB as usize,
        &[
            (TINY_VISION_START_ID as usize, "<|vision_start|>"),
            (TINY_IMAGE_TOKEN_ID as usize, "<|image_pad|>"),
            (TINY_VISION_END_ID as usize, "<|vision_end|>"),
        ],
    );
    std::fs::write(dir.path().join("tokenizer.json"), tok).unwrap();

    let mut rng = SplitMix64::new(0x7428_3701);
    let mut tensors = HashMap::new();
    let h = 64;
    let inter = 128;
    let hd = 16;
    let q_dim = 4 * hd;
    let kv_dim = 2 * hd;
    let lm = |s: &str| format!("model.language_model.{s}");
    tensors.insert(
        lm("embed_tokens.weight"),
        fill_array(&mut rng, &[TINY_VOCAB, h], false),
    );
    tensors.insert(lm("norm.weight"), fill_array(&mut rng, &[h], true));
    tensors.insert(
        "lm_head.weight".into(),
        fill_array(&mut rng, &[TINY_VOCAB, h], false),
    );
    for i in 0..4 {
        let p = |s: &str| lm(&format!("layers.{i}.{s}"));
        tensors.insert(
            p("input_layernorm.weight"),
            fill_array(&mut rng, &[h], true),
        );
        tensors.insert(
            p("post_attention_layernorm.weight"),
            fill_array(&mut rng, &[h], true),
        );
        tensors.insert(
            p("self_attn.q_proj.weight"),
            fill_array(&mut rng, &[q_dim, h], false),
        );
        tensors.insert(
            p("self_attn.k_proj.weight"),
            fill_array(&mut rng, &[kv_dim, h], false),
        );
        tensors.insert(
            p("self_attn.v_proj.weight"),
            fill_array(&mut rng, &[kv_dim, h], false),
        );
        tensors.insert(
            p("self_attn.o_proj.weight"),
            fill_array(&mut rng, &[h, q_dim], false),
        );
        tensors.insert(
            p("self_attn.q_norm.weight"),
            fill_array(&mut rng, &[hd], true),
        );
        tensors.insert(
            p("self_attn.k_norm.weight"),
            fill_array(&mut rng, &[hd], true),
        );
        tensors.insert(
            p("mlp.gate_proj.weight"),
            fill_array(&mut rng, &[inter, h], false),
        );
        tensors.insert(
            p("mlp.up_proj.weight"),
            fill_array(&mut rng, &[inter, h], false),
        );
        tensors.insert(
            p("mlp.down_proj.weight"),
            fill_array(&mut rng, &[h, inter], false),
        );
    }
    let vcfg = Qwen35VisionConfig::from_json(&cfg_val).unwrap();
    insert_qwen_vision_weights(&mut tensors, &mut rng, &vcfg);
    Array::save_safetensors(
        tensors.iter().map(|(k, v)| (k.as_str(), v)),
        None,
        dir.path().join("model.safetensors"),
    )
    .unwrap();
    dir
}

fn spec_for(path: &Path) -> LoadSpec {
    LoadSpec {
        source: path.to_string_lossy().into_owned(),
        ..Default::default()
    }
}

fn greedy_text_request(prompt: &str, max_new_tokens: u32) -> TextLlmRequest {
    TextLlmRequest {
        messages: vec![Message::text(Role::User, prompt)],
        max_new_tokens,
        sampling: Sampling {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            ..Default::default()
        },
        seed: Some(7),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        ..Default::default()
    }
}

fn greedy_image_request(prompt: &str, max_new_tokens: u32) -> TextLlmRequest {
    let pixels: Vec<u8> = (0..(16 * 16 * 3))
        .map(|i| ((i * 29 + 7) % 251) as u8)
        .collect();
    let image = ImageRef::new(16, 16, pixels).unwrap();
    TextLlmRequest {
        messages: vec![Message {
            role: Role::User,
            content: vec![Content::Image(image), Content::text(prompt)],
            thinking: None,
            tool_calls: vec![],
        }],
        max_new_tokens,
        sampling: Sampling {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            ..Default::default()
        },
        seed: Some(7),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        ..Default::default()
    }
}

fn max_abs_diff_mlx(a: &Array, b: &Array) -> f32 {
    let av = to_f32_host(a).unwrap();
    let bv = to_f32_host(b).unwrap();
    assert_eq!(av.len(), bv.len());
    av.iter()
        .zip(&bv)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn copy_qwen4_tiny_snapshot() -> tempfile::TempDir {
    let base = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/qwen4"));
    let dir = tempfile::Builder::new()
        .prefix("mlx-opt1-qwen4-")
        .tempdir()
        .unwrap();
    for file in std::fs::read_dir(base.join("tiny")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), dir.path().join(file.file_name())).unwrap();
    }
    std::fs::write(
        dir.path().join("generation_config.json"),
        json!({"eos_token_id": [241, 250]}).to_string(),
    )
    .unwrap();
    let tokenizer = dir.path().join("tokenizer-compat");
    std::fs::create_dir(&tokenizer).unwrap();
    std::fs::copy(
        base.join("tiny_tokenizer.json"),
        tokenizer.join("tokenizer.json"),
    )
    .unwrap();
    dir
}

// =============================================================================
// Normal CI tests: ZERO learned forward / encode / decode compute
// =============================================================================

#[test]
fn opt1_sequential_pricing_strictly_below_resident_for_multilayer_snapshots() {
    let q35 = write_qwen35_4layer_snapshot();
    let q3vl = write_qwen3vl_4layer_snapshot();

    for (label, dir) in [("qwen35", q35.path()), ("qwen3vl", q3vl.path())] {
        let resident = spec_for(dir);
        let seq_layers = spec_for(dir).with_layer_residency(LayerResidency::Sequential);
        let seq_both = spec_for(dir)
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_layer_residency(LayerResidency::Sequential);

        let b_res = crate::load_memory::required_bytes(&resident).unwrap();
        let b_seq = crate::load_memory::required_bytes(&seq_layers).unwrap();
        let b_both = crate::load_memory::required_bytes(&seq_both).unwrap();

        assert!(
            b_seq < b_res,
            "{label}: sequential layer residency must price strictly below resident ({b_seq} vs {b_res})"
        );
        assert!(
            b_both <= b_seq,
            "{label}: combined sequential vision + layers must not exceed sequential layers alone ({b_both} vs {b_seq})"
        );
    }
}

#[test]
fn opt1_sequential_refuses_lora_adapter_and_gguf() {
    let q35 = write_qwen35_4layer_snapshot();
    let adapter_dir = tempfile::Builder::new()
        .prefix("mlx-opt1-adapter-")
        .tempdir()
        .unwrap();
    let with_adapter = spec_for(q35.path())
        .with_layer_residency(LayerResidency::Sequential)
        .with_adapter(adapter_dir.path().to_string_lossy().into_owned());

    assert!(
        matches!(
            crate::load_memory::required_bytes(&with_adapter),
            Err(CoreError::Unsupported(_))
        ),
        "load_memory::required_bytes must refuse Sequential + LoRA adapter"
    );
    assert!(
        matches!(
            LlamaProvider::load(&with_adapter),
            Err(CoreError::Unsupported(_))
        ),
        "LlamaProvider::load must refuse Sequential + LoRA adapter"
    );

    let gguf_dir = tempfile::Builder::new()
        .prefix("mlx-opt1-gguf-")
        .tempdir()
        .unwrap();
    let gguf_path = gguf_dir.path().join("dummy.gguf");
    std::fs::write(&gguf_path, b"GGUF").unwrap();
    let gguf_spec = spec_for(&gguf_path).with_layer_residency(LayerResidency::Sequential);
    assert!(
        matches!(
            crate::load_memory::required_bytes(&gguf_spec),
            Err(CoreError::Unsupported(_))
        ),
        "load_memory::required_bytes must refuse Sequential + GGUF"
    );
    assert!(
        matches!(
            LlamaProvider::load(&gguf_spec),
            Err(CoreError::Unsupported(_))
        ),
        "LlamaProvider::load must refuse Sequential + GGUF"
    );
}

#[test]
fn opt1_sequential_loads_trunk_and_exposes_stream_observation_without_forward() {
    let q35 = write_qwen35_4layer_snapshot();
    let q3vl = write_qwen3vl_4layer_snapshot();

    for (label, dir) in [("qwen35", q35.path()), ("qwen3vl", q3vl.path())] {
        let resident = LlamaProvider::load(&spec_for(dir)).unwrap();
        assert!(
            resident.stream_observation().is_none(),
            "{label}: resident load must not expose stream_observation"
        );

        let seq_spec = spec_for(dir).with_layer_residency(LayerResidency::Sequential);
        let sequential = LlamaProvider::load(&seq_spec).unwrap();
        let obs = sequential
            .stream_observation()
            .unwrap_or_else(|| panic!("{label}: sequential load must expose stream_observation"));
        assert_eq!(obs.passes(), 0, "{label}: zero passes before any forward");
        assert_eq!(
            obs.layers_materialized(),
            0,
            "{label}: zero layers materialized before any forward"
        );
        assert!(
            !sequential.descriptor().capabilities.supports_lora_adapter,
            "{label}: sequential load must disable supports_lora_adapter"
        );
    }
}

// =============================================================================
// Model-inference parity proofs (registered in scripts/ci/model-inference-proofs.json)
// =============================================================================

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mlx_opt1_qwen35_and_qwen4_sequential_parity_and_observation() {
    // 1. Tiny 4-layer dense Qwen3.5 (2 DeltaNet + 2 FullAttn): Resident vs Sequential parity.
    {
        let dir = write_qwen35_4layer_snapshot();
        let resident = LlamaProvider::load(&spec_for(dir.path())).unwrap();
        let sequential = LlamaProvider::load(
            &spec_for(dir.path()).with_layer_residency(LayerResidency::Sequential),
        )
        .unwrap();
        assert!(resident.stream_observation().is_none());
        let obs = sequential
            .stream_observation()
            .expect("sequential Qwen3.5 exposes StreamObservation");

        let req = greedy_text_request("t1 t2 t3 t4", 4);
        let res_out = resident.generate(&req, &mut |_| {}).unwrap();
        let seq_out = sequential.generate(&req, &mut |_| {}).unwrap();
        assert_eq!(
            res_out.text, seq_out.text,
            "MLX dense Qwen3.5 Resident vs Sequential greedy output mismatch"
        );
        assert!(
            obs.passes() > 0 && obs.layers_materialized() >= 4,
            "expected active sequential passes & materializations, got {obs:?}"
        );
        assert_eq!(
            obs.view_drains(),
            obs.layers_materialized(),
            "every materialized layer view must drain"
        );
    }

    // 2. Tiny 4-layer Q8 quantized Qwen3.5: Resident vs Sequential parity.
    {
        let dir = write_qwen35_4layer_snapshot();
        let mut res_spec = spec_for(dir.path());
        res_spec.quantize = Some(Quantize::Q8);
        let seq_spec = res_spec
            .clone()
            .with_layer_residency(LayerResidency::Sequential);

        let resident = LlamaProvider::load(&res_spec).unwrap();
        let sequential = LlamaProvider::load(&seq_spec).unwrap();
        let obs = sequential
            .stream_observation()
            .expect("sequential Q8 Qwen3.5 exposes StreamObservation");

        let req = greedy_text_request("t1 t2 t3", 3);
        let res_out = resident.generate(&req, &mut |_| {}).unwrap();
        let seq_out = sequential.generate(&req, &mut |_| {}).unwrap();
        assert_eq!(
            res_out.text, seq_out.text,
            "MLX Q8 Qwen3.5 Resident vs Sequential greedy output mismatch"
        );
        assert!(obs.passes() > 0 && obs.layers_materialized() >= 4);
        assert_eq!(obs.view_drains(), obs.layers_materialized());
    }

    // 3. Checked-in tiny Qwen4 snapshot: Resident vs Sequential parity.
    {
        let dir = copy_qwen4_tiny_snapshot();
        let resident = LlamaProvider::load(&spec_for(dir.path())).unwrap();
        let sequential = LlamaProvider::load(
            &spec_for(dir.path()).with_layer_residency(LayerResidency::Sequential),
        )
        .unwrap();
        let obs = sequential
            .stream_observation()
            .expect("sequential Qwen4 exposes StreamObservation");

        let req = greedy_text_request("hello", 3);
        let res_out = resident.generate(&req, &mut |_| {}).unwrap();
        let seq_out = sequential.generate(&req, &mut |_| {}).unwrap();
        assert_eq!(
            res_out.text, seq_out.text,
            "MLX Qwen4 Resident vs Sequential greedy output mismatch"
        );
        assert!(obs.passes() > 0 && obs.layers_materialized() > 0);
        assert_eq!(obs.view_drains(), obs.layers_materialized());
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::opt1_sequential_layers_tests::mlx_opt1_qwen35_and_qwen4_sequential_parity_and_observation");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mlx_opt1_causal_vlm_starcoder_sequential_parity_and_observation() {
    // 1. Tiny 4-layer Qwen3-VL (`CausalLm` with M-RoPE + DeepStack): Resident vs combined
    //    `offload_policy=Sequential` + `layer_residency=Sequential`.
    {
        let dir = write_qwen3vl_4layer_snapshot();
        let mut resident = LlamaProvider::load(&spec_for(dir.path())).unwrap();
        let mut sequential = LlamaProvider::load(
            &spec_for(dir.path())
                .with_offload_policy(OffloadPolicy::Sequential)
                .with_layer_residency(LayerResidency::Sequential),
        )
        .unwrap();
        resident.vision.as_mut().unwrap().processor.min_pixels = 64;
        sequential.vision.as_mut().unwrap().processor.min_pixels = 64;
        assert_eq!(sequential.vision_encoder_loaded(), Some(false));
        let obs = sequential
            .stream_observation()
            .expect("sequential Qwen3-VL exposes StreamObservation");

        let req = greedy_image_request("t1 t2", 3);
        let res_out = resident.generate(&req, &mut |_| {}).unwrap();
        let seq_out = sequential.generate(&req, &mut |_| {}).unwrap();
        assert_eq!(
            res_out.text, seq_out.text,
            "MLX Qwen3-VL Resident vs combined Sequential greedy output mismatch"
        );
        assert_eq!(sequential.vision_encoder_loaded(), Some(false));
        assert!(obs.passes() > 0 && obs.layers_materialized() >= 4);
        assert_eq!(obs.view_drains(), obs.layers_materialized());
    }

    // 2. Tiny 4-layer StarCoder2: Resident vs Sequential prefill + decode logits parity.
    {
        let cfg = StarCoder2Config {
            vocab_size: 32,
            hidden_size: 32,
            intermediate_size: 64,
            layers: 4,
            heads: 4,
            kv_heads: 2,
            rope_theta: 10000.0,
            layer_norm_eps: 1e-5,
        };
        let hd = cfg.hidden_size / cfg.heads;
        let mut rng = SplitMix64::new(0x7428_5c02);
        let mut map = HashMap::new();
        let p = |s: &str| format!("model.svg_transformer.transformer.{s}");
        map.insert(
            p("model.embed_tokens.weight"),
            fill_array(&mut rng, &[cfg.vocab_size, cfg.hidden_size], false),
        );
        map.insert(
            p("model.norm.weight"),
            fill_array(&mut rng, &[cfg.hidden_size], true),
        );
        map.insert(
            p("model.norm.bias"),
            fill_array(&mut rng, &[cfg.hidden_size], false),
        );
        for i in 0..cfg.layers {
            let l = |s: &str| p(&format!("model.layers.{i}.{s}"));
            map.insert(
                l("input_layernorm.weight"),
                fill_array(&mut rng, &[cfg.hidden_size], true),
            );
            map.insert(
                l("input_layernorm.bias"),
                fill_array(&mut rng, &[cfg.hidden_size], false),
            );
            map.insert(
                l("self_attn.q_proj.weight"),
                fill_array(&mut rng, &[cfg.heads * hd, cfg.hidden_size], false),
            );
            map.insert(
                l("self_attn.q_proj.bias"),
                fill_array(&mut rng, &[cfg.heads * hd], false),
            );
            map.insert(
                l("self_attn.k_proj.weight"),
                fill_array(&mut rng, &[cfg.kv_heads * hd, cfg.hidden_size], false),
            );
            map.insert(
                l("self_attn.k_proj.bias"),
                fill_array(&mut rng, &[cfg.kv_heads * hd], false),
            );
            map.insert(
                l("self_attn.v_proj.weight"),
                fill_array(&mut rng, &[cfg.kv_heads * hd, cfg.hidden_size], false),
            );
            map.insert(
                l("self_attn.v_proj.bias"),
                fill_array(&mut rng, &[cfg.kv_heads * hd], false),
            );
            map.insert(
                l("self_attn.o_proj.weight"),
                fill_array(&mut rng, &[cfg.hidden_size, cfg.heads * hd], false),
            );
            map.insert(
                l("self_attn.o_proj.bias"),
                fill_array(&mut rng, &[cfg.hidden_size], false),
            );
            map.insert(
                l("post_attention_layernorm.weight"),
                fill_array(&mut rng, &[cfg.hidden_size], true),
            );
            map.insert(
                l("post_attention_layernorm.bias"),
                fill_array(&mut rng, &[cfg.hidden_size], false),
            );
            map.insert(
                l("mlp.c_fc.weight"),
                fill_array(&mut rng, &[cfg.intermediate_size, cfg.hidden_size], false),
            );
            map.insert(
                l("mlp.c_fc.bias"),
                fill_array(&mut rng, &[cfg.intermediate_size], false),
            );
            map.insert(
                l("mlp.c_proj.weight"),
                fill_array(&mut rng, &[cfg.hidden_size, cfg.intermediate_size], false),
            );
            map.insert(
                l("mlp.c_proj.bias"),
                fill_array(&mut rng, &[cfg.hidden_size], false),
            );
        }
        let dir = tempfile::Builder::new()
            .prefix("mlx-opt1-starcoder2-")
            .tempdir()
            .unwrap();
        let file = dir.path().join("model.safetensors");
        Array::save_safetensors(map.iter().map(|(k, v)| (k.as_str(), v)), None, &file).unwrap();

        let w_all = Weights::from_file(&file).unwrap();
        let resident =
            StarCoder2::from_weights(&w_all, "model.svg_transformer.transformer", cfg).unwrap();
        let source = WeightsSource::File(file);
        let w_trunk = source.open_non_layer().unwrap();
        let sequential = StarCoder2::from_source_sequential(
            &w_trunk,
            source,
            "model.svg_transformer.transformer",
            cfg,
            1,
        )
        .unwrap();
        let obs = sequential
            .stream_observation()
            .expect("sequential StarCoder2 exposes StreamObservation");

        let embeds = fill_array(&mut rng, &[1, 6, cfg.hidden_size], false);
        let mut c1 = resident.cache();
        let mut c2 = sequential.cache();
        let l1 = resident.logits_from_embeds(&embeds, &mut c1, 0).unwrap();
        let l2 = sequential.logits_from_embeds(&embeds, &mut c2, 0).unwrap();
        let diff = max_abs_diff_mlx(&l1, &l2);
        assert!(
            diff < 1e-4,
            "MLX StarCoder2 Resident vs Sequential diff {diff}"
        );
        assert_eq!(obs.passes(), 1);
        assert_eq!(obs.layers_materialized(), 4);
        assert_eq!(obs.view_drains(), 4);
    }

    // 3. Tiny 4-layer GptBigCode (StarVector-1B): Resident vs Sequential logits parity.
    {
        let cfg = GptBigCodeConfig {
            vocab_size: 32,
            hidden_size: 32,
            layers: 4,
            heads: 4,
            positions: 64,
        };
        let inter = 64;
        let hd = cfg.hidden_size / cfg.heads;
        let mut rng = SplitMix64::new(0x7428_b16c);
        let mut map = HashMap::new();
        let p = |s: &str| format!("model.svg_transformer.transformer.transformer.{s}");
        map.insert(
            p("wte.weight"),
            fill_array(&mut rng, &[cfg.vocab_size, cfg.hidden_size], false),
        );
        map.insert(
            p("wpe.weight"),
            fill_array(&mut rng, &[cfg.positions, cfg.hidden_size], false),
        );
        map.insert(
            p("ln_f.weight"),
            fill_array(&mut rng, &[cfg.hidden_size], true),
        );
        map.insert(
            p("ln_f.bias"),
            fill_array(&mut rng, &[cfg.hidden_size], false),
        );
        for i in 0..cfg.layers {
            let l = |s: &str| p(&format!("h.{i}.{s}"));
            map.insert(
                l("ln_1.weight"),
                fill_array(&mut rng, &[cfg.hidden_size], true),
            );
            map.insert(
                l("ln_1.bias"),
                fill_array(&mut rng, &[cfg.hidden_size], false),
            );
            map.insert(
                l("attn.c_attn.weight"),
                fill_array(
                    &mut rng,
                    &[cfg.hidden_size + 2 * hd, cfg.hidden_size],
                    false,
                ),
            );
            map.insert(
                l("attn.c_attn.bias"),
                fill_array(&mut rng, &[cfg.hidden_size + 2 * hd], false),
            );
            map.insert(
                l("attn.c_proj.weight"),
                fill_array(&mut rng, &[cfg.hidden_size, cfg.hidden_size], false),
            );
            map.insert(
                l("attn.c_proj.bias"),
                fill_array(&mut rng, &[cfg.hidden_size], false),
            );
            map.insert(
                l("ln_2.weight"),
                fill_array(&mut rng, &[cfg.hidden_size], true),
            );
            map.insert(
                l("ln_2.bias"),
                fill_array(&mut rng, &[cfg.hidden_size], false),
            );
            map.insert(
                l("mlp.c_fc.weight"),
                fill_array(&mut rng, &[inter, cfg.hidden_size], false),
            );
            map.insert(l("mlp.c_fc.bias"), fill_array(&mut rng, &[inter], false));
            map.insert(
                l("mlp.c_proj.weight"),
                fill_array(&mut rng, &[cfg.hidden_size, inter], false),
            );
            map.insert(
                l("mlp.c_proj.bias"),
                fill_array(&mut rng, &[cfg.hidden_size], false),
            );
        }
        let dir = tempfile::Builder::new()
            .prefix("mlx-opt1-gptbigcode-")
            .tempdir()
            .unwrap();
        let file = dir.path().join("model.safetensors");
        Array::save_safetensors(map.iter().map(|(k, v)| (k.as_str(), v)), None, &file).unwrap();

        let w_all = Weights::from_file(&file).unwrap();
        let resident =
            GptBigCode::from_weights(&w_all, "model.svg_transformer.transformer", cfg).unwrap();
        let source = WeightsSource::File(file);
        let w_trunk = source.open_non_layer().unwrap();
        let sequential = GptBigCode::from_source_sequential(
            &w_trunk,
            source,
            "model.svg_transformer.transformer",
            cfg,
            1,
        )
        .unwrap();
        let obs = sequential
            .stream_observation()
            .expect("sequential GptBigCode exposes StreamObservation");

        let embeds = fill_array(&mut rng, &[1, 6, cfg.hidden_size], false);
        let mut c1 = resident.cache();
        let mut c2 = sequential.cache();
        let l1 = resident.logits_from_embeds(&embeds, &mut c1).unwrap();
        let l2 = sequential.logits_from_embeds(&embeds, &mut c2).unwrap();
        let diff = max_abs_diff_mlx(&l1, &l2);
        assert!(
            diff < 1e-4,
            "MLX GptBigCode Resident vs Sequential diff {diff}"
        );
        assert_eq!(obs.passes(), 1);
        assert_eq!(obs.layers_materialized(), 4);
        assert_eq!(obs.view_drains(), 4);
    }

    // 4. Tiny 4-layer `CausalLm`: prefill pieces that share a pass over streamed layers keep the
    //    bits of the pieces that resident layers run one at a time.
    {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let [resident, sequential] = super::tests::synthetic_streamed_model(&path, 16, 4, 8);
        let mut rng = SplitMix64::new(0x7690);
        let mut start = 0;
        let tiles: Vec<_> = [128, 384, 512, 1, 37]
            .into_iter()
            .map(|n| {
                let tile = (fill_array(&mut rng, &[1, n, 16], false), start);
                start += n as usize;
                tile
            })
            .collect();
        let mut alone = resident.new_cache();
        let expected: Vec<_> = tiles
            .iter()
            .map(|(x, left)| {
                resident
                    .forward_tapped_embeds(x, &mut alone, *left as i32, &[1, 3], None, false)
                    .unwrap()
            })
            .collect();
        let mut cache = sequential.new_cache();
        let actual = sequential
            .forward_tapped_tiles(tiles, &mut cache, &[1, 3], None)
            .unwrap();
        assert_eq!(sequential.stream_observation().unwrap().passes(), 1);
        assert_eq!(actual.len(), expected.len());
        for ((taps, logits), (want_taps, want_logits)) in actual.iter().zip(&expected) {
            assert_eq!(to_f32_host(taps).unwrap(), to_f32_host(want_taps).unwrap());
            assert_eq!(
                to_f32_host(logits).unwrap(),
                to_f32_host(want_logits).unwrap()
            );
        }
        for layer in 0..4 {
            let (k, v) = cache.peek(layer).unwrap().unwrap();
            let (want_k, want_v) = alone.peek(layer).unwrap().unwrap();
            assert_eq!(to_f32_host(&k).unwrap(), to_f32_host(&want_k).unwrap());
            assert_eq!(to_f32_host(&v).unwrap(), to_f32_host(&want_v).unwrap());
        }
    }

    // 5. The same through Glimmer's prefill, with a draft that reads each piece's rows in order, for
    //    pieces that share one pass and for the same pieces in two.
    {
        use crate::models::dflash2::tests::{tiny_config, tiny_draft_with};
        let mut config = tiny_config();
        config.target_layer_ids = (0..config.target_layer_ids.len()).map(|i| i % 4).collect();
        let hidden = config.hidden_size as i32;
        let draft = crate::models::BlockDraft::DFlash2(tiny_draft_with(config, None));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let models = super::tests::synthetic_streamed_model(&path, hidden, 4, 8);
        let runtime = glimmer::Runtime::tiny_staged();
        let _pieces = crate::models::qwen35::qwen4::SmallPieces::begin();
        let ids: Vec<i32> = (0..1300).map(|i| i * 7 % 32).collect();
        let run = |model: &CausalLm, segments: &[usize]| {
            let mut cache = model.new_cache();
            let mut prefill = glimmer::draft::Prefill {
                draft: &draft,
                context: draft.new_context(0),
                captured: Vec::new(),
                retain: false,
            };
            let mut out = None;
            for range in segments.windows(2) {
                let range = range[0]..range[1];
                out = Some(
                    prefill
                        .segment(&runtime, model, &mut cache, &ids, &[], range)
                        .unwrap(),
                );
            }
            let out = out.unwrap();
            assert_eq!(cache.offset(), 1300);
            assert_eq!(prefill.context.next_position(), 1024);
            let hidden = out.hidden.unwrap();
            let kept: Vec<_> = prefill
                .context
                .arrays()
                .chain([&out.logits, &hidden])
                .collect();
            kept.into_iter()
                .map(|a| to_f32_host(a).unwrap())
                .collect::<Vec<_>>()
        };
        let stream = models[1].stream_observation().unwrap();
        let resident = run(&models[0], &[0, 1300]);
        assert!(run(&models[1], &[0, 1300]) == resident);
        assert_eq!(stream.passes(), 1);
        assert!(run(&models[1], &[0, 512, 1300]) == resident);
        assert_eq!(stream.passes(), 3);
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::opt1_sequential_layers_tests::mlx_opt1_causal_vlm_starcoder_sequential_parity_and_observation");
}
