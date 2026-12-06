//! SW-7429 (OPT-2) tests: on-demand staged VLM vision towers (`OffloadPolicy::Sequential`) and
//! `SmallPieces` chunked prefill / tiled vision attention parity across Candle VLMs.
//!
//! Normal CI tests here execute ZERO learned forward/encode/decode compute (only header validation,
//! load-time residency, memory pricing, and chunk-schedule geometry). Every tiny synthetic
//! forward/prefill/generate parity test is isolated behind the canonical `#[ignore]` attribute and
//! registered in `scripts/ci/model-inference-proofs.json`.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use core_llm::{
    Content, ImageRef, Message, OffloadPolicy, Role, Sampling, Speculative, TextLlm,
    TextLlmRequest, ThinkingMode,
};
use serde_json::{json, Value};

use super::super::*;
use super::spec_at;
use crate::models::qwen35::qwen4::{
    prefill_chunk, SmallPieces, SMALL_ATTN_SCORES, SMALL_PREFILL_CHUNK,
};
use crate::models::siglip::{SiglipVisionConfig, SiglipVisionTower};
use crate::models::starcoder2::{StarCoder2, StarCoder2Config};
use crate::models::starvector::{StarVectorDecoder, StarVectorDecoderGeometry};
use crate::primitives::{SplitMix64, TokenRng};

const TINY_VOCAB: usize = 50;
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

fn fill_tensor(rng: &mut SplitMix64, dims: &[usize], ones: bool) -> Tensor {
    let n: usize = dims.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|_| {
            if ones {
                1.0
            } else {
                (rng.next_f32() - 0.5) * 0.2
            }
        })
        .collect();
    Tensor::from_vec(data, dims.to_vec(), &Device::Cpu).unwrap()
}

fn insert_qwen_vision_weights(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut SplitMix64,
    vcfg: &Qwen35VisionConfig,
) {
    let p = |leaf: &str| format!("model.visual.{leaf}");
    let h = vcfg.hidden_size as usize;
    let inter = vcfg.intermediate_size as usize;
    let out_h = vcfg.out_hidden_size as usize;
    let patch = vcfg.patch_size as usize;
    let tp = vcfg.temporal_patch_size as usize;
    let merge = vcfg.spatial_merge_size as usize;
    let merged_h = h * merge * merge;

    tensors.insert(
        p("patch_embed.proj.weight"),
        fill_tensor(
            rng,
            &[h, vcfg.in_channels as usize, tp, patch, patch],
            false,
        ),
    );
    tensors.insert(p("patch_embed.proj.bias"), fill_tensor(rng, &[h], false));
    tensors.insert(
        p("pos_embed.weight"),
        fill_tensor(rng, &[vcfg.num_position_embeddings as usize, h], false),
    );
    for i in 0..vcfg.depth {
        let b = |leaf: &str| p(&format!("blocks.{i}.{leaf}"));
        tensors.insert(b("norm1.weight"), fill_tensor(rng, &[h], true));
        tensors.insert(b("norm1.bias"), fill_tensor(rng, &[h], false));
        tensors.insert(b("norm2.weight"), fill_tensor(rng, &[h], true));
        tensors.insert(b("norm2.bias"), fill_tensor(rng, &[h], false));
        tensors.insert(b("attn.qkv.weight"), fill_tensor(rng, &[3 * h, h], false));
        tensors.insert(b("attn.qkv.bias"), fill_tensor(rng, &[3 * h], false));
        tensors.insert(b("attn.proj.weight"), fill_tensor(rng, &[h, h], false));
        tensors.insert(b("attn.proj.bias"), fill_tensor(rng, &[h], false));
        tensors.insert(
            b("mlp.linear_fc1.weight"),
            fill_tensor(rng, &[inter, h], false),
        );
        tensors.insert(b("mlp.linear_fc1.bias"), fill_tensor(rng, &[inter], false));
        tensors.insert(
            b("mlp.linear_fc2.weight"),
            fill_tensor(rng, &[h, inter], false),
        );
        tensors.insert(b("mlp.linear_fc2.bias"), fill_tensor(rng, &[h], false));
    }
    let mut mergers = vec!["merger".to_string()];
    for tap in 0..vcfg.deepstack_visual_indexes.len() {
        mergers.push(format!("deepstack_merger_list.{tap}"));
    }
    for m in mergers {
        let k = |leaf: &str| p(&format!("{m}.{leaf}"));
        let norm_w = if m == "merger" { h } else { merged_h };
        tensors.insert(k("norm.weight"), fill_tensor(rng, &[norm_w], true));
        tensors.insert(k("norm.bias"), fill_tensor(rng, &[norm_w], false));
        tensors.insert(
            k("linear_fc1.weight"),
            fill_tensor(rng, &[merged_h, merged_h], false),
        );
        tensors.insert(k("linear_fc1.bias"), fill_tensor(rng, &[merged_h], false));
        tensors.insert(
            k("linear_fc2.weight"),
            fill_tensor(rng, &[out_h, merged_h], false),
        );
        tensors.insert(k("linear_fc2.bias"), fill_tensor(rng, &[out_h], false));
    }
}

fn tiny_qwen35_vlm_config() -> Value {
    json!({
        "model_type": "qwen3_5",
        "image_token_id": TINY_IMAGE_TOKEN_ID,
        "vision_start_token_id": TINY_VISION_START_ID,
        "vision_end_token_id": TINY_VISION_END_ID,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "intermediate_size": 64,
            "num_attention_heads": 2,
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
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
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
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0]
        }
    })
}

fn write_qwen35_vlm_snapshot(drop_vision_key: Option<&str>) -> tempfile::TempDir {
    let dir = tempfile::Builder::new()
        .prefix("candle-opt2-qwen35-vlm-")
        .tempdir()
        .unwrap();
    let cfg_val = tiny_qwen35_vlm_config();
    std::fs::write(dir.path().join("config.json"), cfg_val.to_string()).unwrap();
    let tok = word_tokenizer_json(
        TINY_VOCAB,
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
    let mut tensors: HashMap<String, Tensor> = base
        .keys()
        .map(|k| (k.to_owned(), base.require(k).unwrap().clone()))
        .collect();
    let mut rng = SplitMix64::new(0x7429_3501);
    insert_qwen_vision_weights(&mut tensors, &mut rng, &vcfg);
    if let Some(key) = drop_vision_key {
        tensors.remove(key).expect("expected vision key to exist");
    }
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    dir
}

fn tiny_qwen3vl_config() -> Value {
    json!({
        "model_type": "qwen3_vl",
        "image_token_id": TINY_IMAGE_TOKEN_ID,
        "vision_start_token_id": TINY_VISION_START_ID,
        "vision_end_token_id": TINY_VISION_END_ID,
        "text_config": {
            "model_type": "qwen3_vl_text",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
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
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0]
        }
    })
}

fn write_qwen3vl_snapshot() -> tempfile::TempDir {
    let dir = tempfile::Builder::new()
        .prefix("candle-opt2-qwen3vl-")
        .tempdir()
        .unwrap();
    let cfg_val = tiny_qwen3vl_config();
    std::fs::write(dir.path().join("config.json"), cfg_val.to_string()).unwrap();
    let tok = word_tokenizer_json(
        TINY_VOCAB,
        &[
            (TINY_VISION_START_ID as usize, "<|vision_start|>"),
            (TINY_IMAGE_TOKEN_ID as usize, "<|image_pad|>"),
            (TINY_VISION_END_ID as usize, "<|vision_end|>"),
        ],
    );
    std::fs::write(dir.path().join("tokenizer.json"), tok).unwrap();

    let mut rng = SplitMix64::new(0x7429_3701);
    let mut tensors = HashMap::new();
    let h = 32usize;
    let inter = 64usize;
    let hd = 16usize;
    let q_dim = 2 * hd;
    let kv_dim = 2 * hd;
    let lm = |s: &str| format!("model.language_model.{s}");
    tensors.insert(
        lm("embed_tokens.weight"),
        fill_tensor(&mut rng, &[TINY_VOCAB, h], false),
    );
    tensors.insert(lm("norm.weight"), fill_tensor(&mut rng, &[h], true));
    tensors.insert(
        "lm_head.weight".into(),
        fill_tensor(&mut rng, &[TINY_VOCAB, h], false),
    );
    for i in 0..2 {
        let p = |s: &str| lm(&format!("layers.{i}.{s}"));
        tensors.insert(
            p("input_layernorm.weight"),
            fill_tensor(&mut rng, &[h], true),
        );
        tensors.insert(
            p("post_attention_layernorm.weight"),
            fill_tensor(&mut rng, &[h], true),
        );
        tensors.insert(
            p("self_attn.q_proj.weight"),
            fill_tensor(&mut rng, &[q_dim, h], false),
        );
        tensors.insert(
            p("self_attn.k_proj.weight"),
            fill_tensor(&mut rng, &[kv_dim, h], false),
        );
        tensors.insert(
            p("self_attn.v_proj.weight"),
            fill_tensor(&mut rng, &[kv_dim, h], false),
        );
        tensors.insert(
            p("self_attn.o_proj.weight"),
            fill_tensor(&mut rng, &[h, q_dim], false),
        );
        tensors.insert(
            p("self_attn.q_norm.weight"),
            fill_tensor(&mut rng, &[hd], true),
        );
        tensors.insert(
            p("self_attn.k_norm.weight"),
            fill_tensor(&mut rng, &[hd], true),
        );
        tensors.insert(
            p("mlp.gate_proj.weight"),
            fill_tensor(&mut rng, &[inter, h], false),
        );
        tensors.insert(
            p("mlp.up_proj.weight"),
            fill_tensor(&mut rng, &[inter, h], false),
        );
        tensors.insert(
            p("mlp.down_proj.weight"),
            fill_tensor(&mut rng, &[h, inter], false),
        );
    }
    let vcfg = Qwen35VisionConfig::from_json(&cfg_val).unwrap();
    insert_qwen_vision_weights(&mut tensors, &mut rng, &vcfg);
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    dir
}

fn write_tiny_llava_snapshot(drop_vision_key: Option<&str>) -> tempfile::TempDir {
    let (v_hidden, v_inter, l_hidden, l_inter, vocab) = (16, 32, 32, 64, 32usize);
    let (q_dim, kv_dim) = (l_hidden, 2 * (l_hidden / 4));
    let dir = tempfile::Builder::new()
        .prefix("candle-opt2-llava-")
        .tempdir()
        .unwrap();
    let config = json!({
        "architectures": ["LlavaForConditionalGeneration"], "model_type": "llava",
        "image_token_index": 7, "vision_feature_layer": -1,
        "vision_feature_select_strategy": "full", "projector_hidden_act": "gelu",
        "vision_config": {
            "image_size": 8, "patch_size": 4, "num_channels": 3, "hidden_size": v_hidden,
            "intermediate_size": v_inter, "num_hidden_layers": 1, "num_attention_heads": 2,
            "layer_norm_eps": 1e-6
        },
        "text_config": {
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": l_hidden, "intermediate_size": l_inter, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": vocab,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": false
        }
    });
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        word_tokenizer_json(vocab, &[]),
    )
    .unwrap();
    let mut rng = SplitMix64::new(0x7429_11a7);
    let mut weights = HashMap::new();
    let vp = |s: &str| format!("vision_tower.vision_model.{s}");
    weights.insert(
        vp("embeddings.patch_embedding.weight"),
        fill_tensor(&mut rng, &[v_hidden, 3, 4, 4], false),
    );
    weights.insert(
        vp("embeddings.patch_embedding.bias"),
        fill_tensor(&mut rng, &[v_hidden], false),
    );
    weights.insert(
        vp("embeddings.position_embedding.weight"),
        fill_tensor(&mut rng, &[4, v_hidden], false),
    );
    let layer = |s: &str| vp(&format!("encoder.layers.0.{s}"));
    for norm in ["layer_norm1", "layer_norm2"] {
        weights.insert(
            layer(&format!("{norm}.weight")),
            fill_tensor(&mut rng, &[v_hidden], true),
        );
        weights.insert(
            layer(&format!("{norm}.bias")),
            fill_tensor(&mut rng, &[v_hidden], false),
        );
    }
    for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        weights.insert(
            layer(&format!("self_attn.{proj}.weight")),
            fill_tensor(&mut rng, &[v_hidden, v_hidden], false),
        );
        weights.insert(
            layer(&format!("self_attn.{proj}.bias")),
            fill_tensor(&mut rng, &[v_hidden], false),
        );
    }
    weights.insert(
        layer("mlp.fc1.weight"),
        fill_tensor(&mut rng, &[v_inter, v_hidden], false),
    );
    weights.insert(
        layer("mlp.fc1.bias"),
        fill_tensor(&mut rng, &[v_inter], false),
    );
    weights.insert(
        layer("mlp.fc2.weight"),
        fill_tensor(&mut rng, &[v_hidden, v_inter], false),
    );
    weights.insert(
        layer("mlp.fc2.bias"),
        fill_tensor(&mut rng, &[v_hidden], false),
    );
    weights.insert(
        vp("post_layernorm.weight"),
        fill_tensor(&mut rng, &[v_hidden], true),
    );
    weights.insert(
        vp("post_layernorm.bias"),
        fill_tensor(&mut rng, &[v_hidden], false),
    );
    for (i, (out, input)) in [(l_hidden, v_hidden), (l_hidden, l_hidden)]
        .iter()
        .enumerate()
    {
        let key = |leaf: &str| format!("multi_modal_projector.linear_{}.{leaf}", i + 1);
        weights.insert(key("weight"), fill_tensor(&mut rng, &[*out, *input], false));
        weights.insert(key("bias"), fill_tensor(&mut rng, &[*out], false));
    }
    let lm = |s: &str| format!("language_model.{s}");
    weights.insert(
        lm("model.embed_tokens.weight"),
        fill_tensor(&mut rng, &[vocab, l_hidden], false),
    );
    weights.insert(
        lm("model.norm.weight"),
        fill_tensor(&mut rng, &[l_hidden], true),
    );
    weights.insert(
        lm("lm_head.weight"),
        fill_tensor(&mut rng, &[vocab, l_hidden], false),
    );
    for i in 0..2 {
        let p = |s: &str| lm(&format!("model.layers.{i}.{s}"));
        weights.insert(
            p("input_layernorm.weight"),
            fill_tensor(&mut rng, &[l_hidden], true),
        );
        weights.insert(
            p("post_attention_layernorm.weight"),
            fill_tensor(&mut rng, &[l_hidden], true),
        );
        weights.insert(
            p("self_attn.q_proj.weight"),
            fill_tensor(&mut rng, &[q_dim, l_hidden], false),
        );
        weights.insert(
            p("self_attn.k_proj.weight"),
            fill_tensor(&mut rng, &[kv_dim, l_hidden], false),
        );
        weights.insert(
            p("self_attn.v_proj.weight"),
            fill_tensor(&mut rng, &[kv_dim, l_hidden], false),
        );
        weights.insert(
            p("self_attn.o_proj.weight"),
            fill_tensor(&mut rng, &[l_hidden, q_dim], false),
        );
        weights.insert(
            p("mlp.gate_proj.weight"),
            fill_tensor(&mut rng, &[l_inter, l_hidden], false),
        );
        weights.insert(
            p("mlp.up_proj.weight"),
            fill_tensor(&mut rng, &[l_inter, l_hidden], false),
        );
        weights.insert(
            p("mlp.down_proj.weight"),
            fill_tensor(&mut rng, &[l_hidden, l_inter], false),
        );
    }
    if let Some(key) = drop_vision_key {
        weights.remove(key).expect("expected vision key to exist");
    }
    candle_core::safetensors::save(&weights, dir.path().join("model.safetensors")).unwrap();
    dir
}

fn copy_qwen4_tiny_snapshot() -> tempfile::TempDir {
    let base = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/qwen4"));
    let dir = tempfile::tempdir().unwrap();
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

/// Non-ignored CI test (ZERO learned compute): verifies that `OffloadPolicy::Sequential` loads
/// zero vision tensors at load time across Qwen3.5/3.8, Qwen3-VL, Qwen4, and LLaVA/JoyCaption,
/// advertises `supports_vision`, reduces `load_memory_estimate` relative to `Resident`, and
/// eagerly refuses incomplete vision headers.
#[test]
fn sequential_vlm_loads_skip_vision_tensors_and_reduce_load_estimate() {
    // 1. Qwen3.5/3.8 VLM
    let q35 = write_qwen35_vlm_snapshot(None);
    let res_spec = spec_at(q35.path(), None).with_offload_policy(OffloadPolicy::Resident);
    let seq_spec = spec_at(q35.path(), None).with_offload_policy(OffloadPolicy::Sequential);
    let res_est = LlamaProvider::load_memory_estimate(&res_spec, false).unwrap();
    let seq_est = LlamaProvider::load_memory_estimate(&seq_spec, false).unwrap();
    assert!(
        seq_est.host_required_bytes < res_est.host_required_bytes,
        "sequential host estimate {} must be strictly smaller than resident {}",
        seq_est.host_required_bytes,
        res_est.host_required_bytes
    );
    let res_cuda = LlamaProvider::load_memory_estimate(&res_spec, true).unwrap();
    let seq_cuda = LlamaProvider::load_memory_estimate(&seq_spec, true).unwrap();
    assert!(
        seq_cuda.device_required_bytes.unwrap() < res_cuda.device_required_bytes.unwrap(),
        "sequential CUDA estimate {:?} must be strictly smaller than resident {:?}",
        seq_cuda.device_required_bytes,
        res_cuda.device_required_bytes
    );
    let res_provider = LlamaProvider::load(&res_spec).unwrap();
    assert_eq!(res_provider.vision_encoder_loaded(), Some(true));
    let seq_provider = LlamaProvider::load(&seq_spec).unwrap();
    assert!(seq_provider.descriptor().capabilities.supports_vision);
    assert_eq!(seq_provider.vision_encoder_loaded(), Some(false));

    // Incomplete vision headers are refused eagerly under Sequential.
    let q35_bad = write_qwen35_vlm_snapshot(Some("model.visual.merger.linear_fc2.weight"));
    let err = LlamaProvider::load(
        &spec_at(q35_bad.path(), None).with_offload_policy(OffloadPolicy::Sequential),
    )
    .err()
    .expect("incomplete vision tower must fail eagerly")
    .to_string();
    assert!(
        err.contains("vision encoder") && err.contains("merger.linear_fc2.weight"),
        "{err}"
    );

    // 2. Qwen3-VL
    let q3vl = write_qwen3vl_snapshot();
    let vl_res_spec = spec_at(q3vl.path(), None).with_offload_policy(OffloadPolicy::Resident);
    let vl_seq_spec = spec_at(q3vl.path(), None).with_offload_policy(OffloadPolicy::Sequential);
    let vl_res_est = LlamaProvider::load_memory_estimate(&vl_res_spec, false).unwrap();
    let vl_seq_est = LlamaProvider::load_memory_estimate(&vl_seq_spec, false).unwrap();
    assert!(vl_seq_est.host_required_bytes < vl_res_est.host_required_bytes);
    let vl_seq = LlamaProvider::load(&vl_seq_spec).unwrap();
    assert!(vl_seq.descriptor().capabilities.supports_vision);
    assert_eq!(vl_seq.vision_encoder_loaded(), Some(false));

    // 3. Qwen4 VLM
    let q4 = copy_qwen4_tiny_snapshot();
    let q4_seq = LlamaProvider::load(
        &spec_at(q4.path(), None).with_offload_policy(OffloadPolicy::Sequential),
    )
    .unwrap();
    assert!(q4_seq.descriptor().capabilities.supports_vision);
    assert_eq!(q4_seq.vision_encoder_loaded(), Some(false));

    // 4. LLaVA / JoyCaption
    let llava = write_tiny_llava_snapshot(None);
    let llava_res = crate::llava::LlavaModel::from_dir_with_policy(
        llava.path(),
        &Device::Cpu,
        None,
        OffloadPolicy::Resident,
    )
    .unwrap();
    assert!(llava_res.vision_encoder_loaded());
    let llava_seq = crate::llava::LlavaModel::from_dir_with_policy(
        llava.path(),
        &Device::Cpu,
        None,
        OffloadPolicy::Sequential,
    )
    .unwrap();
    assert!(!llava_seq.vision_encoder_loaded());

    let llava_bad =
        write_tiny_llava_snapshot(Some("vision_tower.vision_model.post_layernorm.weight"));
    let err = crate::llava::LlavaModel::from_dir_with_policy(
        llava_bad.path(),
        &Device::Cpu,
        None,
        OffloadPolicy::Sequential,
    )
    .err()
    .expect("incomplete SigLIP tower must fail eagerly")
    .to_string();
    assert!(err.contains("post_layernorm.weight"), "{err}");
}

/// Non-ignored CI test (ZERO learned compute): verifies `SmallPieces` geometry and pricing
/// reductions for vision attention and chunked prefill.
#[test]
fn small_pieces_reduces_priced_vision_and_prefill_workspace() {
    let q35 = write_qwen35_vlm_snapshot(None);
    let provider = LlamaProvider::load(
        &spec_at(q35.path(), None).with_offload_policy(OffloadPolicy::Sequential),
    )
    .unwrap();
    let vision = provider.vision.as_ref().unwrap();

    let route = DecodeRoute::Engine {
        proposer: core_llm::ProposerKind::None,
        drafts: 0,
    };
    let dense_chunk = prefill_chunk();
    let dense_scores = vision.tower.attention_scores();
    let dense_ws = vision.tower.workspace_bytes(4096, 1024 * 1024).unwrap();
    let dense_req =
        priced_request_bytes_tapped(&provider.model, route, 4096, 16, 0, false, None).unwrap();

    let (small_chunk, small_scores, small_ws, small_req) = {
        let _guard = SmallPieces::begin();
        (
            prefill_chunk(),
            vision.tower.attention_scores(),
            vision.tower.workspace_bytes(4096, 1024 * 1024).unwrap(),
            priced_request_bytes_tapped(&provider.model, route, 4096, 16, 0, false, None).unwrap(),
        )
    };

    assert_eq!(small_chunk, SMALL_PREFILL_CHUNK);
    assert!(small_chunk < dense_chunk);
    assert_eq!(small_scores, SMALL_ATTN_SCORES);
    assert!(small_scores <= dense_scores);
    assert!(small_ws < dense_ws, "{small_ws} must be < {dense_ws}");
    assert!(small_req < dense_req, "{small_req} must be < {dense_req}");
}

/// Non-ignored CI test (ZERO learned compute): verifies `StagedStarVectorClip::on_demand`
/// validates both `attn.in_proj` weight and bias header conventions on every layer, and
/// `StagedSiglipVision::on_demand` rejects incomplete headers before decoder weights load.
#[test]
fn starvector_staged_vision_header_validation_covers_in_proj_and_runs_before_decoder() {
    let device = Device::Cpu;
    let write_clip_headers = |dotted_in_proj: bool, drop_key: Option<&str>| {
        let dir = tempfile::tempdir().unwrap();
        let mut map: HashMap<String, Tensor> = HashMap::new();
        let zero = Tensor::zeros(1, DType::F32, &device).unwrap();
        for key in crate::models::StarVectorClip::required_keys() {
            if drop_key == Some(key.as_str()) {
                continue;
            }
            map.insert(key, zero.clone());
        }
        let p = "model.image_encoder.visual_encoder";
        for i in 0..23 {
            let b = format!("{p}.transformer.resblocks.{i}");
            let (w_key, b_key) = if dotted_in_proj {
                (
                    format!("{b}.attn.in_proj.weight"),
                    format!("{b}.attn.in_proj.bias"),
                )
            } else {
                (
                    format!("{b}.attn.in_proj_weight"),
                    format!("{b}.attn.in_proj_bias"),
                )
            };
            if drop_key != Some(w_key.as_str()) {
                map.insert(w_key, zero.clone());
            }
            if drop_key != Some(b_key.as_str()) {
                map.insert(b_key, zero.clone());
            }
        }
        candle_core::safetensors::save(&map, dir.path().join("model.safetensors")).unwrap();
        dir
    };

    // Both naming conventions pass header validation.
    let dotted = write_clip_headers(true, None);
    let staged_dotted =
        crate::models::starvector::StagedStarVectorClip::on_demand(dotted.path(), &device).unwrap();
    assert!(!staged_dotted.is_loaded());

    let underscored = write_clip_headers(false, None);
    let staged_underscored =
        crate::models::starvector::StagedStarVectorClip::on_demand(underscored.path(), &device)
            .unwrap();
    assert!(!staged_underscored.is_loaded());

    // Missing in_proj weight on any layer fails eagerly.
    let missing_w = write_clip_headers(
        true,
        Some("model.image_encoder.visual_encoder.transformer.resblocks.22.attn.in_proj.weight"),
    );
    let err_w =
        crate::models::starvector::StagedStarVectorClip::on_demand(missing_w.path(), &device)
            .err()
            .expect("missing attn.in_proj weight must fail")
            .to_string();
    assert!(
        err_w.contains("resblocks.22.attn.in_proj.weight"),
        "{err_w}"
    );

    // Missing in_proj bias on any layer fails eagerly.
    let missing_b = write_clip_headers(
        false,
        Some("model.image_encoder.visual_encoder.transformer.resblocks.0.attn.in_proj_bias"),
    );
    let err_b =
        crate::models::starvector::StagedStarVectorClip::on_demand(missing_b.path(), &device)
            .err()
            .expect("missing attn.in_proj bias must fail")
            .to_string();
    assert!(err_b.contains("resblocks.0.attn.in_proj.bias"), "{err_b}");

    // SigLIP (StarVector-8B) rejects an incomplete vision header even when zero decoder tensors exist.
    let siglip_bad = tempfile::tempdir().unwrap();
    let vcfg = SiglipVisionConfig {
        image_size: 8,
        patch_size: 4,
        num_channels: 3,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        layer_norm_eps: 1e-6,
    };
    let mut siglip_map: HashMap<String, Tensor> = HashMap::new();
    let zero = Tensor::zeros(1, DType::F32, &device).unwrap();
    let prefix = "model.image_encoder.visual_encoder";
    let drop_siglip = format!("{prefix}.post_layernorm.weight");
    for key in SiglipVisionTower::required_keys(prefix, &vcfg) {
        if key != drop_siglip {
            siglip_map.insert(key, zero.clone());
        }
    }
    candle_core::safetensors::save(&siglip_map, siglip_bad.path().join("model.safetensors"))
        .unwrap();
    let err_siglip = crate::models::siglip::StagedSiglipVision::on_demand(
        siglip_bad.path(),
        &device,
        prefix,
        vcfg,
    )
    .err()
    .expect("incomplete SigLIP header must fail")
    .to_string();
    assert!(err_siglip.contains("post_layernorm.weight"), "{err_siglip}");
}

/// Non-ignored CI test (ZERO learned compute): verifies `PrismMlxCheckpoint::open_without` skips
/// `vision_tower.*` tensors during disk/device load so sequential PrismMlx loads allocate zero
/// vision tensors.
#[test]
fn prism_mlx_open_without_skips_vision_tensors_at_load_time() {
    let device = Device::Cpu;
    let dir = tempfile::tempdir().unwrap();
    let cfg = serde_json::json!({
        "schema_version": 2,
        "model_type": "prism_hadamard_qwen35",
        "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
        "modules": [{"path": "model.embed_tokens", "block": 128, "embedding": true, "dtype": "float16"}]
    });
    let base = "language_model.model.embed_tokens";
    let mut tensors = HashMap::new();
    tensors.insert(
        format!("{base}.weight"),
        Tensor::zeros((2, 8), DType::U32, &device).unwrap(),
    );
    tensors.insert(
        format!("{base}.scales"),
        Tensor::ones((2, 1), DType::F32, &device).unwrap(),
    );
    tensors.insert(
        format!("{base}.biases"),
        Tensor::full(-1f32, (2, 1), &device).unwrap(),
    );
    tensors.insert(
        format!("{base}.signs"),
        Tensor::ones(128, DType::F32, &device).unwrap(),
    );
    tensors.insert(
        "language_model.model.norm.weight".to_owned(),
        Tensor::ones(16, DType::F32, &device).unwrap(),
    );
    // Include vision tensors (even a U32 tensor that would trigger undeclared-packed validation
    // if `open_without` failed to skip vision tensors during read).
    tensors.insert(
        "vision_tower.patch_embed.proj.weight".to_owned(),
        Tensor::zeros((4, 3), DType::F32, &device).unwrap(),
    );
    tensors.insert(
        "vision_tower.sentinel.packed".to_owned(),
        Tensor::zeros((2, 2), DType::U32, &device).unwrap(),
    );
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    std::fs::write(
        dir.path().join("hadamard.json"),
        serde_json::to_vec(&serde_json::json!({
            "prism.hadamard.version": 1,
            "prism.hadamard.block_size": 128,
            "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
            "prism.hadamard.axis": "input-last-dimension",
            "prism.hadamard.sign_mode": "explicit",
            "prism.hadamard.weight_names": [],
            "prism.hadamard.inverse_weight_names": [format!("{base}.weight")],
            "prism.hadamard.sign_widths": [128],
            "prism.hadamard.sign_values": vec![1.0; 128],
            "prism.hadamard.gdn_v_grouped": true
        }))
        .unwrap(),
    )
    .unwrap();

    let checkpoint = crate::prism_checkpoint::PrismMlxCheckpoint::open_without(
        dir.path(),
        &device,
        &cfg,
        is_any_vision_tensor,
    )
    .unwrap();
    assert_eq!(checkpoint.registry.len(), 1);
    assert!(checkpoint
        .weights
        .contains("language_model.model.norm.weight"));
    assert!(
        !checkpoint.weights.keys().any(is_any_vision_tensor),
        "PrismMlx sequential load must not allocate any vision_tower.* tensors"
    );
}

/// Non-ignored CI test (ZERO learned compute): verifies Gemma 4 `kv_sharing` decoders report
/// `supports_small_prefill_chunk() == false` and never underprice under `SmallPieces`.
#[test]
fn gemma4_kv_sharing_refuses_small_pieces_chunked_pricing_and_flag() {
    let device = Device::Cpu;
    let gemma4_cfg_json = serde_json::json!({
        "model_type": "gemma4_unified",
        "architectures": ["Gemma4UnifiedForConditionalGeneration"],
        "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "global_head_dim": 8,
            "num_global_key_value_heads": 1,
            "vocab_size": 32,
            "max_position_embeddings": 128,
            "sliding_window": 16,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "num_kv_shared_layers": 1,
            "tie_word_embeddings": true
        }
    });
    let cfg = crate::config::ModelConfig::from_json(&gemma4_cfg_json).unwrap();
    let mut map: HashMap<String, Tensor> = HashMap::new();
    let z = |shape: &[usize]| Tensor::zeros(shape, DType::F32, &device).unwrap();
    let ones = |n: usize| Tensor::ones(n, DType::F32, &device).unwrap();
    let h = 16usize;
    let inter = 32usize;
    let hd = 8usize;
    map.insert("model.embed_tokens.weight".into(), z(&[32, h]));
    map.insert("model.norm.weight".into(), ones(h));
    for i in 0..2 {
        let lp = |s: &str| format!("model.layers.{i}.{s}");
        map.insert(lp("input_layernorm.weight"), ones(h));
        map.insert(lp("post_attention_layernorm.weight"), ones(h));
        map.insert(lp("pre_feedforward_layernorm.weight"), ones(h));
        map.insert(lp("post_feedforward_layernorm.weight"), ones(h));
        map.insert(
            lp("layer_scalar"),
            Tensor::ones(1, DType::F32, &device).unwrap(),
        );
        map.insert(lp("self_attn.q_proj.weight"), z(&[2 * hd, h]));
        map.insert(lp("self_attn.q_norm.weight"), ones(hd));
        map.insert(lp("self_attn.k_proj.weight"), z(&[hd, h]));
        map.insert(lp("self_attn.v_proj.weight"), z(&[hd, h]));
        map.insert(lp("self_attn.k_norm.weight"), ones(hd));
        map.insert(lp("self_attn.o_proj.weight"), z(&[h, 2 * hd]));
        map.insert(lp("mlp.gate_proj.weight"), z(&[inter, h]));
        map.insert(lp("mlp.up_proj.weight"), z(&[inter, h]));
        map.insert(lp("mlp.down_proj.weight"), z(&[h, inter]));
    }
    let w = Weights::from_map(map, device);
    let model = CausalLm::from_weights(&w, "", cfg).unwrap();
    assert!(model.kv_sharing());
    let decoder = Decoder::Causal(model);
    assert!(!decoder.supports_small_prefill_chunk());

    let route = DecodeRoute::Engine {
        proposer: core_llm::ProposerKind::None,
        drafts: 0,
    };
    let dense_bytes =
        priced_request_bytes_tapped(&decoder, route, 4096, 16, 0, false, None).unwrap();
    let small_bytes = {
        let _guard = SmallPieces::begin();
        priced_request_bytes_tapped(&decoder, route, 4096, 16, 0, false, None).unwrap()
    };
    assert_eq!(
        dense_bytes, small_bytes,
        "KV-sharing Gemma 4 decoder must not underprice under SmallPieces"
    );

    // Contrast: non-KV-sharing Qwen3-VL CausalLm supports SmallPieces and reduces priced bytes.
    let q3vl = write_qwen3vl_snapshot();
    let q3vl_provider = LlamaProvider::load(
        &spec_at(q3vl.path(), None).with_offload_policy(OffloadPolicy::Sequential),
    )
    .unwrap();
    assert!(q3vl_provider.model.supports_small_prefill_chunk());
    let vl_dense =
        priced_request_bytes_tapped(&q3vl_provider.model, route, 4096, 16, 0, false, None).unwrap();
    let vl_small = {
        let _guard = SmallPieces::begin();
        priced_request_bytes_tapped(&q3vl_provider.model, route, 4096, 16, 0, false, None).unwrap()
    };
    assert!(vl_small < vl_dense, "{vl_small} must be < {vl_dense}");
}

/// Non-ignored CI test (ZERO learned compute): verifies `VisionTower::on_demand_with` for
/// `SenseNovaLoop` scopes header reads to `TARGET_SHARDS`, and `VisionReleaseGuard` releases a
/// staged `VisionTower` automatically on early error return.
#[test]
fn sensenova_loop_vision_header_uses_target_shards_and_release_guard_cleans_up_on_error() {
    let device = Device::Cpu;
    let q35 = write_qwen35_vlm_snapshot(None);
    let vcfg = Qwen35VisionConfig::from_json(&tiny_qwen35_vlm_config()).unwrap();

    // `q35` has `model.safetensors` with valid `model.visual.*`, NOT SenseNova-Loop TARGET_SHARDS.
    let err =
        VisionTower::on_demand_with(q35.path(), &device, &vcfg, VisionTowerLayout::SenseNovaLoop)
            .err()
            .expect("SenseNovaLoop header scan must require TARGET_SHARDS")
            .to_string();
    assert!(err.contains("safetensors"), "{err}");

    // RAII release guard must drop and release a loaded VisionTower on early error return.
    let tower = VisionTower::on_demand(q35.path(), &device, &vcfg)
        .unwrap()
        .unwrap();
    assert!(tower.load_bytes() > 0);
    let err_res: CoreResult<()> = (|| {
        let _guard = tower.release_guard(&device);
        let _loaded = tower.get()?;
        assert_eq!(tower.load_bytes(), 0);
        Err(CoreError::InvalidRequest(
            "simulated mid-encoding error".into(),
        ))
    })();
    assert!(err_res.is_err());
    assert!(
        tower.load_bytes() > 0,
        "VisionReleaseGuard must release tower on error path"
    );
}

/// SW-7429 AC1 (Candle): proves end-to-end on tiny fixtures across Qwen4, Qwen3.5/3.8, Qwen3-VL,
/// and LLaVA/JoyCaption that text-only requests load zero vision tensors and image requests match
/// resident output while dropping the vision tower immediately after prefill under
/// `OffloadPolicy::Sequential`.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn ac1_sequential_text_only_loads_zero_vision_and_image_drops_after_prefill() {
    let make_req = |content: Vec<Content>| TextLlmRequest {
        messages: vec![Message {
            role: Role::User,
            content,
            thinking: None,
            tool_calls: Vec::new(),
        }],
        sampling: Sampling::greedy(),
        max_new_tokens: 4,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        ..Default::default()
    };
    let tiny_img = |side: u32| {
        let pixels: Vec<u8> = (0..(side * side * 3) as usize)
            .map(|i| ((i * 29 + 7) % 251) as u8)
            .collect();
        ImageRef::new(side, side, pixels).unwrap()
    };

    // 1. Qwen3.5/3.8 VLM
    let q35 = write_qwen35_vlm_snapshot(None);
    let mut q35_res = LlamaProvider::load(
        &spec_at(q35.path(), None).with_offload_policy(OffloadPolicy::Resident),
    )
    .unwrap();
    let mut q35_seq = LlamaProvider::load(
        &spec_at(q35.path(), None).with_offload_policy(OffloadPolicy::Sequential),
    )
    .unwrap();
    q35_res.vision.as_mut().unwrap().processor.min_pixels = 64;
    q35_seq.vision.as_mut().unwrap().processor.min_pixels = 64;
    assert_eq!(q35_seq.vision_encoder_loaded(), Some(false));

    let text_req = make_req(vec![Content::text("t1 t2 t3 t4")]);
    let res_text = q35_res.generate(&text_req, &mut |_| {}).unwrap();
    let seq_text = q35_seq.generate(&text_req, &mut |_| {}).unwrap();
    assert_eq!(seq_text.text, res_text.text);
    assert_eq!(
        q35_seq.vision_encoder_loaded(),
        Some(false),
        "text-only request must load zero vision tensors"
    );

    let img_req = make_req(vec![Content::Image(tiny_img(16)), Content::text("t5 t6")]);
    let res_img = q35_res.generate(&img_req, &mut |_| {}).unwrap();
    let seq_img = q35_seq.generate(&img_req, &mut |_| {}).unwrap();
    assert_eq!(seq_img.text, res_img.text);
    assert_eq!(
        q35_seq.vision_encoder_loaded(),
        Some(false),
        "image request must drop vision tower after prefill in Sequential"
    );

    // 2. Qwen3-VL
    let q3vl = write_qwen3vl_snapshot();
    let mut vl_res = LlamaProvider::load(
        &spec_at(q3vl.path(), None).with_offload_policy(OffloadPolicy::Resident),
    )
    .unwrap();
    let mut vl_seq = LlamaProvider::load(
        &spec_at(q3vl.path(), None).with_offload_policy(OffloadPolicy::Sequential),
    )
    .unwrap();
    vl_res.vision.as_mut().unwrap().processor.min_pixels = 64;
    vl_seq.vision.as_mut().unwrap().processor.min_pixels = 64;
    assert_eq!(vl_seq.vision_encoder_loaded(), Some(false));
    let vl_res_text = vl_res.generate(&text_req, &mut |_| {}).unwrap();
    let vl_seq_text = vl_seq.generate(&text_req, &mut |_| {}).unwrap();
    assert_eq!(vl_seq_text.text, vl_res_text.text);
    assert_eq!(vl_seq.vision_encoder_loaded(), Some(false));
    let vl_res_img = vl_res.generate(&img_req, &mut |_| {}).unwrap();
    let vl_seq_img = vl_seq.generate(&img_req, &mut |_| {}).unwrap();
    assert_eq!(vl_seq_img.text, vl_res_img.text);
    assert_eq!(vl_seq.vision_encoder_loaded(), Some(false));

    // 3. Qwen4 VLM
    let q4 = copy_qwen4_tiny_snapshot();
    let mut q4_res =
        LlamaProvider::load(&spec_at(q4.path(), None).with_offload_policy(OffloadPolicy::Resident))
            .unwrap();
    let mut q4_seq = LlamaProvider::load(
        &spec_at(q4.path(), None).with_offload_policy(OffloadPolicy::Sequential),
    )
    .unwrap();
    q4_res.vision.as_mut().unwrap().processor.min_pixels = 64;
    q4_seq.vision.as_mut().unwrap().processor.min_pixels = 64;
    assert_eq!(q4_seq.vision_encoder_loaded(), Some(false));
    let q4_text = make_req(vec![Content::text("Hello")]);
    assert_eq!(
        q4_seq.generate(&q4_text, &mut |_| {}).unwrap().text,
        q4_res.generate(&q4_text, &mut |_| {}).unwrap().text
    );
    assert_eq!(q4_seq.vision_encoder_loaded(), Some(false));
    let q4_img = make_req(vec![
        Content::Image(tiny_img(16)),
        Content::text("Describe"),
    ]);
    assert_eq!(
        q4_seq.generate(&q4_img, &mut |_| {}).unwrap().text,
        q4_res.generate(&q4_img, &mut |_| {}).unwrap().text
    );
    assert_eq!(q4_seq.vision_encoder_loaded(), Some(false));

    // 4. LLaVA / JoyCaption
    let llava = write_tiny_llava_snapshot(None);
    let llava_res = crate::llava::LlavaModel::from_dir_with_policy(
        llava.path(),
        &Device::Cpu,
        None,
        OffloadPolicy::Resident,
    )
    .unwrap();
    let llava_seq = crate::llava::LlavaModel::from_dir_with_policy(
        llava.path(),
        &Device::Cpu,
        None,
        OffloadPolicy::Sequential,
    )
    .unwrap();
    assert!(!llava_seq.vision_encoder_loaded());
    let img = tiny_img(8);
    let res_feat = llava_res
        .image_features(&img.pixels, img.width as usize, img.height as usize)
        .unwrap();
    let seq_feat = llava_seq
        .image_features(&img.pixels, img.width as usize, img.height as usize)
        .unwrap();
    assert!(
        !llava_seq.vision_encoder_loaded(),
        "LLaVA must drop SigLIP tower after image_features in Sequential"
    );
    let diff: f32 = (res_feat - seq_feat)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar()
        .unwrap();
    assert!(
        diff < 1e-4,
        "LLaVA Sequential vs Resident feature diff {diff}"
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::opt2_staged_vlm::ac1_sequential_text_only_loads_zero_vision_and_image_drops_after_prefill");
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    (a.to_dtype(DType::F32).unwrap() - b.to_dtype(DType::F32).unwrap())
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
}

/// SW-7429 AC2 (Candle): proves `SmallPieces` chunked prefill and tiled vision attention produce
/// matching logits and visual features against dense prefill across Qwen3.5/3.8, Qwen3-VL,
/// SigLIP/JoyCaption, StarVector-1B decoder, and StarVector-8B decoder.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn ac2_small_pieces_matches_dense_prefill_and_vision_attention() {
    let device = Device::Cpu;

    // 1. Qwen3.5/3.8: text prefill, multimodal M-RoPE + DeepStack prefill, and vision attention
    {
        let dir = write_qwen35_vlm_snapshot(None);
        let cfg_val = tiny_qwen35_vlm_config();
        let qcfg = Qwen35Config::from_json(&cfg_val).unwrap();
        let vcfg = Qwen35VisionConfig::from_json(&cfg_val).unwrap();
        let w = Weights::from_dir(dir.path(), &device).unwrap();
        let model = Qwen35Model::from_weights(&w, "model.language_model", qcfg.clone()).unwrap();
        let vision = Qwen35VisionModel::from_weights(&w, "model.visual", vcfg).unwrap();

        let ids_vec: Vec<i32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let ids = input_ids(&ids_vec, &device).unwrap();
        let mut c_dense = model.new_cache();
        let dense_text = model.decode_logits(&ids, &mut c_dense, 0).unwrap();
        let chunked_text = {
            let _g = SmallPieces::begin_with_limits(Some(3), Some(32));
            let mut c_small = model.new_cache();
            model.decode_logits(&ids, &mut c_small, 0).unwrap()
        };
        let diff = max_abs_diff(&dense_text, &chunked_text);
        assert!(diff < 1e-4, "Qwen3.5 text chunked prefill diff {diff}");

        // Vision tower tiled attention parity (16 patches = 1x4x4 grid, score cap 32 forces tiling)
        let mut rng = SplitMix64::new(0x7429_aaaa);
        let pixels = fill_tensor(&mut rng, &[16, 3 * 2 * 4 * 4], false);
        let grid = [[1i32, 4, 4]];
        let v_dense = vision.forward_with_deepstack(&pixels, &grid).unwrap();
        let v_tiled = vision.forward_within(&pixels, &grid, 32).unwrap();
        let v_diff = max_abs_diff(&v_dense.pooler_output, &v_tiled.pooler_output);
        assert!(
            v_diff < 1e-4,
            "Qwen3.5 vision tiled attention diff {v_diff}"
        );

        // Multimodal M-RoPE + DeepStack prefill parity
        let mut mm_ids = vec![
            1,
            2,
            TINY_IMAGE_TOKEN_ID,
            TINY_IMAGE_TOKEN_ID,
            TINY_IMAGE_TOKEN_ID,
            TINY_IMAGE_TOKEN_ID,
            5,
            6,
            7,
            8,
        ];
        let mm_tensor = input_ids(&mm_ids, &device).unwrap();
        let embeds = model.embed_input_ids(&mm_tensor).unwrap();
        let spliced = model
            .splice_image_features(
                &embeds,
                &mm_ids,
                &v_dense.pooler_output,
                TINY_IMAGE_TOKEN_ID,
            )
            .unwrap();
        let mask: Vec<bool> = mm_ids.iter().map(|&id| id == TINY_IMAGE_TOKEN_ID).collect();
        let pos_t: Vec<i32> = (0..mm_ids.len() as i32).collect();
        let pos_h: Vec<i32> = vec![0, 1, 2, 2, 3, 3, 4, 5, 6, 7];
        let pos_w: Vec<i32> = vec![0, 1, 2, 3, 2, 3, 4, 5, 6, 7];
        let pos = [pos_t.as_slice(), pos_h.as_slice(), pos_w.as_slice()];
        let mut c_mm_dense = model.new_cache();
        let mm_dense = model
            .decode_logits_from_embeds_deepstack(
                &spliced,
                pos,
                &mut c_mm_dense,
                &mask,
                &v_dense.deepstack_features,
            )
            .unwrap();
        let mm_chunked = {
            let _g = SmallPieces::begin_with_limits(Some(3), Some(32));
            let mut c_mm_small = model.new_cache();
            model
                .decode_logits_from_embeds_deepstack(
                    &spliced,
                    pos,
                    &mut c_mm_small,
                    &mask,
                    &v_dense.deepstack_features,
                )
                .unwrap()
        };
        let mm_diff = max_abs_diff(&mm_dense, &mm_chunked);
        assert!(
            mm_diff < 1e-4,
            "Qwen3.5 M-RoPE+DeepStack chunked prefill diff {mm_diff}"
        );
        mm_ids.clear();
    }

    // 2. Qwen3-VL (`CausalLm`: plain prefill + M-RoPE + DeepStack prefill)
    {
        let dir = write_qwen3vl_snapshot();
        let cfg_val = tiny_qwen3vl_config();
        let lcfg = crate::config::ModelConfig::from_json(&cfg_val).unwrap();
        let vcfg = Qwen35VisionConfig::from_json(&cfg_val).unwrap();
        let w = Weights::from_dir(dir.path(), &device).unwrap();
        let model = CausalLm::from_weights(&w, "", lcfg).unwrap();
        let vision = Qwen35VisionModel::from_weights(&w, "model.visual", vcfg).unwrap();

        let mut rng = SplitMix64::new(0x7429_bbbb);
        let pixels = fill_tensor(&mut rng, &[16, 3 * 2 * 4 * 4], false);
        let v_out = vision
            .forward_with_deepstack(&pixels, &[[1, 4, 4]])
            .unwrap();

        let ids_vec = vec![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let ids_t = input_ids(&ids_vec, &device).unwrap();
        let embeds = model.embed_input_ids(&ids_t).unwrap();
        let mut c1 = model.new_cache();
        let dense = model
            .decode_logits_from_embeds(&embeds, &mut c1, 0)
            .unwrap();
        let chunked = {
            let _g = SmallPieces::begin_with_chunk(3);
            let mut c2 = model.new_cache();
            model
                .decode_logits_from_embeds(&embeds, &mut c2, 0)
                .unwrap()
        };
        assert!(
            max_abs_diff(&dense, &chunked) < 1e-4,
            "Qwen3-VL CausalLm chunked prefill mismatch"
        );

        let mm_ids = vec![
            1,
            2,
            TINY_IMAGE_TOKEN_ID,
            TINY_IMAGE_TOKEN_ID,
            TINY_IMAGE_TOKEN_ID,
            TINY_IMAGE_TOKEN_ID,
            5,
            6,
            7,
            8,
        ];
        let mm_t = input_ids(&mm_ids, &device).unwrap();
        let mm_embeds = model
            .splice_vision_features(
                &model.embed_input_ids(&mm_t).unwrap(),
                &mm_ids,
                &v_out.pooler_output,
                &[TINY_IMAGE_TOKEN_ID],
            )
            .unwrap();
        let mask: Vec<bool> = mm_ids.iter().map(|&id| id == TINY_IMAGE_TOKEN_ID).collect();
        let pos_t: Vec<i32> = (0..mm_ids.len() as i32).collect();
        let pos_h: Vec<i32> = vec![0, 1, 2, 2, 3, 3, 4, 5, 6, 7];
        let pos_w: Vec<i32> = vec![0, 1, 2, 3, 2, 3, 4, 5, 6, 7];
        let pos = [pos_t.as_slice(), pos_h.as_slice(), pos_w.as_slice()];
        let mut cm1 = model.new_cache();
        let mm_dense = model
            .decode_logits_from_embeds_mrope_deepstack(
                &mm_embeds,
                pos,
                &mut cm1,
                &mask,
                &v_out.deepstack_features,
            )
            .unwrap();
        let mm_chunked = {
            let _g = SmallPieces::begin_with_chunk(3);
            let mut cm2 = model.new_cache();
            model
                .decode_logits_from_embeds_mrope_deepstack(
                    &mm_embeds,
                    pos,
                    &mut cm2,
                    &mask,
                    &v_out.deepstack_features,
                )
                .unwrap()
        };
        let diff = max_abs_diff(&mm_dense, &mm_chunked);
        assert!(
            diff < 1e-4,
            "Qwen3-VL M-RoPE+DeepStack chunked prefill diff {diff}"
        );
    }

    // 3. SigLIP / JoyCaption tiled vision attention
    {
        let dir = write_tiny_llava_snapshot(None);
        let w = Weights::from_dir(dir.path(), &device).unwrap();
        let vcfg = SiglipVisionConfig {
            image_size: 8,
            patch_size: 4,
            num_channels: 3,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            layer_norm_eps: 1e-6,
        };
        let tower = SiglipVisionTower::from_weights(&w, "vision_tower.vision_model", vcfg).unwrap();
        let mut rng = SplitMix64::new(0x7429_cccc);
        let pixels = fill_tensor(&mut rng, &[1, 3, 8, 8], false);
        let dense = tower.forward(&pixels).unwrap();
        let tiled = {
            let _g = SmallPieces::begin_with_limits(None, Some(8));
            tower.forward(&pixels).unwrap()
        };
        let diff = max_abs_diff(&dense.last_hidden_state, &tiled.last_hidden_state);
        assert!(diff < 1e-4, "SigLIP tiled attention diff {diff}");
    }

    // 4. StarVector-1B decoder (`StarVectorDecoder::forward_embeds`)
    {
        let geom = StarVectorDecoderGeometry {
            hidden: 16,
            layers: 2,
            heads: 2,
            head_dim: 8,
            max_positions: 64,
        };
        let vocab = 32usize;
        let inner = 32usize;
        let mut rng = SplitMix64::new(0x7429_dddd);
        let mut map = HashMap::new();
        let p = |s: &str| format!("model.svg_transformer.transformer.transformer.{s}");
        map.insert(
            p("wte.weight"),
            fill_tensor(&mut rng, &[vocab, geom.hidden], false),
        );
        map.insert(
            p("wpe.weight"),
            fill_tensor(&mut rng, &[geom.max_positions, geom.hidden], false),
        );
        map.insert(
            p("ln_f.weight"),
            fill_tensor(&mut rng, &[geom.hidden], true),
        );
        map.insert(p("ln_f.bias"), fill_tensor(&mut rng, &[geom.hidden], false));
        let qkv_out = geom.hidden + 2 * geom.head_dim;
        for i in 0..geom.layers {
            let h = |s: &str| p(&format!("h.{i}.{s}"));
            map.insert(
                h("ln_1.weight"),
                fill_tensor(&mut rng, &[geom.hidden], true),
            );
            map.insert(h("ln_1.bias"), fill_tensor(&mut rng, &[geom.hidden], false));
            map.insert(
                h("attn.c_attn.weight"),
                fill_tensor(&mut rng, &[qkv_out, geom.hidden], false),
            );
            map.insert(
                h("attn.c_attn.bias"),
                fill_tensor(&mut rng, &[qkv_out], false),
            );
            map.insert(
                h("attn.c_proj.weight"),
                fill_tensor(&mut rng, &[geom.hidden, geom.hidden], false),
            );
            map.insert(
                h("attn.c_proj.bias"),
                fill_tensor(&mut rng, &[geom.hidden], false),
            );
            map.insert(
                h("ln_2.weight"),
                fill_tensor(&mut rng, &[geom.hidden], true),
            );
            map.insert(h("ln_2.bias"), fill_tensor(&mut rng, &[geom.hidden], false));
            map.insert(
                h("mlp.c_fc.weight"),
                fill_tensor(&mut rng, &[inner, geom.hidden], false),
            );
            map.insert(h("mlp.c_fc.bias"), fill_tensor(&mut rng, &[inner], false));
            map.insert(
                h("mlp.c_proj.weight"),
                fill_tensor(&mut rng, &[geom.hidden, inner], false),
            );
            map.insert(
                h("mlp.c_proj.bias"),
                fill_tensor(&mut rng, &[geom.hidden], false),
            );
        }
        let w = Weights::from_map(map, device.clone());
        let decoder = StarVectorDecoder::from_weights_with_geometry(&w, geom).unwrap();
        let embeds = fill_tensor(&mut rng, &[1, 10, geom.hidden], false);
        let mut c1 = decoder.new_cache();
        let dense = decoder.forward_embeds(&embeds, &mut c1).unwrap();
        let chunked = {
            let _g = SmallPieces::begin_with_chunk(3);
            let mut c2 = decoder.new_cache();
            decoder.forward_embeds(&embeds, &mut c2).unwrap()
        };
        let diff = max_abs_diff(&dense, &chunked);
        assert!(
            diff < 1e-4,
            "StarVector-1B decoder chunked prefill diff {diff}"
        );
    }

    // 5. StarVector-8B decoder (`StarCoder2::step_prefill_from_embeds`)
    {
        let cfg = StarCoder2Config {
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            layers: 2,
            heads: 2,
            kv_heads: 1,
            rope_theta: 10000.0,
            layer_norm_eps: 1e-5,
        };
        let hd = cfg.hidden_size / cfg.heads;
        let mut rng = SplitMix64::new(0x7429_eeee);
        let mut map = HashMap::new();
        let p = |s: &str| format!("model.svg_transformer.transformer.{s}");
        map.insert(
            p("model.embed_tokens.weight"),
            fill_tensor(&mut rng, &[cfg.vocab_size, cfg.hidden_size], false),
        );
        map.insert(
            p("model.norm.weight"),
            fill_tensor(&mut rng, &[cfg.hidden_size], true),
        );
        map.insert(
            p("model.norm.bias"),
            fill_tensor(&mut rng, &[cfg.hidden_size], false),
        );
        for i in 0..cfg.layers {
            let l = |s: &str| p(&format!("model.layers.{i}.{s}"));
            map.insert(
                l("input_layernorm.weight"),
                fill_tensor(&mut rng, &[cfg.hidden_size], true),
            );
            map.insert(
                l("input_layernorm.bias"),
                fill_tensor(&mut rng, &[cfg.hidden_size], false),
            );
            map.insert(
                l("self_attn.q_proj.weight"),
                fill_tensor(&mut rng, &[cfg.heads * hd, cfg.hidden_size], false),
            );
            map.insert(
                l("self_attn.q_proj.bias"),
                fill_tensor(&mut rng, &[cfg.heads * hd], false),
            );
            map.insert(
                l("self_attn.k_proj.weight"),
                fill_tensor(&mut rng, &[cfg.kv_heads * hd, cfg.hidden_size], false),
            );
            map.insert(
                l("self_attn.k_proj.bias"),
                fill_tensor(&mut rng, &[cfg.kv_heads * hd], false),
            );
            map.insert(
                l("self_attn.v_proj.weight"),
                fill_tensor(&mut rng, &[cfg.kv_heads * hd, cfg.hidden_size], false),
            );
            map.insert(
                l("self_attn.v_proj.bias"),
                fill_tensor(&mut rng, &[cfg.kv_heads * hd], false),
            );
            map.insert(
                l("self_attn.o_proj.weight"),
                fill_tensor(&mut rng, &[cfg.hidden_size, cfg.heads * hd], false),
            );
            map.insert(
                l("self_attn.o_proj.bias"),
                fill_tensor(&mut rng, &[cfg.hidden_size], false),
            );
            map.insert(
                l("post_attention_layernorm.weight"),
                fill_tensor(&mut rng, &[cfg.hidden_size], true),
            );
            map.insert(
                l("post_attention_layernorm.bias"),
                fill_tensor(&mut rng, &[cfg.hidden_size], false),
            );
            map.insert(
                l("mlp.c_fc.weight"),
                fill_tensor(&mut rng, &[cfg.intermediate_size, cfg.hidden_size], false),
            );
            map.insert(
                l("mlp.c_fc.bias"),
                fill_tensor(&mut rng, &[cfg.intermediate_size], false),
            );
            map.insert(
                l("mlp.c_proj.weight"),
                fill_tensor(&mut rng, &[cfg.hidden_size, cfg.intermediate_size], false),
            );
            map.insert(
                l("mlp.c_proj.bias"),
                fill_tensor(&mut rng, &[cfg.hidden_size], false),
            );
        }
        let w = Weights::from_map(map, device.clone());
        let decoder =
            StarCoder2::from_weights(&w, "model.svg_transformer.transformer", cfg).unwrap();
        let embeds = fill_tensor(&mut rng, &[1, 10, cfg.hidden_size], false);
        let mut c1 = decoder.new_cache();
        let dense = decoder.step_prefill_from_embeds(&embeds, &mut c1).unwrap();
        let chunked = {
            let _g = SmallPieces::begin_with_chunk(3);
            let mut c2 = decoder.new_cache();
            decoder.step_prefill_from_embeds(&embeds, &mut c2).unwrap()
        };
        let diff = max_abs_diff(&dense, &chunked);
        assert!(
            diff < 1e-4,
            "StarVector-8B StarCoder2 chunked prefill diff {diff}"
        );
    }

    // 6. Qwen4 (`Qwen35Model` with Qwen4 streams/MoE): chunked prefill under `SmallPieces` vs dense
    {
        let dir = copy_qwen4_tiny_snapshot();
        let cfg_val = read_json(dir.path(), "config.json").unwrap();
        let qcfg = Qwen35Config::from_json(&cfg_val).unwrap();
        let w = Weights::from_dir(dir.path(), &device).unwrap();
        let model = Qwen35Model::from_weights(&w, "model.language_model", qcfg).unwrap();
        let ids_vec: Vec<i32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let ids = input_ids(&ids_vec, &device).unwrap();
        let mut c_dense = model.new_cache();
        let dense = model.decode_logits(&ids, &mut c_dense, 0).unwrap();
        let chunked = {
            let _g = SmallPieces::begin_with_chunk(3);
            let mut c_small = model.new_cache();
            model.decode_logits(&ids, &mut c_small, 0).unwrap()
        };
        let diff = max_abs_diff(&dense, &chunked);
        assert!(diff < 1e-4, "Qwen4 chunked prefill diff {diff}");
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::opt2_staged_vlm::ac2_small_pieces_matches_dense_prefill_and_vision_attention");
}
