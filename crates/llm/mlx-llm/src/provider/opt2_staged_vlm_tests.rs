//! SW-7429 (OPT-2) tests: on-demand staged VLM vision towers (`OffloadPolicy::Sequential`) and
//! `SmallPieces` chunked prefill / tiled vision attention parity across MLX VLMs.
//!
//! Normal CI tests here execute ZERO learned forward/encode/decode compute (only header validation,
//! load-time residency, memory pricing, and chunk-schedule geometry). Every tiny synthetic
//! forward/prefill/generate parity test is isolated behind the canonical `#[ignore]` attribute and
//! registered in `scripts/ci/model-inference-proofs.json`.

use std::collections::HashMap;
use std::path::Path;

use core_llm::{
    Content, ImageRef, LoadSpec, Message, OffloadPolicy, Role, Sampling, Speculative, TextLlm,
    TextLlmRequest, ThinkingMode,
};
use mlx_rs::Array;
use serde_json::{json, Value};

use super::*;
use crate::models::gpt_bigcode::{GptBigCode, GptBigCodeConfig};
use crate::models::qwen35::qwen4::{prefill_tokens, SmallPieces, SMALL_PREFILL_TOKENS};
use crate::models::siglip::{SiglipVisionConfig, SiglipVisionTower};
use crate::models::starcoder2::{StarCoder2, StarCoder2Config};
use crate::primitives::nn::to_f32_host;
use crate::primitives::sampler::{SplitMix64, TokenRng};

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
        .prefix("mlx-opt2-qwen35-vlm-")
        .tempdir()
        .unwrap();
    let cfg_val = tiny_qwen35_vlm_config();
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
    let mut rng = SplitMix64::new(0x7429_3502);
    insert_qwen_vision_weights(&mut tensors, &mut rng, &vcfg);
    if let Some(key) = drop_vision_key {
        tensors.remove(key).expect("expected vision key to exist");
    }
    Array::save_safetensors(
        tensors.iter().map(|(k, v)| (k.as_str(), v)),
        None,
        dir.path().join("model.safetensors"),
    )
    .unwrap();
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
        .prefix("mlx-opt2-qwen3vl-")
        .tempdir()
        .unwrap();
    let cfg_val = tiny_qwen3vl_config();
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

    let mut rng = SplitMix64::new(0x7429_3702);
    let mut tensors = HashMap::new();
    let h = 32;
    let inter = 64;
    let hd = 16;
    let q_dim = 2 * hd;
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
    for i in 0..2 {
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

fn write_tiny_joycaption_snapshot(drop_vision_key: Option<&str>) -> tempfile::TempDir {
    let (v_hidden, v_inter, l_hidden, l_inter, vocab) = (16, 32, 32, 64, 32);
    let (q_dim, kv_dim) = (l_hidden, 2 * (l_hidden / 4));
    let dir = tempfile::Builder::new()
        .prefix("mlx-opt2-joycaption-")
        .tempdir()
        .unwrap();
    let config = json!({
        "architectures": ["LlavaForConditionalGeneration"], "model_type": "llava",
        "image_token_index": crate::joycaption::IMAGE_TOKEN_ID, "vision_feature_layer": -2,
        "vision_feature_select_strategy": "full", "projector_hidden_act": "gelu",
        "vision_config": {
            "image_size": 8, "patch_size": 4, "num_channels": 3, "hidden_size": v_hidden,
            "intermediate_size": v_inter, "num_hidden_layers": 2, "num_attention_heads": 2,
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
        word_tokenizer_json(vocab as usize, &[]),
    )
    .unwrap();
    let mut rng = SplitMix64::new(0x7429_11a8);
    let mut weights = HashMap::new();
    let vp = |s: &str| format!("vision_tower.vision_model.{s}");
    weights.insert(
        vp("embeddings.patch_embedding.weight"),
        fill_array(&mut rng, &[v_hidden, 3, 4, 4], false),
    );
    weights.insert(
        vp("embeddings.patch_embedding.bias"),
        fill_array(&mut rng, &[v_hidden], false),
    );
    weights.insert(
        vp("embeddings.position_embedding.weight"),
        fill_array(&mut rng, &[4, v_hidden], false),
    );
    for layer_idx in 0..2 {
        let layer = |s: &str| vp(&format!("encoder.layers.{layer_idx}.{s}"));
        for norm in ["layer_norm1", "layer_norm2"] {
            weights.insert(
                layer(&format!("{norm}.weight")),
                fill_array(&mut rng, &[v_hidden], true),
            );
            weights.insert(
                layer(&format!("{norm}.bias")),
                fill_array(&mut rng, &[v_hidden], false),
            );
        }
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            weights.insert(
                layer(&format!("self_attn.{proj}.weight")),
                fill_array(&mut rng, &[v_hidden, v_hidden], false),
            );
            weights.insert(
                layer(&format!("self_attn.{proj}.bias")),
                fill_array(&mut rng, &[v_hidden], false),
            );
        }
        weights.insert(
            layer("mlp.fc1.weight"),
            fill_array(&mut rng, &[v_inter, v_hidden], false),
        );
        weights.insert(
            layer("mlp.fc1.bias"),
            fill_array(&mut rng, &[v_inter], false),
        );
        weights.insert(
            layer("mlp.fc2.weight"),
            fill_array(&mut rng, &[v_hidden, v_inter], false),
        );
        weights.insert(
            layer("mlp.fc2.bias"),
            fill_array(&mut rng, &[v_hidden], false),
        );
    }
    weights.insert(
        vp("post_layernorm.weight"),
        fill_array(&mut rng, &[v_hidden], true),
    );
    weights.insert(
        vp("post_layernorm.bias"),
        fill_array(&mut rng, &[v_hidden], false),
    );
    for (i, (out, input)) in [(l_hidden, v_hidden), (l_hidden, l_hidden)]
        .iter()
        .enumerate()
    {
        let key = |leaf: &str| format!("multi_modal_projector.linear_{}.{leaf}", i + 1);
        weights.insert(key("weight"), fill_array(&mut rng, &[*out, *input], false));
        weights.insert(key("bias"), fill_array(&mut rng, &[*out], false));
    }
    let lm = |s: &str| format!("language_model.{s}");
    weights.insert(
        lm("model.embed_tokens.weight"),
        fill_array(&mut rng, &[vocab, l_hidden], false),
    );
    weights.insert(
        lm("model.norm.weight"),
        fill_array(&mut rng, &[l_hidden], true),
    );
    weights.insert(
        lm("lm_head.weight"),
        fill_array(&mut rng, &[vocab, l_hidden], false),
    );
    for i in 0..2 {
        let p = |s: &str| lm(&format!("model.layers.{i}.{s}"));
        weights.insert(
            p("input_layernorm.weight"),
            fill_array(&mut rng, &[l_hidden], true),
        );
        weights.insert(
            p("post_attention_layernorm.weight"),
            fill_array(&mut rng, &[l_hidden], true),
        );
        weights.insert(
            p("self_attn.q_proj.weight"),
            fill_array(&mut rng, &[q_dim, l_hidden], false),
        );
        weights.insert(
            p("self_attn.k_proj.weight"),
            fill_array(&mut rng, &[kv_dim, l_hidden], false),
        );
        weights.insert(
            p("self_attn.v_proj.weight"),
            fill_array(&mut rng, &[kv_dim, l_hidden], false),
        );
        weights.insert(
            p("self_attn.o_proj.weight"),
            fill_array(&mut rng, &[l_hidden, q_dim], false),
        );
        weights.insert(
            p("mlp.gate_proj.weight"),
            fill_array(&mut rng, &[l_inter, l_hidden], false),
        );
        weights.insert(
            p("mlp.up_proj.weight"),
            fill_array(&mut rng, &[l_inter, l_hidden], false),
        );
        weights.insert(
            p("mlp.down_proj.weight"),
            fill_array(&mut rng, &[l_hidden, l_inter], false),
        );
    }
    if let Some(key) = drop_vision_key {
        weights.remove(key).expect("expected vision key to exist");
    }
    Array::save_safetensors(
        weights.iter().map(|(k, v)| (k.as_str(), v)),
        None,
        dir.path().join("model.safetensors"),
    )
    .unwrap();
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

fn spec_for(dir: &Path, policy: OffloadPolicy) -> LoadSpec {
    LoadSpec {
        source: dir.to_string_lossy().into_owned(),
        offload_policy: policy,
        ..Default::default()
    }
}

fn max_abs_diff_mlx(a: &Array, b: &Array) -> f32 {
    let av = to_f32_host(a).unwrap();
    let bv = to_f32_host(b).unwrap();
    assert_eq!(av.len(), bv.len());
    av.iter()
        .zip(bv.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Non-ignored CI test (ZERO learned compute): verifies that `OffloadPolicy::Sequential` loads
/// zero vision tensors at load time across MLX Qwen3.5/3.8, Qwen3-VL, Qwen4, and JoyCaption,
/// advertises `supports_vision`, reduces `load_memory::required_bytes` relative to `Resident`, and
/// eagerly refuses incomplete vision headers.
#[test]
fn mlx_sequential_vlm_loads_skip_vision_tensors_and_reduce_load_estimate() {
    // 1. Qwen3.5/3.8 VLM
    let q35 = write_qwen35_vlm_snapshot(None);
    let res_spec = spec_for(q35.path(), OffloadPolicy::Resident);
    let seq_spec = spec_for(q35.path(), OffloadPolicy::Sequential);
    let res_bytes = crate::load_memory::required_bytes(&res_spec).unwrap();
    let seq_bytes = crate::load_memory::required_bytes(&seq_spec).unwrap();
    assert!(
        seq_bytes < res_bytes,
        "sequential load bytes {seq_bytes} must be < resident {res_bytes}"
    );
    let res_provider = LlamaProvider::load(&res_spec).unwrap();
    assert_eq!(res_provider.vision_encoder_loaded(), Some(true));
    let seq_provider = LlamaProvider::load(&seq_spec).unwrap();
    assert!(seq_provider.descriptor().capabilities.supports_vision);
    assert_eq!(seq_provider.vision_encoder_loaded(), Some(false));

    let q35_bad = write_qwen35_vlm_snapshot(Some("model.visual.merger.linear_fc2.weight"));
    let err = LlamaProvider::load(&spec_for(q35_bad.path(), OffloadPolicy::Sequential))
        .err()
        .expect("incomplete vision tower must fail eagerly")
        .to_string();
    assert!(
        err.contains("vision encoder") && err.contains("merger.linear_fc2.weight"),
        "{err}"
    );

    // 2. Qwen3-VL
    let q3vl = write_qwen3vl_snapshot();
    let vl_res_bytes =
        crate::load_memory::required_bytes(&spec_for(q3vl.path(), OffloadPolicy::Resident))
            .unwrap();
    let vl_seq_bytes =
        crate::load_memory::required_bytes(&spec_for(q3vl.path(), OffloadPolicy::Sequential))
            .unwrap();
    assert!(vl_seq_bytes < vl_res_bytes);
    let vl_seq = LlamaProvider::load(&spec_for(q3vl.path(), OffloadPolicy::Sequential)).unwrap();
    assert!(vl_seq.descriptor().capabilities.supports_vision);
    assert_eq!(vl_seq.vision_encoder_loaded(), Some(false));

    // 3. Qwen4 VLM
    let q4 = copy_qwen4_tiny_snapshot();
    let q4_res_bytes =
        crate::load_memory::required_bytes(&spec_for(q4.path(), OffloadPolicy::Resident)).unwrap();
    let q4_seq_bytes =
        crate::load_memory::required_bytes(&spec_for(q4.path(), OffloadPolicy::Sequential))
            .unwrap();
    assert!(q4_seq_bytes < q4_res_bytes);
    let q4_seq = LlamaProvider::load(&spec_for(q4.path(), OffloadPolicy::Sequential)).unwrap();
    assert!(q4_seq.descriptor().capabilities.supports_vision);
    assert_eq!(q4_seq.vision_encoder_loaded(), Some(false));

    // 4. JoyCaption
    let jc = write_tiny_joycaption_snapshot(None);
    let jc_res = crate::joycaption::JoyCaptionModel::from_dir_with_policy(
        jc.path(),
        OffloadPolicy::Resident,
    )
    .unwrap();
    assert!(jc_res.vision_encoder_loaded());
    let jc_seq = crate::joycaption::JoyCaptionModel::from_dir_with_policy(
        jc.path(),
        OffloadPolicy::Sequential,
    )
    .unwrap();
    assert!(!jc_seq.vision_encoder_loaded());

    let jc_bad =
        write_tiny_joycaption_snapshot(Some("vision_tower.vision_model.post_layernorm.weight"));
    let err = crate::joycaption::JoyCaptionModel::from_dir_with_policy(
        jc_bad.path(),
        OffloadPolicy::Sequential,
    )
    .err()
    .expect("incomplete SigLIP tower must fail eagerly")
    .to_string();
    assert!(err.contains("post_layernorm.weight"), "{err}");
}

/// Non-ignored CI test (ZERO learned compute): verifies `SmallPieces` geometry and pricing
/// reductions for MLX vision attention and chunked prefill.
#[test]
fn mlx_small_pieces_reduces_priced_vision_and_prefill_workspace() {
    let q35 = write_qwen35_vlm_snapshot(None);
    let provider = LlamaProvider::load(&spec_for(q35.path(), OffloadPolicy::Sequential)).unwrap();
    let vcfg = provider.vision.as_ref().unwrap().tower.config().clone();
    let Decoder::Qwen35(ref m) = provider.model else {
        panic!("expected Qwen35 decoder");
    };
    let qcfg = m.config().clone();

    let dense_tokens = prefill_tokens();
    let dense_ws = vision_workspace_bytes(&vcfg, 4096, 1024 * 1024, 16384).unwrap();
    let dense_extra = estimate_qwen35_workspace_extra_bytes(4096, &qcfg, false).unwrap();

    let (small_tokens, small_ws, small_extra) = {
        let _guard = SmallPieces::begin();
        (
            prefill_tokens(),
            vision_workspace_bytes(&vcfg, 4096, 1024 * 1024, 16384).unwrap(),
            estimate_qwen35_workspace_extra_bytes(4096, &qcfg, false).unwrap(),
        )
    };

    assert_eq!(small_tokens, SMALL_PREFILL_TOKENS);
    assert!(small_tokens < dense_tokens);
    assert!(small_ws < dense_ws, "{small_ws} must be < {dense_ws}");
    assert!(
        small_extra < dense_extra,
        "{small_extra} must be < {dense_extra}"
    );
}

/// Non-ignored CI test (ZERO learned compute): verifies MLX `Qwen35Vision::required_freeing_tower`
/// prices `encoding.max(decoding)` instead of double-charging vision tower + workspace alongside
/// the decoder, credits `freeable_bytes()` when the tower is resident, and `VisionReleaseGuard`
/// releases the tower on early error return.
#[test]
fn mlx_sequential_required_freeing_tower_avoids_double_charging() {
    let q3vl = write_qwen3vl_snapshot();
    let res = LlamaProvider::load(&spec_for(q3vl.path(), OffloadPolicy::Resident)).unwrap();
    let seq = LlamaProvider::load(&spec_for(q3vl.path(), OffloadPolicy::Sequential)).unwrap();

    // Resident tower cannot be freed: returns None.
    assert!(res
        .vision
        .as_ref()
        .unwrap()
        .required_freeing_tower(10_000_000, 4_000_000, 64)
        .is_none());

    let vision = seq.vision.as_ref().unwrap();
    let load_bytes = vision.tower.load_bytes();
    assert!(load_bytes > 0);
    assert_eq!(vision.tower.freeable_bytes(), Some(0));

    // Unloaded sequential tower: `encoding` = tower load + workspace, `decoding` = base + features.
    // Result is `encoding.max(decoding)`, strictly smaller than `decoding_base + encoding`.
    let decoding_base = 8_000_000u64;
    let encoding = load_bytes + 5_000_000u64;
    let combined = decoding_base + encoding;
    let visual_tokens = 64usize;
    let freed_unloaded = vision
        .required_freeing_tower(combined, encoding, visual_tokens)
        .unwrap();
    assert!(
        freed_unloaded < combined,
        "sequential admission must not double-charge vision alongside decoder: {freed_unloaded} vs {combined}"
    );
    assert!(freed_unloaded >= encoding);

    // When the tower is already loaded, `freeable_bytes()` returns its resident size and further
    // reduces the decoding term; `VisionReleaseGuard` releases it automatically on error.
    let err_res: CoreResult<()> = (|| {
        let _guard = vision.tower.release_guard();
        let _loaded = vision.tower.get()?;
        assert!(vision.tower.is_loaded());
        assert_eq!(vision.tower.freeable_bytes(), Some(load_bytes));
        let freed_loaded = vision
            .required_freeing_tower(combined, encoding, visual_tokens)
            .unwrap();
        assert!(
            freed_loaded <= freed_unloaded,
            "loaded freeable tower must not increase sequential required bytes"
        );
        Err(CoreError::InvalidRequest(
            "simulated mid-encoding error".into(),
        ))
    })();
    assert!(err_res.is_err());
    assert!(
        !vision.tower.is_loaded(),
        "MLX VisionReleaseGuard must release tower on error path"
    );
}

/// Non-ignored CI test (ZERO learned compute): verifies MLX `CausalLm` (Qwen3-VL / `Chunked`)
/// request pricing clamps active prefill rows under `SmallPieces` in both dense and compressed
/// estimators while preserving full KV bytes.
#[test]
fn mlx_causal_lm_small_pieces_clamps_active_prefill_rows_in_pricing() {
    let q3vl = write_qwen3vl_snapshot();
    let provider = LlamaProvider::load(&spec_for(q3vl.path(), OffloadPolicy::Sequential)).unwrap();
    let geom = provider.model.memory_geometry();
    let contract = provider.model.workspace_contract();
    assert!(matches!(contract, MlxWorkspaceContract::Chunked));

    let prompt_tokens = 4096usize;
    let max_new_tokens = 32u32;
    let compressed_kv = geom
        .kv_shape()
        .dense_bytes(prompt_tokens as u64 + max_new_tokens as u64)
        .unwrap()
        / 4;

    let dense_routed =
        estimate_routed_request_bytes(prompt_tokens, max_new_tokens, geom, 0, 0).unwrap();
    let dense_compressed = estimate_mlx_compressed_request_bytes(
        prompt_tokens,
        max_new_tokens,
        geom,
        0,
        0,
        contract,
        compressed_kv,
    )
    .unwrap();

    let (small_routed, small_compressed) = {
        let _guard = SmallPieces::begin();
        (
            estimate_routed_request_bytes(prompt_tokens, max_new_tokens, geom, 0, 0).unwrap(),
            estimate_mlx_compressed_request_bytes(
                prompt_tokens,
                max_new_tokens,
                geom,
                0,
                0,
                contract,
                compressed_kv,
            )
            .unwrap(),
        )
    };

    assert!(
        small_routed < dense_routed,
        "SmallPieces must reduce routed request bytes: {small_routed} vs {dense_routed}"
    );
    assert!(
        small_compressed < dense_compressed,
        "SmallPieces must reduce compressed request bytes: {small_compressed} vs {dense_compressed}"
    );
}

/// SW-7429 AC1 (MLX): proves end-to-end on tiny fixtures across Qwen4, Qwen3.5/3.8, Qwen3-VL, and
/// JoyCaption that text-only requests load zero vision tensors and image requests match resident
/// output while dropping the vision tower immediately after prefill under
/// `OffloadPolicy::Sequential`.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mlx_ac1_sequential_text_only_loads_zero_vision_and_image_drops_after_prefill() {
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
    let mut q35_res = LlamaProvider::load(&spec_for(q35.path(), OffloadPolicy::Resident)).unwrap();
    let mut q35_seq =
        LlamaProvider::load(&spec_for(q35.path(), OffloadPolicy::Sequential)).unwrap();
    q35_res.vision.as_mut().unwrap().processor.min_pixels = 64;
    q35_seq.vision.as_mut().unwrap().processor.min_pixels = 64;
    assert_eq!(q35_seq.vision_encoder_loaded(), Some(false));

    let text_req = make_req(vec![Content::text("t1 t2 t3 t4")]);
    let res_text = q35_res.generate(&text_req, &mut |_| {}).unwrap();
    let seq_text = q35_seq.generate(&text_req, &mut |_| {}).unwrap();
    assert_eq!(seq_text.text, res_text.text);
    assert_eq!(q35_seq.vision_encoder_loaded(), Some(false));

    let img_req = make_req(vec![Content::Image(tiny_img(16)), Content::text("t5 t6")]);
    let res_img = q35_res.generate(&img_req, &mut |_| {}).unwrap();
    let seq_img = q35_seq.generate(&img_req, &mut |_| {}).unwrap();
    assert_eq!(seq_img.text, res_img.text);
    assert_eq!(q35_seq.vision_encoder_loaded(), Some(false));

    // 2. Qwen3-VL
    let q3vl = write_qwen3vl_snapshot();
    let mut vl_res = LlamaProvider::load(&spec_for(q3vl.path(), OffloadPolicy::Resident)).unwrap();
    let mut vl_seq =
        LlamaProvider::load(&spec_for(q3vl.path(), OffloadPolicy::Sequential)).unwrap();
    vl_res.vision.as_mut().unwrap().processor.min_pixels = 64;
    vl_seq.vision.as_mut().unwrap().processor.min_pixels = 64;
    assert_eq!(vl_seq.vision_encoder_loaded(), Some(false));
    assert_eq!(
        vl_seq.generate(&text_req, &mut |_| {}).unwrap().text,
        vl_res.generate(&text_req, &mut |_| {}).unwrap().text
    );
    assert_eq!(vl_seq.vision_encoder_loaded(), Some(false));
    assert_eq!(
        vl_seq.generate(&img_req, &mut |_| {}).unwrap().text,
        vl_res.generate(&img_req, &mut |_| {}).unwrap().text
    );
    assert_eq!(vl_seq.vision_encoder_loaded(), Some(false));

    // 3. Qwen4 VLM
    let q4 = copy_qwen4_tiny_snapshot();
    let mut q4_res = LlamaProvider::load(&spec_for(q4.path(), OffloadPolicy::Resident)).unwrap();
    let mut q4_seq = LlamaProvider::load(&spec_for(q4.path(), OffloadPolicy::Sequential)).unwrap();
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

    // 4. JoyCaption
    let jc = write_tiny_joycaption_snapshot(None);
    let jc_res = crate::joycaption::JoyCaptionModel::from_dir_with_policy(
        jc.path(),
        OffloadPolicy::Resident,
    )
    .unwrap();
    let jc_seq = crate::joycaption::JoyCaptionModel::from_dir_with_policy(
        jc.path(),
        OffloadPolicy::Sequential,
    )
    .unwrap();
    assert!(!jc_seq.vision_encoder_loaded());
    let img = tiny_img(8);
    let res_feat = jc_res
        .image_features(&img.pixels, img.width as usize, img.height as usize)
        .unwrap();
    let seq_feat = jc_seq
        .image_features(&img.pixels, img.width as usize, img.height as usize)
        .unwrap();
    assert!(
        !jc_seq.vision_encoder_loaded(),
        "JoyCaption must drop SigLIP tower after image_features in Sequential"
    );
    let diff = max_abs_diff_mlx(&res_feat, &seq_feat);
    assert!(diff < 1e-3, "JoyCaption Sequential vs Resident diff {diff}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::opt2_staged_vlm_tests::mlx_ac1_sequential_text_only_loads_zero_vision_and_image_drops_after_prefill");
}

/// SW-7429 AC2 (MLX): proves `SmallPieces` chunked prefill and tiled vision attention produce
/// matching logits and visual features against dense prefill across Qwen4, Qwen3.5/3.8, Qwen3-VL,
/// SigLIP/JoyCaption, StarVector-1B (`GptBigCode`), and StarVector-8B (`StarCoder2`).
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mlx_ac2_small_pieces_matches_dense_prefill_and_vision_attention() {
    // 1. Qwen3.5/3.8: text prefill, multimodal M-RoPE + DeepStack prefill, and vision attention
    {
        let dir = write_qwen35_vlm_snapshot(None);
        let cfg_val = tiny_qwen35_vlm_config();
        let qcfg = Qwen35Config::from_json(&cfg_val).unwrap();
        let vcfg = Qwen35VisionConfig::from_json(&cfg_val).unwrap();
        let w = Weights::from_dir(dir.path()).unwrap();
        let model = Qwen35Model::from_weights(&w, "model.language_model", qcfg).unwrap();
        let vision = Qwen35VisionModel::from_weights(&w, "model.visual", vcfg).unwrap();

        let ids_vec = vec![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let ids = Array::from_slice(&ids_vec, &[1, ids_vec.len() as i32]);
        let mut c1 = model.new_cache();
        let dense = model.decode_logits(&ids, &mut c1, 0).unwrap();
        let chunked = {
            let _g = SmallPieces::begin_with_limits(Some(3), Some(32));
            let mut c2 = model.new_cache();
            model.decode_logits(&ids, &mut c2, 0).unwrap()
        };
        let diff = max_abs_diff_mlx(&dense, &chunked);
        assert!(diff < 2e-2, "MLX Qwen3.5 text chunked prefill diff {diff}");

        let mut rng = SplitMix64::new(0x7429_aaaa);
        let pixels = fill_array(&mut rng, &[16, 3 * 2 * 4 * 4], false);
        let grid = [[1i32, 4, 4]];
        let v_dense = vision.forward_with_deepstack(&pixels, &grid).unwrap();
        let v_tiled = vision.forward_within(&pixels, &grid, Some(32)).unwrap();
        let v_diff = max_abs_diff_mlx(&v_dense.pooler_output, &v_tiled.pooler_output);
        assert!(
            v_diff < 1e-3,
            "MLX Qwen3.5 vision tiled attention diff {v_diff}"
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
        let mm_arr = Array::from_slice(&mm_ids, &[1, mm_ids.len() as i32]);
        let embeds = model.embed_input_ids(&mm_arr).unwrap();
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
        let mut cm1 = model.new_cache();
        let mm_dense = model
            .prefill_with_deepstack(
                &mm_ids,
                &spliced,
                pos,
                &mut cm1,
                &mask,
                &v_dense.deepstack_features,
            )
            .unwrap();
        let mm_chunked = {
            let _g = SmallPieces::begin_with_limits(Some(3), Some(32));
            let mut cm2 = model.new_cache();
            model
                .prefill_with_deepstack(
                    &mm_ids,
                    &spliced,
                    pos,
                    &mut cm2,
                    &mask,
                    &v_dense.deepstack_features,
                )
                .unwrap()
        };
        let mm_diff = max_abs_diff_mlx(&mm_dense, &mm_chunked);
        assert!(
            mm_diff < 2e-2,
            "MLX Qwen3.5 M-RoPE+DeepStack diff {mm_diff}"
        );
    }

    // 2. Qwen4: chunked prefill under `SmallPieces` vs dense
    {
        let dir = copy_qwen4_tiny_snapshot();
        let cfg_val = read_config_value(dir.path()).unwrap();
        let qcfg = Qwen35Config::from_json(&cfg_val).unwrap();
        let w = Weights::from_configured_dir(dir.path(), &cfg_val).unwrap();
        let model = Qwen35Model::from_weights(&w, "model.language_model", qcfg).unwrap();
        let ids_vec = vec![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let ids = Array::from_slice(&ids_vec, &[1, ids_vec.len() as i32]);
        let mut c1 = model.new_cache();
        let dense = model.decode_logits(&ids, &mut c1, 0).unwrap();
        let chunked = {
            let _g = SmallPieces::begin_with_chunk(3);
            let mut c2 = model.new_cache();
            model.decode_logits(&ids, &mut c2, 0).unwrap()
        };
        let diff = max_abs_diff_mlx(&dense, &chunked);
        assert!(diff < 2e-2, "MLX Qwen4 chunked prefill diff {diff}");
    }

    // 3. Qwen3-VL (`CausalLm`: plain prefill + M-RoPE + DeepStack prefill)
    {
        let dir = write_qwen3vl_snapshot();
        let cfg_val = tiny_qwen3vl_config();
        let lcfg = ModelConfig::from_json(&cfg_val).unwrap();
        let vcfg = Qwen35VisionConfig::from_json(&cfg_val).unwrap();
        let w = Weights::from_dir(dir.path()).unwrap();
        let model = CausalLm::from_weights(&w, "", lcfg).unwrap();
        let vision = Qwen35VisionModel::from_weights(&w, "model.visual", vcfg).unwrap();

        let mut rng = SplitMix64::new(0x7429_bbbb);
        let pixels = fill_array(&mut rng, &[16, 3 * 2 * 4 * 4], false);
        let v_out = vision
            .forward_with_deepstack(&pixels, &[[1, 4, 4]])
            .unwrap();

        let ids_vec = vec![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let ids_arr = Array::from_slice(&ids_vec, &[1, ids_vec.len() as i32]);
        let embeds = model.embed_input_ids(&ids_arr).unwrap();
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
        let diff = max_abs_diff_mlx(&dense, &chunked);
        assert!(
            diff < 2e-2,
            "MLX Qwen3-VL CausalLm chunked prefill diff {diff}"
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
        let mm_arr = Array::from_slice(&mm_ids, &[1, mm_ids.len() as i32]);
        let mm_embeds = model
            .splice_image_features(
                &model.embed_input_ids(&mm_arr).unwrap(),
                &mm_ids,
                &v_out.pooler_output,
                TINY_IMAGE_TOKEN_ID,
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
        let mm_diff = max_abs_diff_mlx(&mm_dense, &mm_chunked);
        assert!(
            mm_diff < 2e-2,
            "MLX Qwen3-VL M-RoPE+DeepStack diff {mm_diff}"
        );
    }

    // 4. SigLIP / JoyCaption tiled vision attention
    {
        let dir = write_tiny_joycaption_snapshot(None);
        let w = Weights::from_dir(dir.path()).unwrap();
        let vcfg = SiglipVisionConfig {
            image_size: 8,
            patch_size: 4,
            num_channels: 3,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            layer_norm_eps: 1e-6,
        };
        let tower = SiglipVisionTower::from_weights(&w, "vision_tower.vision_model", vcfg).unwrap();
        let mut rng = SplitMix64::new(0x7429_cccc);
        let pixels = fill_array(&mut rng, &[1, 8, 8, 3], false);
        let dense = tower.forward(&pixels).unwrap();
        let tiled = {
            let _g = SmallPieces::begin_with_limits(None, Some(8));
            tower.forward(&pixels).unwrap()
        };
        let diff = max_abs_diff_mlx(&dense.last_hidden_state, &tiled.last_hidden_state);
        assert!(diff < 1e-3, "MLX SigLIP tiled attention diff {diff}");
    }

    // 5. StarVector-1B decoder (`GptBigCode::logits_from_embeds`)
    {
        let cfg = GptBigCodeConfig {
            vocab_size: 32,
            hidden_size: 16,
            layers: 2,
            heads: 2,
            positions: 64,
        };
        let hd = cfg.hidden_size / cfg.heads;
        let qkv_out = cfg.hidden_size + 2 * hd;
        let mut rng = SplitMix64::new(0x7429_dddd);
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
            let h = |s: &str| p(&format!("h.{i}.{s}"));
            map.insert(
                h("ln_1.weight"),
                fill_array(&mut rng, &[cfg.hidden_size], true),
            );
            map.insert(
                h("ln_1.bias"),
                fill_array(&mut rng, &[cfg.hidden_size], false),
            );
            map.insert(
                h("attn.c_attn.weight"),
                fill_array(&mut rng, &[qkv_out, cfg.hidden_size], false),
            );
            map.insert(
                h("attn.c_attn.bias"),
                fill_array(&mut rng, &[qkv_out], false),
            );
            map.insert(
                h("attn.c_proj.weight"),
                fill_array(&mut rng, &[cfg.hidden_size, cfg.hidden_size], false),
            );
            map.insert(
                h("attn.c_proj.bias"),
                fill_array(&mut rng, &[cfg.hidden_size], false),
            );
            map.insert(
                h("ln_2.weight"),
                fill_array(&mut rng, &[cfg.hidden_size], true),
            );
            map.insert(
                h("ln_2.bias"),
                fill_array(&mut rng, &[cfg.hidden_size], false),
            );
            map.insert(
                h("mlp.c_fc.weight"),
                fill_array(&mut rng, &[32, cfg.hidden_size], false),
            );
            map.insert(h("mlp.c_fc.bias"), fill_array(&mut rng, &[32], false));
            map.insert(
                h("mlp.c_proj.weight"),
                fill_array(&mut rng, &[cfg.hidden_size, 32], false),
            );
            map.insert(
                h("mlp.c_proj.bias"),
                fill_array(&mut rng, &[cfg.hidden_size], false),
            );
        }
        let w = Weights::from_map(map);
        let decoder =
            GptBigCode::from_weights(&w, "model.svg_transformer.transformer", cfg).unwrap();
        let embeds = fill_array(&mut rng, &[1, 10, cfg.hidden_size], false);
        let mut c1 = decoder.cache();
        let dense = decoder.logits_from_embeds(&embeds, &mut c1).unwrap();
        let chunked = {
            let _g = SmallPieces::begin_with_chunk(3);
            let mut c2 = decoder.cache();
            decoder.logits_from_embeds(&embeds, &mut c2).unwrap()
        };
        let diff = max_abs_diff_mlx(&dense, &chunked);
        assert!(
            diff < 1e-3,
            "MLX StarVector-1B GptBigCode chunked prefill diff {diff}"
        );
    }

    // 6. StarVector-8B decoder (`StarCoder2::logits_from_embeds`)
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
        let w = Weights::from_map(map);
        let decoder =
            StarCoder2::from_weights(&w, "model.svg_transformer.transformer", cfg).unwrap();
        let embeds = fill_array(&mut rng, &[1, 10, cfg.hidden_size], false);
        let mut c1 = decoder.cache();
        let dense = decoder.logits_from_embeds(&embeds, &mut c1, 0).unwrap();
        let chunked = {
            let _g = SmallPieces::begin_with_chunk(3);
            let mut c2 = decoder.cache();
            decoder.logits_from_embeds(&embeds, &mut c2, 0).unwrap()
        };
        let diff = max_abs_diff_mlx(&dense, &chunked);
        assert!(
            diff < 1e-3,
            "MLX StarVector-8B StarCoder2 chunked prefill diff {diff}"
        );
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::opt2_staged_vlm_tests::mlx_ac2_small_pieces_matches_dense_prefill_and_vision_attention");
}
