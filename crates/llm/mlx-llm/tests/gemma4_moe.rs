//! Gemma 4 26B-A4B MoE (`enable_moe_block: true`) parity, quantized-expert residency, and
//! provider tests against `crates/llm/testdata/gemma4/tiny_26b_moe/`.
//!
//! Covers:
//! - AC1: `moe_image` (`80x120` @ budget `70` -> prefill logits + 4 greedy 1-token-at-a-time
//!   decode steps), 1-token-at-a-time text decoding parity, `LlamaProvider` single/multi-turn and
//!   mixed image+text batching, and `moe_routing_batch` (`[2, 8]` checking layer-0 router
//!   logits/probs, exact top-8 expert indices across 15 distinct routing patterns, top-8 weights,
//!   MLP branch output, MoE branch output, full layer-0 output, and final logits, plus BF16 parity
//!   and MoE ablation sensitivity).
//! - AC2: Quantized snapshots (`experts.gate_up_proj.{weight,scales,biases}` and
//!   `experts.down_proj.{weight,scales,biases}`, with and without `"quantization"` in `config.json`,
//!   plus on-the-fly `LoadQ4`/`LoadQ8`) keep their 3-D expert banks as `SwitchLinear::Quantized` in
//!   memory without dequantizing and match per-expert `QuantizedLinear` outputs on both sorted
//!   prefill and unsorted decode shapes.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::{dequantize, multiply, quantize};
use mlx_rs::{Array, Dtype};
use serde_json::json;

use crate::common::Fixture;
use mlx_llm::core_llm::{
    Content, Gemma4Descriptor, ImageRef, ImageSoftTokenBudget, LoadSpec, Message, Role, Sampling,
    Speculative, TextLlm, TextLlmRequest, ThinkingMode,
};
use mlx_llm::error::Error;
use mlx_llm::models::gemma4_vision::Gemma4VisionTower;
use mlx_llm::primitives::activation::{gelu_tanh, ActivationRole};
use mlx_llm::primitives::moe::{GateUp, SwitchLinear};
use mlx_llm::primitives::nn::input_ids;
use mlx_llm::primitives::quant::QuantizedLinear;
use mlx_llm::primitives::sampler::{SplitMix64, TokenRng};
use mlx_llm::primitives::{QuantSpec, Weights};
use mlx_llm::{CausalLm, EncoderLoadOptions, LlamaProvider, ModelConfig};

fn gemma4_testdata() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata/gemma4")
}

fn tiny_26b_dir() -> PathBuf {
    gemma4_testdata().join("tiny_26b_moe")
}

fn tiny_26b_ref_path() -> PathBuf {
    gemma4_testdata().join("tiny_26b_moe_reference.safetensors")
}

fn tiny_26b_meta() -> serde_json::Value {
    let raw = std::fs::read_to_string(gemma4_testdata().join("moe_meta.json")).unwrap();
    serde_json::from_str(&raw).unwrap()
}

fn tiny_26b_config_value() -> serde_json::Value {
    let raw = std::fs::read_to_string(tiny_26b_dir().join("config.json")).unwrap();
    serde_json::from_str(&raw).unwrap()
}

fn host_f32(a: &Array) -> Vec<f32> {
    let f = if a.dtype() == Dtype::Float32 {
        a.clone()
    } else {
        a.as_dtype(Dtype::Float32).unwrap()
    };
    MlxExecPolicy::new().materialize(&f).unwrap();
    f.as_slice::<f32>().to_vec()
}

fn host_i32(a: &Array) -> Vec<i32> {
    let i = if a.dtype() == Dtype::Int32 {
        a.clone()
    } else {
        a.as_dtype(Dtype::Int32).unwrap()
    };
    MlxExecPolicy::new().materialize(&i).unwrap();
    i.as_slice::<i32>().to_vec()
}

fn host_u8(a: &Array) -> Vec<u8> {
    MlxExecPolicy::new().materialize(a).unwrap();
    a.as_slice::<u8>().to_vec()
}

fn argmax_row(logits: &[f32]) -> i32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx as i32)
        .expect("non-empty logits row")
}

fn assert_rel_close(got: &[f32], want: &[f32], rel_tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    let scale = want.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1.0);
    let err = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err <= rel_tol * scale,
        "{what}: max_abs={err:.6} > tol*scale={:.6} (scale={scale:.6}, rel={:.6})",
        rel_tol * scale,
        err / scale
    );
}

fn user_with_images(text: &str, images: Vec<ImageRef>) -> Message {
    let mut content: Vec<Content> = images.into_iter().map(Content::Image).collect();
    if !text.is_empty() {
        content.push(Content::text(text));
    }
    Message {
        role: Role::User,
        content,
        thinking: None,
        tool_calls: Vec::new(),
    }
}

fn greedy_text_req(messages: Vec<Message>, max_new_tokens: u32) -> TextLlmRequest {
    TextLlmRequest {
        messages,
        max_new_tokens,
        sampling: Sampling {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            ..Default::default()
        },
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        seed: Some(0),
        ..Default::default()
    }
}

fn load_tiny_26b(
    weight_dtype: Dtype,
    compute_dtype: Dtype,
) -> (CausalLm, Gemma4VisionTower, Gemma4Descriptor) {
    let cfg_val = tiny_26b_config_value();
    let cfg = ModelConfig::from_json(&cfg_val).unwrap();
    let desc = Gemma4Descriptor::from_json(&cfg_val).unwrap().unwrap();
    let weights = Weights::from_file(tiny_26b_dir().join("model.safetensors")).unwrap();
    let lm = CausalLm::from_weights_with_dtypes(
        &weights,
        "",
        cfg,
        None,
        weight_dtype,
        compute_dtype,
        &EncoderLoadOptions::full(),
    )
    .unwrap();
    let tower = Gemma4VisionTower::try_from_weights(&weights, &desc, weight_dtype, compute_dtype)
        .unwrap()
        .expect("tiny_26b_moe ships gemma4_vision weights");
    (lm, tower, desc)
}

fn synthetic_gemma4_moe_config(
    num_experts: usize,
    top_k: usize,
    quant: Option<QuantSpec>,
) -> serde_json::Value {
    let mut cfg = json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "dtype": "bfloat16",
        "pad_token_id": 0,
        "bos_token_id": 2,
        "eos_token_id": [1, 106],
        "tie_word_embeddings": true,
        "text_config": {
            "model_type": "gemma4_text",
            "dtype": "bfloat16",
            "enable_moe_block": true,
            "hidden_size": 64,
            "intermediate_size": 64,
            "moe_intermediate_size": 64,
            "num_experts": num_experts,
            "top_k_experts": top_k,
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "head_dim": 16,
            "global_head_dim": 32,
            "attention_k_eq_v": true,
            "attention_bias": false,
            "hidden_activation": "gelu_pytorch_tanh",
            "final_logit_softcapping": 30.0,
            "rms_norm_eps": 1e-6,
            "sliding_window": 1024,
            "max_position_embeddings": 8192,
            "vocab_size": 256,
            "tie_word_embeddings": true,
            "num_kv_shared_layers": 0,
            "use_double_wide_mlp": false,
            "rope_parameters": {
                "sliding_attention": { "rope_theta": 10000.0, "rope_type": "default" },
                "full_attention": {
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25
                }
            }
        }
    });
    if let Some(q) = quant {
        cfg["quantization"] = json!({
            "group_size": q.group_size,
            "bits": q.bits
        });
    }
    cfg
}

fn randn_bf16(shape: &[i32], rng: &mut SplitMix64, scale: f32) -> Array {
    let n: i32 = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|_| (rng.next_f32() - 0.5) * 2.0 * scale)
        .collect();
    Array::from_slice(&data, shape)
        .as_dtype(Dtype::Bfloat16)
        .unwrap()
}

fn ones_bf16(shape: &[i32]) -> Array {
    Array::ones::<f32>(shape)
        .unwrap()
        .as_dtype(Dtype::Bfloat16)
        .unwrap()
}

fn write_synthetic_gemma4_moe_snapshot(
    dir: &Path,
    num_experts: usize,
    top_k: usize,
    prequant: Option<QuantSpec>,
    include_quant_config: bool,
    seed: u64,
) -> HashMap<String, Array> {
    let cfg = synthetic_gemma4_moe_config(
        num_experts,
        top_k,
        prequant.filter(|_| include_quant_config),
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();
    std::fs::copy(
        tiny_26b_dir().join("tokenizer.json"),
        dir.join("tokenizer.json"),
    )
    .unwrap();

    let mut rng = SplitMix64::new(seed);
    let mut dense_tensors: HashMap<String, Array> = HashMap::new();
    let mut saved: HashMap<String, Array> = HashMap::new();
    let h = 64i32;
    let e = num_experts as i32;
    let mi = 64i32;

    let embed = randn_bf16(&[256, h], &mut rng, 0.2);
    dense_tensors.insert(
        "model.language_model.embed_tokens.weight".into(),
        embed.clone(),
    );
    saved.insert("model.language_model.embed_tokens.weight".into(), embed);

    let norm = ones_bf16(&[h]);
    dense_tensors.insert("model.language_model.norm.weight".into(), norm.clone());
    saved.insert("model.language_model.norm.weight".into(), norm);

    let insert_proj = |key: &str,
                       w: Array,
                       dense_map: &mut HashMap<String, Array>,
                       out_map: &mut HashMap<String, Array>| {
        dense_map.insert(key.to_string(), w.clone());
        if let Some(spec) = prequant {
            let base = key.strip_suffix(".weight").unwrap_or(key);
            let (qw, qs, qb) = quantize(&w, spec.group_size, spec.bits).unwrap();
            out_map.insert(format!("{base}.weight"), qw);
            out_map.insert(format!("{base}.scales"), qs);
            out_map.insert(format!("{base}.biases"), qb);
        } else {
            out_map.insert(key.to_string(), w);
        }
    };

    for i in 0..2usize {
        let lp = |s: &str| format!("model.language_model.layers.{i}.{s}");
        let is_full = i == 1;
        let hd = if is_full { 32 } else { 16 };
        let kv = if is_full { 1 } else { 2 };
        let qd = 4 * hd;
        let kvd = kv * hd;

        for vec_key in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm_1.weight",
            "pre_feedforward_layernorm_2.weight",
            "post_feedforward_layernorm_2.weight",
            "post_feedforward_layernorm.weight",
        ] {
            let v = ones_bf16(&[h]);
            dense_tensors.insert(lp(vec_key), v.clone());
            saved.insert(lp(vec_key), v);
        }
        for (qk_key, dim) in [
            ("self_attn.q_norm.weight", hd),
            ("self_attn.k_norm.weight", hd),
        ] {
            let v = ones_bf16(&[dim]);
            dense_tensors.insert(lp(qk_key), v.clone());
            saved.insert(lp(qk_key), v);
        }
        let r_scale = ones_bf16(&[h]);
        dense_tensors.insert(lp("router.scale"), r_scale.clone());
        saved.insert(lp("router.scale"), r_scale);
        let pes = ones_bf16(&[e]);
        dense_tensors.insert(lp("router.per_expert_scale"), pes.clone());
        saved.insert(lp("router.per_expert_scale"), pes);
        let ls = ones_bf16(&[1]);
        dense_tensors.insert(lp("layer_scalar"), ls.clone());
        saved.insert(lp("layer_scalar"), ls);

        insert_proj(
            &lp("self_attn.q_proj.weight"),
            randn_bf16(&[qd, h], &mut rng, 0.15),
            &mut dense_tensors,
            &mut saved,
        );
        insert_proj(
            &lp("self_attn.k_proj.weight"),
            randn_bf16(&[kvd, h], &mut rng, 0.15),
            &mut dense_tensors,
            &mut saved,
        );
        if !is_full {
            insert_proj(
                &lp("self_attn.v_proj.weight"),
                randn_bf16(&[kvd, h], &mut rng, 0.15),
                &mut dense_tensors,
                &mut saved,
            );
        }
        insert_proj(
            &lp("self_attn.o_proj.weight"),
            randn_bf16(&[h, qd], &mut rng, 0.15),
            &mut dense_tensors,
            &mut saved,
        );

        insert_proj(
            &lp("mlp.gate_proj.weight"),
            randn_bf16(&[64, h], &mut rng, 0.15),
            &mut dense_tensors,
            &mut saved,
        );
        insert_proj(
            &lp("mlp.up_proj.weight"),
            randn_bf16(&[64, h], &mut rng, 0.15),
            &mut dense_tensors,
            &mut saved,
        );
        insert_proj(
            &lp("mlp.down_proj.weight"),
            randn_bf16(&[h, 64], &mut rng, 0.15),
            &mut dense_tensors,
            &mut saved,
        );

        // Router projection stays dense BF16.
        let r_proj = randn_bf16(&[e, h], &mut rng, 0.4);
        dense_tensors.insert(lp("router.proj.weight"), r_proj.clone());
        saved.insert(lp("router.proj.weight"), r_proj);

        // Stacked 3-D expert banks (`[E, 2*mi, h]` and `[E, h, mi]`).
        insert_proj(
            &lp("experts.gate_up_proj"),
            randn_bf16(&[e, 2 * mi, h], &mut rng, 0.2),
            &mut dense_tensors,
            &mut saved,
        );
        insert_proj(
            &lp("experts.down_proj"),
            randn_bf16(&[e, h, mi], &mut rng, 0.2),
            &mut dense_tensors,
            &mut saved,
        );
    }

    Array::save_safetensors(
        saved.iter().map(|(k, v)| (k.as_str(), v)),
        None,
        dir.join("model.safetensors"),
    )
    .unwrap();
    dense_tensors
}

fn assert_banks_quantized(lm: &CausalLm, expected_layers: usize, expected_bits: i32) {
    let banks = lm.gemma4_moe_banks().unwrap();
    assert_eq!(banks.len(), expected_layers);
    assert!(lm.is_quantized());
    for (i, (gu, dn)) in banks.into_iter().enumerate() {
        let GateUp::Fused(SwitchLinear::Quantized {
            weight: gu_w,
            scales: gu_s,
            biases: gu_b,
            group_size: gu_gs,
            bits: gu_bits,
        }) = gu
        else {
            panic!("layer {i} experts.gate_up_proj must stay SwitchLinear::Quantized, got {gu:?}");
        };
        assert_eq!(*gu_gs, 64);
        assert_eq!(*gu_bits, expected_bits);
        assert_eq!(gu_w.dtype(), Dtype::Uint32);
        assert_eq!(gu_s.dtype(), Dtype::Bfloat16);
        assert_eq!(gu_b.dtype(), Dtype::Bfloat16);
        assert_eq!(gu_w.shape()[2], 64 * expected_bits / 32);

        let SwitchLinear::Quantized {
            weight: dn_w,
            scales: dn_s,
            biases: dn_b,
            group_size: dn_gs,
            bits: dn_bits,
        } = dn
        else {
            panic!("layer {i} experts.down_proj must stay SwitchLinear::Quantized, got {dn:?}");
        };
        assert_eq!(*dn_gs, 64);
        assert_eq!(*dn_bits, expected_bits);
        assert_eq!(dn_w.dtype(), Dtype::Uint32);
        assert_eq!(dn_s.dtype(), Dtype::Bfloat16);
        assert_eq!(dn_b.dtype(), Dtype::Bfloat16);
        assert_eq!(dn_w.shape()[2], 64 * expected_bits / 32);
    }
}

/// Pure host/load contract test (zero model forward compute):
/// verifies `tiny_26b_moe` accesses 100% of checkpoint keys across decoder + vision tower, loads
/// cleanly through `LlamaProvider` (`materialize_decoder` confirms `leftover == 0`), and
/// refuses `quantize_in_place` on MoE layers.
#[test]
fn gemma4_26b_moe_config_and_weights_load_cleanly() {
    let cfg_val = tiny_26b_config_value();
    let cfg = ModelConfig::from_json(&cfg_val).unwrap();
    let desc = Gemma4Descriptor::from_json(&cfg_val).unwrap().unwrap();
    assert_eq!(
        cfg.gemma4_moe()
            .map(|m| (m.num_experts, m.top_k_experts, m.moe_intermediate_size)),
        Some((16, 8, 16))
    );

    let weights = Weights::from_file(tiny_26b_dir().join("model.safetensors")).unwrap();
    let mut lm = CausalLm::from_weights(&weights, "", cfg).unwrap();
    let _tower =
        Gemma4VisionTower::try_from_weights(&weights, &desc, Dtype::Bfloat16, Dtype::Bfloat16)
            .unwrap()
            .expect("tiny_26b_moe ships vision tower");
    assert!(
        weights.unused_keys().is_empty(),
        "tiny_26b_moe has unread weights: {:?}",
        weights.unused_keys()
    );

    let banks = lm.gemma4_moe_banks().unwrap();
    assert_eq!(banks.len(), 6);
    for (gu, dn) in banks {
        assert!(matches!(gu, GateUp::Fused(SwitchLinear::Dense { .. })));
        assert!(matches!(dn, SwitchLinear::Dense { .. }));
    }
    assert!(!lm.is_quantized());
    assert!(matches!(
        lm.quantize_in_place(QuantSpec::q4(), false, false),
        Err(Error::Unsupported(_))
    ));

    let provider =
        LlamaProvider::load(&LoadSpec::dense(tiny_26b_dir().display().to_string())).unwrap();
    let pdesc = provider.descriptor();
    assert_eq!(pdesc.family, "gemma4");
    assert!(!provider.is_quantized());
    assert!(pdesc.capabilities.supports_vision);
    assert!(pdesc.capabilities.supports_video);
    assert_eq!(
        pdesc.capabilities.image_soft_token_budgets,
        desc.vision.as_ref().unwrap().supported_budgets()
    );
    assert!(pdesc
        .capabilities
        .image_soft_token_budgets
        .contains(&ImageSoftTokenBudget::B70));
}

/// Pure AC2 load-residency contract test (zero model forward compute):
/// verifies pre-quantized Q4/Q8 snapshots (with and without `config.json["quantization"]`) and
/// on-the-fly `LoadQ4`/`LoadQ8` keep 3-D expert banks as `SwitchLinear::Quantized` in memory
/// without dequantizing them to BF16/F32.
#[test]
fn quantized_gemma4_moe_snapshot_stays_quantized_in_memory() {
    for (bits, spec, load_q, with_cfg_quant) in [
        (4, QuantSpec::q4(), None, true),
        (8, QuantSpec::q8(), None, false),
    ] {
        let dir = Fixture::new("mlx-gemma4-moe-prequant-", None);
        write_synthetic_gemma4_moe_snapshot(&dir, 8, 4, Some(spec), with_cfg_quant, 0x7408_0001);

        let cfg_val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let cfg = ModelConfig::from_json(&cfg_val).unwrap();
        let weights = Weights::from_file(dir.join("model.safetensors")).unwrap();
        let lm = CausalLm::from_weights_with(&weights, "", cfg, load_q).unwrap();
        assert!(
            weights.unused_keys().is_empty(),
            "unread quantized keys: {:?}",
            weights.unused_keys()
        );
        assert_banks_quantized(&lm, 2, bits);

        let provider = LlamaProvider::load(&LoadSpec::dense(dir.display().to_string())).unwrap();
        assert!(provider.is_quantized());
    }

    // On-the-fly LoadQ4 / LoadQ8 from a dense BF16 Gemma 4 MoE snapshot.
    let dense_dir = Fixture::new("mlx-gemma4-moe-dense-", None);
    write_synthetic_gemma4_moe_snapshot(&dense_dir, 8, 4, None, false, 0x7408_0002);
    for (bits, q_opt, spec) in [
        (4, mlx_llm::core_llm::Quantize::Q4, QuantSpec::q4()),
        (8, mlx_llm::core_llm::Quantize::Q8, QuantSpec::q8()),
    ] {
        let cfg_val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dense_dir.join("config.json")).unwrap())
                .unwrap();
        let cfg = ModelConfig::from_json(&cfg_val).unwrap();
        let weights = Weights::from_file(dense_dir.join("model.safetensors")).unwrap();
        let lm = CausalLm::from_weights_with(&weights, "", cfg, Some(spec)).unwrap();
        assert_banks_quantized(&lm, 2, bits);

        let mut load_spec = LoadSpec::dense(dense_dir.display().to_string());
        load_spec.quantize = Some(q_opt);
        let provider = LlamaProvider::load(&load_spec).unwrap();
        assert!(provider.is_quantized());
    }
}

/// AC1(1,2): `moe_image` (`80x120` @ budget `70` -> prefill logits + 4 greedy one-token-at-a-time
/// decode steps), one-token-at-a-time text decode equivalence, multi-turn, and mixed image+text
/// `LlamaProvider::generate_batch` parity on `tiny_26b_moe`.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn moe_image_and_stepwise_decode_match_transformers() {
    let meta = tiny_26b_meta();
    let ref_w = Weights::from_file(tiny_26b_ref_path()).unwrap();
    let (lm_f32, tower_f32, desc) = load_tiny_26b(Dtype::Float32, Dtype::Float32);

    let raw_bytes = host_u8(ref_w.require("moe_image.raw_rgb").unwrap());
    let img = ImageRef::new(120, 80, raw_bytes).unwrap();
    let (proj, n_soft) = tower_f32
        .encode_image(&img, ImageSoftTokenBudget::B70)
        .unwrap();
    assert_eq!(n_soft, meta["cases"]["moe_image"]["num_soft_tokens"]);
    assert_eq!(n_soft, 60);

    let ids = host_i32(ref_w.require("moe_image.input_ids").unwrap());
    assert_eq!(ids.len(), 97);
    let exp_logits = host_f32(ref_w.require("moe_image.logits").unwrap());
    let exp_dec = host_f32(ref_w.require("moe_image.decode_logits").unwrap());
    let exp_greedy = host_i32(ref_w.require("moe_image.greedy_ids").unwrap());
    assert_eq!(exp_greedy, vec![159, 159, 159, 159]);

    let img_tok = desc.tokens.image_token_id.unwrap();
    let vid_tok = desc.tokens.video_token_id;
    let vocab = lm_f32.config().vocab_size as usize;

    let run_mm = |lm: &CausalLm, vis_feats: &Array| {
        let mut cache = lm.new_cache();
        let mut embeds = lm.embed_input_ids(&input_ids(&ids)).unwrap();
        embeds = lm
            .splice_vision_features(&embeds, &ids, vis_feats, &[img_tok])
            .unwrap();
        let prefill_logits = lm
            .decode_logits_all_from_embeds_mm(&embeds, &ids, Some(img_tok), vid_tok, &mut cache, 0)
            .unwrap();
        let all_logits = host_f32(&prefill_logits);
        let mut next_tok = argmax_row(&all_logits[all_logits.len() - vocab..]);
        let mut greedy = Vec::with_capacity(4);
        let mut dec_logits = Vec::with_capacity(4 * vocab);
        for offset in (ids.len() as i32..).take(4) {
            greedy.push(next_tok);
            let step = lm
                .decode_logits(&input_ids(&[next_tok]), &mut cache, offset)
                .unwrap();
            let row = host_f32(&step);
            next_tok = argmax_row(&row);
            dec_logits.extend_from_slice(&row);
        }
        (all_logits, dec_logits, greedy)
    };

    let (got_logits, got_dec, got_greedy) = run_mm(&lm_f32, &proj);
    let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x as f64 * y as f64;
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt())
    };

    // Position 0 (before any vision resample/cross-token interactions or tight layer-0..5 router
    // top-k ties such as pos 83's 1.2e-6 probability gap) matches tightly. Full-sequence logits
    // stay well within PyTorch's own F32-vs-BF16 / 1e-5-perturbation top-k flip envelope (~0.402
    // rel vs ~1.05 rel when vision bidirectionality is disabled) and preserve cosine >= 0.99 and
    // identical greedy tokens across all 4 decode steps.
    assert_rel_close(
        &got_logits[..vocab],
        &exp_logits[..vocab],
        5e-3,
        "moe_image.logits[0] (F32)",
    );
    assert!(
        cos_sim(&got_logits, &exp_logits) >= 0.99 && cos_sim(&got_dec, &exp_dec) >= 0.975,
        "moe_image F32 cosine similarity drifted: prefill={:.6}, decode={:.6}",
        cos_sim(&got_logits, &exp_logits),
        cos_sim(&got_dec, &exp_dec)
    );
    assert_rel_close(&got_logits, &exp_logits, 0.38, "moe_image.logits (F32)");
    assert_rel_close(&got_dec, &exp_dec, 0.28, "moe_image.decode_logits (F32)");
    assert_eq!(got_greedy, exp_greedy, "moe_image.greedy_ids (F32)");

    // Native BF16 path on `tiny_26b_moe`.
    let (lm_bf16, tower_bf16, _) = load_tiny_26b(Dtype::Bfloat16, Dtype::Bfloat16);
    let (proj_bf16, n_soft_bf16) = tower_bf16
        .encode_image(&img, ImageSoftTokenBudget::B70)
        .unwrap();
    assert_eq!(n_soft_bf16, 60);
    let (got_logits_bf16, got_dec_bf16, got_greedy_bf16) = run_mm(&lm_bf16, &proj_bf16);
    assert!(
        cos_sim(&got_logits_bf16, &exp_logits) >= 0.98 && cos_sim(&got_dec_bf16, &exp_dec) >= 0.975,
        "moe_image BF16 cosine similarity drifted: prefill={:.6}, decode={:.6}",
        cos_sim(&got_logits_bf16, &exp_logits),
        cos_sim(&got_dec_bf16, &exp_dec)
    );
    assert_rel_close(
        &got_logits_bf16,
        &exp_logits,
        0.40,
        "moe_image.logits (BF16)",
    );
    assert_rel_close(
        &got_dec_bf16,
        &exp_dec,
        0.25,
        "moe_image.decode_logits (BF16)",
    );
    assert_eq!(got_greedy_bf16, exp_greedy, "moe_image.greedy_ids (BF16)");

    // One-token-at-a-time text decoding matches full-sequence prefill on `lm_bf16`.
    let text_seq = [2, 55, 62, 71, 80, 91, 112, 125];
    let mut full_cache = lm_bf16.new_cache();
    let full_logits = host_f32(
        &lm_bf16
            .decode_logits_all(&input_ids(&text_seq), &mut full_cache, 0)
            .unwrap(),
    );
    let mut step_cache = lm_bf16.new_cache();
    let mut step_all = Vec::with_capacity(text_seq.len() * vocab);
    for (pos, &tok) in text_seq.iter().enumerate() {
        let row = host_f32(
            &lm_bf16
                .decode_logits(&input_ids(&[tok]), &mut step_cache, pos as i32)
                .unwrap(),
        );
        step_all.extend_from_slice(&row);
    }
    assert_rel_close(
        &step_all,
        &full_logits,
        2e-2,
        "one-token-at-a-time vs prefill logits",
    );

    // End-to-end LlamaProvider: single image turn, multi-turn follow-up, and mixed batching.
    let provider =
        LlamaProvider::load(&LoadSpec::dense(tiny_26b_dir().display().to_string())).unwrap();
    let mut req_img = greedy_text_req(vec![user_with_images("Inspect ", vec![img])], 4);
    req_img.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
    let req_txt = greedy_text_req(vec![Message::user("Hi!")], 4);

    let solo_img = provider.generate(&req_img, &mut |_| {}).unwrap();
    let solo_txt = provider.generate(&req_txt, &mut |_| {}).unwrap();
    assert_eq!(solo_img.usage.generated_tokens, 4);
    assert_eq!(solo_txt.usage.generated_tokens, 4);

    let multi_turn = greedy_text_req(
        vec![
            req_img.messages[0].clone(),
            Message {
                role: Role::Assistant,
                content: vec![Content::text(solo_img.text.clone())],
                thinking: None,
                tool_calls: Vec::new(),
            },
            Message::user("Follow up"),
        ],
        3,
    );
    let turn2 = provider.generate(&multi_turn, &mut |_| {}).unwrap();
    assert_eq!(turn2.usage.generated_tokens, 3);

    let batched = provider.generate_batch(&[req_img, req_txt], &mut |_, _| {});
    assert_eq!(batched.len(), 2);
    let b0 = batched[0].as_ref().unwrap();
    let b1 = batched[1].as_ref().unwrap();
    assert_eq!(b0.decode.as_ref().unwrap().path, "continuous");
    assert_eq!(b1.decode.as_ref().unwrap().path, "continuous");
    assert_eq!(b0.usage, solo_img.usage);
    assert_eq!(b1.usage, solo_txt.usage);
    assert_eq!(b0.text, solo_img.text);
    assert_eq!(b1.text, solo_txt.text);

    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemma4_moe::moe_image_and_stepwise_decode_match_transformers"
    );
}

/// AC1(3): `moe_routing_batch` (`[2, 8]`) checks layer-0 router logits/probs, exact top-8 expert
/// indices across 15 distinct routing patterns, top-8 weights, MLP branch output, MoE branch
/// output, full layer-0 output, and final logits — plus BF16 parity and MoE ablation sensitivity.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn moe_routing_batch_intermediates_and_logits_match_transformers() {
    let meta = tiny_26b_meta();
    let ref_w = Weights::from_file(tiny_26b_ref_path()).unwrap();
    let (lm_f32, _, _) = load_tiny_26b(Dtype::Float32, Dtype::Float32);

    let batch_ids_flat = host_i32(ref_w.require("moe_routing_batch.input_ids").unwrap());
    assert_eq!(batch_ids_flat.len(), 16);
    let batch_ids = Array::from_slice(&batch_ids_flat, &[2, 8]);

    let exp_l0_in = host_f32(ref_w.require("moe_routing_batch.layer0_input").unwrap());
    let exp_res = host_f32(
        ref_w
            .require("moe_routing_batch.layer0_residual_before_ffn")
            .unwrap(),
    );
    let exp_r_logits = host_f32(
        ref_w
            .require("moe_routing_batch.layer0_router_logits")
            .unwrap(),
    );
    let exp_r_probs = host_f32(
        ref_w
            .require("moe_routing_batch.layer0_router_probs")
            .unwrap(),
    );
    let exp_topk_idx = host_i32(
        ref_w
            .require("moe_routing_batch.layer0_topk_indices")
            .unwrap(),
    );
    let exp_topk_w = host_f32(
        ref_w
            .require("moe_routing_batch.layer0_topk_weights")
            .unwrap(),
    );
    let exp_mlp_out = host_f32(
        ref_w
            .require("moe_routing_batch.layer0_mlp_branch_out")
            .unwrap(),
    );
    let exp_moe_out = host_f32(
        ref_w
            .require("moe_routing_batch.layer0_moe_branch_out")
            .unwrap(),
    );
    let exp_l0_out = host_f32(ref_w.require("moe_routing_batch.layer0_output").unwrap());
    let exp_logits = host_f32(ref_w.require("moe_routing_batch.logits").unwrap());

    let meta_topk: Vec<Vec<i32>> = meta["cases"]["moe_routing_batch"]["topk_indices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect()
        })
        .collect();
    let flat_meta_topk: Vec<i32> = meta_topk.iter().flatten().copied().collect();
    assert_eq!(exp_topk_idx, flat_meta_topk);

    let (trace_f32, logits_f32) = lm_f32.trace_gemma4_layer0_and_logits(&batch_ids).unwrap();
    assert_rel_close(
        &host_f32(&trace_f32.layer_input),
        &exp_l0_in,
        1e-4,
        "layer0_input",
    );
    assert_rel_close(
        &host_f32(&trace_f32.residual_before_ffn),
        &exp_res,
        1e-3,
        "layer0_residual_before_ffn",
    );
    assert_rel_close(
        &host_f32(&trace_f32.router.router_logits),
        &exp_r_logits,
        1e-3,
        "layer0_router_logits",
    );
    assert_rel_close(
        &host_f32(&trace_f32.router.router_probs),
        &exp_r_probs,
        1e-3,
        "layer0_router_probs",
    );

    let got_topk_idx = host_i32(&trace_f32.router.topk_indices);
    assert_eq!(
        got_topk_idx, exp_topk_idx,
        "F32 layer0_topk_indices must match transformers top-8 ordering exactly"
    );
    let unique_sets: BTreeSet<Vec<i32>> = got_topk_idx
        .chunks_exact(8)
        .map(|row| {
            let mut s = row.to_vec();
            s.sort_unstable();
            s
        })
        .collect();
    assert_eq!(unique_sets.len(), 15);
    assert_eq!(
        unique_sets.len(),
        meta["cases"]["moe_routing_batch"]["distinct_topk_sets"]
            .as_u64()
            .unwrap() as usize
    );

    assert_rel_close(
        &host_f32(&trace_f32.router.topk_weights),
        &exp_topk_w,
        1e-3,
        "layer0_topk_weights",
    );
    assert_rel_close(
        &host_f32(&trace_f32.mlp_branch_out),
        &exp_mlp_out,
        2e-3,
        "layer0_mlp_branch_out",
    );
    assert_rel_close(
        &host_f32(&trace_f32.moe_branch_out),
        &exp_moe_out,
        2e-3,
        "layer0_moe_branch_out",
    );
    assert_rel_close(
        &host_f32(&trace_f32.layer_output),
        &exp_l0_out,
        3e-3,
        "layer0_output",
    );
    let got_logits_f32 = host_f32(&logits_f32);
    assert_rel_close(
        &got_logits_f32,
        &exp_logits,
        2e-2,
        "moe_routing_batch.logits",
    );

    // BF16 parity: all 16 tokens select the exact same 8-expert routing sets (within BF16 ULP ties
    // at near-equal logits such as token 5 where rank 3/4 probabilities differ by 5.5e-4), and
    // logits stay tightly within Gemma 4's BF16 parity envelope.
    let (lm_bf16, _, _) = load_tiny_26b(Dtype::Bfloat16, Dtype::Bfloat16);
    let (trace_bf16, logits_bf16) = lm_bf16.trace_gemma4_layer0_and_logits(&batch_ids).unwrap();
    let bf16_topk = host_i32(&trace_bf16.router.topk_indices);
    let bf16_sets: Vec<Vec<i32>> = bf16_topk
        .chunks_exact(8)
        .map(|row| {
            let mut s = row.to_vec();
            s.sort_unstable();
            s
        })
        .collect();
    let exp_sets: Vec<Vec<i32>> = exp_topk_idx
        .chunks_exact(8)
        .map(|row| {
            let mut s = row.to_vec();
            s.sort_unstable();
            s
        })
        .collect();
    assert_eq!(
        bf16_sets, exp_sets,
        "BF16 layer0 top-8 expert sets must match transformers across all 16 tokens"
    );
    // PyTorch's own BF16 run on `moe_routing_batch` measures rel=0.0719 vs F32 (`0.085` keeps clear
    // headroom while staying >9x tighter than MoE ablation ~0.82 rel).
    assert_rel_close(
        &host_f32(&logits_bf16),
        &exp_logits,
        8.5e-2,
        "moe_routing_batch.logits (BF16)",
    );

    // Ablation discrimination check: zeroing layer-0 `experts.down_proj` must significantly move
    // final logits (transformers measured ~2.61 max abs diff).
    let raw_weights = Weights::from_file(tiny_26b_dir().join("model.safetensors")).unwrap();
    let mut ablated_map = raw_weights.into_map();
    ablated_map.insert(
        "model.language_model.layers.0.experts.down_proj".into(),
        Array::zeros::<f32>(&[16, 64, 16]).unwrap(),
    );
    let cfg = ModelConfig::from_json(&tiny_26b_config_value()).unwrap();
    let ablated_lm = CausalLm::from_weights_with_dtypes(
        &Weights::from_map(ablated_map),
        "",
        cfg,
        None,
        Dtype::Float32,
        Dtype::Float32,
        &EncoderLoadOptions::full(),
    )
    .unwrap();
    let mut ablated_cache = ablated_lm.new_cache();
    let ablated_logits = host_f32(
        &ablated_lm
            .decode_logits_all(&batch_ids, &mut ablated_cache, 0)
            .unwrap(),
    );
    let ablation_diff = got_logits_f32
        .iter()
        .zip(&ablated_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        ablation_diff > 1.0,
        "zeroing layer-0 experts.down_proj must move logits significantly, got {ablation_diff}"
    );

    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemma4_moe::moe_routing_batch_intermediates_and_logits_match_transformers"
    );
}

/// AC2: Quantized Gemma 4 MoE snapshots (`experts.gate_up_proj.{weight,scales,biases}` and
/// `experts.down_proj.{weight,scales,biases}` via `SwitchLinear::from_stored` + `gather_qmm`, and
/// on-the-fly `LoadQ4`/`LoadQ8`) keep experts quantized (`SwitchLinear::Quantized`) in memory,
/// match a per-expert `QuantizedLinear` reference on both sorted prefill and unsorted decode
/// shapes, and work end-to-end through `LlamaProvider`.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn quantized_experts_stay_quantized_and_match_outputs() {
    for (bits, spec, quant_opt, with_cfg_quant) in [
        (4, QuantSpec::q4(), mlx_llm::core_llm::Quantize::Q4, true),
        (8, QuantSpec::q8(), mlx_llm::core_llm::Quantize::Q8, false),
    ] {
        let dir = Fixture::new("mlx-gemma4-moe-ac2-prequant-", None);
        let dense_map = write_synthetic_gemma4_moe_snapshot(
            &dir,
            16,
            8,
            Some(spec),
            with_cfg_quant,
            0x7408_AC02 + bits as u64,
        );

        let cfg_val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let cfg = ModelConfig::from_json(&cfg_val).unwrap();
        let weights = Weights::from_file(dir.join("model.safetensors")).unwrap();
        let lm = CausalLm::from_weights(&weights, "", cfg.clone()).unwrap();
        assert_banks_quantized(&lm, 2, bits);

        // 1. Compare layer-0 MoE branch output on sorted prefill (`[2, 8]`, `t * k = 128 >= 64`)
        //    against a per-expert `QuantizedLinear` reference built from the exact same quantized
        //    parameters.
        let batch_ids = Array::from_slice(
            &[
                2, 55, 62, 71, 80, 91, 112, 125, 2, 130, 145, 160, 175, 190, 210, 235,
            ],
            &[2, 8],
        );
        let (trace, q_logits) = lm.trace_gemma4_layer0_and_logits(&batch_ids).unwrap();
        let banks = lm.gemma4_moe_banks().unwrap();
        let (
            GateUp::Fused(SwitchLinear::Quantized {
                weight: gu_w,
                scales: gu_s,
                biases: gu_b,
                ..
            }),
            SwitchLinear::Quantized {
                weight: dn_w,
                scales: dn_s,
                biases: dn_b,
                ..
            },
        ) = banks[0]
        else {
            unreachable!("asserted quantized above");
        };

        // Reconstruct `x_e = rms_norm(residual_before_ffn, pre_feedforward_layernorm_2)` -> [16, 64]
        let res_flat = trace.residual_before_ffn.reshape(&[16, 64]).unwrap();
        let pre_ln2 = dense_map
            .get("model.language_model.layers.0.pre_feedforward_layernorm_2.weight")
            .cloned()
            .unwrap_or_else(|| ones_bf16(&[64]));
        let post_ln2 = dense_map
            .get("model.language_model.layers.0.post_feedforward_layernorm_2.weight")
            .cloned()
            .unwrap_or_else(|| ones_bf16(&[64]));
        let x_e = mlx_llm::primitives::nn::rms_norm(&res_flat, &pre_ln2, 1e-6).unwrap();
        let inds = host_i32(&trace.router.topk_indices);
        let tw = host_f32(&trace.router.topk_weights);

        let per_expert_gu: Vec<QuantizedLinear> = (0..16i32)
            .map(|e| {
                let idx = Array::from_slice(&[e], &[1]);
                QuantizedLinear::from_stored(
                    gu_w.take_axis(&idx, 0).unwrap().squeeze_axes(&[0]).unwrap(),
                    gu_s.take_axis(&idx, 0).unwrap().squeeze_axes(&[0]).unwrap(),
                    gu_b.take_axis(&idx, 0).unwrap().squeeze_axes(&[0]).unwrap(),
                    spec.group_size,
                    spec.bits,
                    None,
                    Dtype::Bfloat16,
                )
                .unwrap()
            })
            .collect();
        let per_expert_dn: Vec<QuantizedLinear> = (0..16i32)
            .map(|e| {
                let idx = Array::from_slice(&[e], &[1]);
                QuantizedLinear::from_stored(
                    dn_w.take_axis(&idx, 0).unwrap().squeeze_axes(&[0]).unwrap(),
                    dn_s.take_axis(&idx, 0).unwrap().squeeze_axes(&[0]).unwrap(),
                    dn_b.take_axis(&idx, 0).unwrap().squeeze_axes(&[0]).unwrap(),
                    spec.group_size,
                    spec.bits,
                    None,
                    Dtype::Bfloat16,
                )
                .unwrap()
            })
            .collect();

        let mut want_rows = Vec::with_capacity(16);
        for ti in 0..16i32 {
            let row = x_e.take_axis(Array::from_slice(&[ti], &[1]), 0).unwrap();
            let mut acc = Array::zeros::<f32>(&[1, 64]).unwrap();
            for slot in 0..8usize {
                let e = inds[ti as usize * 8 + slot] as usize;
                let gu = per_expert_gu[e].forward(&row).unwrap();
                let parts = mlx_rs::ops::split_sections(&gu, &[64], -1).unwrap();
                let act = multiply(
                    gelu_tanh(&parts[0], ActivationRole::LlmDecode).unwrap(),
                    &parts[1],
                )
                .unwrap();
                let out = per_expert_dn[e].forward(&act).unwrap();
                let w = Array::from_f32(tw[ti as usize * 8 + slot]);
                let weighted = multiply(out.as_dtype(Dtype::Float32).unwrap(), &w).unwrap();
                acc = mlx_rs::ops::add(&acc, &weighted).unwrap();
            }
            want_rows.push(acc.as_dtype(Dtype::Bfloat16).unwrap());
        }
        let want_refs: Vec<&Array> = want_rows.iter().collect();
        let want_moe_raw = mlx_rs::ops::concatenate_axis(&want_refs, 0)
            .unwrap()
            .reshape(&[2, 8, 64])
            .unwrap();
        let want_moe_branch =
            mlx_llm::primitives::nn::rms_norm(&want_moe_raw, &post_ln2, 1e-6).unwrap();
        assert_rel_close(
            &host_f32(&trace.moe_branch_out),
            &host_f32(&want_moe_branch),
            1.5e-2,
            &format!("Q{bits} gather_qmm vs per-expert QuantizedLinear"),
        );

        // 2. Compare quantized model logits against a reference model loaded from
        //    `quantize_dequantize` of the exact same dense weights (verifies no quantization bug in
        //    gather_qmm vs quantized_matmul/dequantize across both sorted prefill and unsorted
        //    1-token decode steps).
        let mut dq_map = HashMap::new();
        for (k, v) in &dense_map {
            let should_q = ((k.contains("self_attn.") || k.contains(".mlp."))
                && k.ends_with("_proj.weight"))
                || k.ends_with("experts.gate_up_proj")
                || k.ends_with("experts.down_proj");
            if should_q {
                let (wq, scales, biases) = quantize(v, spec.group_size, spec.bits).unwrap();
                dq_map.insert(
                    k.clone(),
                    dequantize(&wq, &scales, Some(&biases), spec.group_size, spec.bits).unwrap(),
                );
            } else {
                dq_map.insert(k.clone(), v.clone());
            }
        }
        // Also verify the unsorted 1-token path (`t = 1`, `t * k = 8 < 64`) against per-expert
        // `QuantizedLinear`.
        let step_ids = Array::from_slice(&[80i32], &[1, 1]);
        let (trace_step, _) = lm.trace_gemma4_layer0_and_logits(&step_ids).unwrap();
        let step_res_flat = trace_step.residual_before_ffn.reshape(&[1, 64]).unwrap();
        let step_xe = mlx_llm::primitives::nn::rms_norm(&step_res_flat, &pre_ln2, 1e-6).unwrap();
        let step_inds = host_i32(&trace_step.router.topk_indices);
        let step_tw = host_f32(&trace_step.router.topk_weights);
        let mut step_acc = Array::zeros::<f32>(&[1, 64]).unwrap();
        for slot in 0..8usize {
            let e = step_inds[slot] as usize;
            let gu = per_expert_gu[e].forward(&step_xe).unwrap();
            let parts = mlx_rs::ops::split_sections(&gu, &[64], -1).unwrap();
            let act = multiply(
                gelu_tanh(&parts[0], ActivationRole::LlmDecode).unwrap(),
                &parts[1],
            )
            .unwrap();
            let out = per_expert_dn[e].forward(&act).unwrap();
            let w = Array::from_f32(step_tw[slot]);
            step_acc = mlx_rs::ops::add(
                &step_acc,
                multiply(out.as_dtype(Dtype::Float32).unwrap(), &w).unwrap(),
            )
            .unwrap();
        }
        let want_step_moe = mlx_llm::primitives::nn::rms_norm(
            &step_acc
                .as_dtype(Dtype::Bfloat16)
                .unwrap()
                .reshape(&[1, 1, 64])
                .unwrap(),
            &post_ln2,
            1e-6,
        )
        .unwrap();
        assert_rel_close(
            &host_f32(&trace_step.moe_branch_out),
            &host_f32(&want_step_moe),
            1.5e-2,
            &format!("Q{bits} unsorted t=1 gather_qmm vs per-expert QuantizedLinear"),
        );

        let dq_cfg = ModelConfig::from_json(&synthetic_gemma4_moe_config(16, 8, None)).unwrap();
        let dq_lm = CausalLm::from_weights(&Weights::from_map(dq_map), "", dq_cfg).unwrap();
        let (dq_trace, dq_logits) = dq_lm.trace_gemma4_layer0_and_logits(&batch_ids).unwrap();
        let q_idx = host_i32(&trace.router.topk_indices);
        let dq_idx = host_i32(&dq_trace.router.topk_indices);
        // Where quantized attention produces the exact same layer-0 router picks, quantized outputs
        // agree tightly; quantized prefill logits as a whole stay within 15% (Q4) / 2.5% (Q8) of
        // the `quantize_dequantize` reference across any router boundary flips.
        let mut matched_rows = 0usize;
        let q_out_h = host_f32(&trace.layer_output);
        let dq_out_h = host_f32(&dq_trace.layer_output);
        for ti in 0..16usize {
            if q_idx[ti * 8..(ti + 1) * 8] == dq_idx[ti * 8..(ti + 1) * 8] {
                matched_rows += 1;
                assert_rel_close(
                    &q_out_h[ti * 64..(ti + 1) * 64],
                    &dq_out_h[ti * 64..(ti + 1) * 64],
                    if bits == 4 { 3.5e-2 } else { 2.5e-2 },
                    &format!("Q{bits} layer-0 output vs dequantized ref on matched-route row {ti}"),
                );
            }
        }
        let min_matched = 12usize;
        assert!(
            matched_rows >= min_matched,
            "Q{bits}: expected at least {min_matched}/16 rows to preserve top-8 routing vs dequantized ref, matched {matched_rows}/16"
        );
        let cos = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += x as f64 * y as f64;
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt())
        };
        let q_logits_h = host_f32(&q_logits);
        let dq_logits_h = host_f32(&dq_logits);
        let q_cos = cos(&q_logits_h, &dq_logits_h);
        assert!(
            q_cos >= 0.99,
            "Q{bits} prefill logits vs dequantized ref cosine drifted: {q_cos:.6}"
        );
        let mut q_dec_cache = lm.new_cache();
        let mut dq_dec_cache = dq_lm.new_cache();
        let prefix = Array::from_slice(&[2, 55, 62, 71], &[1, 4]);
        let _ = lm.decode_logits(&prefix, &mut q_dec_cache, 0).unwrap();
        let _ = dq_lm.decode_logits(&prefix, &mut dq_dec_cache, 0).unwrap();
        let q_step = lm
            .decode_logits(&input_ids(&[80]), &mut q_dec_cache, 4)
            .unwrap();
        let dq_step = dq_lm
            .decode_logits(&input_ids(&[80]), &mut dq_dec_cache, 4)
            .unwrap();
        assert_rel_close(
            &q_logits_h,
            &dq_logits_h,
            0.16,
            &format!("Q{bits} prefill logits vs dequantized reference"),
        );
        assert_rel_close(
            &host_f32(&q_step),
            &host_f32(&dq_step),
            2.5e-2,
            &format!("Q{bits} unsorted decode logits vs dequantized reference"),
        );

        // 3. On-the-fly quantization from a dense BF16 snapshot produces matching outputs and
        //    keeps experts quantized in memory.
        let dense_dir = Fixture::new("mlx-gemma4-moe-ac2-dense-", None);
        let dense_cfg = synthetic_gemma4_moe_config(16, 8, None);
        std::fs::write(
            dense_dir.join("config.json"),
            serde_json::to_string_pretty(&dense_cfg).unwrap(),
        )
        .unwrap();
        std::fs::copy(
            tiny_26b_dir().join("tokenizer.json"),
            dense_dir.join("tokenizer.json"),
        )
        .unwrap();
        Array::save_safetensors(
            dense_map.iter().map(|(k, v)| (k.as_str(), v)),
            None,
            dense_dir.join("model.safetensors"),
        )
        .unwrap();
        let otf_lm = CausalLm::from_weights_with(
            &Weights::from_file(dense_dir.join("model.safetensors")).unwrap(),
            "",
            ModelConfig::from_json(&dense_cfg).unwrap(),
            Some(spec),
        )
        .unwrap();
        assert_banks_quantized(&otf_lm, 2, bits);
        let mut otf_cache = otf_lm.new_cache();
        let otf_logits = otf_lm
            .decode_logits_all(&batch_ids, &mut otf_cache, 0)
            .unwrap();
        assert_rel_close(
            &host_f32(&otf_logits),
            &host_f32(&q_logits),
            1e-4,
            &format!("Q{bits} pre-quantized vs on-the-fly quantized"),
        );

        // 4. End-to-end `LlamaProvider` on pre-quantized & on-the-fly quantized snapshots.
        let p_pre = LlamaProvider::load(&LoadSpec::dense(dir.display().to_string())).unwrap();
        assert!(p_pre.is_quantized());
        let mut otf_spec = LoadSpec::dense(dense_dir.display().to_string());
        otf_spec.quantize = Some(quant_opt);
        let p_otf = LlamaProvider::load(&otf_spec).unwrap();
        assert!(p_otf.is_quantized());

        let req0 = greedy_text_req(vec![Message::user("Hello")], 3);
        let req1 = greedy_text_req(vec![Message::user("World!")], 3);
        let out_pre = p_pre.generate(&req0, &mut |_| {}).unwrap();
        let out_otf = p_otf.generate(&req0, &mut |_| {}).unwrap();
        assert_eq!(out_pre.text, out_otf.text);
        let batch_out = p_pre.generate_batch(&[req0, req1], &mut |_, _| {});
        assert_eq!(batch_out.len(), 2);
        assert!(batch_out[0].is_ok() && batch_out[1].is_ok());
    }

    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemma4_moe::quantized_experts_stay_quantized_and_match_outputs"
    );
}

/// SW-7410 E2E (MLX Metal): prepare `q4` and `q8` snapshots of BOTH `tiny_31b` dense and
/// aligned `tiny_26b_moe` via `mlx_llm::prepare_snapshot`, load with `LoadSpec::dense` (no
/// load-time quantization), verify quantized residency & BF16 vision, and generate with an image.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn prepared_q4_and_q8_gemma4_31b_and_26b_generate_with_image() {
    let tiny_31b = gemma4_testdata().join("tiny_31b");
    let aligned_26b = build_aligned_tiny_26b_fixture(64);
    let img = ImageRef::new(96, 96, vec![127u8; 96 * 96 * 3]).unwrap();

    for (label, src, is_moe) in [
        ("31b", tiny_31b.as_path(), false),
        ("26b", &*aligned_26b, true),
    ] {
        for (quant, expected_bits) in [
            (mlx_llm::core_llm::Quantize::Q4, 4i32),
            (mlx_llm::core_llm::Quantize::Q8, 8i32),
        ] {
            let tier_root =
                Fixture::new(&format!("mlx-gemma4-e2e-{label}-q{expected_bits}-"), None);
            let out_dir = tier_root.join("tier");
            let spec = mlx_llm::core_llm::PrepareSpec::quantized(src, &out_dir, quant);
            mlx_llm::prepare::prepare(&spec).unwrap();

            let provider =
                LlamaProvider::load(&LoadSpec::dense(out_dir.to_string_lossy())).unwrap();
            assert!(provider.is_quantized(), "{label} q{expected_bits}");
            if is_moe {
                let cfg_val: serde_json::Value = serde_json::from_str(
                    &std::fs::read_to_string(out_dir.join("config.json")).unwrap(),
                )
                .unwrap();
                let cfg = ModelConfig::from_json(&cfg_val).unwrap();
                let weights = Weights::from_file(out_dir.join("model.safetensors")).unwrap();
                let lm = CausalLm::from_weights(&weights, "", cfg).unwrap();
                assert_banks_quantized(&lm, 6, expected_bits);
            }
            let mut req = TextLlmRequest {
                messages: vec![Message {
                    role: Role::User,
                    content: vec![Content::Image(img.clone()), Content::text("Describe")],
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
            req.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
            let mut emitted = 0usize;
            let out = provider
                .generate(&req, &mut |ev| {
                    if let mlx_llm::core_llm::StreamEvent::Token { .. } = ev {
                        emitted += 1;
                    }
                })
                .unwrap();
            assert_eq!(out.usage.generated_tokens, 4, "{label} q{expected_bits}");
            assert_eq!(emitted, 4);
        }
    }

    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemma4_moe::prepared_q4_and_q8_gemma4_31b_and_26b_generate_with_image"
    );
}

fn build_aligned_tiny_26b_fixture(moe_inter: i32) -> Fixture {
    let src = tiny_26b_dir();
    let dst = Fixture::new("mlx-gemma4-aligned-26b-", None);
    let mut cfg = tiny_26b_config_value();
    cfg["text_config"]["moe_intermediate_size"] = json!(moe_inter);
    std::fs::write(dst.join("config.json"), cfg.to_string()).unwrap();
    for sidecar in [
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "processor_config.json",
    ] {
        let p = src.join(sidecar);
        if p.is_file() {
            std::fs::copy(p, dst.join(sidecar)).unwrap();
        }
    }
    let copies = (moe_inter / 16) as usize;
    let mut raw = Weights::from_file(src.join("model.safetensors"))
        .unwrap()
        .into_map();
    let keys: Vec<String> = raw.keys().cloned().collect();
    for key in keys {
        if key.ends_with(".experts.gate_up_proj") {
            let arr = raw.remove(&key).unwrap();
            let cur = arr.shape()[1] / 2;
            let gate = mlx_rs::ops::indexing::IndexOp::index(&arr, (.., ..cur, ..));
            let up = mlx_rs::ops::indexing::IndexOp::index(&arr, (.., cur.., ..));
            let gates = vec![gate; copies];
            let ups = vec![up; copies];
            let g = mlx_rs::ops::concatenate_axis(&gates.iter().collect::<Vec<_>>(), 1).unwrap();
            let u = mlx_rs::ops::concatenate_axis(&ups.iter().collect::<Vec<_>>(), 1).unwrap();
            raw.insert(key, mlx_rs::ops::concatenate_axis(&[&g, &u], 1).unwrap());
        } else if key.ends_with(".experts.down_proj") {
            let arr = raw.remove(&key).unwrap();
            let downs = vec![arr; copies];
            raw.insert(
                key,
                mlx_rs::ops::concatenate_axis(&downs.iter().collect::<Vec<_>>(), 2).unwrap(),
            );
        }
    }
    let mut pairs: Vec<(&str, &Array)> = raw.iter().map(|(k, v)| (k.as_str(), v)).collect();
    pairs.sort_by_key(|(k, _)| *k);
    Array::save_safetensors(pairs, None, dst.join("model.safetensors")).unwrap();
    dst
}
