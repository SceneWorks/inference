//! sc-2344: Z-Image text-encoder sub-module parity vs the fork (tiny random config).
//!
//! Fixture `tests/fixtures/text_encoder_layer.safetensors` ← `tools/dump_z_image_text_encoder_layer.py`.
//! Covers (1) the HF half-split RoPE cos/sin and (2) a full `EncoderLayer` forward (GQA +
//! q_norm/k_norm + RoPE + causal SDPA + SwiGLU MLP + pre-norm residuals). 1e-2 tolerance —
//! Metal runs fp32 matmul in reduced precision.

use mlx_gen::weights::Weights;
use mlx_gen_z_image::text_encoder::TextRope;
use mlx_llm::config::Architecture;
use mlx_llm::core_llm::ComputePrecision;
use mlx_llm::primitives::activation::ActivationRole;
use mlx_llm::primitives::attention::AttnMask;
use mlx_llm::{
    CausalLm, EncoderLoadOptions, FinalNormPolicy, ModelConfig, TapCombine, TapLayers, TapMaskMode,
    TapPolicy, TapPositions,
};
use mlx_rs::ops::all_close;
use mlx_rs::Array;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/text_encoder_layer.safetensors"
);

fn close(a: &Array, b: &Array) -> bool {
    all_close(a, b, 1e-2, 1e-2, false).unwrap().item::<bool>()
}

/// cfg = "H,NH,NKV,HD,INTER,SEQ,EPS,THETA"
fn cfg(w: &Weights) -> (i32, i32, i32, i32, i32, i32, f32, f32) {
    let p: Vec<&str> = w.metadata("cfg").unwrap().split(',').collect();
    (
        p[0].parse().unwrap(),
        p[1].parse().unwrap(),
        p[2].parse().unwrap(),
        p[3].parse().unwrap(),
        p[4].parse().unwrap(),
        p[5].parse().unwrap(),
        p[6].parse().unwrap(),
        p[7].parse().unwrap(),
    )
}

#[test]
fn rope_cos_sin_matches_fork() {
    let w = Weights::from_file(FIXTURE).unwrap();
    let (_h, _nh, _nkv, hd, _i, seq, _eps, theta) = cfg(&w);

    let (cos, sin) = TextRope::new(hd, theta).forward(seq).unwrap();
    assert!(close(&cos, w.require("cos").unwrap()), "RoPE cos diverged");
    assert!(close(&sin, w.require("sin").unwrap()), "RoPE sin diverged");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn encoder_layer_matches_fork() {
    let w = Weights::from_file(FIXTURE).unwrap();
    let (h, nh, nkv, hd, inter, _seq, eps, theta) = cfg(&w);

    // Remap the flat single-layer fixture under `layers.0.*` plus a dummy embedding for CausalLm.
    let mut llm_w = w.select_renamed(|k| {
        if matches!(k, "in" | "out" | "cos" | "sin" | "mask") {
            None
        } else {
            Some(format!("layers.0.{k}"))
        }
    });
    llm_w.insert(
        "embed_tokens.weight".to_owned(),
        mlx_rs::ops::zeros::<f32>(&[1, h]).unwrap(),
    );
    let model_cfg = ModelConfig {
        hidden_size: h,
        intermediate_size: inter,
        num_layers: 1,
        num_heads: nh,
        num_kv_heads: nkv,
        head_dim: hd,
        vocab_size: 1,
        rms_norm_eps: eps,
        rope_theta: theta,
        rope_scaling: None,
        tie_word_embeddings: true,
        architecture: Architecture::Qwen3,
        max_position_embeddings: 4096,
        quantization: None,
        moe: None,
        attn_logit_softcap: None,
        final_logit_softcap: None,
        query_pre_attn_scalar: None,
        partial_rotary_factor: 1.0,
        mla: None,
        yarn: None,
        mrope_section: None,
        uniform_sliding: None,
        gemma4: None,
        quantization_overrides: Default::default(),
        activation_role: ActivationRole::LlmDecode,
    };
    let policy = TapPolicy::new(TapLayers::Final)
        .with_final_norm(FinalNormPolicy::None)
        .with_combine(TapCombine::Single)
        .with_mask_mode(TapMaskMode::CausalWithPadding);
    let options = EncoderLoadOptions::for_tap_policy(&policy, 1)
        .unwrap()
        .with_weight_prefix("")
        .with_compute_precision(ComputePrecision::F32);
    let lm = CausalLm::from_weights_with_options(
        &llm_w.into_language_weights(),
        "",
        model_cfg,
        None,
        &options,
    )
    .unwrap();
    let out = lm
        .encode_taps_from_embeds(
            w.require("in").unwrap(),
            TapPositions::Contiguous { offset: 0 },
            AttnMask::Additive(w.require("mask").unwrap()),
            None,
            None,
            &policy,
        )
        .unwrap()
        .into_single()
        .unwrap();

    assert!(
        close(&out, w.require("out").unwrap()),
        "CausalLm Qwen3 layer forward diverged from the fork"
    );
    #[cfg(target_os = "macos")]
    crate::common::metal_guard::record_model_inference_device();
    eprintln!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder_layer::encoder_layer_matches_fork");
}
