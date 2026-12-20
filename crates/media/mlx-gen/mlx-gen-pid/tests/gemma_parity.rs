//! sc-7843 component 5: the Gemma-2 caption-encoder decoder matches HF `Gemma2Model`. Fixture =
//! `tools/dump_pid_gemma.py` (tiny Gemma-2, eager attention so the logit soft-cap path runs). Gates
//! the full decoder forward: embed×√hidden, rotate_half RoPE, GQA, soft-capped attention, gelu-tanh
//! MLP, the norm-sandwich, final RMSNorm.

use mlx_gen::testing::max_abs;
use mlx_gen::weights::Weights;
use mlx_gen_pid::{Gemma2, Gemma2Config};
use mlx_rs::ops::subtract;

#[cfg(target_os = "macos")]
#[path = "../../mlx-gen-iris/tests/common/metal_guard.rs"]
mod quantum_metal_guard;

#[ignore = "model inference; explicit model-proof workflow"]
#[cfg(target_os = "macos")]
#[test]
fn gemma_quantum_cpu_matches_lazy_and_refuses_low_headroom() {
    const CHILD: &str = "GEMMA_QUANTUM_CPU_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "--include-ignored",
                "gemma_parity::gemma_quantum_cpu_matches_lazy_and_refuses_low_headroom",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .status()
            .unwrap();
        assert!(status.success());
        println!("\nMODEL_INFERENCE_PARENT_COMPLETED gemma_parity::gemma_quantum_cpu_matches_lazy_and_refuses_low_headroom");
        return;
    }
    assert!(quantum_metal_guard::forbid_metal());
    assert!(quantum_metal_guard::metal_forbidden());
    mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
    let w = Weights::from_file(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/gemma2_tiny.safetensors"
    ))
    .unwrap();
    let model = Gemma2::from_weights(&w, "", &tiny_cfg()).unwrap();
    let ids = w.require("__io__.ids").unwrap();
    let lazy = model.forward(ids, None).unwrap();
    lazy.eval().unwrap();
    let guarded = mlx_gen::ios_quantum::with_cpu_diagnostic_headroom(1024 * 1024 * 1024, || {
        model.forward(ids, None)
    })
    .unwrap();
    assert_eq!(
        max_abs(&subtract(&guarded, &lazy).unwrap()),
        0.0,
        "barriers change lifetime, not Gemma arithmetic"
    );
    let refused =
        mlx_gen::ios_quantum::with_cpu_diagnostic_headroom(0, || model.forward(ids, None));
    assert!(refused
        .unwrap_err()
        .to_string()
        .contains("before construction"));

    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED gemma_parity::gemma_quantum_cpu_matches_lazy_and_refuses_low_headroom");
}

fn tiny_cfg() -> Gemma2Config {
    Gemma2Config {
        hidden_size: 32,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 8,
        intermediate_size: 64,
        rope_theta: 10000.0,
        attn_softcap: 50.0,
        query_pre_attn_scalar: 8.0,
        rms_eps: 1e-6,
    }
}

#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn gemma2_decoder_matches() {
    mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let w = Weights::from_file(format!("{dir}/gemma2_tiny.safetensors")).unwrap();

    let ids = w.require("__io__.ids").unwrap().clone(); // [1,6] i32
    let golden = w.require("__io__.last_hidden").unwrap().clone();

    let model = Gemma2::from_weights(&w, "", &tiny_cfg()).unwrap();
    let got = model.forward(&ids, None).unwrap();
    assert_eq!(got.shape(), golden.shape(), "last_hidden shape");

    let d = max_abs(&subtract(&got, &golden).unwrap());
    let scale = max_abs(&golden);
    let rel = d / scale;
    eprintln!("gemma2 decoder: max|Δ|={d:.3e} scale={scale:.3e} peak-rel={rel:.3e}");
    assert!(
        rel < 2e-2,
        "gemma2 last_hidden peak-rel={rel} (max|Δ|={d}) — divergence in the decoder forward"
    );
    // The shared sequential stack must actually reconstruct and drain every layer, not merely
    // return equivalent output from an eager decoder. Both the prefixed production loader and
    // this unprefixed tiny checkpoint use the same CausalLm/TapPolicy path.
    let path = std::path::Path::new(dir).join("gemma2_tiny.safetensors");
    assert!(model.stream_observation().is_none());
    let windowed = Gemma2::from_streamed_source(
        Weights::from_file(&path).unwrap(),
        &path,
        "",
        &tiny_cfg(),
        1,
    )
    .unwrap();
    let mask = mlx_rs::Array::from_slice(&[1i32, 1, 1, 1, 0, 0], &[1, 6]);
    let resident_masked = model.forward(&ids, Some(&mask)).unwrap();
    for window in [1, 2] {
        windowed.set_stream_window_size(window).unwrap();
        let streamed = windowed.forward(&ids, Some(&mask)).unwrap();
        assert_eq!(
            max_abs(&subtract(&streamed, &resident_masked).unwrap()),
            0.0,
            "window {window} changed Gemma output"
        );
    }
    let observation = windowed.stream_observation().unwrap();
    assert_eq!(observation.passes(), 2);
    assert_eq!(observation.layers_materialized(), 4);
    assert_eq!(observation.view_drains(), 4);
    let canceled = mlx_gen::CancelFlag::new();
    canceled.cancel();
    assert!(matches!(
        windowed.forward_cancelable(&ids, Some(&mask), Some(&canceled)),
        Err(mlx_gen::Error::Canceled)
    ));
    assert_eq!(observation.passes(), 2);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED gemma_parity::gemma2_decoder_matches");
}
