//! Fixed-seed Apple Metal NAG comparison on a Q4, sequential, window-one generator.
use std::path::PathBuf;

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn krea_nag_steering() {
    let root = PathBuf::from(
        std::env::var_os("KREA_TURBO_DIR")
            .expect("set KREA_TURBO_DIR to the pinned Q4 tier directory"),
    );
    let out = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("select proof artifact directory"),
    );
    let temp = tempfile::tempdir().unwrap();
    let spec = mlx_gen::testing::nag::model_spec(
        root,
        &temp.path().join("nag-query.safetensors"),
        "transformer.transformer_blocks.0.attn.to_q",
        6144,
    );
    let generator = mlx_gen_krea::model::load(&spec).expect("load real Q4 snapshot with adapter");
    mlx_gen::testing::nag::steering(generator.as_ref(), &out);
    #[cfg(target_os = "macos")]
    crate::model_inference_device::record_model_inference_device();
    eprintln!("\nMODEL_INFERENCE_BODY_COMPLETED nag_real_weights::krea_nag_steering");
}
