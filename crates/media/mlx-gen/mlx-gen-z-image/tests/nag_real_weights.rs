//! Fixed-seed Apple Metal NAG comparison on a Q4, sequential, window-one generator.
use std::path::PathBuf;

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn z_image_nag_steering() {
    let root = PathBuf::from(
        std::env::var_os("MLX_GEN_ZIMAGE_SNAPSHOT")
            .expect("set MLX_GEN_ZIMAGE_SNAPSHOT to the pinned Q4 tier directory"),
    );
    let out = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("select proof artifact directory"),
    );
    let temp = tempfile::tempdir().unwrap();
    let spec = mlx_gen::testing::nag::model_spec(
        root,
        &temp.path().join("nag-query.safetensors"),
        "transformer.layers.0.attention.to_q",
        3840,
    );
    let generator =
        mlx_gen_z_image::model::load(&spec).expect("load real Q4 snapshot with adapter");
    mlx_gen::testing::nag::steering(generator.as_ref(), &out);
    #[cfg(target_os = "macos")]
    crate::common::metal_guard::record_model_inference_device();
    eprintln!("\nMODEL_INFERENCE_BODY_COMPLETED nag_real_weights::z_image_nag_steering");
}
