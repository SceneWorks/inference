//! Explicit native SenseNova MTP correctness and on/off benchmark.
#[path = "../../test-support/sensenova_mtp.rs"]
mod proof;

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn sensenova_mtp_correctness_and_benchmark() {
    proof::run(
        |spec| mlx_llm::LlamaProvider::load(spec).unwrap(),
        "mlx",
        None,
    );
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED sensenova_mtp::sensenova_mtp_correctness_and_benchmark"
    );
}
