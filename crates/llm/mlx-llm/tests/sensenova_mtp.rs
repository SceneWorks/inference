//! Explicit native SenseNova MTP correctness and on/off benchmark.
#[path = "../../test-support/sensenova_mtp.rs"]
mod proof;

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn sensenova_mtp_correctness_and_benchmark() {
    proof::run(
        |spec| mlx_llm::LlamaProvider::load(spec).unwrap(),
        "mlx",
        Some(
            &|model: &mlx_llm::LlamaProvider, request, expected, actual| {
                #[cfg(not(feature = "model-inference-proof"))]
                {
                    let _ = (model, request, expected, actual);
                    serde_json::Value::Null
                }
                #[cfg(feature = "model-inference-proof")]
                {
                    let first = proof::first_difference(expected, actual);
                    let prefix: Vec<i32> = expected[..first].iter().map(|&id| id as i32).collect();
                    let (cached, fresh) = model
                        .sensenova_proof_final_logits(request, &prefix)
                        .unwrap();
                    let generated: Vec<i32> = actual.iter().map(|&id| id as i32).collect();
                    let margins = model
                        .sensenova_proof_token_margins(request, &generated)
                        .unwrap();
                    let mut diagnostic = proof::logit_diagnostic(expected, actual, &cached, &fresh);
                    diagnostic["generated_token_margins"] = serde_json::json!(margins);
                    diagnostic
                }
            },
        ),
    );
    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED sensenova_mtp::sensenova_mtp_correctness_and_benchmark"
    );
}
