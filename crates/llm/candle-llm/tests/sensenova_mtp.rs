//! Explicit native SenseNova MTP correctness and on/off benchmark.
#[path = "../../test-support/sensenova_mtp.rs"]
mod proof;

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn sensenova_mtp_correctness_and_benchmark() {
    #[cfg(feature = "model-inference-proof")]
    {
        let device = candle_llm::device::select_device().unwrap();
        let mut row = vec![-100f32; 248_320];
        row[1829] = 10.;
        row[8501] = 10.;
        let logits = candle_core::Tensor::from_vec(row, (1, 1, 248_320), &device)
            .unwrap()
            .to_dtype(candle_core::DType::BF16)
            .unwrap();
        let scalar = candle_llm::primitives::sampler::argmax_device(&logits).unwrap();
        let rows = candle_llm::primitives::sampler::argmax_rows_device(
            &candle_core::Tensor::cat(&[&logits, &logits], 1).unwrap(),
        )
        .unwrap();
        println!(
            "SENSENOVA_ARGMAX_TIE {}",
            serde_json::json!({"scalar":scalar,"rows":rows})
        );
    }
    proof::run(
        |spec| candle_llm::LlamaProvider::load(spec).unwrap(),
        "candle",
        Some(
            &|model: &candle_llm::LlamaProvider, request, expected, actual| {
                #[cfg(not(feature = "model-inference-proof"))]
                {
                    let _ = (model, request, expected, actual);
                    serde_json::Value::Null
                }
                #[cfg(feature = "model-inference-proof")]
                {
                    let first = expected
                        .iter()
                        .zip(actual)
                        .position(|(a, b)| a != b)
                        .unwrap_or(expected.len().min(actual.len()));
                    let prefix: Vec<i32> = expected[..first].iter().map(|&id| id as i32).collect();
                    let (_, rows) = model.sensenova_proof_logits(request, &prefix).unwrap();
                    let (cached, fresh) = rows.last().unwrap();
                    let summarize = |row: &[f32]| {
                        let mut indices: Vec<usize> = (0..row.len()).collect();
                        indices.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                        serde_json::json!({"top":indices[..6].iter().map(|&id|serde_json::json!([id,row[id]])).collect::<Vec<_>>(),
                    "plain_logit":expected.get(first).map(|&id| row[id as usize]),
                    "mtp_logit":actual.get(first).map(|&id| row[id as usize])})
                    };
                    serde_json::json!({"first_divergence":first,"plain_token":expected.get(first),"mtp_token":actual.get(first),
                "cached":summarize(cached),"fresh":summarize(fresh),
                "max_centered_error":cached.iter().zip(fresh).map(|(&a,&b)|((a-cached[0])-(b-fresh[0])).abs()).fold(0f32,f32::max)})
                }
            },
        ),
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED sensenova_mtp_correctness_and_benchmark");
}
