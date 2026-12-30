//! The registered accelerator body. This is only built for explicit model proofs.
#[path = "../../../../testdata/nemochonk/native.rs"]
mod common;

use super::runtime::Runtime;
use common::{Capture, Rows};
use core_llm::{
    nemochonk::{self as nano, chat::Prompt},
    TextLlmRequest,
};

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn native_publisher_parity() {
    assert_eq!(
        std::env::var("GITHUB_EVENT_NAME").as_deref(),
        Ok("workflow_dispatch")
    );
    assert_eq!(std::env::var("GITHUB_ACTIONS").as_deref(), Ok("true"));
    let reference = std::env::var("NEMOCHONK_REFERENCE_DIR").unwrap();
    let pin = std::env::var("NEMOCHONK_REFERENCE_SHA256").unwrap();
    let receipt = std::env::var("NEMOCHONK_REFERENCE_RECEIPT_SHA256").unwrap();
    let source = std::env::var("NEMOCHONK_SOURCE_SHA").unwrap();
    let snapshot = std::env::var("NEMOCHONK_SNAPSHOT_DIR").unwrap();
    let capture = Capture::read(std::path::Path::new(&reference), &pin, &receipt, source);
    super::decoder::admit_device().unwrap();
    mlx_rs::memory::clear_cache();
    mlx_rs::memory::reset_peak_memory();
    common::run(
        &snapshot,
        capture,
        super::available().unwrap(),
        Runtime::load,
        observe,
        |engine| {
            engine
                .last_reused
                .load(std::sync::atomic::Ordering::Relaxed)
        },
        || {
            let bytes = mlx_rs::memory::get_peak_memory() as u64;
            mlx_rs::memory::reset_peak_memory();
            bytes
        },
    );
    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::nemochonk::proof::native_publisher_parity");
}

fn observe(
    engine: &Runtime,
    prompt: &Prompt,
    req: &TextLlmRequest,
    chunks: &[usize],
    restore: bool,
) -> Rows {
    use super::vision::Tower;
    use mlx_rs::ops::indexing::TryIndexOp;
    let cancel = core_llm::CancelFlag::new();
    let decoder = engine.decoder();
    let mut state = super::decoder::Cache::default();
    let tower = Tower::load(decoder.weights());
    let inputs = nano::image_inputs(prompt, &req.messages).unwrap();
    let images: Vec<_> = inputs
        .iter()
        .map(|input| tower.encode(input).unwrap())
        .collect();
    let mut begin = 0;

    for &size in chunks {
        let end = begin + size;
        for ids in prompt.ids[begin..end].chunks(size) {
            let offset = state.len();
            let mut x = decoder.embeddings(ids).unwrap();
            for image in &images {
                x = image.insert(&x, offset).unwrap();
            }
            let next = offset + ids.len();
            if next == prompt.ids.len() {
                let last = ids.len() - 1;
                let (hidden, trace) = decoder
                    .forward_traced(&x, &mut state, &cancel, &[last])
                    .unwrap();
                let last_row = hidden
                    .try_index((last as i32..last as i32 + 1, ..))
                    .unwrap();
                let logits = decoder.logits(&last_row).unwrap();
                assert_eq!(state.len(), prompt.ids.len());
                return Rows::from([
                    ("gdp_first", read(&trace.gdp_first)),
                    ("gdp_last", read(&trace.gdp_last)),
                    ("sparse", read(&trace.sparse)),
                    ("router", read(&trace.router)),
                    ("experts", read(&trace.experts)),
                    ("weights", read(&trace.weights)),
                    ("indices", read(&trace.indices)),
                    ("logits", read(&logits)),
                ]);
            }
            decoder.forward(&x, &mut state, &cancel).unwrap();
        }
        assert_eq!(state.len(), end);
        if restore && begin == 0 {
            let saved = state.clone();
            // Advance a sibling with a different token. A shallow alias that
            // overwrites retained state must not pass a continuation check.
            let x = decoder
                .embeddings(&[(prompt.ids[end] + 1) % nano::VOCAB_SIZE as u32])
                .unwrap();
            decoder.forward(&x, &mut state, &cancel).unwrap();
            engine.synchronize().unwrap();
            assert_eq!(state.len(), end + 1);
            state = saved;
            assert_eq!(state.len(), end);
        }
        begin = end;
    }
    panic!("missing final teacher row")
}
fn read(array: &mlx_rs::Array) -> Vec<f32> {
    crate::primitives::nn::to_f32_host(&array.as_dtype(mlx_rs::Dtype::Float32).unwrap()).unwrap()
}
