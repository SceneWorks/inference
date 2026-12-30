//! The registered accelerator body. This is only built for explicit model proofs.
#[path = "../../../../testdata/nemochonk/native.rs"]
mod common;

use super::Runtime;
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
    assert_eq!(std::env::consts::OS, "windows");
    assert_eq!(
        std::env::var("CUDA_VISIBLE_DEVICES").as_deref(),
        Ok("GPU-e4b79931-7be6-f216-460a-f5405cfafffe")
    );
    let device = crate::device::select_device().unwrap();
    assert!(device.is_cuda());
    let budget = crate::provider::nano_headroom(&device).unwrap();
    // The workflow isolates one UUID, which becomes logical device zero.
    // Follow the current pool even if the runner installed a capped pool.
    let pool = candle_quant_kernels::cuda_mempool::MemPool::device_current(0)
        .expect("current CUDA allocation pool");
    device.synchronize().unwrap();
    assert!(pool.reset_used_high_water());
    common::run(
        &snapshot,
        capture,
        budget,
        |snapshot, spec| Runtime::load(snapshot, &device, spec),
        observe,
        |engine| {
            engine
                .last_reused
                .load(std::sync::atomic::Ordering::Relaxed)
        },
        || {
            device.synchronize().unwrap();
            let bytes = pool.used_high().expect("CUDA live allocation peak");
            // Preserve the continuous reserved watermark used by admission.
            assert!(pool.reset_used_high_water());
            bytes
        },
    );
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
    let decoder = &engine.model;
    let mut state = super::State::default();
    let tower = Tower::load(decoder.weights());
    let inputs = nano::image_inputs(prompt, &req.messages).unwrap();
    let images: Vec<_> = inputs
        .iter()
        .map(|input| tower.encode(input).unwrap())
        .collect();
    let mut begin = 0;

    for &size in chunks {
        let end = begin + size;
        for ids in prompt.ids[begin..end].chunks(super::CHUNK) {
            let offset = state.len();
            let mut x = decoder.embed(ids).unwrap();
            for image in &images {
                x = image.insert(&x, offset).unwrap();
            }
            let next = offset + ids.len();
            if next == prompt.ids.len() {
                let last = ids.len() - 1;
                let (output, trace) = decoder
                    .forward_traced(&x, &mut state, &|| false, &[last])
                    .unwrap();
                let logits = output.logits;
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
            decoder.prefill_chunk(&x, &mut state, &|| false).unwrap();
        }
        assert_eq!(state.len(), end);
        if restore && begin == 0 {
            let saved = state.clone();
            // Advance a sibling with a different token. A shallow alias that
            // overwrites retained state must not pass a continuation check.
            let x = decoder
                .embed(&[(prompt.ids[end] + 1) % nano::VOCAB_SIZE as u32])
                .unwrap();
            decoder.prefill_chunk(&x, &mut state, &|| false).unwrap();
            engine.drain_device().unwrap();
            assert_eq!(state.len(), end + 1);
            state = saved;
            assert_eq!(state.len(), end);
        }
        begin = end;
    }
    panic!("missing final teacher row")
}
fn read(tensor: &candle_core::Tensor) -> Vec<f32> {
    assert!(tensor.device().is_cuda());
    tensor
        .to_dtype(candle_core::DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}
