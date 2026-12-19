//! Real shipped packed SD3.5 sources through the production registry and one-block window.

use mlx_gen::gen_core::{
    GenerationMemory, MemoryStrategy, MemoryStrategySupport, TransformerComponent,
};
use mlx_gen::{
    GenerationOutput, GenerationRequest, Image, LoadShape, LoadSpec, OffloadPolicy, Quant,
    WeightsSource,
};
use mlx_rs::memory::{clear_cache, get_peak_memory, reset_peak_memory};
use std::path::PathBuf;

fn compare(provider: &str, quant: Quant) {
    let root = PathBuf::from(
        std::env::var_os("SD3_PACKED_WINDOW_ROOT").expect("exact pinned packed tier"),
    );
    let registry = mlx_gen_sd3::provider_registry().unwrap();
    let render = |windowed: bool| -> (Image, usize) {
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_quant(quant)
            .with_offload_policy(OffloadPolicy::Sequential)
            // The declared deferred load must still serve a staged-only request. Only the
            // request-level window we compare may cause the shared heavy loader to evict blocks.
            .with_load_shape(LoadShape::DeferredMaterialization);
        let model = registry
            .load(provider, &spec)
            .expect("load exact packed tier");
        let contract = model
            .memory_strategy_contract()
            .expect("SD3 memory contract");
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::Implemented
        );
        let turbo = provider == "sd3_5_large_turbo";
        let mut memory = GenerationMemory {
            stage_residency: true,
            tile_vae_decode: true,
            chunk_attention: true,
            decode_tile_edge: Some(mlx_gen_sd3::memory_strategy::DECODE_TILE_EDGE),
            decode_overlap: Some(mlx_gen_sd3::memory_strategy::DECODE_OVERLAP),
            attention_chunk_size: Some(mlx_gen_sd3::memory_strategy::ATTENTION_CHUNK_SIZE),
            ..Default::default()
        };
        if windowed {
            memory.stream_transformer_blocks = true;
            memory.transformer_window_size = Some(1);
            memory.transformer_window_component = Some(TransformerComponent::Dit);
        }
        clear_cache();
        reset_peak_memory();
        let req = GenerationRequest {
            width: 512,
            height: 512,
            steps: Some(1),
            seed: Some(5937),
            prompt: "Photograph of a red fox in a snowy forest".into(),
            negative_prompt: (!turbo).then(|| "blurred".to_owned()),
            guidance: (!turbo).then_some(if provider == "sd3_5_medium" { 5.0 } else { 3.5 }),
            memory: Some(memory),
            ..Default::default()
        };
        model.validate(&req).expect("valid staged request");
        let GenerationOutput::Images(mut images) = model
            .generate(&req, &mut |_| {})
            .expect("generate exact packed tier")
        else {
            panic!("SD3 must generate an image")
        };
        assert_eq!(images.len(), 1);
        let image = images.pop().unwrap();
        assert_eq!((image.width, image.height), (512, 512));
        assert_eq!(image.pixels.len(), 512 * 512 * 3);
        assert!(*image.pixels.iter().max().unwrap() - *image.pixels.iter().min().unwrap() > 32);
        let peak = get_peak_memory();
        assert!(peak > 0);
        drop(model);
        clear_cache();
        (image, peak)
    };
    let (control, control_peak) = render(false);
    let (windowed, windowed_peak) = render(true);
    assert_eq!(
        control.pixels, windowed.pixels,
        "packed block streaming must preserve the same request and seed"
    );
    println!("SD3_PACKED_WINDOW provider={provider} quant={quant:?} control_active_peak={control_peak} stream_active_peak={windowed_peak} exact_rgb=true");
    crate::model_inference_device::record_model_inference_device();
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn large_q4() {
    compare("sd3_5_large", Quant::Q4);
    println!("MODEL_INFERENCE_BODY_COMPLETED packed_window_real_weights::large_q4");
}
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn large_q8() {
    compare("sd3_5_large", Quant::Q8);
    println!("MODEL_INFERENCE_BODY_COMPLETED packed_window_real_weights::large_q8");
}
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn turbo_q4() {
    compare("sd3_5_large_turbo", Quant::Q4);
    println!("MODEL_INFERENCE_BODY_COMPLETED packed_window_real_weights::turbo_q4");
}
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn turbo_q8() {
    compare("sd3_5_large_turbo", Quant::Q8);
    println!("MODEL_INFERENCE_BODY_COMPLETED packed_window_real_weights::turbo_q8");
}
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn medium_q4() {
    compare("sd3_5_medium", Quant::Q4);
    println!("MODEL_INFERENCE_BODY_COMPLETED packed_window_real_weights::medium_q4");
}
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn medium_q8() {
    compare("sd3_5_medium", Quant::Q8);
    println!("MODEL_INFERENCE_BODY_COMPLETED packed_window_real_weights::medium_q8");
}
