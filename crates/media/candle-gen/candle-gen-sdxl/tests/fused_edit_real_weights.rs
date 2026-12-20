//! Exercise the native fused-checkpoint import registration itself with real SDXL weights.
#![cfg(feature = "cuda")]

use candle_gen::gen_core::{
    Conditioning, GenerationOutput, GenerationRequest, Image, ImportedModelOperation,
    ImportedModelSource, LoadSpec, Quant, WeightsSource,
};
use std::path::PathBuf;

fn input(name: &str) -> WeightsSource {
    WeightsSource::File(PathBuf::from(std::env::var_os(name).expect(name)))
}

fn check_imported_edit(quant: Option<Quant>) {
    let mut spec = LoadSpec::new(input("SDXL_FUSED_EDIT_CHECKPOINT"))
        .with_component("tokenizer_clip_l", input("SDXL_FUSED_EDIT_CLIP_L"))
        .with_component("tokenizer_clip_bigg", input("SDXL_FUSED_EDIT_CLIP_BIGG"));
    if let Some(quant) = quant {
        spec = spec.with_quant(quant);
    }
    let registry = candle_gen_sdxl::provider_registry().unwrap();
    let model = registry
        .load_imported(
            "sdxl",
            ImportedModelSource::FusedCheckpoint,
            ImportedModelOperation::Edit,
            &spec,
        )
        .expect("fused editable SDXL load");
    assert_eq!(model.descriptor().id, "sdxl_edit");
    assert_eq!(
        model.descriptor().required_components,
        &["tokenizer_clip_l", "tokenizer_clip_bigg"]
    );
    let (width, height) = (512u32, 512u32);
    let source = Image {
        width,
        height,
        pixels: (0..height)
            .flat_map(|y| (0..width).flat_map(move |x| [(x / 2) as u8, (y / 2) as u8, 96]))
            .collect(),
    };
    let mask = |value: u8| Image {
        width,
        height,
        pixels: vec![value; (width * height * 3) as usize],
    };
    let half_mask = Image {
        width,
        height,
        pixels: (0..height)
            .flat_map(|_| (0..width).flat_map(|x| [if x < width / 2 { 0 } else { 255 }; 3]))
            .collect(),
    };
    let request = GenerationRequest {
        prompt: "A red fox on a snowy path, a photograph".into(),
        negative_prompt: Some("blurry".into()),
        width,
        height,
        count: 1,
        steps: Some(2),
        guidance: Some(5.0),
        seed: Some(5915),
        conditioning: vec![Conditioning::Reference {
            image: source.clone(),
            strength: Some(1.0),
        }],
        ..Default::default()
    };
    let mut invalid = request.clone();
    invalid.conditioning.clear();
    assert!(model.validate(&invalid).is_err());
    invalid.conditioning = vec![request.conditioning[0].clone(); 2];
    assert!(model.validate(&invalid).is_err());
    let render = |req: &GenerationRequest| {
        model.validate(req).expect("accepted edit request");
        let GenerationOutput::Images(images) = model
            .generate(req, &mut |_| {})
            .expect("registered edit render")
        else {
            panic!("expected image output")
        };
        assert_eq!(images.len(), 1);
        let image = &images[0];
        assert_eq!((image.width, image.height), (width, height));
        assert_eq!(image.pixels.len(), (width * height * 3) as usize);
        let min = *image.pixels.iter().min().unwrap();
        let max = *image.pixels.iter().max().unwrap();
        assert!(max.saturating_sub(min) > 32, "expected nonconstant output");
        image.pixels.clone()
    };
    let plain = render(&request);
    assert_eq!(plain, render(&request), "same source + seed must replay");
    let mut masked = request.clone();
    masked
        .conditioning
        .push(Conditioning::Mask { image: mask(255) });
    assert_eq!(
        plain,
        render(&masked),
        "all-white mask must equal plain repaint"
    );
    let mut reconstruction = request.clone();
    reconstruction.conditioning = vec![Conditioning::Reference {
        image: source,
        strength: Some(0.0),
    }];
    let keep = render(&reconstruction);
    masked.conditioning[1] = Conditioning::Mask { image: mask(0) };
    assert_eq!(
        keep,
        render(&masked),
        "black mask must preserve the source latent"
    );
    assert_ne!(plain, keep, "denoising must actually change the source");
    masked.conditioning[1] = Conditioning::Mask { image: half_mask };
    let partial = render(&masked);
    assert_ne!(partial, keep);
    assert_ne!(partial, plain);
    assert_eq!(
        partial,
        render(&masked),
        "partial mask must replay at the same seed"
    );
    println!("FUSED_SDXL_EDIT_ACCEPTED quant={quant:?} seeded_replay=true whole_keep=true whole_repaint=true partial_mask=true");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn fused_sdxl_edit_dense() {
    check_imported_edit(None);
    println!("\nMODEL_INFERENCE_BODY_COMPLETED fused_edit_real_weights::fused_sdxl_edit_dense");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn fused_sdxl_edit_q4() {
    check_imported_edit(Some(Quant::Q4));
    println!("\nMODEL_INFERENCE_BODY_COMPLETED fused_edit_real_weights::fused_sdxl_edit_q4");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn fused_sdxl_edit_q8() {
    check_imported_edit(Some(Quant::Q8));
    println!("\nMODEL_INFERENCE_BODY_COMPLETED fused_edit_real_weights::fused_sdxl_edit_q8");
}
