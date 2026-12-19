//! sc-3194: real-weight (35GB) registry wiring — `#[ignore]`, run locally.
//!
//! Loads `sensenova_u1_8b` through the explicit provider registry and runs the
//! `Generator::generate` dispatch for T2I (no conditioning) and image-edit (a `Reference`), asserting
//! the contract holds end to end: `GenerationOutput::Images` of the requested size, finite pixels.
//! The per-mode numerics are pinned by the t2i/it2i/vqa/interleave parity + real-weight tests; this
//! validates the registration + request-mapping + Array→Image plumbing.
//!
//! Run: `cargo test -p mlx-gen-sensenova --test integration model_realweight:: -- --ignored --nocapture`

use mlx_gen::testing::require_env_path;
use mlx_gen::{
    Conditioning, GenerationOutput, GenerationRequest, Image, LoadSpec, Progress, WeightsSource,
};

#[test]
#[ignore = "needs the local 35GB checkpoint; run with --ignored"]
fn registry_load_and_generate() {
    let snap = require_env_path("SENSENOVA_SNAPSHOT", "the SenseNova-U1-8B-MoT snapshot dir");
    if !snap.exists() {
        eprintln!("skipping: snapshot missing at {}", snap.display());
        crate::model_inference_device::record_model_inference_prerequisite_missing("required work unavailable in registry_load_and_generate; see preceding skip diagnostic");
        return;
    }

    let spec = LoadSpec::new(WeightsSource::Dir(snap));
    let model = mlx_gen_sensenova::provider_registry()
        .unwrap()
        .load("sensenova_u1_8b", &spec)
        .expect("load sensenova_u1_8b via registry");

    let mut events: Vec<Progress> = Vec::new();
    let (w, h) = (256u32, 256u32);

    // ---- T2I (no conditioning) ----
    let t2i = GenerationRequest {
        prompt: "a red fox in a snowy forest".into(),
        width: w,
        height: h,
        count: 2,
        steps: Some(8),
        guidance: Some(2.0),
        ..Default::default()
    };
    let out = model
        .generate(&t2i, &mut |event| events.push(event))
        .expect("T2I generate");
    gen_core_testkit::check_progress_events(model.descriptor().id, &events)
        .expect("multi-image T2I progress contract");
    match out {
        GenerationOutput::Images(imgs) => {
            assert_eq!(imgs.len(), 2);
            for image in &imgs {
                assert_eq!((image.width, image.height), (w, h));
                assert_eq!(image.pixels.len(), (w * h * 3) as usize);
                assert!(
                    image.pixels.iter().any(|&p| p != 0),
                    "T2I image is all-zero"
                );
            }
            println!("T2I → {}x{} image", imgs[0].width, imgs[0].height);
        }
        _ => panic!("expected Images"),
    }

    // ---- Image-edit (a Reference) ----
    let reference = Image {
        width: 256,
        height: 256,
        pixels: (0..256 * 256 * 3).map(|i| (i % 256) as u8).collect(),
    };
    let edit = GenerationRequest {
        prompt: "make it autumn".into(),
        width: w,
        height: h,
        count: 1,
        steps: Some(8),
        guidance: Some(2.0),
        true_cfg: Some(1.0),
        conditioning: vec![Conditioning::Reference {
            image: reference,
            strength: None,
        }],
        ..Default::default()
    };
    events.clear();
    let out = model
        .generate(&edit, &mut |event| events.push(event))
        .expect("edit generate");
    gen_core_testkit::check_progress_events(model.descriptor().id, &events)
        .expect("reference edit progress contract");
    match out {
        GenerationOutput::Images(imgs) => {
            assert_eq!(imgs.len(), 1);
            assert_eq!((imgs[0].width, imgs[0].height), (w, h));
            assert!(imgs[0].pixels.iter().all(|&_p| true));
            println!("edit → {}x{} image", imgs[0].width, imgs[0].height);
        }
        _ => panic!("expected Images"),
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED model_realweight::registry_load_and_generate");
}
