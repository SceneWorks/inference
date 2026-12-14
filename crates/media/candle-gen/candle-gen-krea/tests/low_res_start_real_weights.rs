//! `low_res_start` on real Krea 2 Turbo weights: one fixed-seed 1664x2496 render of the full schedule
//! and one that runs steps 0..4 of 8 at half size, with the wall time of both.
//!
//! The scene is a dark silhouette against a plain sky, where a switch that comes too late leaves a
//! visible ghost outline; inspect the saved images. `KREA_IMPORTED_DIT` selects an imported
//! fine-tune, with `KREA_TURBO_DIR` as its companion snapshot.
//!
//! ```sh
//! KREA_TURBO_DIR=<snapshot>/bf16 [KREA_IMPORTED_DIT=<checkpoint>] KREA_SMOKE_ARTIFACT_DIR=<out> \
//!   cargo test -p candle-gen-krea --release --features cuda,flash-attn,model-inference-proof \
//!   --test integration low_res_start_real_weights:: -- --ignored --nocapture --test-threads=1
//! ```

use std::path::PathBuf;
use std::time::{Duration, Instant};

use candle_gen::gen_core::{
    FeatureParams, GenerationOutput, GenerationRequest, Generator, Image, LoadSpec,
    LowResStartSpec, WeightsSource,
};

const PROMPT: &str = "Full-body photograph of a woman in her thirties wearing a green raincoat, \
     jeans and boots, walking a spaniel on a pebble beach, looking at the camera, windy overcast day.";
const SIZE: (u32, u32) = (1664, 2496);

fn load() -> Box<dyn Generator> {
    let snapshot = PathBuf::from(std::env::var_os("KREA_TURBO_DIR").expect("set KREA_TURBO_DIR"));
    match std::env::var_os("KREA_IMPORTED_DIT") {
        Some(dit) => candle_gen_krea::load_from_native_dit_file(
            PathBuf::from(dit),
            snapshot,
            &[],
            candle_gen_krea::descriptor(),
        ),
        None => candle_gen_krea::provider_registry()
            .unwrap()
            .load("krea_2_turbo", &LoadSpec::new(WeightsSource::Dir(snapshot))),
    }
    .expect("load Krea 2 Turbo")
}

fn render(
    generator: &dyn Generator,
    (width, height): (u32, u32),
    low_res_start: Option<LowResStartSpec>,
) -> (Image, Duration) {
    let request = GenerationRequest {
        prompt: PROMPT.into(),
        width,
        height,
        seed: Some(11),
        steps: Some(8),
        features: FeatureParams {
            low_res_start,
            ..Default::default()
        },
        ..Default::default()
    };
    let start = Instant::now();
    let output = generator.generate(&request, &mut |_| {}).expect("generate");
    let elapsed = start.elapsed();
    let GenerationOutput::Images(mut images) = output else {
        panic!("expected images");
    };
    let image = images.pop().expect("one image");
    assert_eq!((image.width, image.height), (width, height));
    (image, elapsed)
}

fn save(image: &Image, name: &str) {
    let dir = std::env::var_os("KREA_SMOKE_ARTIFACT_DIR")
        .map_or_else(std::env::temp_dir, PathBuf::from)
        .join("krea_low_res_start");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.png"));
    image::save_buffer(
        &path,
        &image.pixels,
        image.width,
        image.height,
        image::ExtendedColorType::Rgb8,
    )
    .unwrap();
    eprintln!("  saved {}", path.display());
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn krea_turbo_low_res_start_is_faster_at_full_output_size() {
    let generator = load();
    // Load and kernel warm-up stay out of the timed renders.
    render(generator.as_ref(), (512, 512), None);
    let (full, full_time) = render(generator.as_ref(), SIZE, None);
    save(&full, "full");
    let half = LowResStartSpec::new(4, Some(0.5));
    let (low, low_time) = render(generator.as_ref(), SIZE, Some(half));
    save(&low, "low_res_start");
    eprintln!("[krea low_res_start] full {full_time:.2?}, 4 of 8 at half size {low_time:.2?}");
    assert_ne!(
        full.pixels, low.pixels,
        "low_res_start must reach the denoise"
    );
    assert!(
        low_time < full_time,
        "low_res_start must be faster: {low_time:.2?} vs {full_time:.2?}"
    );
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED low_res_start_real_weights::krea_turbo_low_res_start_is_faster_at_full_output_size"
    );
}
