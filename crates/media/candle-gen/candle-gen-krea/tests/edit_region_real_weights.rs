//! Krea 2 edits that finish on the region they change, on real weights (SW-7695): the q8 tiers and
//! edit LoRA the app installs, editing the checked-in photograph of a dog in front of a rug.
#![cfg(all(feature = "cuda", feature = "model-inference-proof"))]

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_gen::gen_core::{
    AdapterKind, AdapterSpec, Conditioning, EditRegionReport, EditRegionSpec, GenerationMemory,
    GenerationOutput, GenerationRequest, Generator, Image, LoadSpec, WeightsSource,
    WholeFrameReason,
};
use candle_gen::testkit::{cuda_mempool_used_high_bytes, reset_cuda_mempool_high_water};

const EDGE: u32 = 1024;
const LOCAL: &str = "Add a small red bow tie at the dog's neck.";
const WHOLE_SCENE: &str = "Change the scene to a dark moonlit night outdoors in heavy snow.";

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

/// Part of the 1024x2048 photograph, from row `top`.
fn photograph(top: u32, width: u32, height: u32) -> Image {
    let photo =
        image::load_from_memory(include_bytes!("../../../../../tests/fixtures/iris/dog.jpg"))
            .expect("decode the photograph")
            .to_rgb8();
    let part = image::imageops::crop_imm(&photo, 0, top, width, height).to_image();
    assert_eq!(part.dimensions(), (width, height));
    Image {
        width,
        height,
        pixels: part.into_raw(),
    }
}

/// The square around the dog's face, already at the output size.
fn source() -> Image {
    photograph(420, EDGE, EDGE)
}

fn edit_lora() -> AdapterSpec {
    AdapterSpec::new(env_path("KREA_EDIT_LORA"), 1.0, AdapterKind::Lora)
}

fn tier(directory: &str) -> LoadSpec {
    LoadSpec::new(WeightsSource::Dir(env_path(directory))).with_adapters(vec![edit_lora()])
}

fn request(prompt: &str, sources: Vec<Image>) -> GenerationRequest {
    GenerationRequest {
        prompt: prompt.into(),
        width: EDGE,
        height: EDGE,
        count: 1,
        seed: Some(1234),
        conditioning: vec![Conditioning::MultiReference { images: sources }],
        ..Default::default()
    }
}

fn with_region(request: &GenerationRequest) -> GenerationRequest {
    let mut request = request.clone();
    request.features.edit_region = Some(EditRegionSpec::default());
    request
}

struct Rendered {
    images: Vec<Image>,
    regions: Vec<EditRegionReport>,
    seconds: f64,
    peak: u64,
}

fn render(name: &str, generator: &dyn Generator, request: &GenerationRequest) -> Rendered {
    let output = env_path("MODEL_PROOF_OUTPUT_DIR");
    std::fs::create_dir_all(&output).expect("create the proof artifact directory");
    assert!(reset_cuda_mempool_high_water(0));
    let started = Instant::now();
    let report = generator
        .generate_with_report(request, &mut |_| {})
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let seconds = started.elapsed().as_secs_f64();
    let Some(GenerationOutput::Images(images)) = report.output else {
        panic!("{name}: expected images");
    };
    let peak = cuda_mempool_used_high_bytes(0).expect("the CUDA pool reports its peak");
    println!(
        "{name}: {seconds:.1} s, peak {peak} bytes, {:?}",
        report.edit_regions
    );
    assert_eq!(images.len(), request.count as usize);
    for (index, image) in images.iter().enumerate() {
        save(&output, &format!("{name}-{index}.png"), image);
    }
    Rendered {
        images,
        regions: report.edit_regions,
        seconds,
        peak,
    }
}

fn save(output: &Path, name: &str, image: &Image) {
    image::save_buffer(
        output.join(name),
        &image.pixels,
        image.width,
        image.height,
        image::ColorType::Rgb8,
    )
    .expect("save the PNG");
}

/// Every image finished on a region, changed inside it and kept the source outside it.
fn assert_regions(name: &str, rendered: &Rendered, source: &Image) {
    assert_eq!(rendered.images.len(), rendered.regions.len(), "{name}");
    for (image, report) in rendered.images.iter().zip(&rendered.regions) {
        let EditRegionReport::Region {
            x,
            y,
            width,
            height,
            ..
        } = *report
        else {
            panic!("{name}: a local edit must finish on its region, got {report:?}");
        };
        let mut changed = 0;
        for (at, (got, kept)) in image.pixels.iter().zip(&source.pixels).enumerate() {
            let (column, row) = (at as u32 / 3 % EDGE, at as u32 / 3 / EDGE);
            if (x..x + width).contains(&column) && (y..y + height).contains(&row) {
                changed += usize::from(got.abs_diff(*kept) > 32);
            } else {
                assert_eq!(got, kept, "{name}: ({column}, {row}) is outside the region");
            }
        }
        assert!(changed > 1000, "{name}: the region kept the source");
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn turbo_edits_finish_on_their_region() {
    let source = source();
    let local = request(LOCAL, vec![source.clone()]);
    let pair = request(LOCAL, vec![source.clone(), photograph(0, 700, 1500)]);
    let load = || {
        candle_gen_krea::load_turbo_edit(&tier("KREA_TURBO_DIR")).expect("load Krea 2 Turbo Edit")
    };

    let resident = load();
    let first = render("turbo-region", resident.as_ref(), &with_region(&local));
    assert_regions("resident", &first, &source);
    let ordinary = render("turbo-ordinary", resident.as_ref(), &local);
    assert!(ordinary.regions.is_empty());
    // The first render also paid for the load.
    let warm = render("turbo-warm-region", resident.as_ref(), &with_region(&local));
    assert_eq!(warm.images[0].pixels, first.images[0].pixels);
    println!("turbo speedup: {:.2}x", ordinary.seconds / warm.seconds);

    let mut batch = with_region(&local);
    batch.count = 2;
    let batch = render("turbo-batch", resident.as_ref(), &batch);
    assert_regions("batch", &batch, &source);
    assert_eq!(batch.images[0].pixels, first.images[0].pixels);

    let both = render(
        "turbo-two-references",
        resident.as_ref(),
        &with_region(&pair),
    );
    assert_regions("two references", &both, &source);

    let scene = request(WHOLE_SCENE, vec![source.clone()]);
    let whole = render("turbo-scene-ordinary", resident.as_ref(), &scene);
    let fallback = render(
        "turbo-scene-region",
        resident.as_ref(),
        &with_region(&scene),
    );
    assert!(
        matches!(
            fallback.regions[..],
            [EditRegionReport::WholeFrame {
                reason: WholeFrameReason::RegionTooLarge,
                ..
            }]
        ),
        "{:?}",
        fallback.regions
    );
    assert_eq!(
        fallback.images[0].pixels, whole.images[0].pixels,
        "the fallback is the ordinary edit"
    );
    drop(resident);

    // The request, not the load, asks for sequential residency: the text encoder leaves before the
    // transformer loads, which the lower peak shows.
    let sequential = load();
    for (name, request, expected) in [
        ("turbo-sequential-region", &local, &first),
        ("turbo-sequential-two-references", &pair, &both),
    ] {
        let mut staged = with_region(request);
        staged.memory = Some(GenerationMemory {
            stage_residency: true,
            ..Default::default()
        });
        let staged = render(name, sequential.as_ref(), &staged);
        assert_regions(name, &staged, &source);
        assert_eq!(staged.regions, expected.regions, "{name}");
        assert_eq!(staged.images[0].pixels, expected.images[0].pixels, "{name}");
        assert!(staged.peak < expected.peak, "{name}: not sequential");
    }
    println!("\nMODEL_INFERENCE_BODY_COMPLETED edit_region_real_weights::turbo_edits_finish_on_their_region");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_raw_edit_finishes_on_its_region() {
    let source = source();
    let generator =
        candle_gen_krea::load_edit(&tier("KREA_RAW_DIR")).expect("load Krea 2 Raw Edit");
    let mut local = request(LOCAL, vec![source.clone()]);
    local.steps = Some(28);
    let ordinary = render("raw-ordinary", generator.as_ref(), &local);
    let region = render("raw-region", generator.as_ref(), &with_region(&local));
    assert_regions("raw", &region, &source);
    println!("raw speedup: {:.2}x", ordinary.seconds / region.seconds);
    println!("\nMODEL_INFERENCE_BODY_COMPLETED edit_region_real_weights::a_raw_edit_finishes_on_its_region");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn an_imported_checkpoint_edit_finishes_on_its_region() {
    let source = source();
    let generator = candle_gen_krea::load_from_native_dit_file(
        env_path("KREA_IMPORTED_DIT"),
        env_path("KREA_BASE_SNAPSHOT"),
        &[edit_lora()],
        candle_gen_krea::turbo_edit_descriptor(),
    )
    .expect("load the imported Krea 2 Turbo checkpoint");
    for (name, sources) in [
        ("one-reference", vec![source.clone()]),
        (
            "two-references",
            vec![source.clone(), photograph(0, 700, 1500)],
        ),
    ] {
        let region = render(
            &format!("imported-{name}"),
            generator.as_ref(),
            &with_region(&request(LOCAL, sources)),
        );
        assert_regions(name, &region, &source);
    }
    println!("\nMODEL_INFERENCE_BODY_COMPLETED edit_region_real_weights::an_imported_checkpoint_edit_finishes_on_its_region");
}
