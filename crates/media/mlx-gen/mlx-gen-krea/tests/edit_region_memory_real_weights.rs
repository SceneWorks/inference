//! A Krea 2 Turbo edit that finishes on its region needs no more memory than the ordinary edit
//! (SW-7696): the q4 tier and edit LoRA the app installs, staged alone and with every memory lever,
//! which is the least memory this edit can run in. The source is the photograph of a dog the Candle
//! proof edits.

use std::path::PathBuf;
use std::time::Instant;

use mlx_gen::gen_core::{
    Conditioning, EditRegionReport, EditRegionSpec, GenerationMemory, GenerationOutput,
    GenerationRequest, Generator, TransformerComponent, WholeFrameReason,
};
use mlx_gen::media::Image;
use mlx_gen::testing::save_png;
use mlx_gen::{AdapterKind, AdapterSpec, LoadShape, LoadSpec, OffloadPolicy, WeightsSource};
use mlx_gen_krea::block_memory_strategy::{
    ATTENTION_CHUNK_SIZE, DECODE_OVERLAP, DECODE_TILE_EDGE, TRANSFORMER_WINDOW_SIZE,
};
use mlx_rs::memory::{clear_cache, get_peak_memory, reset_peak_memory, set_cache_limit};

const EDGE: u32 = 1024;
const LOCAL: &str = "Add a small red bow tie at the dog's neck.";
const WHOLE_SCENE: &str = "Change the scene to a dark moonlit night outdoors in heavy snow.";
/// The region's latents and embedded references, which it holds beside the whole frame's: at most
/// two references of 4096 tokens, 6144 wide in bf16, is 96 MiB.
const REGION_STATE: usize = 128 << 20;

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

/// The most memory a render used, and what its last stage, the final decode, used.
#[derive(Clone, Copy, Debug)]
struct Peak {
    whole: usize,
    decode: usize,
}

/// The edit, ordinary or finished on its region.
fn render(
    name: &str,
    generator: &dyn Generator,
    (prompt, sources): (&str, &[Image]),
    memory: GenerationMemory,
    region: Option<EditRegionSpec>,
) -> (Image, Vec<EditRegionReport>, Peak) {
    let mut request = GenerationRequest {
        prompt: prompt.into(),
        width: EDGE,
        height: EDGE,
        count: 1,
        seed: Some(1234),
        conditioning: vec![Conditioning::MultiReference {
            images: sources.to_vec(),
        }],
        memory: Some(memory),
        ..Default::default()
    };
    request.features.edit_region = region;
    let output = env_path("MODEL_PROOF_OUTPUT_DIR");
    std::fs::create_dir_all(&output).expect("create the proof artifact directory");
    clear_cache();
    reset_peak_memory();
    let started = Instant::now();
    let mut stages = Vec::new();
    let report = generator
        .generate_with_report(&request, &mut |progress| {
            stages.push((format!("{progress:?}"), get_peak_memory()));
            reset_peak_memory();
        })
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let decode = get_peak_memory();
    let whole = stages
        .iter()
        .fold(decode, |peak, (_, stage)| peak.max(*stage));
    println!(
        "{name}: {:.1} s, peak {whole} bytes, {:?}",
        started.elapsed().as_secs_f64(),
        report.edit_regions
    );
    for (until, stage) in &stages {
        println!("{name}: {stage} bytes until {until}");
    }
    println!("{name}: {decode} bytes until the end");
    let Some(GenerationOutput::Images(mut images)) = report.output else {
        panic!("{name}: expected an image");
    };
    assert_eq!(images.len(), 1, "{name}");
    let image = images.remove(0);
    save_png(&image, output.join(format!("{name}.png")));
    (image, report.edit_regions, Peak { whole, decode })
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_region_edit_fits_where_the_ordinary_edit_does() {
    // The app's limit. Without one, MLX keeps the VAE's freed buffers: 42 GiB held, 13 in use.
    set_cache_limit(2 << 30);
    let spec = LoadSpec::new(WeightsSource::Dir(env_path("KREA_TURBO_DIR")))
        .with_adapters(vec![AdapterSpec::new(
            env_path("KREA_EDIT_LORA"),
            1.0,
            AdapterKind::Lora,
        )])
        .with_offload_policy(OffloadPolicy::Sequential)
        .with_load_shape(LoadShape::DeferredMaterialization);
    let generator = mlx_gen_krea::load_turbo_edit(&spec).expect("load Krea 2 Turbo Edit");
    let generator = generator.as_ref();
    let staged = GenerationMemory {
        stage_residency: true,
        ..Default::default()
    };
    let least = GenerationMemory {
        tile_vae_decode: true,
        decode_tile_edge: Some(DECODE_TILE_EDGE),
        decode_overlap: Some(DECODE_OVERLAP),
        chunk_attention: true,
        attention_chunk_size: Some(ATTENTION_CHUNK_SIZE),
        stream_transformer_blocks: true,
        transformer_window_size: Some(TRANSFORMER_WINDOW_SIZE),
        transformer_window_component: Some(TransformerComponent::Dit),
        ..staged
    };
    let local = Some(EditRegionSpec::default());
    // Nothing is too large, so an edit of the whole scene finishes on a crop of nearly all of it.
    let largest = Some(EditRegionSpec {
        max_share: 1.0,
        ..EditRegionSpec::default()
    });
    let source = photograph(420, EDGE, EDGE);
    let pair = [source.clone(), photograph(0, 700, 1500)];

    let mut levels = Vec::new();
    for (level, memory) in [("staged", staged), ("least", least)] {
        let name = |kind: &str| format!("{level}-{kind}");
        let edit = (LOCAL, &pair[..]);
        let (_, none, ordinary) = render(&name("ordinary"), generator, edit, memory, None);
        assert!(none.is_empty());
        let (image, reports, region) = render(&name("region"), generator, edit, memory, local);
        let [EditRegionReport::Region {
            x,
            y,
            width,
            height,
            ..
        }] = reports[..]
        else {
            panic!("{level}: a local edit must finish on its region, got {reports:?}");
        };
        for (at, (got, kept)) in image.pixels.iter().zip(&source.pixels).enumerate() {
            let (column, row) = (at as u32 / 3 % EDGE, at as u32 / 3 / EDGE);
            let inside = (x..x + width).contains(&column) && (y..y + height).contains(&row);
            assert!(
                inside || got == kept,
                "{level}: ({column}, {row}) is outside the region"
            );
        }
        let edit = (WHOLE_SCENE, &pair[..]);
        let (_, reports, widest) = render(&name("widest"), generator, edit, memory, largest);
        assert!(
            matches!(reports[..], [EditRegionReport::Region { .. }]),
            "{level}: {reports:?}"
        );
        levels.push((level, ordinary, region, widest));
    }

    // Read twice, then finished on the whole frame.
    let scene = (WHOLE_SCENE, &pair[..1]);
    let (whole, _, ordinary) = render("least-scene-ordinary", generator, scene, least, None);
    let (fallback, reports, peak) = render("least-scene-region", generator, scene, least, local);
    assert!(
        matches!(
            reports[..],
            [EditRegionReport::WholeFrame {
                reason: WholeFrameReason::RegionTooLarge,
                ..
            }]
        ),
        "{reports:?}"
    );
    assert_eq!(
        fallback.pixels, whole.pixels,
        "the fallback is the ordinary edit"
    );
    levels.push(("fallback", ordinary, peak, peak));

    println!("{levels:#?}");
    // Tiles, so the levers were really on.
    assert!(levels[1].1.decode < levels[0].1.decode);
    for (level, ordinary, region, widest) in levels {
        for peak in [region, widest] {
            assert!(
                peak.whole <= ordinary.whole + REGION_STATE,
                "{level}: {peak:?}, ordinary {ordinary:?}"
            );
        }
    }
    #[cfg(target_os = "macos")]
    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED edit_region_memory_real_weights::a_region_edit_fits_where_the_ordinary_edit_does");
}
