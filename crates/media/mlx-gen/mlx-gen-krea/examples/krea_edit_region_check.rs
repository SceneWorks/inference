//! Real-weight check of finishing a Krea 2 edit on its region (SW-F412). MANUAL, on Metal, not CI.
//!
//! Loads one edit generator, then renders each case twice at the same seed: as an ordinary
//! whole-frame edit, and with `edit_region`. The finished whole-frame edit shows what the edit really
//! changed, so the region read from the early prediction is compared with the region read from it.
//!
//! `cargo run --release -p mlx-gen-krea --example krea_edit_region_check -- \
//!    <turbo|raw> <snapshot> <identity-edit LoRA> <output dir> <memory cap in GiB> <case file> [steps]`
//!
//! Each line of the case file is `name | source.png[, second.png] | instruction`. With the source
//! `new:WIDTHxHEIGHT:prompt` the picture is rendered first, by the same weights' text-to-image route.
//! A fourth field renders a batch with `edit_region` only: `| 2` renders two images.
//! The run cancels itself through the engine when the process footprint passes the cap, or when a
//! file named `stop` appears in the output directory.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use gen_core_family::krea_edit_region::{find_edit_region, fit_source, unit_pixels};
use mlx_gen::gen_core::imageops::resize_lanczos_u8;
use mlx_gen::gen_core::{
    CancelFlag, Conditioning, EditRegionReport, EditRegionSpec, GenerationOutput,
    GenerationRequest, Generator, LoadSpec, WeightsSource,
};
use mlx_gen::media::Image;
use mlx_gen::sc20686::own_phys_footprint;
use mlx_gen::testing::save_png;
use mlx_gen::{AdapterKind, AdapterSpec};

const GIB: u64 = 1 << 30;
const SEED: u64 = 42;

fn read_picture(path: &str) -> Image {
    let picture = image::open(path)
        .unwrap_or_else(|error| panic!("open {path}: {error}"))
        .to_rgb8();
    let (width, height) = picture.dimensions();
    Image {
        width,
        height,
        pixels: picture.into_raw(),
    }
}

/// Cancel the renders through the engine when the footprint passes `cap` or `stop` appears.
fn guard_memory(cap: u64, stop: PathBuf, cancel: CancelFlag) {
    mlx_rs::memory::set_memory_limit(cap as usize);
    // The app's own limit on freed buffers MLX keeps for reuse.
    mlx_rs::memory::set_cache_limit(2 * GIB as usize);
    std::thread::spawn(move || loop {
        let footprint = own_phys_footprint().map_or(0, |(current, _)| current);
        if footprint > cap || stop.exists() {
            eprintln!("[check] stopping: footprint {} GiB", footprint / GIB);
            cancel.cancel();
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    });
}

fn render(
    generator: &dyn Generator,
    request: &GenerationRequest,
) -> (Vec<Image>, f64, Vec<EditRegionReport>) {
    mlx_rs::memory::reset_peak_memory();
    let started = Instant::now();
    let report = generator
        .generate_with_report(request, &mut |_| {})
        .expect("render");
    let Some(GenerationOutput::Images(images)) = report.output else {
        panic!("expected an image");
    };
    let seconds = started.elapsed().as_secs_f64();
    eprintln!(
        "[check] {seconds:.1} s, MLX peak {:.1} GiB",
        mlx_rs::memory::get_peak_memory() as f64 / GIB as f64
    );
    (images, seconds, report.edit_regions)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [variant, snapshot, lora, out, cap, cases, steps @ ..] = &args[..] else {
        panic!("usage: <turbo|raw> <snapshot> <lora> <output dir> <cap GiB> <case file> [steps]");
    };
    let steps = steps.first().map(|steps| steps.parse().expect("steps"));
    let out = Path::new(out);
    std::fs::create_dir_all(out).expect("output directory");
    let cancel = CancelFlag::new();
    let cap = cap.parse::<u64>().expect("cap in GiB") * GIB;
    guard_memory(cap, out.join("stop"), cancel.clone());

    let base = LoadSpec::new(WeightsSource::Dir(PathBuf::from(snapshot)));
    let cases: Vec<(String, String, String, Option<u32>)> = std::fs::read_to_string(cases)
        .expect("case file")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let parts: Vec<&str> = line.split('|').map(str::trim).collect();
            let (name, source, instruction, batch) = match parts[..] {
                [name, source, instruction] => (name, source, instruction, None),
                [name, source, instruction, batch] => (name, source, instruction, Some(batch)),
                _ => panic!("expected `name | source | instruction [| images]`: {line}"),
            };
            (
                name.into(),
                source.into(),
                instruction.into(),
                batch.map(|count| count.parse().expect("images")),
            )
        })
        .collect();

    // Pictures the cases ask for, rendered before the edit generator loads.
    if cases
        .iter()
        .any(|(_, source, _, _)| source.starts_with("new:"))
    {
        let generator = mlx_gen_krea::load(&base).expect("load text-to-image");
        for (name, source, _, _) in &cases {
            let path = out.join(format!("{name}-source.png"));
            let Some(rest) = source.strip_prefix("new:") else {
                continue;
            };
            if path.exists() {
                continue;
            }
            let (size, prompt) = rest.split_once(':').expect("new:WIDTHxHEIGHT:prompt");
            let (width, height) = size.split_once('x').expect("WIDTHxHEIGHT");
            let request = GenerationRequest {
                prompt: prompt.into(),
                width: width.parse().expect("width"),
                height: height.parse().expect("height"),
                count: 1,
                seed: Some(SEED),
                cancel: cancel.clone(),
                ..Default::default()
            };
            let (picture, seconds, _) = render(generator.as_ref(), &request);
            eprintln!("[check] {name}: source in {seconds:.1} s");
            save_png(&picture[0], &path);
        }
    }
    mlx_gen::memory_probe::clear_cache();

    let spec = base.with_adapters(vec![AdapterSpec::new(
        PathBuf::from(lora),
        1.0,
        AdapterKind::Lora,
    )]);
    let generator = match variant.as_str() {
        "turbo" => mlx_gen_krea::load_turbo_edit(&spec),
        "raw" => mlx_gen_krea::load_edit(&spec),
        other => panic!("unknown variant {other}"),
    }
    .expect("load edit generator");

    for (name, source, instruction, batch) in &cases {
        let mut images: Vec<Image> = if source.starts_with("new:") {
            let path = out.join(format!("{name}-source.png"));
            vec![read_picture(&path.to_string_lossy())]
        } else {
            source
                .split(',')
                .map(|path| read_picture(path.trim()))
                .collect()
        };
        let (width, height) = (images[0].width / 16 * 16, images[0].height / 16 * 16);
        let fitted = fit_source(&images[0], width, height, resize_lanczos_u8).expect("fit source");
        let conditioning = if images.len() == 1 {
            Conditioning::Reference {
                image: images.remove(0),
                strength: None,
            }
        } else {
            Conditioning::MultiReference { images }
        };
        let mut request = GenerationRequest {
            prompt: instruction.clone(),
            width,
            height,
            count: 1,
            seed: Some(SEED),
            conditioning: vec![conditioning],
            steps,
            cancel: cancel.clone(),
            ..Default::default()
        };
        if let Some(count) = batch {
            request.count = *count;
            request.features.edit_region = Some(EditRegionSpec::default());
            let (images, seconds, reports) = render(generator.as_ref(), &request);
            println!("{name}: {seconds:.1} s for {count}");
            for (index, (image, report)) in images.iter().zip(&reports).enumerate() {
                save_png(image, out.join(format!("{name}-region-{index}.png")));
                println!("  image {index}: {report:?}");
            }
            assert_eq!(
                (images.len(), reports.len()),
                (*count as usize, *count as usize)
            );
            continue;
        }
        let (whole, whole_seconds, _) = render(generator.as_ref(), &request);
        let whole = &whole[0];
        save_png(whole, out.join(format!("{name}-whole.png")));
        request.features.edit_region = Some(EditRegionSpec::default());
        let (region, region_seconds, reports) = render(generator.as_ref(), &request);
        save_png(&region[0], out.join(format!("{name}-region.png")));

        let changed = find_edit_region(&unit_pixels(whole), &fitted)
            .expect("read the finished edit")
            .map(|found| found.bounds);
        let peak = own_phys_footprint().map_or(0.0, |(_, peak)| peak as f64 / GIB as f64);
        println!(
            "{name}: whole {whole_seconds:.1} s, region {region_seconds:.1} s, {:.2}x; peak {peak:.1} GiB\n  read early: {:?}\n  finished whole-frame edit: {changed:?}",
            whole_seconds / region_seconds,
            reports.first()
        );
    }
}
