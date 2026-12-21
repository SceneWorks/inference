//! SCRATCH (not committed): bounded real-weight MOSS edit render per newly allowed control.
use candle_gen::{candle_core::Device, gen_core::*};
use candle_gen_moss_image::MossImageGenerator;
use gen_core_moss_image::moss_image::*;
use std::path::{Path, PathBuf};

const HUB: &str = "E:/huggingface/hub";
fn snap(repo: &str, rev: &str) -> PathBuf {
    PathBuf::from(HUB)
        .join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots")
        .join(rev)
}
fn save(out: &Path, name: &str, image: &Image) {
    image::RgbImage::from_raw(image.width, image.height, image.pixels.clone())
        .unwrap()
        .save(out.join(format!("{name}.png")))
        .unwrap();
}

fn main() {
    let out = PathBuf::from(std::env::var("OUT").expect("OUT"));
    std::fs::create_dir_all(&out).unwrap();
    let only: Option<Vec<String>> = std::env::var("ONLY")
        .ok()
        .map(|v| v.split(',').map(str::to_owned).collect());
    let sft = snap(SFT_REPO, SFT_REVISION);
    let mut spec = LoadSpec::new(WeightsSource::Dir(sft.clone()));
    let dmd = snap(DMD_REPO, DMD_REVISION);
    let turbo4 = snap(TURBO4_REPO, TURBO4_REVISION);
    let dmd2 = snap(DMD2_REPO, DMD2_REVISION);
    for (id, source) in [
        (
            moss_image_edit::EDIT_COMPONENT,
            WeightsSource::Dir(snap(
                moss_image_edit::EDIT_REPOSITORY,
                moss_image_edit::EDIT_REVISION,
            )),
        ),
        (
            DMD_LORA_COMPONENT,
            WeightsSource::File(dmd.join("lora.safetensors")),
        ),
        (
            TURBO4_LORA_COMPONENT,
            WeightsSource::File(turbo4.join(TURBO4_LORA_FILE)),
        ),
        (
            TURBO4_TRANSFORMER_COMPONENT,
            WeightsSource::Dir(turbo4.clone()),
        ),
        (
            DMD2_LORA_COMPONENT,
            WeightsSource::File(dmd2.join(DMD2_LORA_FILE)),
        ),
    ] {
        spec.components.insert(id.into(), source);
    }
    let generator = MossImageGenerator::load_on_device(
        MossImageVariant::Sft,
        &spec,
        Device::new_cuda(0).unwrap(),
    )
    .unwrap();
    let size = 1024;
    // The reference: MOSS text-to-image with the 8-step LoRA.
    let reference_path = out.join("reference.png");
    let reference = if reference_path.exists() {
        let img = image::open(&reference_path).unwrap().to_rgb8();
        Image {
            width: img.width(),
            height: img.height(),
            pixels: img.into_raw(),
        }
    } else {
        let mut req = GenerationRequest {
            prompt: "A studio photograph of a red ceramic teapot on a rustic wooden table, soft window light, detailed".into(),
            width: size,
            height: size,
            seed: Some(4242),
            ..Default::default()
        };
        req.extensions.moss_image_mut().options = Some(MossImageOptions {
            acceleration: MossImageAcceleration::Turbo8Bf16,
            ..Default::default()
        });
        let run = generator.generate_with_report(&req, &mut |_| {}).unwrap();
        let GenerationOutput::Images(mut images) = run.output.unwrap() else {
            panic!("images")
        };
        let image = images.remove(0);
        save(&out, "reference", &image);
        image
    };
    let slg = || MossSkipLayerGuidance {
        layers: vec![7, 8, 9],
        scale: 2.0,
        start: 0.01,
        stop: 0.5,
    };
    type Adjust = Box<dyn Fn(&mut GenerationRequest)>;
    let accel = |mode: MossImageAcceleration| -> Adjust {
        Box::new(move |r: &mut GenerationRequest| {
            r.extensions.moss_image_mut().options = Some(MossImageOptions {
                acceleration: mode,
                ..Default::default()
            })
        })
    };
    let cases: Vec<(&str, Adjust)> = vec![
        ("00-default", Box::new(|_| {})),
        (
            "01-slg",
            Box::new(move |r| {
                r.extensions.moss_image_mut().options = Some(MossImageOptions {
                    slg: Some(slg()),
                    ..Default::default()
                })
            }),
        ),
        (
            "02-uncond-skip-22",
            Box::new(|r| {
                r.extensions.moss_image_mut().options = Some(MossImageOptions {
                    uncond_skip_layers: Some(vec![22]),
                    ..Default::default()
                })
            }),
        ),
        (
            "10-uncond-skip-22-window",
            Box::new(|r| {
                r.extensions.moss_image_mut().options = Some(MossImageOptions {
                    uncond_skip_layers: Some(vec![22]),
                    uncond_skip_start: Some(0.0),
                    uncond_skip_stop: Some(0.5),
                    ..Default::default()
                })
            }),
        ),
        (
            "03-er_sde-simple",
            Box::new(|r| {
                r.sampler = Some("er_sde".into());
                r.scheduler = Some("simple".into());
            }),
        ),
        ("04-turbo8-bf16", accel(MossImageAcceleration::Turbo8Bf16)),
        ("05-turbo8-fp32", accel(MossImageAcceleration::Turbo8Fp32)),
        ("06-turbo4-bf16", accel(MossImageAcceleration::Turbo4Bf16)),
        ("07-turbo4-fp32", accel(MossImageAcceleration::Turbo4Fp32)),
        ("08-dmd2-bf16", accel(MossImageAcceleration::Dmd2Bf16)),
        (
            "09-turbo8-cfg3-slg",
            Box::new(move |r| {
                r.guidance = Some(3.0);
                r.negative_prompt = Some("blurry, low quality".into());
                r.extensions.moss_image_mut().options = Some(MossImageOptions {
                    acceleration: MossImageAcceleration::Turbo8Bf16,
                    slg: Some(slg()),
                    ..Default::default()
                })
            }),
        ),
    ];
    for (name, adjust) in cases {
        if only
            .as_ref()
            .is_some_and(|o| !o.iter().any(|n| name.starts_with(n.as_str())))
        {
            continue;
        }
        let mut req = GenerationRequest {
            prompt: "Make the teapot bright blue and add a lit white candle beside it".into(),
            width: size,
            height: size,
            seed: Some(7),
            ..Default::default()
        };
        adjust(&mut req);
        req.extensions.moss_image_mut().edit = Some(moss_image_edit::MossImageEditRequest {
            references: vec![reference.clone()],
            ..Default::default()
        });
        let started = std::time::Instant::now();
        let result = generator.generate_with_report(&req, &mut |_| {});
        match result {
            Ok(run) => {
                let report = run.moss_image_edit_report().cloned();
                let GenerationOutput::Images(images) = run.output.unwrap() else {
                    panic!("images")
                };
                save(&out, name, &images[0]);
                if let Some(report) = report {
                    std::fs::write(
                        out.join(format!("{name}.receipt.json")),
                        serde_json::to_vec_pretty(&report).unwrap(),
                    )
                    .unwrap();
                    let r = &report.base.data().resolved;
                    println!(
                        "{name}: ok {:.1}s accel={:?} steps={} cfg={} shift={} sampler={:?} scheduler={:?} uncond_skip={:?} slg={:?} adapters={}",
                        started.elapsed().as_secs_f32(),
                        r.acceleration,
                        r.steps,
                        r.guidance,
                        r.shift,
                        r.sampler,
                        r.scheduler,
                        r.uncond_skip_layers,
                        r.slg.as_ref().map(|s| (&s.layers, s.scale)),
                        report.base.data().adapter_reports.len()
                    );
                } else {
                    println!("{name}: ok (no receipt)");
                }
            }
            Err(e) => println!("{name}: ERROR {e}"),
        }
    }
}
