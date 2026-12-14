//! One fixed-seed Krea 2 Turbo render with NAG on, shared by the Candle and MLX proof cases.
//! Runs of the same case on two commits compare by `rgb_sha256` and by the retained PNG.

use std::path::Path;

use gen_core::{
    Conditioning, FeatureParams, GenerationOutput, GenerationReport, GenerationRequest, Generator,
    Image, NagConfig, Progress,
};
use sha2::{Digest, Sha256};

const EDGE: u32 = 1024;
const STEPS: u32 = 8;
const SEED: u64 = 1234;
/// `tests/fixtures/iris/dog.jpg` is 1024x2048. This row starts a square crop around the face.
const REFERENCE_TOP: u32 = 420;

/// Runs the request through the backend and returns its report with backend facts to retain.
pub type Execute<'a> = dyn Fn(
        &GenerationRequest,
        &mut dyn FnMut(Progress),
    ) -> gen_core::Result<(GenerationReport, serde_json::Value)>
    + 'a;

pub fn run_text_to_image(generator: &dyn Generator, output: &Path, execute: &Execute<'_>) {
    assert_eq!(generator.descriptor().id, "krea_2_turbo");
    render(
        &text_to_image_request(),
        generator.descriptor().id,
        output,
        execute,
    );
}

pub fn run_edit(generator: &dyn Generator, output: &Path, execute: &Execute<'_>) {
    assert_eq!(generator.descriptor().id, "krea_2_turbo_edit");
    render(&edit_request(), generator.descriptor().id, output, execute);
}

fn text_to_image_request() -> GenerationRequest {
    request(
        "Studio photograph of a single red apple on a vivid blue background.",
        "Vivid blue background, deep cobalt blue wall and blue tabletop.",
        Vec::new(),
    )
}

/// The negative prompt names the rug behind the dog, so the edit and NAG push the same way.
fn edit_request() -> GenerationRequest {
    request(
        "change the background to a snowy mountain landscape",
        "Patterned red and blue rug hanging on an indoor wall.",
        vec![Conditioning::Reference {
            image: reference(),
            strength: None,
        }],
    )
}

fn request(
    prompt: &str,
    negative_prompt: &str,
    conditioning: Vec<Conditioning>,
) -> GenerationRequest {
    GenerationRequest {
        prompt: prompt.into(),
        width: EDGE,
        height: EDGE,
        count: 1,
        steps: Some(STEPS),
        guidance: Some(0.0),
        seed: Some(SEED),
        conditioning,
        features: FeatureParams {
            nag: Some(NagConfig {
                negative_prompt: negative_prompt.into(),
                ..Default::default()
            }),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// The reference has the output size, so the provider does not resample it.
fn reference() -> Image {
    let photo = image::load_from_memory(include_bytes!("../../../../tests/fixtures/iris/dog.jpg"))
        .expect("decode the reference photograph")
        .to_rgb8();
    let square = image::imageops::crop_imm(&photo, 0, REFERENCE_TOP, EDGE, EDGE).to_image();
    assert_eq!(square.dimensions(), (EDGE, EDGE));
    Image {
        width: EDGE,
        height: EDGE,
        pixels: square.into_raw(),
    }
}

fn rgb_sha256(image: &Image) -> String {
    Sha256::digest(&image.pixels)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn render(request: &GenerationRequest, provider: &str, output: &Path, execute: &Execute<'_>) {
    let nag = request.features.nag.as_ref().expect("NAG is on");
    let mut reported_steps = Vec::new();
    let started = std::time::Instant::now();
    let (report, backend) = execute(request, &mut |progress| {
        if let Progress::Step { current, total } = progress {
            assert_eq!(total, STEPS);
            reported_steps.push(current);
        }
    })
    .expect("complete the render");
    let seconds = started.elapsed().as_secs_f64();

    assert_eq!(report.nag, Some(nag.execution_report(STEPS)), "NAG receipt");
    assert!(
        (1..=STEPS).all(|step| reported_steps.contains(&step)),
        "{reported_steps:?}"
    );
    let Some(GenerationOutput::Images(images)) = report.output else {
        panic!("expected image output");
    };
    let [image] = images.as_slice() else {
        panic!("expected exactly one image");
    };
    assert_eq!((image.width, image.height), (EDGE, EDGE));
    assert_eq!(image.pixels.len(), (EDGE * EDGE * 3) as usize);
    let (min, max) = (image.pixels.iter().min(), image.pixels.iter().max());
    assert!(
        max.zip(min).is_some_and(|(max, min)| max - min > 16),
        "degenerate render"
    );

    let reference = request.conditioning.iter().find_map(|item| match item {
        Conditioning::Reference { image, .. } => Some(rgb_sha256(image)),
        _ => None,
    });
    let evidence = serde_json::json!({
        "provider": provider,
        "tier": "q4",
        "prompt": request.prompt,
        "reference_rgb_sha256": reference,
        "width": EDGE,
        "height": EDGE,
        "seed": SEED,
        "steps": STEPS,
        "requested_nag": nag,
        "nag_receipt": report.nag,
        "rgb_sha256": rgb_sha256(image),
        "seconds": seconds,
        "backend": backend,
    });
    std::fs::create_dir_all(output).expect("create the proof artifact directory");
    image::save_buffer(
        output.join("image.png"),
        &image.pixels,
        EDGE,
        EDGE,
        image::ColorType::Rgb8,
    )
    .expect("save the PNG");
    std::fs::write(
        output.join("metrics.json"),
        serde_json::to_vec_pretty(&evidence).expect("serialize the metrics"),
    )
    .expect("save the metrics");
    println!("{evidence}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn completed(request: &GenerationRequest) -> GenerationReport {
        let pixels = (0..EDGE * EDGE * 3).map(|i| (i % 251) as u8).collect();
        let mut report = GenerationReport::from_output(GenerationOutput::Images(vec![Image {
            width: EDGE,
            height: EDGE,
            pixels,
        }]));
        report.nag = request
            .features
            .nag
            .as_ref()
            .map(|nag| nag.execution_report(STEPS));
        report
    }

    /// Renders with a stub backend whose report `alter` changes first.
    fn stub_render(alter: impl Fn(&mut GenerationReport)) -> serde_json::Value {
        let directory = tempfile::tempdir().unwrap();
        render(
            &edit_request(),
            "stub",
            directory.path(),
            &|request, progress| {
                for current in 1..=STEPS {
                    progress(Progress::Step {
                        current,
                        total: STEPS,
                    });
                }
                let mut report = completed(request);
                alter(&mut report);
                Ok((report, serde_json::json!({})))
            },
        );
        let saved = image::open(directory.path().join("image.png"))
            .unwrap()
            .to_rgb8();
        let evidence: serde_json::Value =
            serde_json::from_slice(&std::fs::read(directory.path().join("metrics.json")).unwrap())
                .unwrap();
        let hash: String = Sha256::digest(saved.as_raw())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(evidence["rgb_sha256"], hash);
        evidence
    }

    #[test]
    fn evidence_binds_the_receipt_and_the_saved_pixels() {
        let evidence = stub_render(|_| {});
        assert_eq!(evidence["nag_receipt"]["active_steps"], STEPS);
        assert_eq!(
            evidence["reference_rgb_sha256"],
            rgb_sha256(&reference()).as_str()
        );
    }

    #[test]
    #[should_panic(expected = "NAG receipt")]
    fn a_receipt_for_fewer_steps_is_refused() {
        stub_render(|report| report.nag.as_mut().unwrap().active_steps -= 1);
    }

    #[test]
    #[should_panic(expected = "expected exactly one image")]
    fn a_second_image_is_refused() {
        stub_render(|report| {
            let Some(GenerationOutput::Images(images)) = report.output.as_mut() else {
                unreachable!()
            };
            images.push(images[0].clone());
        });
    }
}
