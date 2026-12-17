//! One fixed-seed 1024x1024 render per case, with NAG on or off, shared by the Candle and MLX proof
//! cases of every model that has them. Runs of a case on two commits, or of two cases that differ
//! only in NAG or in a backend variant, compare by `rgb_sha256`, the retained PNG and the timings.

use std::path::{Path, PathBuf};
use std::time::Instant;

use gen_core::{
    Conditioning, FeatureParams, GenerationOutput, GenerationReport, GenerationRequest, Generator,
    Image, LoadPhase, LoadSpec, NagConfig, Progress, Quant, WeightsSource,
};
use gen_core_h3::h3_image_tier::{DIT_DIR, TEXT_ENCODER_DIR};
use sha2::{Digest, Sha256};

const EDGE: u32 = 1024;
const SEED: u64 = 1234;
/// `tests/fixtures/iris/dog.jpg` is 1024x2048. This row starts a square crop around the face.
const REFERENCE_TOP: u32 = 420;

/// One render. A case with `nag: false` is the same request without its NAG config.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    /// The provider id the loaded generator must report.
    pub provider: &'static str,
    /// The weight tier the proof test loads; recorded, not read.
    pub tier: &'static str,
    pub steps: u32,
    pub guidance: Option<f32>,
    pub prompt: &'static str,
    pub negative_prompt: &'static str,
    /// Edit the checked-in reference photograph instead of generating from text alone.
    pub edit: bool,
    pub nag: bool,
    /// NAG `(phi, alpha)` in place of the defaults; `tau` keeps its default.
    pub nag_strength: Option<(f32, f32)>,
}

pub const KREA_TEXT_TO_IMAGE: Case = Case {
    provider: "krea_2_turbo",
    tier: "q4",
    steps: 8,
    guidance: Some(0.0),
    prompt: "Studio photograph of a single red apple on a vivid blue background.",
    negative_prompt: "Vivid blue background, deep cobalt blue wall and blue tabletop.",
    edit: false,
    nag: true,
    nag_strength: None,
};

/// The negative prompt names the rug behind the dog, so the edit and NAG push the same way.
pub const KREA_EDIT: Case = Case {
    provider: "krea_2_turbo_edit",
    prompt: "change the background to a snowy mountain landscape",
    negative_prompt: "Patterned red and blue rug hanging on an indoor wall.",
    edit: true,
    ..KREA_TEXT_TO_IMAGE
};

/// MiniMax-H3-Image runs its six distilled steps without CFG. The negative prompt names a detail the
/// prompt does not ask for but the render without NAG has, so suppression shows as its absence
/// rather than as a fight with the prompt.
pub const H3_IMAGE_TEXT_TO_IMAGE: Case = Case {
    provider: "minimax_h3_image",
    tier: "q4",
    steps: 6,
    guidance: None,
    negative_prompt: "The apple's brown stem.",
    ..KREA_TEXT_TO_IMAGE
};

/// The edit puts the dog on a beach. The negative prompt names the footprints that the render
/// without NAG leaves in the sand and the prompt does not ask for.
pub const H3_IMAGE_EDIT: Case = Case {
    prompt: "Place the dog from <Picture 1> on a sunny beach, with blue ocean waves behind it.",
    negative_prompt: "Footprints in the sand.",
    edit: true,
    ..H3_IMAGE_TEXT_TO_IMAGE
};

/// The q4 MiniMax-H3-Image load of both backends, from the directories the proof stages: the image
/// snapshot's `vae_diffusers/` and `tokenizer/`, its packed q4 DiT and MiniMax-H3's own q4 text
/// encoder. Both snapshot folders are staged into one snapshot root, the load's root.
pub fn h3_image_q4_spec() -> LoadSpec {
    let staged = |name: &str| {
        PathBuf::from(
            std::env::var_os(name).unwrap_or_else(|| panic!("set {name} to its pinned directory")),
        )
    };
    let vae = staged("MINIMAX_H3_IMAGE_VAE");
    let root = vae.parent().expect("vae_diffusers/ is in a snapshot");
    assert_eq!(staged("MINIMAX_H3_IMAGE_TOKENIZER"), root.join("tokenizer"));
    let mut spec = LoadSpec::new(WeightsSource::Dir(root.to_path_buf())).with_quant(Quant::Q4);
    spec.components.insert(
        DIT_DIR.into(),
        WeightsSource::Dir(staged("MINIMAX_H3_IMAGE_Q4_DIT")),
    );
    spec.components.insert(
        TEXT_ENCODER_DIR.into(),
        WeightsSource::Dir(staged("MINIMAX_H3_Q4_TEXT_ENCODER")),
    );
    spec
}

/// What the backend measured around one generation.
pub struct Measured {
    pub report: GenerationReport,
    /// Peak of live device allocations during the generation, as the backend counts them.
    pub peak_memory_bytes: Option<u64>,
    /// Other backend facts to retain.
    pub facts: serde_json::Value,
}

/// Runs the request through the backend.
pub type Execute<'a> =
    dyn Fn(&GenerationRequest, &mut dyn FnMut(Progress)) -> gen_core::Result<Measured> + 'a;

/// Seconds since the render started at each progress event the timings read.
#[derive(Default)]
struct Timeline {
    steps: Vec<(u32, f64)>,
    /// `(start, end)` of each prompt encoding, in order.
    encodes: Vec<(f64, Option<f64>)>,
}

impl Timeline {
    fn observe(&mut self, at: f64, progress: &Progress) {
        match progress {
            Progress::Step { current, .. } => self.steps.push((*current, at)),
            Progress::Loading(LoadPhase::EncodingPrompt) => self.encodes.push((at, None)),
            Progress::PromptEncodingComplete => {
                if let Some((_, end @ None)) = self.encodes.last_mut() {
                    *end = Some(at);
                }
            }
            _ => {}
        }
    }

    /// The mean gap, in seconds, between consecutive step completions. The first step is not in
    /// it: its start cannot be told apart from the model load before it.
    fn mean_step_gap(&self) -> f64 {
        let (first, last) = (self.steps[0], self.steps[self.steps.len() - 1]);
        (last.1 - first.1) / f64::from(last.0 - first.0)
    }

    /// How long each prompt encoding took, in seconds.
    fn encodes(&self) -> Vec<f64> {
        self.encodes
            .iter()
            .map(|&(start, end)| end.expect("every prompt encoding completes") - start)
            .collect()
    }
}

pub fn run(case: &Case, generator: &dyn Generator, output: &Path, execute: &Execute<'_>) {
    assert_eq!(generator.descriptor().id, case.provider);
    render(case, output, execute);
}

fn render(case: &Case, output: &Path, execute: &Execute<'_>) {
    let request = request(case);
    let started = Instant::now();
    let mut timeline = Timeline::default();
    let measured = execute(&request, &mut |progress| {
        if let Progress::Step { total, .. } = progress {
            assert_eq!(total, case.steps);
        }
        timeline.observe(started.elapsed().as_secs_f64(), &progress);
    })
    .expect("complete the render");
    let seconds = started.elapsed().as_secs_f64();
    let report = measured.report;

    assert_eq!(
        report.nag,
        request
            .features
            .nag
            .as_ref()
            .map(|nag| nag.execution_report(case.steps)),
        "NAG receipt"
    );
    let reported: Vec<u32> = timeline.steps.iter().map(|&(step, _)| step).collect();
    assert_eq!(
        reported,
        (1..=case.steps).collect::<Vec<_>>(),
        "every step once, in order"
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

    let encodes = timeline.encodes();
    // A NAG request encodes its negative prompt second, as a prompt encoding of its own.
    let negative_encode_seconds = (case.nag && encodes.len() == 2).then(|| encodes[1]);
    let reference = request.conditioning.iter().find_map(|item| match item {
        Conditioning::Reference { image, .. } => Some(rgb_sha256(&image.pixels)),
        _ => None,
    });
    let evidence = serde_json::json!({
        "provider": case.provider,
        "tier": case.tier,
        "prompt": request.prompt,
        "reference_rgb_sha256": reference,
        "width": EDGE,
        "height": EDGE,
        "seed": SEED,
        "steps": case.steps,
        "guidance": case.guidance,
        "requested_nag": request.features.nag,
        "nag_receipt": report.nag,
        "rgb_sha256": rgb_sha256(&image.pixels),
        "total_seconds": seconds,
        "mean_denoise_seconds_per_step": timeline.mean_step_gap(),
        "prompt_encode_seconds": encodes,
        "negative_encode_seconds": negative_encode_seconds,
        "peak_memory_bytes": measured.peak_memory_bytes,
        "backend": measured.facts,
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

fn request(case: &Case) -> GenerationRequest {
    let conditioning = if case.edit {
        vec![Conditioning::Reference {
            image: reference(),
            strength: None,
        }]
    } else {
        Vec::new()
    };
    GenerationRequest {
        prompt: case.prompt.into(),
        width: EDGE,
        height: EDGE,
        count: 1,
        steps: Some(case.steps),
        guidance: case.guidance,
        seed: Some(SEED),
        conditioning,
        features: FeatureParams {
            nag: case.nag.then(|| {
                let defaults = NagConfig::default();
                let (phi, alpha) = case.nag_strength.unwrap_or((defaults.phi, defaults.alpha));
                NagConfig {
                    negative_prompt: case.negative_prompt.into(),
                    phi,
                    alpha,
                    ..defaults
                }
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

fn rgb_sha256(pixels: &[u8]) -> String {
    Sha256::digest(pixels)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Renders `case` with a stub backend that encodes each prompt it is given, then steps, and
    /// returns a report that `alter` changes first.
    fn stub_render(case: &Case, alter: impl Fn(&mut GenerationReport)) -> serde_json::Value {
        let directory = tempfile::tempdir().unwrap();
        render(case, directory.path(), &|request, progress| {
            for _ in 0..1 + usize::from(request.features.nag.is_some()) {
                progress(Progress::Loading(LoadPhase::EncodingPrompt));
                progress(Progress::PromptEncodingComplete);
            }
            for current in 1..=case.steps {
                progress(Progress::Step {
                    current,
                    total: case.steps,
                });
            }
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
                .map(|nag| nag.execution_report(case.steps));
            alter(&mut report);
            Ok(Measured {
                report,
                peak_memory_bytes: Some(7),
                facts: serde_json::json!({}),
            })
        });
        let saved = image::open(directory.path().join("image.png"))
            .unwrap()
            .to_rgb8();
        let evidence: serde_json::Value =
            serde_json::from_slice(&std::fs::read(directory.path().join("metrics.json")).unwrap())
                .unwrap();
        assert_eq!(evidence["rgb_sha256"], rgb_sha256(saved.as_raw()));
        evidence
    }

    #[test]
    fn evidence_binds_the_receipt_and_the_saved_pixels() {
        let evidence = stub_render(&H3_IMAGE_EDIT, |_| {});
        assert_eq!(evidence["nag_receipt"]["active_steps"], 6);
        assert_eq!(
            evidence["requested_nag"]["negative_prompt"],
            "Footprints in the sand."
        );
        assert_eq!(evidence["prompt"], H3_IMAGE_EDIT.prompt);
        assert_eq!(
            evidence["reference_rgb_sha256"],
            rgb_sha256(&reference().pixels).as_str()
        );
        assert_eq!(evidence["peak_memory_bytes"], 7);
    }

    /// Timings come from the progress events: each prompt encoding's pair, and the gaps between
    /// step completions.
    #[test]
    fn the_timeline_reads_encodings_and_step_gaps() {
        let mut timeline = Timeline::default();
        let step = |current| Progress::Step { current, total: 3 };
        for (at, progress) in [
            (1.0, Progress::Loading(LoadPhase::EncodingPrompt)),
            (2.0, Progress::PromptEncodingComplete),
            (2.5, Progress::Loading(LoadPhase::TextEncoder)),
            (3.0, Progress::Loading(LoadPhase::EncodingPrompt)),
            (3.5, Progress::PromptEncodingComplete),
            (10.0, step(1)),
            (14.0, step(2)),
            (20.0, step(3)),
            (21.0, Progress::Decoding),
        ] {
            timeline.observe(at, &progress);
        }
        assert_eq!(timeline.encodes(), [1.0, 0.5]);
        assert_eq!(timeline.mean_step_gap(), 5.0);
    }

    #[test]
    fn a_case_without_nag_sends_and_reports_none() {
        let case = Case {
            nag: false,
            ..H3_IMAGE_TEXT_TO_IMAGE
        };
        assert!(request(&case).features.nag.is_none());
        let evidence = stub_render(&case, |_| {});
        assert!(evidence["nag_receipt"].is_null());
        assert!(evidence["reference_rgb_sha256"].is_null());
    }

    #[test]
    fn on_and_off_differ_only_in_the_nag_config() {
        for case in [
            KREA_TEXT_TO_IMAGE,
            KREA_EDIT,
            H3_IMAGE_TEXT_TO_IMAGE,
            H3_IMAGE_EDIT,
        ] {
            let mut on = request(&case);
            let off = request(&Case { nag: false, ..case });
            let nag = on.features.nag.take().unwrap();
            assert_eq!(nag.negative_prompt, case.negative_prompt);
            assert!(nag.is_active());
            assert_eq!(format!("{on:?}"), format!("{off:?}"), "{}", case.provider);
        }
    }

    /// A strength override changes only `phi` and `alpha`; `tau` and the negative stay.
    #[test]
    fn a_strength_override_sets_phi_and_alpha_only() {
        let defaults = NagConfig::default();
        let nag = request(&H3_IMAGE_EDIT).features.nag.unwrap();
        assert_eq!((nag.phi, nag.alpha), (defaults.phi, defaults.alpha));
        let strong = request(&Case {
            nag_strength: Some((8.0, 0.5)),
            ..H3_IMAGE_EDIT
        })
        .features
        .nag
        .unwrap();
        assert_eq!(
            (strong.phi, strong.alpha, strong.tau),
            (8.0, 0.5, defaults.tau)
        );
        assert_eq!(strong.negative_prompt, H3_IMAGE_EDIT.negative_prompt);
    }

    /// The H3 negatives name a detail of the render without NAG that the prompt does not ask for;
    /// the prompts stay those of the renders without NAG.
    #[test]
    fn h3_negatives_name_what_the_prompt_does_not_ask_for() {
        for (case, negative, detail) in [
            (H3_IMAGE_TEXT_TO_IMAGE, "The apple's brown stem.", "stem"),
            (H3_IMAGE_EDIT, "Footprints in the sand.", "footprint"),
        ] {
            assert_eq!(case.negative_prompt, negative);
            let nag = request(&case).features.nag.unwrap();
            assert_eq!(nag.negative_prompt, negative);
            assert!(
                !case.prompt.to_lowercase().contains(detail),
                "{}",
                case.prompt
            );
        }
        assert_eq!(H3_IMAGE_TEXT_TO_IMAGE.prompt, KREA_TEXT_TO_IMAGE.prompt);
    }

    #[test]
    #[should_panic(expected = "NAG receipt")]
    fn a_receipt_for_fewer_steps_is_refused() {
        stub_render(&KREA_EDIT, |report| {
            report.nag.as_mut().unwrap().active_steps -= 1
        });
    }

    #[test]
    #[should_panic(expected = "NAG receipt")]
    fn a_receipt_without_nag_is_refused() {
        let case = Case {
            nag: false,
            ..KREA_TEXT_TO_IMAGE
        };
        stub_render(&case, |report| {
            report.nag = Some(NagConfig::default().execution_report(case.steps))
        });
    }

    #[test]
    #[should_panic(expected = "expected exactly one image")]
    fn a_second_image_is_refused() {
        stub_render(&KREA_EDIT, |report| {
            let Some(GenerationOutput::Images(images)) = report.output.as_mut() else {
                unreachable!()
            };
            images.push(images[0].clone());
        });
    }
}
