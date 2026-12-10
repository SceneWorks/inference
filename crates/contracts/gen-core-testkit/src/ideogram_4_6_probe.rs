//! Shared real-weight workflow for the two registered Ideogram 4.6 providers.

use std::path::Path;
use std::sync::{Arc, Mutex};

use gen_core::{
    Conditioning, GenerationMemory, GenerationOutput, GenerationRequest, Generator,
    Ideogram46Extension, Image, Progress, PromptEnhancementOutcome, PromptEnhancementReport,
    PromptEnhancementSink,
};

const STEPS: u32 = 12;
const SEED: u64 = 42;
const CAPTION: &str = r##"{
    "high_level_description": "A red ceramic vase on an ochre tabletop.",
    "style_description": {
        "aesthetics": "minimal and warm",
        "lighting": "soft daylight",
        "photo": "eye-level perspective, shallow depth of field",
        "medium": "photograph",
        "color_palette": ["#96372A", "#BC923F", "#F3ECDC"]
    },
    "compositional_deconstruction": {
        "background": "Ochre tabletop against a light wall.",
        "elements": [{"type": "obj", "bbox": [300, 200, 675, 825], "desc": "A red ceramic vase."}]
    }
}"##;

pub fn run(generator: &dyn Generator, output: &Path) {
    run_with_memory(generator, output, None);
}

/// Verify one complete native 4K render through the registered production route.
pub fn run_4k(generator: &dyn Generator, output: &Path, memory: GenerationMemory) {
    assert_eq!(generator.descriptor().id, "ideogram_4_6_dev");
    let request = GenerationRequest {
        prompt: "A blue ceramic vase beside a red book in a sunlit room.".into(),
        width: 4096,
        height: 4096,
        seed: Some(SEED),
        memory: Some(memory),
        ..Default::default()
    };
    let image = render(generator, &request, (4096, 4096));
    save(output, "generation-4096.png", image);
}

/// Run the same scenario and assertions with the proof case's source-fixed memory controls.
pub fn run_with_memory(generator: &dyn Generator, output: &Path, memory: Option<GenerationMemory>) {
    assert_eq!(generator.descriptor().id, "ideogram_4_6_dev");
    let base = GenerationRequest {
        prompt: "A red ceramic vase beside a square blue book on an ochre tabletop.".into(),
        width: 288,
        height: 256,
        seed: Some(SEED),
        memory,
        ..Default::default()
    };
    save(
        output,
        "generation.png",
        render(generator, &base, (288, 256)),
    );

    let structured = GenerationRequest {
        prompt: CAPTION.into(),
        ..base.clone()
    };
    save(
        output,
        "structured-generation.png",
        render(generator, &structured, (288, 256)),
    );
    let invalid_geometry = GenerationRequest {
        width: 289,
        ..base.clone()
    };
    assert!(generator.validate(&invalid_geometry).is_err());
    let invalid_tokens = GenerationRequest {
        prompt: " ordinary".repeat(3_000),
        ..base.clone()
    };
    let error = generator.validate(&invalid_tokens).unwrap_err();
    assert!(error.to_string().contains("2048"), "{error}");
    let invalid_shift = GenerationRequest {
        scheduler_shift: Some(1.0),
        ..base.clone()
    };
    assert!(generator.validate(&invalid_shift).is_err());

    let first = reference(300, 264, false);
    let second = reference(300, 264, true);
    save(output, "reference-1.png", first.clone());
    save(output, "reference-2.png", second.clone());

    let edit = GenerationRequest {
        prompt: "Replace the square in image 1 with a green circle. Use the color from image 2 if supplied. Preserve the rest of image 1.".into(),
        width: 0,
        height: 0,
        conditioning: vec![Conditioning::Reference {
            image: first.clone(),
            strength: None,
        }],
        extensions: gen_core::FamilyExtensions {
            ideogram_4_6: Some(Ideogram46Extension {
                snapback: Some(false),
                ..Default::default()
            }),
            ..Default::default()
        },
        ..base
    };
    let single = render(generator, &edit, (300, 264));
    save(output, "single-reference.png", single.clone());

    let multi = GenerationRequest {
        conditioning: vec![Conditioning::MultiReference {
            images: vec![first.clone(), second.clone()],
        }],
        ..edit.clone()
    };
    let raw = render(generator, &multi, (300, 264));
    assert_ne!(raw, single, "adding the second reference had no effect");
    save(output, "multiple-references.png", raw.clone());

    let swapped = GenerationRequest {
        conditioning: vec![Conditioning::MultiReference {
            images: vec![second, first.clone()],
        }],
        ..edit.clone()
    };
    let reordered = render(generator, &swapped, (300, 264));
    assert_ne!(raw, reordered, "reference order had no effect");
    save(output, "reordered-references.png", reordered);

    let snapback = GenerationRequest {
        extensions: gen_core::FamilyExtensions::default(),
        ..multi
    };
    let restored = render(generator, &snapback, (300, 264));
    let raw_matches = matching_pixels(&raw, &first);
    let restored_matches = matching_pixels(&restored, &first);
    assert!(
        restored_matches > raw_matches,
        "Snapback restored no additional first-reference pixels: {raw_matches} → {restored_matches}"
    );
    assert!(
        restored_matches < 300 * 264,
        "Snapback erased the entire edit"
    );
    save(output, "snapback.png", restored);

    let explicit = GenerationRequest {
        width: 288,
        height: 256,
        ..snapback
    };
    let explicit_raw = GenerationRequest {
        extensions: edit.extensions,
        ..explicit.clone()
    };
    let resized = render(generator, &explicit, (288, 256));
    assert_eq!(
        resized,
        render(generator, &explicit_raw, (288, 256)),
        "Snapback must not affect a differently sized output"
    );
    save(output, "resized-edit.png", resized);

    let metrics = serde_json::json!({
        "model": generator.descriptor().id,
        "seed": SEED,
        "steps": STEPS,
        "raw_first_reference_matched_pixels": raw_matches,
        "snapback_first_reference_matched_pixels": restored_matches
    });
    std::fs::write(
        output.join("metrics.json"),
        serde_json::to_vec_pretty(&metrics).expect("serialize evidence"),
    )
    .expect("write metrics");
}

/// Qualify the optional adapted encoder and verify that every exit leaves base conditioning intact.
pub fn run_magic_prompt(generator: &dyn Generator, output: &Path, memory: GenerationMemory) {
    assert_eq!(generator.descriptor().id, "ideogram_4_6_dev");
    let reports = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&reports);
    let raw = GenerationRequest {
        prompt: "A red ceramic vase on an ochre tabletop.".into(),
        width: 288,
        height: 256,
        seed: Some(SEED),
        memory: Some(memory),
        prompt_enhancement: PromptEnhancementSink::new(move |report| {
            sink.lock().unwrap().push(report);
        }),
        ..Default::default()
    };
    let unadapted = render(generator, &raw, (288, 256));
    let baseline = reports.lock().unwrap().remove(0);
    assert_eq!(
        baseline,
        PromptEnhancementReport::absent(raw.prompt.as_str())
    );

    let scene = GenerationRequest {
        enhance_prompt: true,
        ..raw.clone()
    };
    save(
        output,
        "magic-generation.png",
        render(generator, &scene, (288, 256)),
    );
    let scene_report = reports.lock().unwrap().remove(0);
    assert_enhanced(&scene_report, &scene, "text_to_image");
    let scene_caption: serde_json::Value =
        serde_json::from_str(&scene_report.effective_prompt).expect("valid scene JSON");
    assert!(scene_caption["high_level_description"].is_string());
    assert!(scene_caption["compositional_deconstruction"].is_object());

    let edit = GenerationRequest {
        prompt: "Replace the red square in image 1 with a circle in the color shown in image 2. Preserve the background.".into(),
        width: 0,
        height: 0,
        conditioning: vec![Conditioning::MultiReference {
            images: vec![reference(300, 264, false), reference(320, 256, true)],
        }],
        ..scene.clone()
    };
    save(
        output,
        "magic-edit.png",
        render(generator, &edit, (300, 264)),
    );
    let edit_report = reports.lock().unwrap().remove(0);
    assert_enhanced(&edit_report, &edit, "image_to_image");
    let edit_caption: serde_json::Value =
        serde_json::from_str(&edit_report.effective_prompt).expect("valid edit JSON");
    assert!(edit_caption["instruction_caption"]["high_level_instruction"].is_string());

    let rejected = GenerationRequest {
        prompt_enhancement: PromptEnhancementSink::new_fallible(|report| {
            assert_eq!(report.outcome, PromptEnhancementOutcome::Enhanced);
            Err(gen_core::Error::Msg(
                "proof effective caption rejected".into(),
            ))
        }),
        ..edit.clone()
    };
    let error = generator
        .generate(&rejected, &mut |progress| {
            assert!(
                !matches!(progress, Progress::Step { .. }),
                "screening must precede denoising"
            );
        })
        .expect_err("caption consumer refusal must stop generation");
    assert!(error
        .to_string()
        .contains("proof effective caption rejected"));

    let truncated = GenerationRequest {
        enhance_max_tokens: Some(1),
        ..scene.clone()
    };
    assert!(generator
        .generate(&truncated, &mut |progress| {
            assert!(
                !matches!(progress, Progress::Step { .. }),
                "truncated caption must stop generation"
            );
        })
        .is_err());

    let cancelled = GenerationRequest {
        cancel: gen_core::CancelFlag::new(),
        ..scene
    };
    let mut decoding_began = false;
    let error = generator
        .generate(&cancelled, &mut |progress| {
            assert!(
                !matches!(progress, Progress::Step { .. }),
                "cancelled caption must stop generation"
            );
            if matches!(progress, Progress::Upsampling { tokens, .. } if tokens > 0) {
                decoding_began = true;
                cancelled.cancel.cancel();
            }
        })
        .expect_err("cancel during adapted token generation");
    assert!(
        decoding_began,
        "proof cancellation must reach the adapted decoder"
    );
    assert!(matches!(error, gen_core::Error::Canceled), "{error}");

    assert!(
        reports.lock().unwrap().is_empty(),
        "failed expansion emitted a caption"
    );
    let after = render(generator, &raw, (288, 256));
    assert_eq!(
        unadapted, after,
        "adapted weights changed base conditioning"
    );
    let raw_report = reports.lock().unwrap().remove(0);
    assert_eq!(raw_report, baseline);
    let metrics = serde_json::json!({
        "model": generator.descriptor().id,
        "seed": SEED,
        "steps": STEPS,
        "scene_caption": scene_caption,
        "ordered_reference_sizes": [[300, 264], [320, 256]],
        "edit_caption": edit_caption,
        "rejected_before_denoise": true,
        "truncated_before_denoise": true,
        "cancelled_during_decoder": true,
        "raw_pixels_unchanged": true,
    });
    std::fs::write(
        output.join("magic-prompt.json"),
        serde_json::to_vec_pretty(&metrics).expect("serialize evidence"),
    )
    .expect("write Magic Prompt evidence");
}

fn assert_enhanced(report: &PromptEnhancementReport, request: &GenerationRequest, mode: &str) {
    assert_eq!(report.outcome, PromptEnhancementOutcome::Enhanced);
    assert_eq!(report.original_prompt, request.prompt);
    assert_eq!(report.mode.as_deref(), Some(mode));
}

fn render(generator: &dyn Generator, request: &GenerationRequest, size: (u32, u32)) -> Image {
    let mut last_step = 0;
    let result = generator
        .generate(request, &mut |progress| {
            if let Progress::Step { current, total } = progress {
                assert_eq!(total, STEPS);
                last_step = current;
            }
        })
        .expect("registered Ideogram 4.6 generation");
    assert_eq!(last_step, STEPS, "full default schedule did not execute");
    let GenerationOutput::Images(mut images) = result else {
        panic!("Ideogram did not return RGB images");
    };
    assert_eq!(images.len(), 1);
    let image = images.remove(0);
    assert_eq!((image.width, image.height), size);
    assert_eq!(image.pixels.len(), (size.0 * size.1) as usize * 3);
    assert!(
        image.pixels.iter().any(|&v| v != image.pixels[0]),
        "uniform image"
    );
    image
}

fn reference(width: u32, height: u32, palette: bool) -> Image {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let color = if (100..195).contains(&x) && (82..178).contains(&y) {
                if palette {
                    [26, 135, 77]
                } else {
                    [190, 55, 42]
                }
            } else if palette {
                [243, 236, 220]
            } else {
                let shade = (y / 16) as u8;
                [176 + shade, 184 + shade, 195 + shade]
            };
            pixels.extend_from_slice(&color);
        }
    }
    Image {
        width,
        height,
        pixels,
    }
}

fn matching_pixels(image: &Image, reference: &Image) -> usize {
    image
        .pixels
        .chunks_exact(3)
        .zip(reference.pixels.chunks_exact(3))
        .filter(|(pixel, source)| pixel == source)
        .count()
}

fn save(output: &Path, name: &str, image: Image) {
    image::save_buffer(
        output.join(name),
        &image.pixels,
        image.width,
        image.height,
        image::ColorType::Rgb8,
    )
    .expect("save PNG proof");
}
