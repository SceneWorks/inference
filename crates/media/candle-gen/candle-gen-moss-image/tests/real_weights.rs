//! Terminal-only native smoke. Never executed by ordinary CI or the implementation story.
use candle_gen::{
    candle_core::Device,
    gen_core::{self, *},
};
use candle_gen_moss_image::MossImageGenerator;
use gen_core_moss_image::moss_image::*;
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

fn required(name: &str) -> PathBuf {
    PathBuf::from(
        std::env::var_os(name)
            .unwrap_or_else(|| panic!("set {name}; no cache discovery or fetching is performed")),
    )
}
fn prepared(variant: MossImageVariant, base: &Path, shared: &Path, dmd: &Path) -> LoadSpec {
    prepared_with_adapters(variant, base, shared, dmd, Vec::new())
}
/// [`prepared`] with `adapters` attached BEFORE the file pins are prepared: a prepared spec's pin
/// set must cover every file source, adapters included, so an adapter cannot be added afterwards.
fn prepared_with_adapters(
    variant: MossImageVariant,
    base: &Path,
    shared: &Path,
    dmd: &Path,
    adapters: Vec<AdapterSpec>,
) -> LoadSpec {
    let adapter_paths: Vec<PathBuf> = adapters.iter().map(|a| a.path.clone()).collect();
    let mut spec = LoadSpec::new(WeightsSource::Dir(base.into())).with_adapters(adapters);
    spec.components.insert(
        MOSS_SHARED_SNAPSHOT_COMPONENT.into(),
        WeightsSource::Dir(shared.into()),
    );
    if variant == MossImageVariant::Sft {
        for (id, name) in [
            (DMD_LORA_COMPONENT, "lora.safetensors"),
            (DMD_TIME_COMPONENT, "time_embedding.safetensors"),
            (DMD_DATASPACE_COMPONENT, "dataspace.safetensors"),
        ] {
            spec.components
                .insert(id.into(), WeightsSource::File(dmd.join(name)));
        }
        spec.components.insert(
            DMD_TRANSFORMER_COMPONENT.into(),
            WeightsSource::Dir(dmd.into()),
        );
    }
    let mut paths = BTreeSet::new();
    for relative in SNAPSHOT_FILES.iter().filter(|p| **p != "LICENSE") {
        paths.insert(if relative.starts_with("transformer/") {
            base.join(relative)
        } else {
            shared.join(relative)
        });
    }
    if variant == MossImageVariant::Sft {
        for name in [
            "lora.safetensors",
            "time_embedding.safetensors",
            "dataspace.safetensors",
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors.index.json",
            "transformer/diffusion_pytorch_model-00001-of-00004.safetensors",
            "transformer/diffusion_pytorch_model-00002-of-00004.safetensors",
            "transformer/diffusion_pytorch_model-00003-of-00004.safetensors",
            "transformer/diffusion_pytorch_model-00004-of-00004.safetensors",
        ] {
            paths.insert(dmd.join(name));
        }
    }
    paths.extend(adapter_paths);
    spec.prepare_with_file_pins(
        paths
            .into_iter()
            .map(|p| PinnedWeightsFile::pin(p).unwrap()),
    )
    .unwrap();
    spec
}
fn record(output: &Path, value: serde_json::Value) {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(output.join("backend-cases.jsonl"))
        .unwrap();
    writeln!(file, "{value}").unwrap();
}
fn save(output: &Path, name: &str, images: &[Image], report: &MossImageExecutionReport) {
    let skip_png = std::env::var("MOSS_NATIVE_SKIP_PNG").as_deref() == Ok("1");
    for (i, image) in images.iter().enumerate().filter(|_| !skip_png) {
        image::RgbImage::from_raw(image.width, image.height, image.pixels.clone())
            .unwrap()
            .save(output.join(format!("{name}-{i}.png")))
            .unwrap();
    }
    std::fs::write(
        output.join(format!("{name}.receipt.json")),
        serde_json::to_vec_pretty(report).unwrap(),
    )
    .unwrap();
    record(
        output,
        serde_json::json!({"case":name,"status":"completed","receipt":format!("{name}.receipt.json"),"pngs_skipped":skip_png,"images":images.len()}),
    );
}
fn images(output: GenerationOutput) -> Vec<Image> {
    match output {
        GenerationOutput::Images(i) => i,
        other => panic!("unexpected native output {other:?}"),
    }
}

#[test]
#[ignore = "requires root-owned fresh physical GPU0 lease, exact staged assets and terminal sc-26325 admission"]
fn native_complete_surface_campaign() {
    assert_eq!(
        std::env::var("MOSS_NATIVE_TERMINAL_ADMITTED").as_deref(),
        Ok("sc-26325-physical-gpu0")
    );
    assert_eq!(std::env::var("MOSS_PHYSICAL_GPU_INDEX").as_deref(), Ok("0"));
    let expected =
        std::env::var("MOSS_EXPECTED_CUDA_UUID").expect("fresh allocator's physical GPU0 UUID");
    assert!(!expected.is_empty());
    assert_eq!(
        std::env::var("CUDA_VISIBLE_DEVICES").unwrap(),
        expected,
        "allocator must expose only the admitted physical GPU0 UUID"
    );
    let base = required("MOSS_BASE_SNAPSHOT");
    let shared = required("MOSS_SHARED_SNAPSHOT");
    let dmd = required("MOSS_DMD_SNAPSHOT");
    let output = required("MOSS_NATIVE_OUTPUT_DIR");
    std::fs::create_dir_all(&output).unwrap();
    let request = GenerationRequest {
        prompt: "A red ceramic teapot beside a blue cup on a wooden table".into(),
        width: 256,
        height: 256,
        steps: Some(2),
        seed: Some(26324),
        ..Default::default()
    };
    for variant in [MossImageVariant::Base, MossImageVariant::Sft] {
        let spec = prepared(
            variant,
            if variant == MossImageVariant::Base {
                &base
            } else {
                &shared
            },
            &shared,
            &dmd,
        );
        let generator =
            MossImageGenerator::load_on_device(variant, &spec, Device::new_cuda(0).unwrap())
                .unwrap();
        let ordinary_run = generator
            .generate_with_report(&request, &mut |p| eprintln!("{variant:?} {p:?}"))
            .unwrap();
        let report = ordinary_run
            .moss_image_report()
            .cloned()
            .expect("actual complete native receipt");
        let ordinary = images(ordinary_run.output.unwrap());
        assert_eq!(
            report.data().execution_device,
            MossImageExecutionDevice::Cuda
        );
        assert_eq!(
            report.data().resolved.acceleration,
            MossImageAcceleration::Off
        );
        save(
            &output,
            &format!("{variant:?}-ordinary"),
            &ordinary,
            &report,
        );
        if variant == MossImageVariant::Sft {
            for precision in [MossDmdPrecision::UnmergedBf16, MossDmdPrecision::FullFp32] {
                let mut req = request.clone();
                req.steps = Some(8);
                req.extensions.moss_image_mut().options = Some(MossImageOptions {
                    acceleration: MossImageAcceleration::Dmd(precision),
                    ..Default::default()
                });
                let accel_run = generator
                    .generate_with_report(&req, &mut |p| eprintln!("{precision:?} {p:?}"))
                    .unwrap();
                let report = accel_run.moss_image_report().cloned().unwrap();
                let accelerated = images(accel_run.output.unwrap());
                assert_eq!(
                    report.data().resolved.acceleration,
                    MossImageAcceleration::Dmd(precision)
                );
                assert_eq!(
                    report.data().adapter_reports.len(),
                    usize::from(precision == MossDmdPrecision::UnmergedBf16)
                );
                save(
                    &output,
                    &format!("Sft-{precision:?}"),
                    &accelerated,
                    &report,
                );
                let off_run = generator
                    .generate_with_report(&request, &mut |_| {})
                    .unwrap();
                let off_report = off_run.moss_image_report().cloned().unwrap();
                let off = images(off_run.output.unwrap());
                assert_eq!(
                    ordinary, off,
                    "OFF must recover exact ordinary weights after {precision:?}"
                );
                save(
                    &output,
                    &format!("Sft-off-after-{precision:?}"),
                    &off,
                    &off_report,
                );
            }
            // The native advanced route consumes real provided embeddings, masks and exact FP32
            // noise; output stays latent so this adds no image-quality/adoption comparison.
            let embed: Vec<f32> = (0..2 * 3 * 4096)
                .map(|i| (i as f32 * 0.001).sin() * 0.1)
                .collect();
            let mask = [1, 0, 1, 1, 1, 0];
            let negative = vec![0.0; 2 * 2 * 4096];
            let noise: Vec<f32> = (0..4 * 128 * 16 * 16)
                .map(|i| (i as f32 * 0.017).sin())
                .collect();
            let mut req = request.clone();
            req.prompt.clear();
            req.count = 2;
            req.guidance = Some(1.0);
            req.extensions.moss_image_mut().options = Some(MossImageOptions {
                uncond_skip_layers: Some(vec![]),
                slg: Some(MossSkipLayerGuidance {
                    layers: vec![24],
                    scale: 1.5,
                    start: 0.0,
                    stop: 1.0,
                }),
                ..Default::default()
            });
            let advanced = MossImageAdvancedInputs {
                positive: Some(MossImageEmbeddings {
                    values: &embed,
                    batch: 2,
                    sequence: 3,
                    mask: Some(&mask),
                }),
                negative: Some(MossImageEmbeddings {
                    values: &negative,
                    batch: 2,
                    sequence: 2,
                    mask: None,
                }),
                negative_prompts: None,
                noise: Some(&noise),
                output: MossImageOutputKind::Latents,
            };
            let output_latents = generator
                .generate_moss_advanced(&req, advanced, &mut |_| {})
                .unwrap();
            match output_latents {
                MossImageAdvancedOutput::Latents { values, shape } => {
                    assert_eq!(shape, [4, 128, 16, 16]);
                    assert!(values.iter().all(|v| v.is_finite()));
                }
                other => panic!("unexpected advanced output {other:?}"),
            };
            let report = generator.last_execution_report().unwrap();
            assert!(report.data().samples.iter().all(|s| s.seed.is_none()));
            std::fs::write(
                output.join("Sft-advanced.receipt.json"),
                serde_json::to_vec_pretty(&report).unwrap(),
            )
            .unwrap();
            record(
                &output,
                serde_json::json!({"case":"Sft-advanced","status":"completed","receipt":"Sft-advanced.receipt.json","images":0,"pngs_skipped":true}),
            );
        }
        let mut canceled = request.clone();
        // Each variant must retain its own cancellation attempt; cloned flags share state.
        canceled.cancel = CancelFlag::default();
        let result = generator.generate(&canceled, &mut |p| {
            if matches!(p, Progress::Step { current: 1, .. }) {
                canceled.cancel.cancel()
            }
        });
        assert!(matches!(result, Err(gen_core::Error::Canceled)));
        assert!(generator.last_execution_report().is_none());
        record(
            &output,
            serde_json::json!({"case":format!("{variant:?}-cancel"),"status":"canceled","typed_cancelled":true,"receipt_cleared":true}),
        );
        let mut recovered = request.clone();
        recovered.cancel = CancelFlag::default();
        let recovered_run = generator
            .generate_with_report(&recovered, &mut |_| {})
            .unwrap();
        let recovered_report = recovered_run.moss_image_report().cloned().unwrap();
        let recovered = images(recovered_run.output.unwrap());
        assert_eq!(ordinary, recovered);
        save(
            &output,
            &format!("{variant:?}-warm-after-cancel"),
            &recovered,
            &recovered_report,
        );
    }
}

#[cfg(feature = "model-inference-proof")]
fn bounded_root() -> std::path::PathBuf {
    let root = std::path::PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("manual executor output directory"),
    )
    .join("bespoke_acceptance");
    std::fs::create_dir_all(&root).unwrap();
    root
}
#[cfg(feature = "model-inference-proof")]
fn bounded_peak(sampler: candle_gen::testkit::PeakSampler, root: &std::path::Path) {
    let peak = sampler.stop();
    assert!(
        peak > 0,
        "selected physical CUDA device peak must be observed"
    );
    std::fs::write(
        root.join("peak_device_bytes.txt"),
        (peak * 1024 * 1024).to_string(),
    )
    .unwrap();
}

#[test]
#[cfg(feature = "model-inference-proof")]
#[ignore = "model inference; explicit model-proof workflow"]
fn moss_bounded_acceleration_acceptance() {
    let root = bounded_root();
    let comparison = candle_gen::train::comparison::requested_stage().is_some();
    let cadence = candle_gen::train::comparison::ComparisonCadence::OrdinaryShort;
    let steps = if comparison { cadence.updates() } else { 4 };
    // Same fixed geometry in every arm; no additional fit probe or resolution grid.
    let resolution = if comparison { 256 } else { 64 };
    let base = required("MOSS_BASE_SNAPSHOT");
    let shared = required("MOSS_SHARED_SNAPSHOT");
    let input = root.join("input.png");
    if comparison {
        // The comparison arms keep their fixed historical square geometry.
        image::RgbImage::from_pixel(
            resolution as u32,
            resolution as u32,
            image::Rgb([80, 140, 210]),
        )
        .save(&input)
        .unwrap();
    } else {
        // A 2:3 portrait of three horizontal bands (blue / cream / green), at least the run's
        // edge² area: the default path trains it whole on its own aspect canvas (SW-7172), never
        // a centre-cropped square, and never upscaled.
        let (w, h) = (resolution as u32, resolution as u32 * 3 / 2);
        let bands = [[80u8, 140, 210], [235, 225, 200], [40, 160, 70]];
        image::RgbImage::from_fn(w, h, |_, y| image::Rgb(bands[(y * 3 / h) as usize]))
            .save(&input)
            .unwrap();
    }
    let config = TrainingConfig {
        rank: 2,
        alpha: 2.,
        learning_rate: 1e-3,
        steps,
        resolution,
        batch_size: 1,
        gradient_accumulation: 1,
        lr_warmup_steps: 0,
        save_every: 0,
        seed: 7,
        train_dtype: "bf16".into(),
        gradient_checkpointing: false,
        ..Default::default()
    };
    let items = vec![TrainingItem::captioned(input, "a blue tile".into())];
    let sampler = (!comparison).then(candle_gen::testkit::PeakSampler::start_rendered);
    // A new child owns a fresh native trainer/Run, initial parameters, native
    // optimizer, EMA/data cursors and (restoration) critic/SN state. No quality
    // render or adapter reload is repeated by this timing-only supplement.
    let run = || {
        let spec = prepared(MossImageVariant::Base, &base, &shared, &shared);
        if comparison {
            comparison_initialization(&config, &items, &spec);
        }
        let mut trainer = candle_gen_moss_image::register_providers(
            candle_gen::gen_core::ProviderRegistryBuilder::new(),
        )
        .build()
        .unwrap()
        .load_trainer(MossImageVariant::Base.provider_id(), &spec)
        .unwrap();
        let output = trainer
            .train(
                &TrainingRequest {
                    items,
                    config,
                    output_dir: root.join("out"),
                    file_name: "adapter.safetensors".into(),
                    trigger_words: vec![],
                    cancel: CancelFlag::new(),
                },
                &mut |_| {},
            )
            .unwrap();
        assert_eq!(output.steps, steps);
        assert!(output.final_loss.is_finite());
        (output, spec)
    };
    let (output, _spec) = if comparison {
        candle_gen::train::comparison::with_stage(
            &root.join("comparison_metrics.json"),
            "moss",
            cadence,
            run,
        )
    } else {
        candle_gen::train::profile::with_bounded_cohort_for(
            &root.join("metrics.json"),
            &[
                "moss:geometry-storage-hit",
                "moss:frozen-caption-storage-hit",
                "moss:frozen-projection-pack",
            ],
            run,
        )
    };
    if comparison {
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED real_weights::moss_bounded_acceleration_acceptance"
        );
        return;
    }
    bounded_peak(sampler.expect("ordinary fixture sampler"), &root);
    let tensors =
        candle_gen::candle_core::safetensors::load(&output.adapter_path, &Device::Cpu).unwrap();
    assert!(!tensors.is_empty());
    drop(tensors);
    let generator = candle_gen_moss_image::register_providers(
        candle_gen::gen_core::ProviderRegistryBuilder::new(),
    )
    .build()
    .unwrap()
    .load(
        MossImageVariant::Base.provider_id(),
        &prepared_with_adapters(
            MossImageVariant::Base,
            &base,
            &shared,
            &shared,
            vec![AdapterSpec::new(output.adapter_path, 1., AdapterKind::Lora)],
        ),
    )
    .unwrap();
    let rendered = images(
        generator
            .generate(
                &GenerationRequest {
                    prompt: "a blue tile".into(),
                    width: 256,
                    height: 256,
                    steps: Some(2),
                    seed: Some(7),
                    ..Default::default()
                },
                &mut |_| {},
            )
            .unwrap(),
    );
    assert_eq!(rendered.len(), 1);
    assert_eq!(rendered[0].pixels.len(), 256 * 256 * 3);
    assert!(rendered[0].pixels.iter().any(|p| *p != 0));
    candle_gen::testkit::save_image_png(&root.join("adapter_sample.png"), &rendered[0]);
    println!("\nMODEL_INFERENCE_BODY_COMPLETED real_weights::moss_bounded_acceleration_acceptance");
}

#[cfg(feature = "model-inference-proof")]
fn comparison_input_sha256(path: &std::path::Path) -> String {
    use sha2::Digest;
    format!(
        "{:x}",
        sha2::Sha256::digest(std::fs::read(path).expect("comparison input"))
    )
}

#[cfg(feature = "model-inference-proof")]
fn comparison_initialization(
    config: &candle_gen::gen_core::TrainingConfig,
    items: &[candle_gen::gen_core::TrainingItem],
    spec: &candle_gen::gen_core::LoadSpec,
) {
    let data = items.iter().map(|item| {
        let sidecars = item.model_options.iter().map(|(key,value)| {
            let value = if let Some(path) = value.as_str().filter(|path| std::path::Path::new(path).is_file()) {
                serde_json::json!({"file_sha256":comparison_input_sha256(std::path::Path::new(path))})
            } else { value.clone() };
            (key.clone(),value)
        }).collect::<serde_json::Map<String,serde_json::Value>>();
        serde_json::json!({"image_sha256":comparison_input_sha256(&item.image_path),
            "caption":item.caption,"sidecars":sidecars,
            "references":item.reference_image_paths.iter().map(|path|comparison_input_sha256(path)).collect::<Vec<_>>(),
            "control":item.control_image_path.as_deref().map(comparison_input_sha256),
            "subject_mask":item.subject_mask_path.as_deref().map(comparison_input_sha256)})
    }).collect::<Vec<_>>();
    candle_gen::train::comparison::record_initialization(&serde_json::json!({
        "training_config":format!("{config:?}"),"source_spec":format!("{spec:?}"),
        "seed":config.seed,"resolution":config.resolution,"batch_size":config.batch_size,
        "gradient_accumulation":config.gradient_accumulation,"data":data,
        "factory":"fresh native trainer in one comparison child; no resumed mutable run",
        "claim_limit":"content/configuration witnesses; not a claim of whole checkpoint bytes or tensor equality from source flags"
    }));
}

/// The in-job prompt enhancer on the published SFT checkpoint: one plain render, one enhanced
/// render (head attach + caption + render), the same enhanced render again (warm head, same seed,
/// same caption), a replay that encodes the recorded caption without generating, and the enhanced
/// render again with staged residency (the warm weights drop and the head loads again). Every
/// render's sampled device peak must stay under the admission estimate for it. Writes the PNGs,
/// receipts, caption, timings and peaks to `MODEL_PROOF_OUTPUT_DIR`.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn moss_prompt_enhancer_real_weights() {
    use std::sync::{Arc, Mutex};
    use std::time::Instant;
    let sft = required("MOSS_SFT_SNAPSHOT");
    let head = required("MOSS_ENHANCER_HEAD_SNAPSHOT").join(PROMPT_ENHANCER_HEAD_FILE);
    let output = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("manual executor output directory"),
    )
    .join("prompt_enhancer");
    std::fs::create_dir_all(&output).unwrap();
    let mut spec = LoadSpec::new(WeightsSource::Dir(sft.clone()));
    spec.components.insert(
        MOSS_SHARED_SNAPSHOT_COMPONENT.into(),
        WeightsSource::Dir(sft.clone()),
    );
    spec.components.insert(
        PROMPT_ENHANCER_HEAD_COMPONENT.into(),
        WeightsSource::File(head.clone()),
    );
    let mut paths: BTreeSet<PathBuf> = SNAPSHOT_FILES
        .iter()
        .filter(|p| **p != "LICENSE")
        .map(|p| sft.join(p))
        .collect();
    paths.insert(head);
    spec.prepare_with_file_pins(
        paths
            .into_iter()
            .map(|p| PinnedWeightsFile::pin(p).unwrap()),
    )
    .unwrap();
    let gpu = candle_gen::testkit::probe_gpu();
    let used = || candle_gen::testkit::used_mib(gpu).expect("nvidia-smi reports the GPU");
    let before_mib = used();
    let device = Device::new_cuda(0).unwrap();
    let generator =
        MossImageGenerator::load_on_device(MossImageVariant::Sft, &spec, device).unwrap();
    let reports = Arc::new(Mutex::new(Vec::<PromptEnhancementReport>::new()));
    let sink_reports = reports.clone();
    let plain = GenerationRequest {
        prompt: "a red fox curled up asleep in fresh snow at dusk".into(),
        width: 1024,
        height: 1024,
        steps: Some(28),
        seed: Some(20261221),
        prompt_enhancement: PromptEnhancementSink::new(move |r| {
            sink_reports.lock().unwrap().push(r)
        }),
        ..Default::default()
    };
    let enhanced = GenerationRequest {
        enhance_prompt: true,
        ..plain.clone()
    };
    let mut timings = serde_json::Map::new();
    let mut peaks = serde_json::Map::new();
    let mut run = |name: &str, req: &GenerationRequest| {
        reports.lock().unwrap().clear();
        let estimate = generator
            .estimated_peak_bytes(req, MossImageAdvancedInputs::default())
            .unwrap();
        let sampler = candle_gen::testkit::PeakSampler::start(gpu);
        let started = Instant::now();
        let completed = generator
            .generate_with_report(req, &mut |p| eprintln!("{name} {p:?}"))
            .unwrap();
        let seconds = started.elapsed().as_secs_f64();
        let observed = sampler.stop().saturating_sub(before_mib) * 1024 * 1024;
        eprintln!("{name}: peak {observed} of estimated {estimate}");
        assert!(
            observed > 0 && observed <= estimate,
            "{name}: observed {observed} bytes, admission priced {estimate}"
        );
        peaks.insert(
            name.into(),
            serde_json::json!({ "observedBytes": observed, "estimatedBytes": estimate }),
        );
        let report = completed.moss_image_report().cloned().unwrap();
        let images = images(completed.output.unwrap());
        save(&output, name, &images, &report);
        timings.insert(name.into(), serde_json::json!(seconds));
        eprintln!("{name}: {seconds:.2}s");
        (images, report, reports.lock().unwrap().clone())
    };
    let (_, plain_report, plain_reports) = run("plain-warmup", &plain);
    assert!(plain_report.data().prompt_enhancement.is_none());
    assert_eq!(plain_reports.len(), 1);
    let _ = run("plain", &plain);
    let (first, first_report, first_reports) = run("enhanced-cold-head", &enhanced);
    let (second, second_report, _) = run("enhanced-warm-head", &enhanced);
    let receipt = first_report.data().prompt_enhancement.clone().unwrap();
    assert_eq!(receipt.source, MossPromptEnhancementSource::Generated);
    assert_eq!(
        second_report
            .data()
            .prompt_enhancement
            .as_ref()
            .unwrap()
            .captions[0]
            .caption_sha256,
        receipt.captions[0].caption_sha256,
        "one seed, one caption"
    );
    let caption = first_reports[0].effective_prompt.clone();
    assert_ne!(caption, plain.prompt, "the enhancer rewrote the prompt");
    std::fs::write(output.join("caption.txt"), &caption).unwrap();
    let mut replay = enhanced.clone();
    replay.extensions.moss_image_mut().options = Some(MossImageOptions {
        prompt_enhancer: Some(MossPromptEnhancer {
            captions: vec![caption.clone()],
            ..Default::default()
        }),
        ..Default::default()
    });
    let (replayed, replay_report, _) = run("replay-recorded-caption", &replay);
    assert_eq!(
        replay_report
            .data()
            .prompt_enhancement
            .as_ref()
            .unwrap()
            .source,
        MossPromptEnhancementSource::Recorded
    );
    assert_eq!(
        first, second,
        "the warm head reproduces the cold-head render"
    );
    assert_eq!(
        first, replayed,
        "replay reproduces the render without generating"
    );
    let staged = GenerationRequest {
        memory: Some(GenerationMemory {
            stage_residency: true,
            ..Default::default()
        }),
        ..enhanced.clone()
    };
    let (staged_images, _, _) = run("enhanced-staged-after-warm", &staged);
    assert_eq!(first, staged_images, "staging changes memory, not pixels");
    std::fs::write(
        output.join("metrics.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "seconds": timings,
            "peaks": peaks,
            "receipt": receipt,
        }))
        .unwrap(),
    )
    .unwrap();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED real_weights::moss_prompt_enhancer_real_weights");
}

/// What a CUDA process takes outside its tensor pool: `nvidia-smi` less the pool on an idle card.
const CUDA_CONTEXT_BYTES: u64 = 640 * 1024 * 1024;

/// The allocator's own high-water marks for each phase of a render, so a peak over its estimate
/// names the phase: `used` is live tensors, `reserved` what the GPU reports as taken.
struct PhasePeaks {
    phase: String,
    peaks: serde_json::Map<String, serde_json::Value>,
}
impl PhasePeaks {
    fn start() -> Self {
        let mut peaks = Self {
            phase: "start".into(),
            peaks: Default::default(),
        };
        peaks.record();
        peaks.peaks.clear();
        peaks
    }
    /// Progress reports mark where the next phase begins; every denoise step shares one phase.
    fn enter(&mut self, progress: &Progress) {
        self.record();
        self.phase = match progress {
            Progress::Step { .. } => "denoise".into(),
            other => format!("after {other:?}"),
        };
    }
    fn finish(mut self) -> serde_json::Map<String, serde_json::Value> {
        self.record();
        self.peaks
    }
    #[cfg(feature = "cuda")]
    fn record(&mut self) {
        let pool = candle_gen::cuda_mempool::MemPool::device_current(0).expect("CUDA pool");
        let (used, reserved) = (pool.used_high().unwrap(), pool.reserved_high().unwrap());
        let high = |key: &str| {
            self.peaks
                .get(&self.phase)
                .map_or(0, |p| p[key].as_u64().unwrap())
        };
        let peak = serde_json::json!({
            "usedBytes": used.max(high("usedBytes")),
            "reservedBytes": reserved.max(high("reservedBytes")),
        });
        self.peaks.insert(self.phase.clone(), peak);
        assert!(pool.reset_high_water());
    }
    #[cfg(not(feature = "cuda"))]
    fn record(&mut self) {}
}

/// SW-7608: admission prices the text encoder at the dtype the device loads, so the estimate no
/// longer carries a spare 14.8 GiB. A 2048x2048 render must still peak below it, resident and staged.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn moss_2048_peak_stays_below_the_estimate() {
    let sft = required("MOSS_SFT_SNAPSHOT");
    let output = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("manual executor output directory"),
    )
    .join("peak_2048");
    std::fs::create_dir_all(&output).unwrap();
    let mut spec = LoadSpec::new(WeightsSource::Dir(sft.clone()));
    spec.components.insert(
        MOSS_SHARED_SNAPSHOT_COMPONENT.into(),
        WeightsSource::Dir(sft.clone()),
    );
    spec.prepare_with_file_pins(
        SNAPSHOT_FILES
            .iter()
            .filter(|p| **p != "LICENSE")
            .map(|p| PinnedWeightsFile::pin(sft.join(p)).unwrap()),
    )
    .unwrap();
    let generator = MossImageGenerator::load_on_device(
        MossImageVariant::Sft,
        &spec,
        Device::new_cuda(0).unwrap(),
    )
    .unwrap();
    let normal = GenerationRequest {
        prompt: "a red fox curled up asleep in fresh snow at dusk".into(),
        width: 2048,
        height: 2048,
        steps: Some(28),
        seed: Some(20261222),
        ..Default::default()
    };
    let staged = GenerationRequest {
        memory: Some(GenerationMemory {
            stage_residency: true,
            ..Default::default()
        }),
        ..normal.clone()
    };
    let mut peaks = serde_json::Map::new();
    let mut over = Vec::new();
    let mut run = |name: &str, req: &GenerationRequest| {
        let estimate = generator
            .estimated_peak_bytes(req, MossImageAdvancedInputs::default())
            .unwrap();
        let mut phases = PhasePeaks::start();
        let completed = generator
            .generate_with_report(req, &mut |p| {
                eprintln!("{name} {p:?}");
                phases.enter(&p);
            })
            .unwrap();
        let phases = phases.finish();
        // This process's own pool, not `nvidia-smi`: other programs share the card.
        let observed = phases
            .values()
            .map(|p| p["reservedBytes"].as_u64().unwrap())
            .max()
            .unwrap_or(0)
            + CUDA_CONTEXT_BYTES;
        eprintln!("{name}: peak {observed} of estimated {estimate}");
        let report = completed.moss_image_report().cloned().unwrap();
        let images = images(completed.output.unwrap());
        save(&output, name, &images, &report);
        peaks.insert(
            name.into(),
            serde_json::json!({ "observedBytes": observed, "estimatedBytes": estimate, "phases": phases }),
        );
        // Written before the comparison, so a peak over its estimate still leaves both numbers.
        std::fs::write(
            output.join("metrics.json"),
            serde_json::to_vec_pretty(&peaks).unwrap(),
        )
        .unwrap();
        assert!(
            observed > CUDA_CONTEXT_BYTES,
            "{name}: the GPU peak was not observed"
        );
        if observed > estimate {
            over.push(format!(
                "{name}: observed {observed} bytes, admission priced {estimate}"
            ));
        }
        images
    };
    let resident = run("normal", &normal);
    assert_eq!(
        resident,
        run("staged", &staged),
        "staging changes memory, not pixels"
    );
    assert!(over.is_empty(), "{over:?}");
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED real_weights::moss_2048_peak_stays_below_the_estimate"
    );
}

/// SW-7692: edits up to 2048x2048 must peak below their admission estimate and fit a 96 GB card,
/// whether the references are smaller than the output or match it.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn moss_edit_peaks_stay_below_the_estimate() {
    use gen_core::moss_image_edit::{MossImageEditRequest, EDIT_COMPONENT};
    let sft = required("MOSS_SFT_SNAPSHOT");
    let adapter = required("MOSS_EDIT_SNAPSHOT");
    let kernels = candle_gen::fused_attention::FLASH_ATTN_COMPILED;
    assert!(
        kernels,
        "build with flash-attn: the app ships it, and edits take minutes without"
    );
    let output = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("manual executor output directory"),
    )
    .join("edit_peaks");
    std::fs::create_dir_all(&output).unwrap();
    let mut spec = LoadSpec::new(WeightsSource::Dir(sft.clone()));
    spec.components.insert(
        MOSS_SHARED_SNAPSHOT_COMPONENT.into(),
        WeightsSource::Dir(sft.clone()),
    );
    spec.components
        .insert(EDIT_COMPONENT.into(), WeightsSource::Dir(adapter.clone()));
    spec.prepare_with_file_pins(
        SNAPSHOT_FILES
            .iter()
            .filter(|p| **p != "LICENSE")
            .map(|p| sft.join(p))
            .chain(
                ["adapter_config.json", "adapter_model.safetensors"].map(|name| adapter.join(name)),
            )
            .map(|p| PinnedWeightsFile::pin(p).unwrap()),
    )
    .unwrap();
    let generator = MossImageGenerator::load_on_device(
        MossImageVariant::Sft,
        &spec,
        Device::new_cuda(0).unwrap(),
    )
    .unwrap();
    let source = GenerationRequest {
        prompt: "a woman in a yellow raincoat on a rainy city street, waist-up photograph".into(),
        width: 2048,
        height: 2048,
        steps: Some(28),
        seed: Some(20261226),
        ..Default::default()
    };
    let write = |name: &str, image: &Image| {
        image::RgbImage::from_raw(image.width, image.height, image.pixels.clone())
            .unwrap()
            .save(output.join(format!("{name}.png")))
            .unwrap();
    };
    let reference = images(generator.generate(&source, &mut |_| {}).unwrap()).remove(0);
    write("source", &reference);
    let mut peaks = serde_json::Map::new();
    let mut over = Vec::new();
    // The last case runs without the fused kernel, whose scores the price must also cover; its
    // peak repeats every step, so two steps show it.
    for (size, reference_max_edge, steps, fused) in [
        (1024, 512, 30, true),
        (1024, 1024, 30, true),
        (1536, 1536, 30, true),
        (2048, 512, 30, true),
        (2048, 2048, 30, true),
        (1536, 1536, 2, false),
    ] {
        let kernel = if fused { "" } else { "_materialized" };
        let name = format!("edit_{size}_reference_{reference_max_edge}{kernel}");
        let edit = MossImageEditRequest {
            references: vec![reference.clone()],
            reference_max_edge,
            ..Default::default()
        };
        let mut request = GenerationRequest {
            prompt:
                "Change the yellow raincoat to deep emerald green. Keep everything else the same."
                    .into(),
            width: size,
            height: size,
            steps: Some(steps),
            seed: Some(1234),
            ..Default::default()
        };
        let estimate = candle_gen_moss_image::memory_strategy::edit_request_peak(
            MossImageVariant::Sft,
            &spec,
            &request,
            edit.as_inputs(),
        )
        .unwrap();
        request.extensions.moss_image_mut().edit = Some(edit.clone());
        let mut phases = PhasePeaks::start();
        let started = std::time::Instant::now();
        let materialized = (!fused).then(candle_gen::fused_attention::enter_materialized_attention);
        let edited = images(
            generator
                .generate(&request, &mut |p| phases.enter(&p))
                .unwrap(),
        )
        .remove(0);
        drop(materialized);
        let phases = phases.finish();
        let observed = phases
            .values()
            .map(|p| p["reservedBytes"].as_u64().unwrap())
            .max()
            .unwrap_or(0)
            + CUDA_CONTEXT_BYTES;
        eprintln!(
            "{name}: peak {observed} of estimated {estimate} in {:?}",
            started.elapsed()
        );
        write(&name, &edited);
        peaks.insert(
            name.clone(),
            serde_json::json!({ "observedBytes": observed, "estimatedBytes": estimate, "phases": phases }),
        );
        // Written before the comparison, so a peak over its estimate still leaves both numbers.
        std::fs::write(
            output.join("metrics.json"),
            serde_json::to_vec_pretty(&peaks).unwrap(),
        )
        .unwrap();
        assert!(
            observed > CUDA_CONTEXT_BYTES,
            "{name}: the GPU peak was not observed"
        );
        if observed > estimate {
            over.push(format!(
                "{name}: observed {observed} bytes, admission priced {estimate}"
            ));
        }
    }
    assert!(over.is_empty(), "{over:?}");
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED real_weights::moss_edit_peaks_stay_below_the_estimate"
    );
}
