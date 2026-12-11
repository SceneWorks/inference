//! Fixed real-weight training proof shared by the two native Ideogram 4.6 providers.
//! Invoke only from a registered, ignored model-proof body.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gen_core::train::{TrainingItem, TrainingProgress, TrainingRequest};
use gen_core::weightsmeta::{
    read_safetensors_tensor_payloads, safetensors_file_tensor_locations, Dtype,
};
use gen_core::{
    AdapterKind, AdapterSpec, Conditioning, FamilyExtensions, GenerationMemory, GenerationOutput,
    GenerationRequest, Ideogram46Extension, Image, LoadShape, LoadSpec, LrSchedule, OffloadPolicy,
    Progress, ProviderRegistry, WeightsSource,
};
pub use gen_core_train::ideogram_4_6::TrainingMode;
use gen_core_train::ideogram_4_6::{
    adapters, default_training_config, prepare_bf16_base, resolve_targets, Target, FAMILY,
    OPTIONS_KEY, TRAINER_ID,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const TRAIN_EDGE: u32 = 256;
const RENDER_EDGE: u32 = 256;
const TRAIN_STEPS: u32 = 4;
const RENDER_STEPS: u32 = 6;
const SEED: u64 = 4216;
const RANK: u32 = 4;
const LEARNING_RATE: f32 = 0.001;
const GUIDANCE: f32 = 3.0;
const MAX_ADAPTER_BYTES: u64 = 1 << 20;
const CAPTION: &str =
    "A blue circle centered on a warm cream backdrop with soft horizontal stripes.";
const EDIT: &str =
    "Replace the red square with a blue circle. Preserve the striped cream background.";
const ADAPTER: &str = "trained.safetensors";
const FIRST_STEP: &str = "trained-step000001.safetensors";
const TARGETS: [&str; 4] = [
    "layers.0.attention.to_q",
    "layers.0.attention.to_k",
    "layers.0.attention.to_v",
    "final_layer.linear",
];

/// Train one dataset mode and verify that a fresh registered render consumes the learned artifact.
/// All selected outputs are written under the proof controller's private generated directory.
pub fn run(registry: &ProviderRegistry, snapshot: &Path, output: &Path, mode: TrainingMode) {
    assert!(
        snapshot.is_dir(),
        "required official BF16 snapshot is missing"
    );
    std::fs::create_dir_all(output).expect("private proof output directory");
    assert!(
        [
            "target.png",
            "base.png",
            "lora.png",
            "guided.png",
            "ema.png",
            "metrics.json"
        ]
        .iter()
        .all(|name| !output.join(name).exists()),
        "proof output directory already contains results"
    );
    // Learned weights and resume bundles belong to the private case workspace.
    let private = tempfile::Builder::new()
        .prefix("ideogram-dev-train-")
        .tempdir_in(output.parent().expect("private proof case workspace"))
        .expect("private training checkpoint directory");

    let target = output.join("target.png");
    save_rgb(&target, &fixture(false));
    let reference = (mode == TrainingMode::Edit).then(|| {
        let path = output.join("reference.png");
        assert!(!path.exists(), "proof output already contains a reference");
        let image = fixture(true);
        save_rgb(&path, &image);
        (path, image)
    });
    let (prompt, training_item) = if let Some((path, _)) = &reference {
        (
            EDIT,
            TrainingItem::edit_pair(target, EDIT.into(), vec![path.clone()]),
        )
    } else {
        (CAPTION, TrainingItem::captioned(target, CAPTION.into()))
    };

    let modules = TARGETS.map(str::to_owned);
    let targets = resolve_targets(&modules).expect("proof's four exact Dev projection paths");
    assert_eq!(targets.len(), TARGETS.len());
    let mut config = default_training_config();
    config.resolution = TRAIN_EDGE;
    config.steps = TRAIN_STEPS;
    config.save_every = 1;
    config.sample_every = 0;
    config.rank = RANK;
    config.alpha = RANK as f32;
    config.seed = SEED;
    config.batch_size = 1;
    config.gradient_accumulation = 1;
    config.learning_rate = LEARNING_RATE;
    config.lr_scheduler = LrSchedule::Constant;
    config.lr_warmup_steps = 0;
    config.lora_target_modules = modules.into();
    // The four-step edit proof must visit real image conditioning at every step.
    config.model_options.insert(
        OPTIONS_KEY.into(),
        json!({"caption_dropout_prob": 0.0, "max_sequence_length": 384}),
    );
    let request = TrainingRequest {
        items: vec![training_item],
        config,
        output_dir: private.path().to_owned(),
        file_name: ADAPTER.into(),
        trigger_words: Vec::new(),
        cancel: Default::default(),
    };
    let mut spec =
        LoadSpec::new(WeightsSource::Dir(snapshot.to_owned())).with_resolved_route(TRAINER_ID);
    prepare_bf16_base(&mut spec).expect("prepare the pinned local base");
    let (training, losses, backend) = {
        let mut trainer = registry
            .load_trainer(TRAINER_ID, &spec)
            .expect("registered Dev trainer");
        let desc = trainer.descriptor();
        assert_eq!(desc.id, TRAINER_ID);
        assert_eq!(desc.family, FAMILY);
        let backend = desc.backend;
        trainer
            .validate(&request)
            .expect("registered trainer validates the fixture");
        let mut losses = Vec::new();
        let training = trainer
            .train_with_report(&request, &mut |progress| {
                if let TrainingProgress::Training { step, total, loss } = progress {
                    assert_eq!(step as usize, losses.len() + 1);
                    assert_eq!(total, TRAIN_STEPS);
                    assert!(
                        loss.is_finite() && loss > 0.0,
                        "invalid step {step} loss {loss}"
                    );
                    losses.push(loss);
                }
            })
            .expect("native trainer executes its learned updates");
        (training, losses, backend)
    };
    assert_eq!(training.output.steps, TRAIN_STEPS);
    assert_eq!(losses.len(), TRAIN_STEPS as usize);
    assert_eq!(Some(&training.output.final_loss), losses.last());
    assert!(
        training.warnings.is_empty(),
        "training warnings: {:?}",
        training.warnings
    );
    let final_file = private.path().join(ADAPTER);
    let ema_file = private.path().join("ema").join(ADAPTER);
    assert_eq!(
        training
            .output
            .adapter_path
            .canonicalize()
            .expect("published adapter"),
        final_file.canonicalize().expect("named proof adapter"),
    );
    let first = inspect_adapter(&private.path().join(FIRST_STEP), &targets, mode);
    let raw = inspect_adapter(&final_file, &targets, mode);
    let ema = inspect_adapter(&ema_file, &targets, mode);
    let learned = learned_updates(&first, &raw, &ema, &targets);
    assert_independent_qkv(&raw);
    let raw_identity = adapter_identity(&final_file);
    let ema_identity = adapter_identity(&ema_file);
    let terminal = private
        .path()
        .join(format!("trained-step{TRAIN_STEPS:06}.resume.safetensors"));
    let terminal_meta = gen_core::safetensors_file_metadata(&terminal)
        .expect("terminal resume bundle exists with a valid header");
    assert_eq!(terminal_meta["step"], TRAIN_STEPS.to_string());
    assert_eq!(terminal_meta["update_idx"], TRAIN_STEPS.to_string());

    // MLX's native stream route requires matching load and request residency settings.
    // Candle uses its resident entry point for this proof, with the runner's own memory gate.
    let staged = backend == "mlx";
    let transformer_window_size = staged.then_some(4);
    let spec = if staged {
        spec.with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization)
    } else {
        spec
    };
    let request = GenerationRequest {
        prompt: prompt.into(),
        width: RENDER_EDGE,
        height: RENDER_EDGE,
        steps: Some(RENDER_STEPS),
        seed: Some(SEED),
        conditioning: reference
            .into_iter()
            .map(|(_, image)| Conditioning::Reference {
                image,
                strength: None,
            })
            .collect(),
        extensions: FamilyExtensions {
            ideogram_4_6: Some(Ideogram46Extension {
                snapback: Some(false),
                ..Default::default()
            }),
            ..Default::default()
        },
        memory: staged.then_some(GenerationMemory {
            stage_residency: true,
            stream_transformer_blocks: true,
            transformer_window_size,
            ..Default::default()
        }),
        ..Default::default()
    };
    let base = render(registry, &spec, &request, backend);
    let adapted_spec = overlay(&spec, final_file);
    let adapted = render(registry, &adapted_spec, &request, backend);
    let (pixels_changed, peak_channel_change, mean_channel_change) =
        require_image_delta("trained LoRA", &base, &adapted);
    let guided_request = GenerationRequest {
        guidance: Some(GUIDANCE),
        ..request.clone()
    };
    let guided = render(registry, &adapted_spec, &guided_request, backend);
    let (guided_pixels_changed, guided_peak_channel_change, guided_mean_channel_change) =
        require_image_delta("adapted LoRA guidance", &adapted, &guided);

    let ema_spec = overlay(&spec, ema_file);
    let ema_image = render(registry, &ema_spec, &request, backend);
    let (ema_pixels_changed, ema_peak_channel_change, ema_mean_channel_change) =
        require_image_delta("trained EMA LoRA", &base, &ema_image);
    save_rgb(&output.join("base.png"), &base);
    save_rgb(&output.join("lora.png"), &adapted);
    save_rgb(&output.join("guided.png"), &guided);
    save_rgb(&output.join("ema.png"), &ema_image);
    let metrics = json!({
        "trainer": TRAINER_ID,
        "backend": backend,
        "family": FAMILY,
        "training_mode": mode.as_str(),
        "training_steps": TRAIN_STEPS,
        "training_edge": TRAIN_EDGE,
        "training_losses": losses,
        "learning_rate": LEARNING_RATE,
        "rank": RANK,
        "learned_projections": learned,
        "split_qkv_factors_distinct": true,
        "raw_adapter": raw_identity,
        "ema_adapter": ema_identity,
        "terminal_resume_step": TRAIN_STEPS,
        "render_seed": SEED,
        "render_steps": RENDER_STEPS,
        "render_edge": RENDER_EDGE,
        "render_stage_residency": staged,
        "render_transformer_window_size": transformer_window_size,
        "pixels_changed": pixels_changed,
        "peak_channel_change": peak_channel_change,
        "mean_channel_change": mean_channel_change,
        "guided_scale": GUIDANCE,
        "guided_pixels_changed": guided_pixels_changed,
        "guided_peak_channel_change": guided_peak_channel_change,
        "guided_mean_channel_change": guided_mean_channel_change,
        "ema_pixels_changed": ema_pixels_changed,
        "ema_peak_channel_change": ema_peak_channel_change,
        "ema_mean_channel_change": ema_mean_channel_change,
    });
    std::fs::write(
        output.join("metrics.json"),
        serde_json::to_vec_pretty(&metrics).expect("serialize proof evidence"),
    )
    .expect("write proof evidence after training and fresh render assertions");
}

fn overlay(base: &LoadSpec, adapter: PathBuf) -> LoadSpec {
    let mut overlay = LoadSpec::new(base.weights.clone())
        .with_resolved_route(TRAINER_ID)
        .with_adapters(vec![AdapterSpec::new(adapter, 1.0, AdapterKind::Lora)]);
    overlay
        .prepare_file_sources()
        .expect("seal the trained adapter for its reload");
    base.reconfigured_adapters_from(&overlay)
        .expect("retain the base replay's route, sources and residency settings")
}

fn adapter_identity(path: &Path) -> Value {
    let bytes = std::fs::read(path).expect("read the validated LoRA artifact for its receipt");
    assert!(bytes.len() as u64 <= MAX_ADAPTER_BYTES);
    json!({ "bytes": bytes.len(), "sha256": format!("{:x}", Sha256::digest(&bytes)) })
}

fn fixture(square: bool) -> Image {
    let mut pixels = Vec::with_capacity((TRAIN_EDGE * TRAIN_EDGE * 3) as usize);
    let radius = i64::from(TRAIN_EDGE / 4);
    for y in 0..TRAIN_EDGE {
        for x in 0..TRAIN_EDGE {
            let dx = i64::from(x) - i64::from(TRAIN_EDGE / 2);
            let dy = i64::from(y) - i64::from(TRAIN_EDGE / 2);
            let stripe = (y / 6 % 8) as u8;
            let rgb = if square && dx.abs() < radius && dy.abs() < radius {
                [198, 53, 42]
            } else if !square && dx * dx + dy * dy < radius * radius {
                [27, 96, 180]
            } else {
                [244 - stripe, 228 - stripe, 198 - stripe]
            };
            pixels.extend(rgb);
        }
    }
    Image {
        width: TRAIN_EDGE,
        height: TRAIN_EDGE,
        pixels,
    }
}

fn save_rgb(path: &Path, image: &Image) {
    image::save_buffer(
        path,
        &image.pixels,
        image.width,
        image.height,
        image::ColorType::Rgb8,
    )
    .expect("save proof RGB image");
}

fn inspect_adapter(
    path: &Path,
    targets: &[Target],
    mode: TrainingMode,
) -> BTreeMap<String, Vec<f32>> {
    let size = std::fs::metadata(path)
        .expect("durable adapter exists")
        .len();
    assert!(
        size > 8 && size <= MAX_ADAPTER_BYTES,
        "invalid adapter length {size}"
    );
    let layout = safetensors_file_tensor_locations(path).expect("exact safeguarded adapter header");
    let metadata = gen_core::weightsmeta::safetensors_metadata_from_json(path, &layout.header_json)
        .expect("Dev adapter metadata");
    assert_eq!(metadata["family"], FAMILY);
    assert_eq!(metadata["baseModel"], TRAINER_ID);
    assert_eq!(metadata["trainingMode"], mode.as_str());
    let projections = adapters::inspect_layout(path, &layout, None, |name| {
        panic!("writer emitted an unexpected per-projection alpha tensor: {name}");
    })
    .expect("exact native Dev adapter interchange");
    adapters::verify_targets(&projections, targets)
        .expect("all requested split projections exported");
    assert!(projections
        .iter()
        .all(|p| p.rank == RANK as usize && p.scale == 1.0));
    assert_eq!(layout.tensors.len(), targets.len() * 2);
    assert!(layout.tensors.iter().all(|t| t.header.dtype == Dtype::F32));
    read_safetensors_tensor_payloads(path, |_| true, MAX_ADAPTER_BYTES)
        .expect("read only the trained LoRA factors")
        .into_iter()
        .map(|(name, bytes)| {
            let values = bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("FP32 value")))
                .collect::<Vec<_>>();
            assert!(values.iter().all(|&x| x.is_finite()), "non-finite {name}");
            (name, values)
        })
        .collect()
}

fn learned_updates(
    first: &BTreeMap<String, Vec<f32>>,
    raw: &BTreeMap<String, Vec<f32>>,
    ema: &BTreeMap<String, Vec<f32>>,
    targets: &[Target],
) -> Vec<Value> {
    targets
        .iter()
        .map(|target| {
            let a = format!("transformer.{}.lora_A.weight", target.path);
            let b = format!("transformer.{}.lora_B.weight", target.path);
            let max_delta = |lhs: &[f32], rhs: &[f32]| {
                assert_eq!(lhs.len(), rhs.len());
                lhs.iter()
                    .zip(rhs)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f32::max)
            };
            let a_changed = max_delta(&first[&a], &raw[&a]);
            let b_changed = max_delta(&first[&b], &raw[&b]);
            let first_b_peak = first[&b].iter().copied().map(f32::abs).fold(0.0, f32::max);
            let ema_from_first = max_delta(&first[&b], &ema[&b]);
            let ema_from_raw = max_delta(&raw[&b], &ema[&b]);
            assert!(
                first_b_peak > 0.0,
                "{} had no learned B factor after the first update",
                target.path
            );
            assert!(
                a_changed > 0.0 && b_changed > 0.0,
                "{} stopped updating after its first step",
                target.path
            );
            assert!(
                ema_from_first > 0.0 && ema_from_raw > 0.0,
                "{} did not publish an updated EMA shadow",
                target.path
            );
            json!({
                "path": target.path,
                "first_b_peak": first_b_peak,
                "a_change_after_first": a_changed,
                "b_change_after_first": b_changed,
                "ema_b_change_after_first": ema_from_first,
                "ema_b_difference_from_raw": ema_from_raw
            })
        })
        .collect()
}

fn assert_independent_qkv(raw: &BTreeMap<String, Vec<f32>>) {
    // All three projections have the same geometry, so repeated payloads would be
    // evidence of sharing rather than a difference in how the shapes were stored.
    for factor in ["lora_A", "lora_B"] {
        let key = |target| format!("transformer.{target}.{factor}.weight");
        for (first, second) in [(0, 1), (0, 2), (1, 2)] {
            let (a, b) = (TARGETS[first], TARGETS[second]);
            assert!(
                raw[&key(a)] != raw[&key(b)],
                "{a} and {b} share their {factor} payload"
            );
        }
    }
}

fn render(
    registry: &ProviderRegistry,
    spec: &LoadSpec,
    req: &GenerationRequest,
    backend: &str,
) -> Image {
    let renderer = registry
        .load(TRAINER_ID, spec)
        .expect("fresh registered Dev renderer");
    let descriptor = renderer.descriptor();
    assert_eq!(descriptor.backend, backend);
    assert_eq!(
        descriptor.capabilities.supports_guidance,
        !spec.adapters.is_empty()
    );
    if spec.adapters.is_empty() {
        let guided = GenerationRequest {
            guidance: Some(GUIDANCE),
            ..req.clone()
        };
        assert!(matches!(
            renderer.validate(&guided),
            Err(gen_core::Error::Unsupported(_))
        ));
    }
    let mut steps = 0;
    let output = renderer
        .generate(req, &mut |progress| {
            if let Progress::Step { current, total } = progress {
                assert_eq!(total, RENDER_STEPS);
                assert_eq!(current, steps + 1);
                steps = current;
            }
        })
        .expect("native registered render");
    assert_eq!(steps, RENDER_STEPS);
    let GenerationOutput::Images(mut images) = output else {
        panic!("registered Dev route did not return RGB images");
    };
    assert_eq!(images.len(), 1);
    let image = images.remove(0);
    assert_eq!((image.width, image.height), (RENDER_EDGE, RENDER_EDGE));
    assert_eq!(image.pixels.len(), (RENDER_EDGE * RENDER_EDGE * 3) as usize);
    assert!(
        image
            .pixels
            .chunks_exact(3)
            .any(|pixel| pixel != &image.pixels[..3]),
        "uniform model image"
    );
    image
}

fn require_image_delta(label: &str, base: &Image, adapted: &Image) -> (u64, u8, f64) {
    assert_eq!(base.pixels.len(), adapted.pixels.len());
    let mut changed = 0;
    let mut peak = 0;
    let mut total = 0;
    for (a, b) in base
        .pixels
        .chunks_exact(3)
        .zip(adapted.pixels.chunks_exact(3))
    {
        changed += u64::from(a != b);
        for (&a, &b) in a.iter().zip(b) {
            let delta = a.abs_diff(b);
            peak = peak.max(delta);
            total += u64::from(delta);
        }
    }
    let mean = total as f64 / base.pixels.len() as f64;
    assert!(
        changed * 100 >= u64::from(RENDER_EDGE).pow(2) && peak >= 2 && mean >= 0.1,
        "{label} had no meaningful effect: {changed} pixels changed, peak channel delta {peak}, mean channel delta {mean}"
    );
    (changed, peak, mean)
}
