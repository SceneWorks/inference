//! Shared proof inputs and artifacts used by the Metal model validation cases.
use crate::gen_core::generator::{ExecutionFact, ExecutionIdentity};
use crate::gen_core::{GenerationMemory, Generator, NagConfig, TransformerComponent};
use crate::{
    AdapterKind, AdapterSpec, GenerationOutput, GenerationRequest, LoadShape, LoadSpec,
    OffloadPolicy, Quant, WeightsSource,
};
use mlx_rs::Array;
use std::path::{Path, PathBuf};

/// Optional authored controls for manual examples; entrypoints own process input reads.
/// Parsing checks authored f64 values before narrowing through the shared policy.
pub fn from_controls(
    prompt: Option<String>,
    phi: Option<String>,
    tau: Option<String>,
    alpha: Option<String>,
) -> Option<NagConfig> {
    let prompt = prompt?;
    let read = |value: Option<String>, default| {
        value.map_or(default, |v| v.parse::<f64>().expect("numeric NAG control"))
    };
    Some(
        NagConfig::from_authored(prompt, read(phi, 4.0), read(tau, 2.5), read(alpha, 0.25))
            .expect("valid NAG controls"),
    )
}

/// Assert that `execution` holds the controls [`crate::nag::attend`] records exactly when `request`
/// asks for active NAG. A report's NAG receipt comes from the request, so only these show that guided
/// attention ran.
pub fn assert_nag_attention_recorded(request: &GenerationRequest, execution: &ExecutionIdentity) {
    let identity = execution
        .resolved()
        .expect("capture a resolved native execution");
    let active = request.features.nag.as_ref().filter(|nag| nag.is_active());
    let names = NagConfig::default();
    for (key, value) in crate::nag::applied_controls(active.unwrap_or(&names)) {
        let expected = active.map(|_| ExecutionFact::f32_bits(value).expect("finite control"));
        assert_eq!(
            identity.provider_choices.get(key),
            expected.as_ref(),
            "{key}"
        );
    }
}

/// A small deterministic rank-one attention adapter exercises replay in the streamed block.
pub fn model_spec(root: PathBuf, adapter: &Path, q_path: &str, width: i32) -> LoadSpec {
    let vals: Vec<_> = (0..width).map(|i| ((i % 17) - 8) as f32 * 0.0005).collect();
    let a = Array::from_slice(&vals, &[1, width]);
    let b = Array::from_slice(&vals, &[width, 1]);
    let ka = format!("{q_path}.lora_A.weight");
    let kb = format!("{q_path}.lora_B.weight");
    Array::save_safetensors([(ka.as_str(), &a), (kb.as_str(), &b)], None, adapter).unwrap();
    LoadSpec::new(WeightsSource::Dir(root))
        .with_quant(Quant::Q4)
        .with_offload_policy(OffloadPolicy::Sequential)
        .with_load_shape(LoadShape::DeferredMaterialization)
        .with_adapters(vec![AdapterSpec::new(
            adapter.to_path_buf(),
            1.0,
            AdapterKind::Lora,
        )])
}

/// Fixed red fruit and blue background give a visible suppression target and a subject to preserve.
/// The negative text spans multiple caption blocks. 528x528 gives 1089 real patch tokens on Z:
/// its main attention also sees 31 learned image pad rows under unequal caption offsets.
pub fn steering(generator: &dyn Generator, out: &Path) {
    steering_with_negative(
        generator,
        out,
        "A bright blue studio backdrop fills the photograph, a deep cobalt blue wall and blue table, rich saturated azure and navy hues covering the entire background behind the subject, blue reflected light on the tabletop, every corner of the studio background painted an intense blue color.",
    );
}

/// Render the fixed-seed off, default and custom arms for an explicit negative prompt.
pub fn steering_with_negative(generator: &dyn Generator, out: &Path, negative_prompt: &str) {
    let mut req = GenerationRequest {
        prompt: "Studio photograph of a single red apple on a vivid blue background.".into(),
        width: 528,
        height: 528,
        count: 1,
        steps: Some(8),
        guidance: Some(0.0),
        seed: Some(1234),
        memory: Some(GenerationMemory {
            stage_residency: true,
            chunk_attention: true,
            stream_transformer_blocks: true,
            transformer_window_size: Some(1),
            transformer_window_component: Some(TransformerComponent::Dit),
            ..Default::default()
        }),
        ..Default::default()
    };
    let negative = NagConfig {
        negative_prompt: negative_prompt.into(),
        ..Default::default()
    };
    let custom = NagConfig {
        phi: 7.0,
        tau: 3.0,
        alpha: 0.40,
        ..negative.clone()
    };
    std::fs::create_dir_all(out).unwrap();
    let mut metrics = Vec::new();
    let mut previous = None;
    for (name, config) in [
        ("off", None),
        ("default", Some(negative)),
        ("custom", Some(custom)),
    ] {
        req.features.nag = config;
        mlx_rs::memory::clear_cache();
        mlx_rs::memory::reset_peak_memory();
        let started = std::time::Instant::now();
        let mut reported_steps = Vec::new();
        let completed = generator
            .generate_with_execution_report(&req, &mut |p| {
                if let crate::Progress::Step { current, .. } = p {
                    reported_steps.push(current);
                }
            })
            .expect("complete native render");
        let seconds = started.elapsed().as_secs_f64();
        let peak = mlx_rs::memory::get_peak_memory();
        let identity = completed
            .execution
            .resolved()
            .expect("capture a resolved native execution");
        let report = completed.generation;
        assert_nag_attention_recorded(&req, &completed.execution);
        if generator.descriptor().id == "z_image_turbo" && req.features.nag.is_some() {
            let ExecutionFact::Resolved { value } = &identity.quality_policy else {
                panic!("missing Z-Image quality policy");
            };
            assert_eq!(
                value["nag.distinct_image_pad_rope"], true,
                "fixture must exercise unequal padded captions and nonzero image padding"
            );
        }
        assert_eq!(
            report.nag,
            req.features.nag.as_ref().map(|n| n.execution_report(8))
        );
        assert!(reported_steps.contains(&8));
        let Some(GenerationOutput::Images(images)) = report.output else {
            panic!("expected image output")
        };
        let [image] = images.as_slice() else {
            panic!("expected one image")
        };
        assert_eq!((image.width, image.height), (528, 528));
        assert!(image.pixels.iter().min() < image.pixels.iter().max());
        if let Some(prev) = previous.as_ref() {
            assert!(
                prev != &image.pixels,
                "{name} must change the fixed-seed render"
            );
        }
        previous = Some(image.pixels.clone());
        super::save_png(image, out.join(format!("{name}.png")));
        // Continuous blue dominance across the frame; report alongside the retained image for inspection.
        let blue = image
            .pixels
            .chunks_exact(3)
            .map(|p| f64::from(p[2].saturating_sub(p[0].max(p[1]))))
            .sum::<f64>()
            / f64::from(image.width * image.height);
        metrics.push(serde_json::json!({"arm":name,"requested":req.features.nag,"execution":completed.execution,"receipt":report.nag,"seconds":seconds,
            "peak_active_bytes":peak,"progress_steps":reported_steps,"mean_blue_dominance":blue}));
    }
    let evidence = serde_json::json!({"provider":generator.descriptor().id,"prompt":req.prompt,"seed":req.seed,
        "width":req.width,"height":req.height,"tier":"q4","block_window":1,"adapter":"rank-1 main block 0 query projection","arms":metrics});
    std::fs::write(
        out.join("metrics.json"),
        serde_json::to_vec_pretty(&evidence).unwrap(),
    )
    .unwrap();
    println!("{evidence}");
}
