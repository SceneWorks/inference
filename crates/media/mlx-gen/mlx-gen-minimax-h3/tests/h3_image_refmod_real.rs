//! SW-7366: **H3-Image renders from RefMods on real weights (MLX)**. One `#[ignore]`d test runs the
//! shared probe, `gen_core_testkit::h3_image_refmod_probe`, which states the cases, what is asserted
//! and what the reported identity score does and does not show.
//!
//! Inputs, all required:
//!
//! * `MINIMAX_H3_IMAGE_SNAPSHOT`: MiniMax-H3-Image (`transformer_diffusers/`, `vae_diffusers/`,
//!   `tokenizer/`);
//! * `MINIMAX_H3_SNAPSHOT`: MiniMax-H3's `text_encoder/` shards 1-12 and 14, and `vae/`, which the
//!   RefMod extractor reads;
//! * `MINIMAX_H3_IMAGE_COMMUNITY_LORAS`: `name=path`, one community H3-Image LoRA;
//! * `IRIS_REPA_TEACHER_DIR`: `facebook/dinov2-base` (`model.safetensors`), the frozen encoder behind
//!   the identity score;
//! * `MINIMAX_H3_IMAGE_ACCEPTANCE_OUT`: where the PNGs, RefMods, `receipt.json` and
//!   `contact-sheet.png` go.
//!
//! No image is supplied: every reference is rendered or drawn by the run itself.

use std::path::PathBuf;

use gen_core_iris::train::repa::TeacherArch;
use gen_core_testkit::h3_image_refmod_probe::{
    planar_signed, run, ProbeBackend, ProbeLoad, ProbeRender, PATCH_GRID,
};
use mlx_gen::gen_core::refmod::RefModExtractor;
use mlx_gen::gen_core::{GenerationRequest, LoadSpec, MemoryBudget, MemoryStrategy, WeightsSource};
use mlx_gen::media::Image;
use mlx_gen_iris::train::teacher::Teacher;
use mlx_gen_minimax_h3::h3_image::admission::{
    estimate, ladder, ImageMemoryFacts, ImageRequestShape,
};
use mlx_gen_minimax_h3::refmod::load_refmod_extractor;
use mlx_gen_minimax_h3::training::memory::device_budget;

use crate::h3_image_acceptance_real::{bf16_spec, community_loras, load, lora, render_admitted};

fn env_dir(key: &str) -> PathBuf {
    let raw = std::env::var(key).unwrap_or_default();
    assert!(!raw.is_empty(), "{key} must be set");
    PathBuf::from(raw)
}

/// A budget that refuses every rung above bounded transformer residency and holds that one.
fn streamed_budget(spec: &LoadSpec, req: &GenerationRequest) -> MemoryBudget {
    let contract = load(spec).memory_strategy_contract().unwrap().clone();
    let tier = mlx_gen::request_scope::loaded_tier(spec);
    let facts = ImageMemoryFacts::resolve(spec).unwrap();
    let shape = ImageRequestShape::from_request(req).unwrap();
    let peaks = ladder(&contract, tier)
        .into_iter()
        .map(|s| {
            let peak = estimate(&contract, &facts, &shape, &s)
                .unwrap()
                .peak_bytes();
            (s.strategy, peak)
        })
        .collect::<Vec<_>>();
    let streamed = peaks
        .iter()
        .find(|(s, _)| *s == MemoryStrategy::BoundedTransformerResidency)
        .expect("the deferred load streams with a LoRA")
        .1;
    let above = peaks
        .iter()
        .filter(|(s, _)| *s != MemoryStrategy::BoundedTransformerResidency)
        .map(|(_, peak)| *peak)
        .min()
        .expect("a rung above");
    assert!(
        streamed < above,
        "the streamed rung must need less: {peaks:?}"
    );
    MemoryBudget {
        total_bytes: (streamed + above) / 2,
        committed_bytes: 0,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    }
}

struct Mlx {
    teacher: Teacher,
}

impl ProbeBackend for Mlx {
    fn name(&self) -> &'static str {
        "mlx"
    }

    fn render(&mut self, label: &str, how: ProbeLoad, request: GenerationRequest) -> ProbeRender {
        let (spec, budget) = match how {
            ProbeLoad::Plain => (bf16_spec(false, Vec::new()), device_budget()),
            ProbeLoad::Vision => (bf16_spec(true, Vec::new()), device_budget()),
            ProbeLoad::StreamedLora => {
                let spec = bf16_spec(false, vec![lora(&community_loras()[0].1)]);
                let budget = streamed_budget(&spec, &request);
                (spec, budget)
            }
        };
        let done = render_admitted(label, &spec, request, budget);
        let strategy = done.admission.estimate.selection.strategy;
        assert!(
            how != ProbeLoad::StreamedLora
                || strategy == MemoryStrategy::BoundedTransformerResidency,
            "{label}: admitted on {strategy:?}"
        );
        ProbeRender {
            image: done.image,
            seconds: done.seconds,
            peak_bytes: done.peak_bytes,
            strategy: format!("{strategy:?}"),
            execution: serde_json::to_value(&done.execution).unwrap(),
        }
    }

    fn extractor(&mut self) -> Box<dyn RefModExtractor> {
        load_refmod_extractor(&LoadSpec::new(WeightsSource::Dir(env_dir(
            "MINIMAX_H3_SNAPSHOT",
        ))))
        .expect("load the RefMod extractor")
    }

    fn patch_tokens(&mut self, image: &Image) -> Vec<f32> {
        let pixels = mlx_rs::Array::from_slice(
            &planar_signed(image),
            &[1, 3, image.height as i32, image.width as i32],
        );
        let tokens = self
            .teacher
            .tokens(&pixels, (PATCH_GRID, PATCH_GRID))
            .expect("DINOv2 patch tokens");
        tokens.eval().expect("evaluate the patch tokens");
        tokens.as_slice::<f32>().to_vec()
    }
}

#[test]
#[ignore = "needs MINIMAX_H3_IMAGE_SNAPSHOT + MINIMAX_H3_SNAPSHOT (text_encoder/ shards 1-12 and 14, vae/) + MINIMAX_H3_IMAGE_COMMUNITY_LORAS + IRIS_REPA_TEACHER_DIR + MINIMAX_H3_IMAGE_ACCEPTANCE_OUT; twenty-two 1024² renders"]
fn h3_image_renders_from_every_refmod_kind() {
    let mut backend = Mlx {
        teacher: Teacher::load(
            &env_dir("IRIS_REPA_TEACHER_DIR"),
            TeacherArch::from_entrypoint("dinov2_vitb14").unwrap(),
        )
        .expect("load dinov2-base"),
    };
    run(&mut backend, &env_dir("MINIMAX_H3_IMAGE_ACCEPTANCE_OUT"));
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED h3_image_refmod_real::h3_image_renders_from_every_refmod_kind"
    );
}
