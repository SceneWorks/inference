//! SW-7366: **H3-Image renders from RefMods on real weights (Candle/CUDA)**. One `#[ignore]`d test runs the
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

#![cfg_attr(not(feature = "cuda"), allow(dead_code, unused_imports))]

use std::path::PathBuf;

use candle_gen::candle_core::{Device, Tensor};
use candle_gen::gen_core::refmod::RefModExtractor;
use candle_gen::gen_core::{
    GenerationRequest, Image, LoadSpec, MemoryNumericTier, MemoryStrategy, WeightsSource,
};
use candle_gen_iris::train::teacher::Teacher;
use candle_gen_minimax_h3::image_memory_strategy::admission::{
    estimate, ladder, ImageRequestShape,
};
use candle_gen_minimax_h3::image_memory_strategy::facts_for;
use candle_gen_minimax_h3::refmod::load_refmod_extractor;
use gen_core_iris::train::repa::TeacherArch;
use gen_core_testkit::h3_image_refmod_probe::{
    planar_signed, run, ProbeBackend, ProbeLoad, ProbeRender, PATCH_GRID,
};

use crate::h3_image_acceptance_real::{bf16_spec, community_loras, load, lora};

fn env_dir(key: &str) -> PathBuf {
    let raw = std::env::var(key).unwrap_or_default();
    assert!(!raw.is_empty(), "{key} must be set");
    PathBuf::from(raw)
}

/// A device budget, at most `free`, that refuses every rung above bounded transformer residency and
/// holds that one.
fn streamed_budget(spec: &LoadSpec, req: &GenerationRequest, free: u64) -> u64 {
    let contract = load(spec).memory_strategy_contract().unwrap().clone();
    let tier = MemoryNumericTier {
        precision: spec.precision,
        quant: spec.quantize,
        component_precision_floors: &[],
    };
    let facts = facts_for(spec).expect("header-only facts of the real sources");
    let shape = ImageRequestShape::from_request(req).unwrap();
    let peaks = ladder(&contract, tier)
        .iter()
        .map(|s| {
            let peak = estimate(&contract, &facts, &shape, s)
                .unwrap()
                .peak_device_bytes();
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
    let budget = ((streamed + above) / 2).min(free);
    assert!(
        streamed <= budget && budget < above,
        "{budget} B must hold only the streamed rung: {peaks:?}"
    );
    budget
}

struct Cuda {
    teacher: Teacher,
    device: Device,
}

#[cfg(feature = "cuda")]
impl ProbeBackend for Cuda {
    fn name(&self) -> &'static str {
        "candle-cuda"
    }

    fn render(&mut self, label: &str, how: ProbeLoad, request: GenerationRequest) -> ProbeRender {
        use crate::h3_image_acceptance_real::{free_device_bytes, render_admitted};

        let free = free_device_bytes();
        let (spec, budget) = match how {
            ProbeLoad::Plain => (bf16_spec(false, Vec::new()), free),
            ProbeLoad::Vision => (bf16_spec(true, Vec::new()), free),
            ProbeLoad::StreamedLora => {
                let spec = bf16_spec(false, vec![lora(&community_loras()[0].1)]);
                let budget = streamed_budget(&spec, &request, free);
                (spec, budget)
            }
        };
        // Device-level use, so it counts anything else on the card; `nvidia-smi` reports MiB.
        let sampler = candle_gen::testkit::PeakSampler::start_rendered();
        let done = render_admitted(label, &spec, request, budget);
        let peak_bytes = sampler.stop() * 1024 * 1024;
        let strategy = done.admission.estimate.selection.strategy;
        assert!(
            how != ProbeLoad::StreamedLora
                || strategy == MemoryStrategy::BoundedTransformerResidency,
            "{label}: admitted on {strategy:?}"
        );
        ProbeRender {
            image: done.image,
            seconds: done.seconds,
            peak_bytes,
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
        let pixels = Tensor::from_vec(
            planar_signed(image),
            (1, 3, image.height as usize, image.width as usize),
            &self.device,
        )
        .unwrap();
        self.teacher
            .tokens(&pixels, (PATCH_GRID, PATCH_GRID))
            .and_then(|t| Ok(t.flatten_all()?.to_vec1::<f32>()?))
            .expect("DINOv2 patch tokens")
    }
}

#[test]
#[ignore = "needs MINIMAX_H3_IMAGE_SNAPSHOT + MINIMAX_H3_SNAPSHOT (text_encoder/ shards 1-12 and 14, vae/) + MINIMAX_H3_IMAGE_COMMUNITY_LORAS + IRIS_REPA_TEACHER_DIR + MINIMAX_H3_IMAGE_ACCEPTANCE_OUT and CUDA; twenty-two 1024² renders"]
fn h3_image_renders_from_every_refmod_kind_cuda() {
    #[cfg(not(feature = "cuda"))]
    panic!("the probe runs on the GPU; build with --features cuda");
    #[cfg(feature = "cuda")]
    {
        let device = Device::new_cuda(0).expect("CUDA device 0");
        let mut backend = Cuda {
            teacher: Teacher::load(
                &env_dir("IRIS_REPA_TEACHER_DIR"),
                TeacherArch::from_entrypoint("dinov2_vitb14").unwrap(),
                &device,
            )
            .expect("load dinov2-base"),
            device,
        };
        run(&mut backend, &env_dir("MINIMAX_H3_IMAGE_ACCEPTANCE_OUT"));
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED h3_image_refmod_real::h3_image_renders_from_every_refmod_kind_cuda"
        );
    }
}
