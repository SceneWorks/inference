//! Synthetic-DiT proof that one prepared H3-Image DiT stands in for a cold load.
//!
//! A resident generator keeps its DiT between requests and exchanges the adapter stack in place, and
//! it prepares the modulation with the reference rows' timestep whatever the request has. Both must
//! be invisible in the velocity. Gated from ordinary CI, registered in
//! `scripts/ci/model-inference-proofs.json`, and run only by the explicit model-proof workflow.

use super::*;
use crate::image_pipeline::ImageLayout;
use candle_gen::gen_core::{AdapterKind, AdapterSpec};
use gen_core_h3::h3_schedule::SigmaSchedule;

fn config() -> MiniMaxH3DitConfig {
    MiniMaxH3DitConfig {
        num_attention_heads: 4,
        attention_head_dim: 24,
        hidden_size: 64,
        num_layers: 2,
        num_refiner_layers: 2,
        ffn_dim: 32,
        text_dim: 40,
        freq_dim: 16,
        time_embed_hidden_dim: 64,
        time_embed_dim: 48,
        rope_freq_dim: 2,
        audio_in_channels: 0,
        variant: crate::dit::DitVariant::Image { num_pdd_heads: 6 },
        ..Default::default()
    }
}

fn weights() -> Weights {
    let mut map = candle_gen::candle_core::safetensors::load(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/dit_block.safetensors"
        ),
        &Device::Cpu,
    )
    .unwrap();
    for head in 0..6 {
        let wave = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (i as f32 * 0.13 + head as f32 * 0.7).sin() * scale)
                .collect()
        };
        map.insert(
            format!("pdd_proj_out.{head}.weight"),
            Tensor::from_vec(wave(96 * 64, 0.02), (96, 64), &Device::Cpu).unwrap(),
        );
        map.insert(
            format!("pdd_proj_out.{head}.bias"),
            Tensor::from_vec(wave(96, 0.005), 96, &Device::Cpu).unwrap(),
        );
    }
    Weights::from_map(map)
}

fn wave(shape: (usize, usize, usize), step: f32, scale: f32) -> Tensor {
    let n = shape.0 * shape.1 * shape.2;
    let values: Vec<f32> = (0..n).map(|i| (i as f32 * step).sin() * scale).collect();
    Tensor::from_vec(values, shape, &Device::Cpu).unwrap()
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn one_prepared_image_dit_serves_every_adapter_stack_and_mode() {
    let dir = tempfile::tempdir().unwrap();
    let lora = |name: &str, target: &str, value: f32| {
        let path = dir.path().join(name);
        let map: std::collections::HashMap<String, Tensor> = [
            (
                format!("transformer.transformer_blocks.{target}.lora_A.weight"),
                Tensor::full(value, (2, 64), &Device::Cpu).unwrap(),
            ),
            (
                format!("transformer.transformer_blocks.{target}.lora_B.weight"),
                Tensor::full(2.0 * value, (96, 2), &Device::Cpu).unwrap(),
            ),
        ]
        .into();
        candle_gen::candle_core::safetensors::save(&map, &path).unwrap();
        AdapterSpec::new(path, 0.75, AdapterKind::Lora)
    };
    let first = vec![lora("first.safetensors", "0.attn.to_q", 0.3)];
    let second = vec![lora("second.safetensors", "1.attn.to_k", 0.4)];

    let schedule = SigmaSchedule::h3_image_distilled().unwrap();
    let cold = |adapters: &[AdapterSpec], references: bool| {
        let mut dit =
            MiniMaxH3Dit::from_weights(&weights(), &config(), &Device::Cpu, DType::F32).unwrap();
        if !adapters.is_empty() {
            crate::adapters::apply_minimax_h3_image_adapters(&mut dit, adapters).unwrap();
        }
        PreparedImageDit::prepare(dit, schedule.timesteps(), references).unwrap()
    };
    let context = wave((1, 3, 40), 0.19, 0.4);
    let t2i = ImageLayout::text_to_image(3, 4, 4, [1, 2, 2]).unwrap();
    let edit = ImageLayout::edit(&[1, 0, 1], &[(2, 2); 2], 4, 4, [1, 2, 2]).unwrap();
    // The velocity of every step, and the prepared DiT back.
    let velocity = |prepared: PreparedImageDit, layout: &ImageLayout| {
        let rows = layout.num_reference_rows() + layout.num_image_rows();
        let latents = wave((1, rows, 96), 0.31, 0.5);
        let mut model = ImageDit::from_prepared(prepared, layout, &context).unwrap();
        let mut out = Vec::new();
        for step in 0..6 {
            let v = __model_proof_output!(model.forward_traced(
                step,
                &latents,
                &mut ImageDitTrace::default()
            ))
            .unwrap();
            out.extend(v.flatten_all().unwrap().to_vec1::<f32>().unwrap());
        }
        (out, model.into_prepared())
    };

    // Text-to-image and edit requests alternate on one DiT prepared with the reference timestep.
    let warm = cold(&first, true);
    assert!(warm.serves(schedule.timesteps(), false) && warm.serves(schedule.timesteps(), true));
    let (t2i_warm, warm) = velocity(warm, &t2i);
    let (edit_warm, warm) = velocity(warm, &edit);
    let t2i_only = cold(&first, false);
    assert!(!t2i_only.serves(schedule.timesteps(), true));
    let (t2i_first, t2i_only) = velocity(t2i_only, &t2i);
    assert_eq!(t2i_warm, t2i_first);
    assert!(
        ImageDit::from_prepared(t2i_only, &edit, &context).is_err(),
        "a DiT prepared without the reference timestep cannot run an edit"
    );
    assert_eq!(edit_warm, velocity(cold(&first, true), &edit).0);

    // The adapter stack is exchanged, then removed, on that same DiT.
    let mut warm = warm;
    warm.replace_adapters(&second).unwrap();
    let (swapped, mut warm) = velocity(warm, &t2i);
    assert_eq!(swapped, velocity(cold(&second, false), &t2i).0);
    assert_ne!(
        swapped, t2i_first,
        "the fixture LoRAs must move the velocity"
    );
    warm.replace_adapters(&[]).unwrap();
    let (bare, _) = velocity(warm, &t2i);
    assert_eq!(bare, velocity(cold(&[], false), &t2i).0);
    assert_ne!(bare, t2i_first);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::model::warm_tests::one_prepared_image_dit_serves_every_adapter_stack_and_mode");
}
