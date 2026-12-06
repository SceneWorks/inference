//! Synthetic tiny native autograd vs independent CPU PyTorch oracle. NO actual BFL weights.
use crate::common::{fixture, host_f32, ids_of, tiny_config, tiny_package};
use candle_gen::candle_core::{safetensors, DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::train::optim::TrainOptimizer;
use candle_gen_flux3::{training::TrainingGraph, Flux3Dit, SampleTokens};
use gen_core_flux3::training::lora_targets;
use std::collections::BTreeMap;

struct ScalarAdamState {
    weights: Vec<f32>,
    first: Vec<f64>,
    second: Vec<f64>,
}

struct ScalarAdam {
    state: BTreeMap<String, ScalarAdamState>,
}
impl ScalarAdam {
    fn new(graph: &TrainingGraph) -> Self {
        let mut state = BTreeMap::new();
        for factor in &graph.factors {
            for (suffix, var) in [
                ("lora_A.weight", &factor.down),
                ("lora_B.weight", &factor.up),
            ] {
                let weights = host_f32(var.as_tensor());
                let n = weights.len();
                state.insert(
                    format!("{}.{}", factor.target.native, suffix),
                    ScalarAdamState {
                        weights,
                        first: vec![0.0; n],
                        second: vec![0.0; n],
                    },
                );
            }
        }
        Self { state }
    }
    fn step(
        &mut self,
        graph: &TrainingGraph,
        grads: &candle_gen::candle_core::backprop::GradStore,
        step: i32,
    ) {
        let lr = 0.0003f32 as f64;
        let decay = 0.0001f32 as f64;
        for factor in &graph.factors {
            for (suffix, var) in [
                ("lora_A.weight", &factor.down),
                ("lora_B.weight", &factor.up),
            ] {
                let state = self
                    .state
                    .get_mut(&format!("{}.{}", factor.target.native, suffix))
                    .unwrap();
                for (i, gradient) in host_f32(grads.get(var.as_tensor()).unwrap())
                    .into_iter()
                    .enumerate()
                {
                    let g = gradient as f64;
                    state.first[i] = 0.9 * state.first[i] + 0.1 * g;
                    state.second[i] = 0.999 * state.second[i] + 0.001 * g * g;
                    let corrected_m = state.first[i] / (1.0 - 0.9f64.powi(step));
                    let corrected_v = state.second[i] / (1.0 - 0.999f64.powi(step));
                    state.weights[i] = (state.weights[i] as f64 * (1.0 - lr * decay)
                        - lr * corrected_m / (corrected_v.sqrt() + 1e-8))
                        as f32;
                }
            }
        }
    }
}

fn numeric(label: &str, got: &Tensor, expected: &Tensor, absolute: f32, relative: f32) {
    assert_eq!(got.dims(), expected.dims(), "{label}");
    let (got, expected) = (host_f32(got), host_f32(expected));
    let peak = expected
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0f32, f32::max);
    let error = got
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(got.iter().all(|v| v.is_finite()), "{label}: nonfinite");
    let worst = got
        .iter()
        .zip(&expected)
        .enumerate()
        .max_by(|(_, (a, b)), (_, (c, d))| ((*a - *b).abs()).total_cmp(&((*c - *d).abs())))
        .map(|(i, _)| i)
        .unwrap();
    assert!(
        error <= absolute + relative * peak,
        "{label}: absolute error {error}, expected peak {peak}, index {worst}, actual {}, reference {}", got[worst], expected[worst]
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn all_six_projection_families_and_earlier_blocks_match_two_adamw_steps() {
    let device = Device::Cpu;
    let mut config = tiny_config();
    config.dit.flow_map = false;
    let weights = safetensors::load(tiny_package().join("model.safetensors"), &device)
        .unwrap()
        .into_iter()
        .filter(|(k, _)| !k.starts_with("ref_time_in."))
        .collect();
    let vb = VarBuilder::from_tensors(weights, DType::F32, &device);
    let dit = Flux3Dit::from_var_builder(&vb, &config.dit, DType::F32, &device).unwrap();
    let golden = fixture("flux3_training_golden.safetensors");
    let initial = lora_targets(&config.dit, &[])
        .unwrap()
        .into_iter()
        .map(|t| {
            let a = golden
                .require(&format!("initial/{}.lora_A.weight", t.native))
                .clone();
            (t.native, a)
        })
        .collect::<BTreeMap<_, _>>();
    let graph = TrainingGraph::new(dit, 3, 1.5, &[], initial).unwrap();
    assert_eq!(
        graph.factors.len(),
        54,
        "independent Q/K/V A/B at every mode/shared block"
    );
    let frozen_before: Vec<Vec<u32>> = graph
        .dit
        .frozen_tensors()
        .into_iter()
        .map(|t| host_f32(t).into_iter().map(f32::to_bits).collect())
        .collect();
    assert!(!frozen_before.is_empty());
    let mut optimizer = TrainOptimizer::from_config("adamw", graph.vars(), 0.0003, 0.0001).unwrap();
    // Near-zero gradients make Adam's epsilon-conditioned update sensitive to
    // backend reduction rounding. Keep the graph's gradients/loss/velocity against
    // PyTorch, and independently verify the optimizer on the ACTUAL native grads.
    // The companion test pins native optimizer factors against identical PyTorch grads.
    let mut scalar = ScalarAdam::new(&graph);
    let (clean, noise) = (golden.require("clean"), golden.require("noise"));
    let target = noise.sub(clean).unwrap();
    let text_ids = ids_of(golden.require("text_ids"));
    let image_ids = ids_of(golden.require("image_ids"));
    let reference_ids = ids_of(golden.require("reference_ids"));
    for step in 0..2 {
        let sigma = host_f32(golden.require(&format!("step{step}/sigma")))[0];
        let image =
            ((clean * (1.0 - sigma) as f64).unwrap() + (noise * sigma as f64).unwrap()).unwrap();
        let samples = [SampleTokens {
            text: golden.require("text"),
            text_ids: &text_ids,
            image: &image,
            image_ids: &image_ids,
            image_cond: Some((golden.require("reference"), &reference_ids)),
            timestep: sigma,
            target_timestep: None,
        }];
        let prediction = graph.dit.forward_training(&samples).unwrap();
        numeric(
            "velocity",
            &prediction,
            golden.require(&format!("step{step}/prediction")),
            2e-7,
            1e-4,
        );
        let (loss_scalar, grads) = graph.loss_and_grads(&samples, &target, 1.0).unwrap();
        let loss_tensor = Tensor::from_vec(vec![loss_scalar], 1, &device).unwrap();
        numeric(
            "loss",
            &loss_tensor,
            golden.require(&format!("step{step}/loss")),
            2e-7,
            1e-5,
        );
        for factor in &graph.factors {
            for (suffix, var) in [
                ("lora_A.weight", &factor.down),
                ("lora_B.weight", &factor.up),
            ] {
                let name = format!("{}.{}", factor.target.native, suffix);
                let grad = grads
                    .get(var.as_tensor())
                    .unwrap_or_else(|| panic!("detached {name}"));
                numeric(
                    &format!("gradient {name}"),
                    grad,
                    golden.require(&format!("step{step}/gradient/{name}")),
                    1e-11,
                    2e-3,
                );
                if step == 1 {
                    assert!(
                        host_f32(grad).iter().any(|g| g.abs() > 0.0),
                        "zero gradient {name}"
                    );
                }
            }
        }
        scalar.step(&graph, &grads, step + 1);
        optimizer.step(&grads).unwrap();
        for factor in &graph.factors {
            for (suffix, var) in [
                ("lora_A.weight", &factor.down),
                ("lora_B.weight", &factor.up),
            ] {
                let name = format!("{}.{}", factor.target.native, suffix);
                numeric(
                    &format!("updated {name}"),
                    var.as_tensor(),
                    &Tensor::from_vec(scalar.state[&name].weights.clone(), var.shape(), &device)
                        .unwrap(),
                    2e-9,
                    1e-5,
                );
            }
        }
    }
    let frozen_after: Vec<Vec<u32>> = graph
        .dit
        .frozen_tensors()
        .into_iter()
        .map(|t| host_f32(t).into_iter().map(f32::to_bits).collect())
        .collect();
    assert_eq!(
        frozen_after, frozen_before,
        "frozen base DiT weights and QK norms must stay bit-identical across optimizer steps"
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED training_parity::all_six_projection_families_and_earlier_blocks_match_two_adamw_steps");
}

#[test]
fn shared_adamw_matches_torch_on_identical_source_gradients() {
    use candle_gen::candle_core::{backprop::GradStore, Var};
    let golden = fixture("flux3_training_golden.safetensors");
    let mut config = tiny_config();
    config.dit.flow_map = false;
    let mut named = Vec::new();
    for projection in lora_targets(&config.dit, &[]).unwrap() {
        for suffix in ["lora_A.weight", "lora_B.weight"] {
            let name = format!("{}.{}", projection.native, suffix);
            let var = Var::from_tensor(golden.require(&format!("initial/{name}"))).unwrap();
            named.push((name, var));
        }
    }
    let mut optimizer = TrainOptimizer::from_config(
        "adamw",
        named.iter().map(|(_, v)| v.clone()).collect(),
        0.0003,
        0.0001,
    )
    .unwrap();
    for step in 0..2 {
        let mut grads = GradStore::default();
        for (name, var) in &named {
            grads.insert(
                var.as_tensor(),
                golden
                    .require(&format!("step{step}/gradient/{name}"))
                    .clone(),
            );
        }
        optimizer.step(&grads).unwrap();
        for (name, var) in &named {
            numeric(
                &format!("identical-gradient AdamW {name}"),
                var.as_tensor(),
                golden.require(&format!("step{step}/factor/{name}")),
                2e-9,
                1e-5,
            );
        }
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn gradient_checkpointing_matches_uncheckpointed_gradients_on_both_workflows() {
    use gen_core_flux3::training::options::Workflow;

    let device = Device::Cpu;
    let mut config = tiny_config();
    config.dit.flow_map = false;
    let golden = fixture("flux3_training_golden.safetensors");
    let build_graph = || {
        let weights = safetensors::load(tiny_package().join("model.safetensors"), &device)
            .unwrap()
            .into_iter()
            .filter(|(k, _)| !k.starts_with("ref_time_in."))
            .collect();
        let vb = VarBuilder::from_tensors(weights, DType::F32, &device);
        let dit = Flux3Dit::from_var_builder(&vb, &config.dit, DType::F32, &device).unwrap();
        let initial = lora_targets(&config.dit, &[])
            .unwrap()
            .into_iter()
            .map(|t| {
                let a = golden
                    .require(&format!("initial/{}.lora_A.weight", t.native))
                    .clone();
                (t.native, a)
            })
            .collect::<BTreeMap<_, _>>();
        TrainingGraph::new(dit, 3, 1.5, &[], initial).unwrap()
    };

    let (clean, noise) = (golden.require("clean"), golden.require("noise"));
    let target = noise.sub(clean).unwrap();
    let text_ids = ids_of(golden.require("text_ids"));
    let image_ids = ids_of(golden.require("image_ids"));
    let reference_ids = ids_of(golden.require("reference_ids"));

    for workflow in [Workflow::PairedEdit, Workflow::Captioned] {
        let mono = build_graph();
        let ckpt = build_graph();
        let mut opt_mono =
            TrainOptimizer::from_config("adamw", mono.vars(), 0.0003, 0.0001).unwrap();
        let mut opt_ckpt =
            TrainOptimizer::from_config("adamw", ckpt.vars(), 0.0003, 0.0001).unwrap();

        for step in 0..2 {
            let sigma = host_f32(golden.require(&format!("step{step}/sigma")))[0];
            let image = ((clean * (1.0 - sigma) as f64).unwrap() + (noise * sigma as f64).unwrap())
                .unwrap();
            let image_cond = (workflow == Workflow::PairedEdit)
                .then(|| (golden.require("reference"), reference_ids.as_slice()));
            let samples = [SampleTokens {
                text: golden.require("text"),
                text_ids: &text_ids,
                image: &image,
                image_ids: &image_ids,
                image_cond,
                timestep: sigma,
                target_timestep: None,
            }];

            let (loss_mono, grads_mono) = mono
                .loss_and_grads_with_checkpointing(&samples, &target, 1.0, false)
                .unwrap();
            let (loss_ckpt, grads_ckpt) = ckpt
                .loss_and_grads_with_checkpointing(&samples, &target, 1.0, true)
                .unwrap();
            assert!(
                (loss_ckpt - loss_mono).abs() <= 1e-6,
                "{workflow:?} step {step}: loss mismatch ckpt={loss_ckpt} vs mono={loss_mono}"
            );

            for (mf, cf) in mono.factors.iter().zip(&ckpt.factors) {
                assert_eq!(mf.target.native, cf.target.native);
                for (suffix, mv, cv) in [
                    ("lora_A.weight", &mf.down, &cf.down),
                    ("lora_B.weight", &mf.up, &cf.up),
                ] {
                    let name = format!("{}.{}", mf.target.native, suffix);
                    let gm = grads_mono.get(mv.as_tensor());
                    let gc = grads_ckpt.get(cv.as_tensor());
                    if !workflow.trains(&name) {
                        assert!(
                            gm.is_none() && gc.is_none(),
                            "{workflow:?} step {step}: unreached factor {name} must stay absent"
                        );
                        continue;
                    }
                    let gm = gm.unwrap_or_else(|| panic!("mono missing {name}"));
                    let gc = gc.unwrap_or_else(|| panic!("ckpt missing {name}"));
                    numeric(
                        &format!("{workflow:?} step {step} {name}"),
                        gc,
                        gm,
                        1e-6,
                        1e-5,
                    );
                    if step == 1 {
                        assert!(
                            host_f32(gc).iter().any(|g| g.abs() > 0.0),
                            "{workflow:?}: zero checkpointed gradient {name}"
                        );
                    }
                }
            }

            opt_mono.step(&grads_mono).unwrap();
            opt_ckpt.step(&grads_ckpt).unwrap();
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED training_parity::gradient_checkpointing_matches_uncheckpointed_gradients_on_both_workflows");
}

/// SW-7433 AC2: FLUX3 residency planner selects Resident when budget fits all early + single
/// blocks + trunk, and Streamed1Block (1 block + trunk) when resident exceeds budget.
#[test]
fn block_residency_planner_accounts_for_flux3_1_block_plus_trunk() {
    let device = Device::Cpu;
    let mut config = tiny_config();
    config.dit.flow_map = false;
    let weights = safetensors::load(tiny_package().join("model.safetensors"), &device)
        .unwrap()
        .into_iter()
        .filter(|(k, _)| !k.starts_with("ref_time_in."))
        .collect();
    let vb = VarBuilder::from_tensors(weights, DType::F32, &device);
    let dit = Flux3Dit::from_var_builder(&vb, &config.dit, DType::F32, &device).unwrap();
    let initial = lora_targets(&config.dit, &[])
        .unwrap()
        .into_iter()
        .map(|t| {
            let a = Tensor::zeros((2, t.input), DType::F32, &device).unwrap();
            (t.native, a)
        })
        .collect::<BTreeMap<_, _>>();
    let graph = TrainingGraph::new(dit, 2, 2.0, &[], initial).unwrap();
    let trunk = graph.trunk_weight_bytes();
    let blocks = graph.block_weight_bytes();
    let max_blk = *blocks.iter().max().unwrap();
    let all_blks: u64 = blocks.iter().sum();
    assert!(blocks.len() >= 2 && max_blk > 0 && all_blks > max_blk);

    let cfg = candle_gen::gen_core::TrainingConfig {
        gradient_checkpointing: true,
        ..Default::default()
    };
    let resident = graph
        .plan_block_residency(&cfg, Some(trunk + all_blks + 1024))
        .unwrap();
    assert!(!resident.is_streamed());
    assert_eq!(resident.peak_device_weight_bytes, trunk + all_blks);

    let streamed = graph
        .plan_block_residency(&cfg, Some(trunk + max_blk + 1))
        .unwrap();
    assert!(streamed.is_streamed());
    assert_eq!(streamed.peak_device_weight_bytes, trunk + max_blk);
    assert_eq!(streamed.window_blocks, 1);
}

/// SW-7433 AC1: 1-block-window streaming matches resident checkpointed loss and adapter gradients
/// across both FLUX3 training workflows (`PairedEdit` and `Captioned`).
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn streamed_1_block_matches_resident_checkpointed_grads_on_both_workflows() {
    use gen_core_flux3::training::options::Workflow;
    let device = Device::Cpu;
    let mut config = tiny_config();
    config.dit.flow_map = false;
    let golden = fixture("flux3_training_golden.safetensors");
    let build_graph = || {
        let weights = safetensors::load(tiny_package().join("model.safetensors"), &device)
            .unwrap()
            .into_iter()
            .filter(|(k, _)| !k.starts_with("ref_time_in."))
            .collect();
        let vb = VarBuilder::from_tensors(weights, DType::F32, &device);
        let dit = Flux3Dit::from_var_builder(&vb, &config.dit, DType::F32, &device).unwrap();
        let initial = lora_targets(&config.dit, &[])
            .unwrap()
            .into_iter()
            .map(|t| {
                let a = golden
                    .require(&format!("initial/{}.lora_A.weight", t.native))
                    .clone();
                (t.native, a)
            })
            .collect::<BTreeMap<_, _>>();
        TrainingGraph::new(dit, 3, 1.5, &[], initial).unwrap()
    };

    let (clean, noise) = (golden.require("clean"), golden.require("noise"));
    let target = noise.sub(clean).unwrap();
    let text_ids = ids_of(golden.require("text_ids"));
    let image_ids = ids_of(golden.require("image_ids"));
    let reference_ids = ids_of(golden.require("reference_ids"));

    for workflow in [Workflow::PairedEdit, Workflow::Captioned] {
        let res = build_graph();
        let mut streamed = build_graph();
        let offloaded = streamed.offload_blocks_for_training().unwrap();
        assert!(offloaded >= 2 && streamed.is_block_swapped());
        let mut opt_res = TrainOptimizer::from_config("adamw", res.vars(), 0.0003, 0.0001).unwrap();
        let mut opt_stream =
            TrainOptimizer::from_config("adamw", streamed.vars(), 0.0003, 0.0001).unwrap();

        for step in 0..2 {
            let sigma = host_f32(golden.require(&format!("step{step}/sigma")))[0];
            let image = ((clean * (1.0 - sigma) as f64).unwrap() + (noise * sigma as f64).unwrap())
                .unwrap();
            let image_cond = (workflow == Workflow::PairedEdit)
                .then(|| (golden.require("reference"), reference_ids.as_slice()));
            let samples = [SampleTokens {
                text: golden.require("text"),
                text_ids: &text_ids,
                image: &image,
                image_ids: &image_ids,
                image_cond,
                timestep: sigma,
                target_timestep: None,
            }];

            let (loss_res, grads_res) = res
                .loss_and_grads_with_checkpointing(&samples, &target, 1.0, true)
                .unwrap();
            let (loss_stream, grads_stream) = streamed
                .loss_and_grads_with_checkpointing(&samples, &target, 1.0, true)
                .unwrap();
            assert!(
                (loss_res - loss_stream).abs() <= 1e-6,
                "{workflow:?} step {step}: loss mismatch streamed={loss_stream} vs res={loss_res}"
            );

            for (rf, sf) in res.factors.iter().zip(&streamed.factors) {
                for (suffix, rv, sv) in [
                    ("lora_A.weight", &rf.down, &sf.down),
                    ("lora_B.weight", &rf.up, &sf.up),
                ] {
                    let name = format!("{}.{}", rf.target.native, suffix);
                    let gr = grads_res.get(rv.as_tensor());
                    let gs = grads_stream.get(sv.as_tensor());
                    if !workflow.trains(&name) {
                        assert!(gr.is_none() && gs.is_none());
                        continue;
                    }
                    numeric(
                        &format!("{workflow:?} step {step} {name}"),
                        gs.unwrap(),
                        gr.unwrap(),
                        1e-6,
                        1e-5,
                    );
                }
            }

            opt_res.step(&grads_res).unwrap();
            opt_stream.step(&grads_stream).unwrap();
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED training_parity::streamed_1_block_matches_resident_checkpointed_grads_on_both_workflows");
}
