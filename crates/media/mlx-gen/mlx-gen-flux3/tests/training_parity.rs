//! Synthetic CPU PyTorch oracle; executed only on supported MLX hosts.
use crate::common::{cpu_process, fixture, host_f32, on_cpu, tiny_base_config, tiny_package};
use gen_core_flux3::training::lora_targets;
use mlx_gen::{train::lora::LoraParams, weights::Weights};
use mlx_gen_flux3::{
    training::{optim::SourceAdamW, TrainingGraph},
    Flux3Dit, SampleTokens,
};
use mlx_rs::{Array, Dtype};
use std::collections::BTreeMap;

struct ScalarState {
    weights: Vec<f32>,
    first: Vec<f64>,
    second: Vec<f64>,
}
struct ScalarAdam {
    state: BTreeMap<String, ScalarState>,
}
impl ScalarAdam {
    fn new(params: &LoraParams) -> Self {
        Self {
            state: params
                .iter()
                .map(|(key, array)| {
                    let weights = host_f32(array);
                    let n = weights.len();
                    (
                        key.to_string(),
                        ScalarState {
                            weights,
                            first: vec![0.0; n],
                            second: vec![0.0; n],
                        },
                    )
                })
                .collect(),
        }
    }
    fn step(&mut self, grads: &LoraParams, step: i32) {
        let lr = 0.0003f32 as f64;
        let decay = 0.0001f32 as f64;
        for (name, gradient) in grads {
            let state = self.state.get_mut(name.as_ref()).unwrap();
            for (i, gradient) in host_f32(gradient).into_iter().enumerate() {
                let g = gradient as f64;
                state.first[i] = 0.9 * state.first[i] + 0.1 * g;
                state.second[i] = 0.999 * state.second[i] + 0.001 * g * g;
                let m = state.first[i] / (1.0 - 0.9f64.powi(step));
                let v = state.second[i] / (1.0 - 0.999f64.powi(step));
                state.weights[i] = (state.weights[i] as f64 * (1.0 - lr * decay)
                    - lr * m / (v.sqrt() + 1e-8)) as f32;
            }
        }
    }
}

fn ids_of(array: &Array) -> Vec<[f32; 4]> {
    host_f32(array)
        .chunks_exact(4)
        .map(|v| [v[0], v[1], v[2], v[3]])
        .collect()
}

fn numeric(label: &str, got: &Array, expected: &Array, absolute: f32, relative: f32) {
    assert_eq!(got.shape(), expected.shape(), "{label}");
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
    assert!(
        error <= absolute + relative * peak,
        "{label}: error {error}, peak {peak}"
    );
}

#[test]
fn all_six_projection_families_match_two_adamw_steps() {
    cpu_process(
        "training_parity::all_six_projection_families_match_two_adamw_steps",
        || {
            on_cpu(|| {
                let config = tiny_base_config();
                let mut weights =
                    Weights::from_file(tiny_package().join("model.safetensors")).unwrap();
                let remove = weights
                    .keys()
                    .filter(|key| key.starts_with("ref_time_in."))
                    .map(str::to_owned)
                    .collect::<Vec<_>>();
                for key in remove {
                    weights.remove(&key);
                }
                let dit = Flux3Dit::from_weights(&weights, &config.dit, Dtype::Float32).unwrap();
                let mut graph = TrainingGraph::new(dit, 3, 1.5, &[]).unwrap();
                let frozen_before: Vec<Vec<u32>> = graph
                    .dit
                    .arrays()
                    .into_iter()
                    .map(|a| host_f32(a).into_iter().map(f32::to_bits).collect())
                    .collect();
                assert!(!frozen_before.is_empty());
                let golden = fixture("flux3_training_golden.safetensors");
                let mut params = LoraParams::new();
                for target in lora_targets(&config.dit, &[]).unwrap() {
                    for suffix in ["lora_A.weight", "lora_B.weight"] {
                        let name = format!("{}.{}", target.native, suffix);
                        params.insert(
                            name.clone().into(),
                            golden.require(&format!("initial/{name}")).unwrap().clone(),
                        );
                    }
                }
                assert_eq!(params.len(), 108);
                let mut optimizer = SourceAdamW::new(0.0003, 0.0001).unwrap();
                let mut scalar = ScalarAdam::new(&params);
                let get = |key: &str| golden.require(key).unwrap();
                let clean = get("clean");
                let noise = get("noise");
                let target = noise.subtract(clean).unwrap();
                let text_ids = ids_of(get("text_ids"));
                let image_ids = ids_of(get("image_ids"));
                let reference_ids = ids_of(get("reference_ids"));
                for step in 0..2 {
                    let sigma = host_f32(get(&format!("step{step}/sigma")))[0];
                    let image = clean
                        .multiply(Array::from_f32(1.0 - sigma))
                        .unwrap()
                        .add(noise.multiply(Array::from_f32(sigma)).unwrap())
                        .unwrap();
                    let samples = [SampleTokens {
                        text: get("text"),
                        text_ids: &text_ids,
                        image: &image,
                        image_ids: &image_ids,
                        image_cond: Some((get("reference"), &reference_ids)),
                        timestep: sigma,
                        target_timestep: None,
                    }];
                    let prediction = graph.forward_training(&params, &samples).unwrap();
                    numeric(
                        "velocity",
                        &prediction,
                        get(&format!("step{step}/prediction")),
                        2e-7,
                        1e-4,
                    );
                    let (loss, grads) = graph
                        .loss_and_grads(&params, &samples, &target, 1.0)
                        .unwrap();
                    numeric(
                        "loss",
                        &Array::from_f32(loss).reshape(&[1]).unwrap(),
                        get(&format!("step{step}/loss")),
                        2e-7,
                        1e-5,
                    );
                    for (name, gradient) in &grads {
                        numeric(
                            &format!("gradient {name}"),
                            gradient,
                            get(&format!("step{step}/gradient/{name}")),
                            1e-11,
                            2e-3,
                        );
                        if step == 1 {
                            assert!(
                                host_f32(gradient).iter().any(|g| g.abs() > 0.0),
                                "zero gradient {name}"
                            );
                        }
                    }
                    assert_eq!(grads.len(), 108);
                    scalar.step(&grads, step + 1);
                    optimizer.step(&mut params, &grads).unwrap();
                    for (name, factor) in &params {
                        numeric(
                            &format!("updated {name}"),
                            factor,
                            &Array::from_slice(
                                &scalar.state[name.as_ref()].weights,
                                factor.shape(),
                            ),
                            2e-9,
                            1e-5,
                        );
                    }
                }
                let frozen_after: Vec<Vec<u32>> = graph
                    .dit
                    .arrays()
                    .into_iter()
                    .map(|a| host_f32(a).into_iter().map(f32::to_bits).collect())
                    .collect();
                assert_eq!(
                    frozen_after, frozen_before,
                    "frozen base DiT weights and QK norms must stay bit-identical across optimizer steps"
                );
            })
        },
    );
}

#[test]
fn corrected_adamw_matches_identical_torch_gradients() {
    cpu_process(
        "training_parity::corrected_adamw_matches_identical_torch_gradients",
        || {
            on_cpu(|| {
                let golden = fixture("flux3_training_golden.safetensors");
                let config = tiny_base_config();
                let mut params = LoraParams::new();
                for projection in lora_targets(&config.dit, &[]).unwrap() {
                    for suffix in ["lora_A.weight", "lora_B.weight"] {
                        let name = format!("{}.{}", projection.native, suffix);
                        params.insert(
                            name.clone().into(),
                            golden.require(&format!("initial/{name}")).unwrap().clone(),
                        );
                    }
                }
                let mut optimizer = SourceAdamW::new(0.0003, 0.0001).unwrap();
                for step in 0..2 {
                    let grads: LoraParams = params
                        .keys()
                        .map(|name| {
                            (
                                name.clone(),
                                golden
                                    .require(&format!("step{step}/gradient/{name}"))
                                    .unwrap()
                                    .clone(),
                            )
                        })
                        .collect();
                    optimizer.step(&mut params, &grads).unwrap();
                    for (name, factor) in &params {
                        numeric(
                            &format!("identical-gradient AdamW {name}"),
                            factor,
                            golden
                                .require(&format!("step{step}/factor/{name}"))
                                .unwrap(),
                            2e-9,
                            1e-5,
                        );
                    }
                }
            })
        },
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn gradient_checkpointing_matches_uncheckpointed_gradients_on_both_workflows() {
    use gen_core_flux3::training::options::Workflow;

    cpu_process(
        "training_parity::gradient_checkpointing_matches_uncheckpointed_gradients_on_both_workflows",
        || {
            on_cpu(|| {
                let config = tiny_base_config();
                let load_graph_and_params = || {
                    let mut weights =
                        Weights::from_file(tiny_package().join("model.safetensors")).unwrap();
                    let remove = weights
                        .keys()
                        .filter(|key| key.starts_with("ref_time_in."))
                        .map(str::to_owned)
                        .collect::<Vec<_>>();
                    for key in remove {
                        weights.remove(&key);
                    }
                    let dit =
                        Flux3Dit::from_weights(&weights, &config.dit, Dtype::Float32).unwrap();
                    let graph = TrainingGraph::new(dit, 3, 1.5, &[]).unwrap();
                    let golden = fixture("flux3_training_golden.safetensors");
                    let mut params = LoraParams::new();
                    for target in lora_targets(&config.dit, &[]).unwrap() {
                        for suffix in ["lora_A.weight", "lora_B.weight"] {
                            let name = format!("{}.{}", target.native, suffix);
                            params.insert(
                                name.clone().into(),
                                golden.require(&format!("initial/{name}")).unwrap().clone(),
                            );
                        }
                    }
                    (graph, params)
                };

                let golden = fixture("flux3_training_golden.safetensors");
                let get = |key: &str| golden.require(key).unwrap();
                let clean = get("clean");
                let noise = get("noise");
                let target = noise.subtract(clean).unwrap();
                let text_ids = ids_of(get("text_ids"));
                let image_ids = ids_of(get("image_ids"));
                let reference_ids = ids_of(get("reference_ids"));

                for workflow in [Workflow::PairedEdit, Workflow::Captioned] {
                    let (mut mono, mut params_mono) = load_graph_and_params();
                    let (mut ckpt, mut params_ckpt) = load_graph_and_params();
                    let mut opt_mono = SourceAdamW::new(0.0003, 0.0001).unwrap();
                    let mut opt_ckpt = SourceAdamW::new(0.0003, 0.0001).unwrap();

                    for step in 0..2 {
                        let sigma = host_f32(get(&format!("step{step}/sigma")))[0];
                        let image = clean
                            .multiply(Array::from_f32(1.0 - sigma))
                            .unwrap()
                            .add(noise.multiply(Array::from_f32(sigma)).unwrap())
                            .unwrap();
                        let image_cond = (workflow == Workflow::PairedEdit)
                            .then(|| (get("reference"), reference_ids.as_slice()));
                        let samples = [SampleTokens {
                            text: get("text"),
                            text_ids: &text_ids,
                            image: &image,
                            image_ids: &image_ids,
                            image_cond,
                            timestep: sigma,
                            target_timestep: None,
                        }];

                        let (loss_mono, grads_mono) = mono
                            .loss_and_grads_with_checkpointing(
                                &params_mono,
                                &samples,
                                &target,
                                1.0,
                                false,
                            )
                            .unwrap();
                        let (loss_ckpt, grads_ckpt) = ckpt
                            .loss_and_grads_with_checkpointing(
                                &params_ckpt,
                                &samples,
                                &target,
                                1.0,
                                true,
                            )
                            .unwrap();
                        assert!(
                            (loss_ckpt - loss_mono).abs() <= 1e-6,
                            "{workflow:?} step {step}: loss mismatch ckpt={loss_ckpt} vs mono={loss_mono}"
                        );
                        assert_eq!(grads_ckpt.len(), grads_mono.len());

                        for (name, gm) in &grads_mono {
                            let gc = grads_ckpt
                                .get(name)
                                .unwrap_or_else(|| panic!("ckpt missing {name}"));
                            numeric(
                                &format!("{workflow:?} step {step} {name}"),
                                gc,
                                gm,
                                1e-6,
                                1e-5,
                            );
                            if !workflow.trains(name) {
                                assert!(
                                    host_f32(gc).iter().all(|g| *g == 0.0),
                                    "{workflow:?} step {step}: unreached {name} must stay zero"
                                );
                            } else if step == 1 {
                                assert!(
                                    host_f32(gc).iter().any(|g| g.abs() > 0.0),
                                    "{workflow:?}: zero checkpointed gradient {name}"
                                );
                            }
                        }

                        let step_mono: LoraParams = grads_mono
                            .into_iter()
                            .filter(|(k, _)| workflow.trains(k))
                            .collect();
                        let step_ckpt: LoraParams = grads_ckpt
                            .into_iter()
                            .filter(|(k, _)| workflow.trains(k))
                            .collect();
                        opt_mono.step(&mut params_mono, &step_mono).unwrap();
                        opt_ckpt.step(&mut params_ckpt, &step_ckpt).unwrap();
                    }
                }
                #[cfg(feature = "model-inference-proof")]
                println!("\nMODEL_INFERENCE_BODY_COMPLETED training_parity::gradient_checkpointing_matches_uncheckpointed_gradients_on_both_workflows");
            })
        },
    );
}

/// SW-7433 AC2: MLX FLUX3 residency planner selects Resident when budget fits all blocks + trunk
/// and Streamed1Block (1 block + trunk) when resident exceeds budget.
#[test]
fn block_residency_planner_accounts_for_mlx_flux3_1_block_plus_trunk() {
    let mib = 1024u64 * 1024;
    let trunk = 256 * mib;
    let per_blk = 220 * mib;
    let total_blocks = 3 * 5 + 20;
    let cfg = mlx_gen::gen_core::TrainingConfig {
        gradient_checkpointing: true,
        ..Default::default()
    };
    let resident = mlx_gen::train::block_swap::plan_block_residency(
        &cfg,
        trunk,
        vec![per_blk; total_blocks],
        0,
        Some(trunk + total_blocks as u64 * per_blk + mib),
    )
    .unwrap();
    assert!(!resident.is_streamed());
    assert_eq!(
        resident.peak_device_weight_bytes,
        trunk + total_blocks as u64 * per_blk
    );

    let streamed = mlx_gen::train::block_swap::plan_block_residency(
        &cfg,
        trunk,
        vec![per_blk; total_blocks],
        0,
        Some(trunk + 2 * per_blk),
    )
    .unwrap();
    assert!(streamed.is_streamed());
    assert_eq!(streamed.peak_device_weight_bytes, trunk + per_blk);
    assert_eq!(streamed.window_blocks, 1);
}

/// SW-7433 AC1: 1-block-window streaming backed by `LazyBlockWeights` matches resident
/// checkpointed loss and adapter gradients across both FLUX3 workflows on MLX.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn streamed_1_block_matches_resident_checkpointed_grads_on_both_workflows() {
    use gen_core_flux3::training::options::Workflow;
    use mlx_gen::train::block_swap::LazyBlockWeights;

    cpu_process(
        "training_parity::streamed_1_block_matches_resident_checkpointed_grads_on_both_workflows",
        || {
            on_cpu(|| {
                let config = tiny_base_config();
                let model_path = tiny_package().join("model.safetensors");
                let load_graph_and_params = || {
                    let mut weights = Weights::from_file(&model_path).unwrap();
                    let remove = weights
                        .keys()
                        .filter(|key| key.starts_with("ref_time_in."))
                        .map(str::to_owned)
                        .collect::<Vec<_>>();
                    for key in remove {
                        weights.remove(&key);
                    }
                    let dit =
                        Flux3Dit::from_weights(&weights, &config.dit, Dtype::Float32).unwrap();
                    let graph = TrainingGraph::new(dit, 3, 1.5, &[]).unwrap();
                    let golden = fixture("flux3_training_golden.safetensors");
                    let mut params = LoraParams::new();
                    for target in lora_targets(&config.dit, &[]).unwrap() {
                        for suffix in ["lora_A.weight", "lora_B.weight"] {
                            let name = format!("{}.{}", target.native, suffix);
                            params.insert(
                                name.clone().into(),
                                golden.require(&format!("initial/{name}")).unwrap().clone(),
                            );
                        }
                    }
                    (graph, params)
                };

                let golden = fixture("flux3_training_golden.safetensors");
                let get = |key: &str| golden.require(key).unwrap();
                let clean = get("clean");
                let noise = get("noise");
                let target = noise.subtract(clean).unwrap();
                let text_ids = ids_of(get("text_ids"));
                let image_ids = ids_of(get("image_ids"));
                let reference_ids = ids_of(get("reference_ids"));

                for workflow in [Workflow::PairedEdit, Workflow::Captioned] {
                    let (mut res, mut params_res) = load_graph_and_params();
                    let (mut streamed, mut params_stream) = load_graph_and_params();
                    let freed =
                        streamed.enable_streamed_1_block(LazyBlockWeights::from_file(&model_path));
                    assert!(freed >= 2 && streamed.is_block_swapped());
                    let mut opt_res = SourceAdamW::new(0.0003, 0.0001).unwrap();
                    let mut opt_stream = SourceAdamW::new(0.0003, 0.0001).unwrap();

                    for step in 0..2 {
                        let sigma = host_f32(get(&format!("step{step}/sigma")))[0];
                        let image = clean
                            .multiply(Array::from_f32(1.0 - sigma))
                            .unwrap()
                            .add(noise.multiply(Array::from_f32(sigma)).unwrap())
                            .unwrap();
                        let image_cond = (workflow == Workflow::PairedEdit)
                            .then(|| (get("reference"), reference_ids.as_slice()));
                        let samples = [SampleTokens {
                            text: get("text"),
                            text_ids: &text_ids,
                            image: &image,
                            image_ids: &image_ids,
                            image_cond,
                            timestep: sigma,
                            target_timestep: None,
                        }];

                        let (loss_res, grads_res) = res
                            .loss_and_grads_with_checkpointing(
                                &params_res,
                                &samples,
                                &target,
                                1.0,
                                true,
                            )
                            .unwrap();
                        let (loss_stream, grads_stream, diag) = streamed
                            .loss_and_grads_streamed(&params_stream, &samples, &target, 1.0)
                            .unwrap();
                        assert_eq!(diag.peak_live_blocks, 1);
                        assert!(
                            (loss_res - loss_stream).abs() <= 1e-6,
                            "{workflow:?} step {step}: loss mismatch streamed={loss_stream} vs res={loss_res}"
                        );
                        assert_eq!(grads_stream.len(), grads_res.len());

                        for (name, gr) in &grads_res {
                            let gs = grads_stream
                                .get(name)
                                .unwrap_or_else(|| panic!("streamed missing {name}"));
                            numeric(
                                &format!("{workflow:?} step {step} {name}"),
                                gs,
                                gr,
                                1e-6,
                                1e-5,
                            );
                        }

                        let step_res: LoraParams = grads_res
                            .into_iter()
                            .filter(|(k, _)| workflow.trains(k))
                            .collect();
                        let step_stream: LoraParams = grads_stream
                            .into_iter()
                            .filter(|(k, _)| workflow.trains(k))
                            .collect();
                        opt_res.step(&mut params_res, &step_res).unwrap();
                        opt_stream.step(&mut params_stream, &step_stream).unwrap();
                    }
                }
                #[cfg(feature = "model-inference-proof")]
                println!("\nMODEL_INFERENCE_BODY_COMPLETED training_parity::streamed_1_block_matches_resident_checkpointed_grads_on_both_workflows");
            })
        },
    );
}
