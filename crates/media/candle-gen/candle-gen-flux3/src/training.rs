//! Native trainable FLUX3 DiT seam. Frozen base weights stay in the inference graph;
//! adapter `Var`s use the shared trainable residual mechanism, not pre-merged deltas.
pub mod checkpoint;
pub(crate) mod profile;
pub(crate) mod runner;
pub mod trainer;

use std::collections::BTreeMap;

use candle_gen::candle_core::{backprop::GradStore, DType, Tensor, Var};
use candle_gen::train::gradient_checkpoint::{checkpointed_backward, Segment};
use candle_gen::{CandleError, Result};
use gen_backend::{OpMode, ParameterSet, TensorBackend as _, TrainableParam};
use gen_core_flux3::training::{
    lora_targets,
    options::Workflow,
    policy::{plan_gradient_checkpointing, CheckpointSegment},
    LoraTarget,
};
use gen_model_flux3::{
    flow_matching_loss, flow_matching_loss_and_grads, flow_matching_loss_from_prediction,
    Flux3TrainModel,
};

use crate::dit::CandleFlux3Backend;
use crate::{Flux3Dit, SampleTokens};

/// Master-f32 factors. The native graph keeps the SAME Var storage across updates.
pub struct LoraFactors {
    pub target: LoraTarget,
    pub down: Var,
    pub up: Var,
}

/// Owns ONLY the declared adapter factors. No encoder, AE, norm or base weight is trainable.
pub struct TrainingGraph {
    pub dit: Flux3Dit,
    pub factors: Vec<LoraFactors>,
    pub scale: f64,
    /// The configured global LoRA alpha, exported verbatim (never re-derived as `scale * rank`,
    /// which rounds, e.g. 29/7*7 = 29.000000000000004).
    pub alpha: f64,
}

impl TrainingGraph {
    /// `initial_down` must provide every target's Gaussian-initialized A tensor; B is zero.
    /// Passing explicit initialization makes RNG state a trainer-owned/resumable input.
    pub fn new(
        mut dit: Flux3Dit,
        rank: usize,
        alpha: f64,
        targets: &[String],
        mut initial_down: BTreeMap<String, Tensor>,
    ) -> Result<Self> {
        if rank == 0 || !alpha.is_finite() || alpha <= 0.0 {
            return Err(CandleError::Unsupported(
                "flux3 training: rank and alpha must be positive and finite".into(),
            ));
        }
        let selected = lora_targets(dit.config(), targets)
            .map_err(|e| CandleError::Unsupported(e.to_string()))?;
        let mut factors = Vec::with_capacity(selected.len());
        let scale = alpha / rank as f64;
        // Validate every input BEFORE attaching any factor.
        if initial_down.len() != selected.len() {
            return Err(CandleError::Unsupported(
                "flux3 training: initialization target set does not match the declared targets"
                    .into(),
            ));
        }
        for target in selected {
            let down = initial_down.remove(&target.native).ok_or_else(|| {
                CandleError::Unsupported(format!(
                    "flux3 training: missing initialization for {}",
                    target.native
                ))
            })?;
            if down.dims() != [rank, target.input] || down.dtype() != DType::F32 {
                return Err(CandleError::Unsupported(format!(
                    "flux3 training: {} A must be f32 [{rank},{}]",
                    target.native, target.input
                )));
            }
            let down = Var::from_tensor(&down)?;
            let up = Var::zeros((target.output, rank), DType::F32, dit.device())?;
            factors.push(LoraFactors { target, down, up });
        }
        for factor in &factors {
            dit.install_trainable_lora(
                &factor.target.native,
                factor.down.as_tensor().clone(),
                factor.up.as_tensor().clone(),
                scale,
            )?;
        }
        if candle_gen::train::policy::projection_enabled() {
            dit.prepare_training_projections()?;
        }
        Ok(Self {
            dit,
            factors,
            scale,
            alpha,
        })
    }

    pub fn vars(&self) -> Vec<Var> {
        self.factors
            .iter()
            .flat_map(|f| [f.down.clone(), f.up.clone()])
            .collect()
    }

    /// Differentiable velocity loss. Noise/clean mixing and target are both tensor ops;
    /// host reads are left to reporting AFTER backward. Text/AE tensors are frozen inputs.
    pub fn loss(
        &self,
        samples: &[SampleTokens<'_>],
        target: &Tensor,
        weight: f64,
    ) -> Result<Tensor> {
        if !weight.is_finite() || weight < 0.0 {
            return Err(CandleError::Unsupported(
                "flux3 training: loss weight must be nonnegative and finite".into(),
            ));
        }
        flow_matching_loss(self.dit.inner(), samples, target, weight as f32)
    }

    /// Evaluate scalar F32 velocity loss and accumulate gradients through the backend-generic
    /// [`gen_model_flux3::flow_matching_loss_and_grads`] graph under `OpMode::Composable`.
    pub fn loss_and_grads(
        &self,
        samples: &[SampleTokens<'_>],
        target: &Tensor,
        weight: f32,
    ) -> Result<(f32, GradStore)> {
        let mut model = CandleTrainModel(self);
        flow_matching_loss_and_grads(
            self.dit.inner().backend(),
            &mut model,
            samples,
            target,
            weight,
        )
    }

    /// Evaluate scalar F32 velocity loss and accumulate gradients with per-block segmented
    /// gradient checkpointing ([`candle_gen::train::gradient_checkpoint::checkpointed_backward`])
    /// under `OpMode::Composable`, keeping only O(1) block activations live during backward.
    pub fn loss_and_grads_checkpointed(
        &self,
        samples: &[SampleTokens<'_>],
        target: &Tensor,
        weight: f32,
    ) -> Result<(f32, GradStore)> {
        if !weight.is_finite() || weight < 0.0 {
            return Err(CandleError::Unsupported(
                "flux3 training: loss weight must be nonnegative and finite".into(),
            ));
        }
        if self.dit.is_flow_map() {
            return Err(CandleError::Unsupported(
                "flux3 training: requires the undistilled base DiT".into(),
            ));
        }
        let dit = self.dit.inner();
        let backend = dit.backend();
        backend.with_op_mode(OpMode::Composable, || {
            let prepared = dit.prepare_training_forward(samples)?;
            let expected_target = [
                prepared.total_image_tokens(),
                self.dit.config().image_in_channels,
            ];
            if target.dims() != expected_target {
                return Err(CandleError::Unsupported(
                    "flux3 training: packed velocity target shape mismatch".into(),
                ));
            }
            let workflow = if prepared.active_modes().contains(&1) {
                Workflow::PairedEdit
            } else {
                Workflow::Captioned
            };
            let plan = plan_gradient_checkpointing(self.dit.config(), workflow, true)
                .map_err(CandleError::from)?;
            if plan.active_modes != prepared.active_modes() {
                return Err(CandleError::Msg(format!(
                    "flux3 checkpoint: planned active modes {:?} disagree with prepared {:?}",
                    plan.active_modes,
                    prepared.active_modes()
                )));
            }
            let prepared = &prepared;
            let to_core = |e: CandleError| candle_gen::candle_core::Error::Msg(e.to_string());
            let mut segments: Vec<Segment<'_>> = Vec::with_capacity(plan.segments.len());
            for segment in &plan.segments {
                match *segment {
                    CheckpointSegment::EarlyBlock { mode, block } => {
                        let slot = prepared.mode_slot(mode).ok_or_else(|| {
                            CandleError::Msg(format!(
                                "flux3 checkpoint: planned mode {mode} missing from prepared forward"
                            ))
                        })?;
                        segments.push(Box::new(move |state: &[Tensor]| {
                            let updated = dit
                                .forward_early_block(prepared, mode, block, &state[slot])
                                .map_err(to_core)?;
                            let mut next = state.to_vec();
                            next[slot] = updated;
                            Ok(next)
                        }));
                    }
                    CheckpointSegment::MergeStreams => {
                        segments.push(Box::new(move |state: &[Tensor]| {
                            let merged = prepared
                                .merge_streams(dit.backend(), state)
                                .map_err(to_core)?;
                            Ok(vec![merged])
                        }));
                    }
                    CheckpointSegment::SingleBlock { block } => {
                        segments.push(Box::new(move |state: &[Tensor]| {
                            let out = dit
                                .forward_single_block(prepared, block, &state[0])
                                .map_err(to_core)?;
                            Ok(vec![out])
                        }));
                    }
                    CheckpointSegment::FinalLoss => {
                        segments.push(Box::new(move |state: &[Tensor]| {
                            let pred = dit
                                .forward_final_layer(prepared, &state[0])
                                .map_err(to_core)?;
                            let loss = flow_matching_loss_from_prediction(
                                dit.backend(),
                                pred,
                                target,
                                weight,
                            )
                            .map_err(to_core)?;
                            Ok(vec![loss])
                        }));
                    }
                }
            }
            let vars = self.vars();
            checkpointed_backward(&segments, prepared.initial_streams(), &vars)
        })
    }

    /// Evaluate scalar F32 velocity loss and gradients, selecting segmented per-block activation
    /// checkpointing when `gradient_checkpointing` is `true` or monolithic autograd (resident
    /// anchor) when `false`.
    pub fn loss_and_grads_with_checkpointing(
        &self,
        samples: &[SampleTokens<'_>],
        target: &Tensor,
        weight: f32,
        gradient_checkpointing: bool,
    ) -> Result<(f32, GradStore)> {
        if gradient_checkpointing {
            self.loss_and_grads_checkpointed(samples, target, weight)
        } else {
            self.loss_and_grads(samples, target, weight)
        }
    }
}

struct CandleTrainModel<'a>(&'a TrainingGraph);

impl ParameterSet<CandleFlux3Backend> for CandleTrainModel<'_> {
    fn named_params(&self) -> Vec<TrainableParam<Tensor>> {
        self.0
            .factors
            .iter()
            .flat_map(|f| {
                [
                    TrainableParam {
                        name: format!("{}.lora_A.weight", f.target.native),
                        tensor: f.down.as_tensor().clone(),
                    },
                    TrainableParam {
                        name: format!("{}.lora_B.weight", f.target.native),
                        tensor: f.up.as_tensor().clone(),
                    },
                ]
            })
            .collect()
    }

    fn update_params(&mut self, updates: &[(&str, Tensor)]) -> Result<()> {
        for &(name, ref value) in updates {
            let (stem, is_down) = name
                .strip_suffix(".lora_A.weight")
                .map(|s| (s, true))
                .or_else(|| name.strip_suffix(".lora_B.weight").map(|s| (s, false)))
                .ok_or_else(|| {
                    CandleError::Unsupported(format!("flux3 training: unexpected parameter {name}"))
                })?;
            let factor = self
                .0
                .factors
                .iter()
                .find(|f| f.target.native == stem)
                .ok_or_else(|| {
                    CandleError::Unsupported(format!("flux3 training: unknown parameter {name}"))
                })?;
            let var = if is_down { &factor.down } else { &factor.up };
            var.set(value)?;
        }
        Ok(())
    }
}

impl Flux3TrainModel<CandleFlux3Backend> for CandleTrainModel<'_> {
    fn dit(&self) -> &gen_model_flux3::Flux3Dit<CandleFlux3Backend> {
        self.0.dit.inner()
    }
}

#[cfg(test)]
mod tests {
    use crate::nn::{rmsnorm_rope, Rope};
    use candle_gen::candle_core::{Device, Tensor, Var};
    use candle_gen::candle_layers::op_mode::{with_op_mode, OpMode};

    #[test]
    fn training_rmsnorm_preserves_forward_and_nonzero_earlier_projection_gradient() {
        let device = Device::Cpu;
        let x =
            Var::from_tensor(&Tensor::new(&[[[[1f32, 2.0, 3.0, 4.0]]]], &device).unwrap()).unwrap();
        let scale = Tensor::new(&[0.7f32, 1.2, 0.9, 1.4], &device).unwrap();
        let rope = Rope {
            cos: Tensor::new(&[[0.8f32, 0.6]], &device).unwrap(),
            sin: Tensor::new(&[[0.6f32, 0.8]], &device).unwrap(),
        };
        let output = with_op_mode(OpMode::Composable, || {
            rmsnorm_rope(x.as_tensor(), &scale, &rope)
        })
        .unwrap();
        let inference = rmsnorm_rope(&x.as_tensor().detach(), &scale, &rope).unwrap();
        let delta = output
            .sub(&inference)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            delta < 1e-6,
            "training-only primitive RMSNorm changed forward: {delta}"
        );
        let weights = Tensor::new(&[[[[0.3f32, -0.2, 0.4, 0.9]]]], &device).unwrap();
        let grads = output
            .mul(&weights)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        let gradient = grads
            .get(x.as_tensor())
            .expect("RMSNorm must propagate into earlier adapter projections");
        let got = gradient.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(got.iter().any(|g| g.abs() > 1e-4));
        // Independent CPU PyTorch analytical fixture is compared in the integration oracle.
    }
}
