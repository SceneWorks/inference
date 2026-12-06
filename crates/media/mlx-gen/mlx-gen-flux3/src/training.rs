//! Functional native FLUX3 LoRA autograd seam. No Python execution path.
//! Each differentiation re-injects independent A/B factors for every declared
//! projection inside the traced closure. The frozen DiT/AE/text weights are never parameters.
pub mod checkpoint;
pub mod optim;
pub mod trainer;

use std::collections::HashMap;

use crate::dit::MlxFlux3Backend;
use crate::{Flux3Dit, SampleTokens};
use gen_backend::{ParameterSet, TrainableParam};
use gen_core_flux3::training::{lora_targets, LoraTarget};
use gen_model_flux3::{
    flow_matching_loss_and_grads, flow_matching_loss_and_grads_checkpointed, Flux3TrainModel,
};
use mlx_gen::train::lora::LoraParams;
use mlx_gen::{Error, Result};
use mlx_rs::{Array, Dtype};

pub struct TrainingGraph {
    pub dit: Flux3Dit,
    pub targets: Vec<LoraTarget>,
    pub rank: usize,
    pub scale: f64,
    /// The configured global LoRA alpha, exported verbatim (never re-derived as `scale * rank`,
    /// which rounds, e.g. 29/7*7 = 29.000000000000004).
    pub alpha: f64,
}

impl TrainingGraph {
    pub fn new(dit: Flux3Dit, rank: usize, alpha: f64, requested: &[String]) -> Result<Self> {
        if rank == 0 || !alpha.is_finite() || alpha <= 0.0 {
            return Err(Error::Unsupported(
                "flux3 training: rank and alpha must be positive and finite".into(),
            ));
        }
        let targets =
            lora_targets(dit.config(), requested).map_err(|e| Error::Unsupported(e.to_string()))?;
        Ok(Self {
            dit,
            targets,
            rank,
            scale: alpha / rank as f64,
            alpha,
        })
    }

    /// Strict factor set/shape/precision admission before tracing. No ignored keys.
    pub fn validate_factors(&self, params: &LoraParams) -> Result<()> {
        if params.len() != 2 * self.targets.len() {
            return Err(Error::Unsupported(
                "flux3 training: factor key set differs from declared targets".into(),
            ));
        }
        for target in &self.targets {
            for (suffix, shape) in [
                ("lora_A.weight", [self.rank as i32, target.input as i32]),
                ("lora_B.weight", [target.output as i32, self.rank as i32]),
            ] {
                let key = format!("{}.{}", target.native, suffix);
                let array = params.get(key.as_str()).ok_or_else(|| {
                    Error::Unsupported(format!("flux3 training: missing factor {key}"))
                })?;
                if array.shape() != shape || array.dtype() != Dtype::Float32 {
                    return Err(Error::Unsupported(format!(
                        "flux3 training: {key} must be master f32 {shape:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Single non-differentiated forward pass under [`gen_backend::OpMode::Composable`] with
    /// `params` injected, validating factors first (`M4` velocity parity check).
    pub fn forward_training(
        &mut self,
        params: &LoraParams,
        samples: &[SampleTokens<'_>],
    ) -> Result<Array> {
        self.validate_factors(params)?;
        let updates: Vec<(&str, Array)> = params
            .iter()
            .map(|(k, v)| (k.as_ref(), v.clone()))
            .collect();
        let mut model = MlxTrainModel {
            dit: &mut self.dit,
            targets: &self.targets,
            params,
            scale: self.scale,
        };
        model.update_params(&updates)?;
        model.dit.forward_training(samples)
    }

    /// No materialize/eval/host round-trip inside the differentiation closure.
    pub fn loss_and_grads(
        &mut self,
        params: &LoraParams,
        samples: &[SampleTokens<'_>],
        target: &Array,
        weight: f32,
    ) -> Result<(f32, LoraParams)> {
        self.loss_and_grads_with_checkpointing(params, samples, target, weight, false)
    }

    /// Checkpointed variant wrapping every active early block and every single-stream block in
    /// `mlx_rs::transforms::checkpoint` so per-block intermediates are recomputed during backward.
    pub fn loss_and_grads_checkpointed(
        &mut self,
        params: &LoraParams,
        samples: &[SampleTokens<'_>],
        target: &Array,
        weight: f32,
    ) -> Result<(f32, LoraParams)> {
        self.loss_and_grads_with_checkpointing(params, samples, target, weight, true)
    }

    /// Evaluate scalar F32 velocity loss and gradients, selecting per-block activation
    /// checkpointing when `gradient_checkpointing` is `true` or monolithic autograd (resident
    /// anchor) when `false`.
    pub fn loss_and_grads_with_checkpointing(
        &mut self,
        params: &LoraParams,
        samples: &[SampleTokens<'_>],
        target: &Array,
        weight: f32,
        gradient_checkpointing: bool,
    ) -> Result<(f32, LoraParams)> {
        self.validate_factors(params)?;
        let backend = *self.dit.inner().backend();
        let mut model = MlxTrainModel {
            dit: &mut self.dit,
            targets: &self.targets,
            params,
            scale: self.scale,
        };
        if gradient_checkpointing {
            flow_matching_loss_and_grads_checkpointed(&backend, &mut model, samples, target, weight)
        } else {
            flow_matching_loss_and_grads(&backend, &mut model, samples, target, weight)
        }
    }
}

struct MlxTrainModel<'a> {
    dit: &'a mut Flux3Dit,
    targets: &'a [LoraTarget],
    params: &'a LoraParams,
    scale: f64,
}

impl ParameterSet<MlxFlux3Backend> for MlxTrainModel<'_> {
    fn named_params(&self) -> Vec<TrainableParam<Array>> {
        self.targets
            .iter()
            .flat_map(|projection| {
                let a_key = format!("{}.lora_A.weight", projection.native);
                let b_key = format!("{}.lora_B.weight", projection.native);
                [
                    TrainableParam {
                        tensor: self.params[a_key.as_str()].clone(),
                        name: a_key,
                    },
                    TrainableParam {
                        tensor: self.params[b_key.as_str()].clone(),
                        name: b_key,
                    },
                ]
            })
            .collect()
    }

    fn update_params(&mut self, updates: &[(&str, Array)]) -> Result<()> {
        let by_name: HashMap<&str, &Array> = updates.iter().map(|(k, v)| (*k, v)).collect();
        for projection in self.targets {
            let a_key = format!("{}.lora_A.weight", projection.native);
            let b_key = format!("{}.lora_B.weight", projection.native);
            let a = (*by_name
                .get(a_key.as_str())
                .ok_or_else(|| Error::Unsupported(format!("flux3 training: missing {a_key}")))?)
            .clone();
            let b = (*by_name
                .get(b_key.as_str())
                .ok_or_else(|| Error::Unsupported(format!("flux3 training: missing {b_key}")))?)
            .clone();
            self.dit
                .replace_training_lora(&projection.native, a, b, self.scale)?;
        }
        Ok(())
    }
}

impl Flux3TrainModel<MlxFlux3Backend> for MlxTrainModel<'_> {
    fn dit(&self) -> &gen_model_flux3::Flux3Dit<MlxFlux3Backend> {
        self.dit.inner()
    }
}
