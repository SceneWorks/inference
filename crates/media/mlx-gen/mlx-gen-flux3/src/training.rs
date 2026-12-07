//! Functional native FLUX3 LoRA autograd seam. No Python execution path.
//! Each differentiation re-injects independent A/B factors for every declared
//! projection inside the traced closure. The frozen DiT/AE/text weights are never parameters.
pub mod checkpoint;
pub mod optim;
pub mod trainer;

use std::collections::HashMap;

use crate::dit::MlxFlux3Backend;
use crate::{Flux3Dit, SampleTokens};
use gen_backend::{OpMode, ParameterSet, TensorBackend as _, TrainableParam};
use gen_core_flux3::training::{
    lora_targets,
    options::Workflow,
    policy::{plan_gradient_checkpointing, CheckpointSegment},
    LoraTarget,
};
use gen_model_flux3::{
    flow_matching_loss_and_grads, flow_matching_loss_and_grads_checkpointed,
    flow_matching_loss_from_prediction, Flux3BlockId, Flux3TrainModel,
};
use mlx_gen::train::block_swap::{
    mlx_exception, partition_params_by_prefix, streamed_checkpointed_vjp, BlockParamSlice,
    BlockSwapDiagnostics, LazyBlockWeights,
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
    stream_source: Option<LazyBlockWeights>,
    allow_quantized_base: bool,
}

impl TrainingGraph {
    pub fn new(dit: Flux3Dit, rank: usize, alpha: f64, requested: &[String]) -> Result<Self> {
        Self::new_with_qlora(dit, rank, alpha, requested, false)
    }

    /// [`Self::new`] with explicit QLoRA opt-in (`SW-7436`) allowing frozen packed MLX affine
    /// Q4/Q8 base projections alongside FP32 trainable LoRA adapter factors.
    pub fn new_with_qlora(
        dit: Flux3Dit,
        rank: usize,
        alpha: f64,
        requested: &[String],
        allow_quantized_base: bool,
    ) -> Result<Self> {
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
            stream_source: None,
            allow_quantized_base,
        })
    }

    /// Arm 1-block-window streaming backed by `source`, releasing all resident early and
    /// single-stream blocks (`SW-7433`).
    pub fn enable_streamed_1_block(&mut self, source: LazyBlockWeights) -> usize {
        self.stream_source = Some(source);
        self.dit.release_resident_blocks()
    }

    /// Whether 1-block-window streaming is armed on this graph (`SW-7433`).
    pub fn is_block_swapped(&self) -> bool {
        self.stream_source.is_some()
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
            allow_quantized_base: self.allow_quantized_base,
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

    /// Evaluate scalar F32 velocity loss and gradients, selecting 1-block-window streaming when
    /// armed alongside gradient checkpointing, resident per-block activation checkpointing when
    /// `gradient_checkpointing` is `true`, or monolithic autograd when `false`.
    pub fn loss_and_grads_with_checkpointing(
        &mut self,
        params: &LoraParams,
        samples: &[SampleTokens<'_>],
        target: &Array,
        weight: f32,
        gradient_checkpointing: bool,
    ) -> Result<(f32, LoraParams)> {
        if gradient_checkpointing && self.stream_source.is_some() {
            let (loss, grads, _diag) =
                self.loss_and_grads_streamed(params, samples, target, weight)?;
            return Ok((loss, grads));
        }
        self.validate_factors(params)?;
        let backend = *self.dit.inner().backend();
        let mut model = MlxTrainModel {
            dit: &mut self.dit,
            targets: &self.targets,
            params,
            scale: self.scale,
            allow_quantized_base: self.allow_quantized_base,
        };
        if gradient_checkpointing {
            flow_matching_loss_and_grads_checkpointed(&backend, &mut model, samples, target, weight)
        } else {
            flow_matching_loss_and_grads(&backend, &mut model, samples, target, weight)
        }
    }

    /// 1-block-window streamed checkpointed forward + reverse-order VJP backward on MLX
    /// (`SW-7433`), staging at most 1 frozen FLUX.3 block on device at a time while keeping all
    /// trainable LoRA factors resident.
    pub fn loss_and_grads_streamed(
        &mut self,
        params: &LoraParams,
        samples: &[SampleTokens<'_>],
        target: &Array,
        weight: f32,
    ) -> Result<(f32, LoraParams, BlockSwapDiagnostics)> {
        self.validate_factors(params)?;
        if !weight.is_finite() || weight < 0.0 {
            return Err(Error::Unsupported(
                "flux3 training: loss weight must be nonnegative and finite".into(),
            ));
        }
        if self.dit.is_flow_map() {
            return Err(Error::Unsupported(
                "flux3 training: requires the undistilled base DiT".into(),
            ));
        }
        let backend = *self.dit.inner().backend();
        backend.with_op_mode(OpMode::Composable, || {
            let dit_inner = self.dit.inner();
            let prepared = dit_inner.prepare_training_forward(samples)?;
            let expected_target = [
                prepared.total_image_tokens() as i32,
                self.dit.config().image_in_channels as i32,
            ];
            if target.shape() != expected_target {
                return Err(Error::Unsupported(
                    "flux3 training: packed velocity target shape mismatch".into(),
                ));
            }
            let workflow = if prepared.active_modes().contains(&1) {
                Workflow::PairedEdit
            } else {
                Workflow::Captioned
            };
            let plan = plan_gradient_checkpointing(self.dit.config(), workflow, true)
                .map_err(|e| Error::Msg(e.to_string()))?;

            // Build ordered block steps with a flag indicating the MergeStreams boundary.
            let mut block_steps: Vec<(Flux3BlockId, bool)> = Vec::new();
            for segment in &plan.segments {
                match *segment {
                    CheckpointSegment::EarlyBlock { mode, block } => {
                        block_steps.push((Flux3BlockId::Early { mode, block }, false));
                    }
                    CheckpointSegment::MergeStreams => {
                        if let Some(last) = block_steps.last_mut() {
                            last.1 = true;
                        }
                    }
                    CheckpointSegment::SingleBlock { block } => {
                        block_steps.push((Flux3BlockId::Single { block }, false));
                    }
                    CheckpointSegment::FinalLoss => {}
                }
            }
            let block_prefixes: Vec<String> = block_steps
                .iter()
                .map(|(id, _)| format!("{}.", id.prefix()))
                .collect();
            let (block_slices, inactive_slice) =
                partition_params_by_prefix(params, &block_prefixes);

            let initial_state: Vec<Array> = prepared.initial_streams().to_vec();
            let empty_tail = BlockParamSlice::default();
            let scale = self.scale;
            let allow_quantized_base = self.allow_quantized_base;
            let dit = &self.dit;
            let stream_source = self.stream_source.as_ref();

            let out = streamed_checkpointed_vjp(
                block_steps.len(),
                initial_state,
                params,
                &block_slices,
                &empty_tail,
                true,
                |layer| dit.load_train_block(stream_source, block_steps[layer].0),
                |layer, parts, state, bparams| {
                    let (id, merge_after) = block_steps[layer];
                    let prefix = id.prefix();
                    for (leaf, proj) in [
                        ("q_proj", &mut parts.q_proj),
                        ("k_proj", &mut parts.k_proj),
                        ("v_proj", &mut parts.v_proj),
                        ("attn_out", &mut parts.attn_out),
                        ("mlp_in", &mut parts.mlp_in),
                        ("mlp_out", &mut parts.mlp_out),
                    ] {
                        let ak = format!("{prefix}.{leaf}.lora_A.weight");
                        let bk = format!("{prefix}.{leaf}.lora_B.weight");
                        if let (Some(a), Some(b)) =
                            (bparams.get(ak.as_str()), bparams.get(bk.as_str()))
                        {
                            proj.replace_training_lora_with_qlora(
                                a.clone(),
                                b.clone(),
                                scale,
                                allow_quantized_base,
                            )
                            .map_err(mlx_exception)?;
                        }
                    }
                    match id {
                        Flux3BlockId::Early { mode, .. } => {
                            let slot = prepared.mode_slot(mode).ok_or_else(|| {
                                mlx_rs::error::Exception::custom(format!(
                                    "flux3 stream: mode {mode} missing from prepared forward"
                                ))
                            })?;
                            let updated = dit
                                .inner()
                                .forward_early_block_parts(&prepared, mode, parts, &state[slot])
                                .map_err(mlx_exception)?;
                            let mut next = state.to_vec();
                            next[slot] = updated;
                            if merge_after {
                                let merged = prepared
                                    .merge_streams(dit.inner().backend(), &next)
                                    .map_err(mlx_exception)?;
                                Ok(vec![merged])
                            } else {
                                Ok(next)
                            }
                        }
                        Flux3BlockId::Single { .. } => {
                            let next = dit
                                .inner()
                                .forward_single_block_parts(&prepared, parts, &state[0])
                                .map_err(mlx_exception)?;
                            Ok(vec![next])
                        }
                    }
                },
                |final_state, _tail| {
                    let pred = dit
                        .inner()
                        .forward_final_layer(&prepared, &final_state[0])
                        .map_err(mlx_exception)?;
                    flow_matching_loss_from_prediction(dit.inner().backend(), pred, target, weight)
                        .map_err(mlx_exception)
                },
            )?;

            let mut grads = out.grads;
            // Match `flow_matching_loss_and_grads_checkpointed` contract: unreached workflow
            // factors (e.g. `image_cond` in Captioned) carry explicit zero gradients.
            for key in &inactive_slice.keys {
                if let Some(p) = params.get(key) {
                    grads.insert(key.clone(), Array::zeros::<f32>(p.shape())?);
                }
            }
            Ok((out.loss, grads, out.diagnostics))
        })
    }
}

struct MlxTrainModel<'a> {
    dit: &'a mut Flux3Dit,
    targets: &'a [LoraTarget],
    params: &'a LoraParams,
    scale: f64,
    allow_quantized_base: bool,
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
            self.dit.replace_training_lora_with_qlora(
                &projection.native,
                a,
                b,
                self.scale,
                self.allow_quantized_base,
            )?;
        }
        Ok(())
    }
}

impl Flux3TrainModel<MlxFlux3Backend> for MlxTrainModel<'_> {
    fn dit(&self) -> &gen_model_flux3::Flux3Dit<MlxFlux3Backend> {
        self.dit.inner()
    }
}
