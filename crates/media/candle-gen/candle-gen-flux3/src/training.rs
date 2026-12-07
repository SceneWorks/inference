//! Native trainable FLUX3 DiT seam. Frozen base weights stay in the inference graph;
//! adapter `Var`s use the shared trainable residual mechanism, not pre-merged deltas.
pub mod checkpoint;
pub(crate) mod profile;
pub(crate) mod runner;
pub mod trainer;

use std::collections::{BTreeMap, HashMap};

use candle_gen::candle_core::{backprop::GradStore, DType, Device, Tensor, Var};
use candle_gen::train::block_swap::{
    checkpointed_backward_with_block_swap, offload_blocks_to_host, tensor_bytes, HostBlockWindow,
    SwappableBlock,
};
use candle_gen::train::gradient_checkpoint::{checkpointed_backward, Segment};
use candle_gen::{CandleError, Result};
use gen_backend::{OpMode, ParameterSet, TensorBackend as _, TrainableParam};
use gen_core_flux3::training::{
    lora_targets,
    options::Workflow,
    policy::{plan_gradient_checkpointing, CheckpointSegment},
    LoraTarget,
};
use gen_core_train::block_residency::{
    plan_trainer_block_residency, ResolvedBlockResidency, TrainerBlockResidencyInput,
    TrainerBlockResidencyPlan,
};
use gen_model_flux3::{
    flow_matching_loss, flow_matching_loss_and_grads, flow_matching_loss_from_prediction,
    BlockParts, Flux3BlockId, Flux3TrainModel,
};

use crate::dit::CandleFlux3Backend;
use crate::nn::Linear;
use crate::{Flux3Dit, SampleTokens};

struct Flux3SwappableBlock(BlockParts<Linear, Tensor>);

impl SwappableBlock for Flux3SwappableBlock {
    fn base_weight_bytes(&self) -> u64 {
        self.0.q_proj.base_weight_bytes()
            + self.0.k_proj.base_weight_bytes()
            + self.0.v_proj.base_weight_bytes()
            + self.0.mlp_in.base_weight_bytes()
            + self.0.attn_out.base_weight_bytes()
            + self.0.mlp_out.base_weight_bytes()
            + tensor_bytes(&self.0.query_norm)
            + tensor_bytes(&self.0.key_norm)
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.0.q_proj.offload_frozen_base_to_host()?;
        self.0.k_proj.offload_frozen_base_to_host()?;
        self.0.v_proj.offload_frozen_base_to_host()?;
        self.0.mlp_in.offload_frozen_base_to_host()?;
        self.0.attn_out.offload_frozen_base_to_host()?;
        self.0.mlp_out.offload_frozen_base_to_host()?;
        self.0.query_norm = self.0.query_norm.to_device(&Device::Cpu)?;
        self.0.key_norm = self.0.key_norm.to_device(&Device::Cpu)?;
        Ok(())
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self(BlockParts {
            q_proj: self.0.q_proj.copy_base_to_device(device)?,
            k_proj: self.0.k_proj.copy_base_to_device(device)?,
            v_proj: self.0.v_proj.copy_base_to_device(device)?,
            mlp_in: self.0.mlp_in.copy_base_to_device(device)?,
            attn_out: self.0.attn_out.copy_base_to_device(device)?,
            mlp_out: self.0.mlp_out.copy_base_to_device(device)?,
            query_norm: self.0.query_norm.to_device(device)?,
            key_norm: self.0.key_norm.to_device(device)?,
        }))
    }
}

struct HostFlux3Blocks {
    blocks: Vec<Flux3SwappableBlock>,
    index: HashMap<Flux3BlockId, usize>,
    device: Device,
}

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
    host_blocks: Option<HostFlux3Blocks>,
}

impl TrainingGraph {
    /// `initial_down` must provide every target's Gaussian-initialized A tensor; B is zero.
    /// Passing explicit initialization makes RNG state a trainer-owned/resumable input.
    pub fn new(
        dit: Flux3Dit,
        rank: usize,
        alpha: f64,
        targets: &[String],
        initial_down: BTreeMap<String, Tensor>,
    ) -> Result<Self> {
        Self::new_with_qlora(dit, rank, alpha, targets, initial_down, false)
    }

    /// [`Self::new`] with explicit QLoRA opt-in (`SW-7436`) allowing frozen packed GGML Q4/Q8 base
    /// projections alongside FP32 trainable LoRA adapter factors.
    pub fn new_with_qlora(
        mut dit: Flux3Dit,
        rank: usize,
        alpha: f64,
        targets: &[String],
        mut initial_down: BTreeMap<String, Tensor>,
        allow_quantized_base: bool,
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
            dit.install_trainable_lora_with_qlora(
                &factor.target.native,
                factor.down.as_tensor().clone(),
                factor.up.as_tensor().clone(),
                scale,
                allow_quantized_base,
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
            host_blocks: None,
        })
    }

    /// Resident trunk frozen weight bytes outside early and single-stream blocks (`SW-7433`).
    pub fn trunk_weight_bytes(&self) -> u64 {
        self.dit
            .inner()
            .trunk_linears()
            .into_iter()
            .map(Linear::base_weight_bytes)
            .sum()
    }

    /// Per-block frozen base weight bytes across every early and single-stream block (`SW-7433`).
    pub fn block_weight_bytes(&self) -> Vec<u64> {
        if let Some(ref host) = self.host_blocks {
            return host
                .blocks
                .iter()
                .map(SwappableBlock::base_weight_bytes)
                .collect();
        }
        let mut sizes = Vec::new();
        self.dit
            .inner()
            .visit_resident_blocks(|_, linears, qn, kn| {
                let bytes: u64 = linears
                    .into_iter()
                    .map(Linear::base_weight_bytes)
                    .sum::<u64>()
                    + tensor_bytes(qn)
                    + tensor_bytes(kn);
                sizes.push(bytes);
            });
        sizes
    }

    /// Plan training block residency (`Resident` vs `Streamed1Block`, `SW-7433`).
    pub fn plan_block_residency(
        &self,
        cfg: &candle_gen::gen_core::TrainingConfig,
        budget_bytes: Option<u64>,
    ) -> Result<TrainerBlockResidencyPlan> {
        let input = TrainerBlockResidencyInput::from_config(
            cfg,
            self.trunk_weight_bytes(),
            self.block_weight_bytes(),
            0,
            budget_bytes,
        )?;
        Ok(plan_trainer_block_residency(&input)?)
    }

    /// Offload all early and single-stream frozen base blocks to host CPU while keeping installed
    /// trainable LoRA `Var`s resident on `self.dit.device()` (`SW-7433`).
    pub fn offload_blocks_for_training(&mut self) -> Result<usize> {
        if let Some(ref host) = self.host_blocks {
            return Ok(host.blocks.len());
        }
        let device = self.dit.device().clone();
        let taken = self.dit.inner_mut().take_all_blocks();
        let mut blocks = Vec::with_capacity(taken.len());
        let mut index = HashMap::with_capacity(taken.len());
        for (slot, (id, parts)) in taken.into_iter().enumerate() {
            index.insert(id, slot);
            blocks.push(Flux3SwappableBlock(parts));
        }
        let _moved = offload_blocks_to_host(&mut blocks)?;
        let count = blocks.len();
        self.host_blocks = Some(HostFlux3Blocks {
            blocks,
            index,
            device,
        });
        Ok(count)
    }

    /// Whether early and single-stream frozen blocks are host-offloaded (`SW-7433`).
    pub fn is_block_swapped(&self) -> bool {
        self.host_blocks.is_some()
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
            let vars = self.vars();

            if let Some(ref host) = self.host_blocks {
                let window = HostBlockWindow::new(
                    &host.blocks,
                    host.device.clone(),
                    ResolvedBlockResidency::Streamed1Block,
                );
                let window_ref = &window;
                let mut segments: Vec<Segment<'_>> = Vec::with_capacity(plan.segments.len());
                for segment in &plan.segments {
                    match *segment {
                        CheckpointSegment::EarlyBlock { mode, block } => {
                            let slot = prepared.mode_slot(mode).ok_or_else(|| {
                                CandleError::Msg(format!(
                                    "flux3 checkpoint: planned mode {mode} missing from prepared forward"
                                ))
                            })?;
                            let blk_slot = *host
                                .index
                                .get(&Flux3BlockId::Early { mode, block })
                                .ok_or_else(|| {
                                    CandleError::Msg(format!(
                                        "flux3 block swap: missing early block mode={mode} idx={block}"
                                    ))
                                })?;
                            segments.push(Box::new(move |state: &[Tensor]| {
                                let staged = window_ref.stage_block(blk_slot).map_err(to_core)?;
                                let updated = dit
                                    .forward_early_block_parts(
                                        prepared,
                                        mode,
                                        &staged.0,
                                        &state[slot],
                                    )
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
                            let blk_slot = *host
                                .index
                                .get(&Flux3BlockId::Single { block })
                                .ok_or_else(|| {
                                    CandleError::Msg(format!(
                                        "flux3 block swap: missing single block idx={block}"
                                    ))
                                })?;
                            segments.push(Box::new(move |state: &[Tensor]| {
                                let staged = window_ref.stage_block(blk_slot).map_err(to_core)?;
                                let out = dit
                                    .forward_single_block_parts(prepared, &staged.0, &state[0])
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
                let (loss_val, grads, _cotangents, _diag) = checkpointed_backward_with_block_swap(
                    &window,
                    &segments,
                    prepared.initial_streams(),
                    &vars,
                )?;
                return Ok((loss_val, grads));
            }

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

    #[test]
    fn opt9_flux3_qlora_packed_ggml_q4_and_q8_converges_swaps_and_exports_lora() {
        use std::collections::BTreeMap;
        use std::path::Path;

        use candle_gen::candle_core::DType;
        use candle_gen::gen_core::CancelFlag;
        use candle_gen::train::optim::TrainOptimizer;
        use gen_core_flux3::artifacts::NativeDitStorage;
        use gen_core_flux3::native_convert::ConversionSource;
        use gen_core_flux3::training::{lora_targets, ResumeIdentity};
        use gen_core_flux3::DIT_WEIGHTS_FILE;

        let fixtures_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-flux3/tests/fixtures");
        let base_fixture = fixtures_dir.join("tiny-base-snapshot");
        let aux_fixture = fixtures_dir.join("tiny-snapshot");
        let tmp = tempfile::tempdir().unwrap();
        let src_dir = tmp.path().join("source");
        std::fs::create_dir_all(src_dir.join("text_encoder")).unwrap();
        for entry in ["config.json", "model.safetensors"] {
            std::fs::copy(base_fixture.join(entry), src_dir.join(entry)).unwrap();
        }
        std::fs::copy(
            aux_fixture.join("ae.safetensors"),
            src_dir.join("ae.safetensors"),
        )
        .unwrap();
        for entry in std::fs::read_dir(aux_fixture.join("text_encoder")).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(
                entry.path(),
                src_dir.join("text_encoder").join(entry.file_name()),
            )
            .unwrap();
        }
        std::fs::write(src_dir.join("LICENSE.md"), b"license").unwrap();
        std::fs::write(src_dir.join("NOTICE.md"), b"notice").unwrap();

        let source = ConversionSource {
            root: src_dir.clone(),
            repository: gen_core_flux3::BASE_WEIGHTS_REPO.into(),
            revision: gen_core_flux3::BASE_WEIGHTS_REVISION.into(),
        };
        let cfg = gen_core_flux3::resolve_checkpoint(&src_dir).unwrap();
        let targets = lora_targets(&cfg.dit, &[]).unwrap();

        let make_initial = |rank: usize| -> BTreeMap<String, Tensor> {
            targets
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let vals: Vec<f32> = (0..rank * t.input)
                        .map(|j| (((i * 31 + j * 17) as f32).sin()) * 0.1)
                        .collect();
                    (
                        t.native.clone(),
                        Tensor::from_vec(vals, (rank, t.input), &Device::Cpu).unwrap(),
                    )
                })
                .collect()
        };

        for (tag, storage) in [
            ("q4", NativeDitStorage::GgmlQ4_1),
            ("q8", NativeDitStorage::GgmlQ8_0),
        ] {
            let packed_dir = tmp.path().join(format!("packed-{tag}"));
            crate::convert::convert_ggml(&source, storage, &packed_dir, &CancelFlag::new())
                .unwrap();

            // Default TrainingGraph::new MUST refuse packed GGML base.
            let dit_refused = crate::Flux3Dit::load_with_storage(
                &packed_dir.join(DIT_WEIGHTS_FILE),
                &cfg.dit,
                DType::F32,
                &Device::Cpu,
                storage,
            )
            .unwrap();
            assert!(
                super::TrainingGraph::new(dit_refused, 4, 4.0, &[], make_initial(4)).is_err(),
                "{tag}: default TrainingGraph::new must refuse packed GGML base"
            );

            // Explicit opt-in TrainingGraph::new_with_qlora(..., true) admits packed Q4/Q8.
            let dit = crate::Flux3Dit::load_with_storage(
                &packed_dir.join(DIT_WEIGHTS_FILE),
                &cfg.dit,
                DType::F32,
                &Device::Cpu,
                storage,
            )
            .unwrap();
            let mut graph =
                super::TrainingGraph::new_with_qlora(dit, 4, 4.0, &[], make_initial(4), true)
                    .unwrap();
            assert!(
                graph.block_weight_bytes().iter().all(|&b| b > 0),
                "{tag}: packed GGML blocks must report non-zero base weight bytes"
            );

            let image = Tensor::from_vec(
                (0..4 * cfg.dit.image_in_channels)
                    .map(|i| ((i as f32) * 0.23).sin() * 0.5)
                    .collect::<Vec<_>>(),
                (4, cfg.dit.image_in_channels),
                &Device::Cpu,
            )
            .unwrap();
            let text = Tensor::from_vec(
                (0..3 * cfg.dit.text_in_channels)
                    .map(|i| ((i as f32) * 0.19).cos() * 0.5)
                    .collect::<Vec<_>>(),
                (3, cfg.dit.text_in_channels),
                &Device::Cpu,
            )
            .unwrap();
            let target = Tensor::from_vec(
                (0..4 * cfg.dit.image_in_channels)
                    .map(|i| ((i as f32) * 0.41).sin() * 0.25)
                    .collect::<Vec<_>>(),
                (4, cfg.dit.image_in_channels),
                &Device::Cpu,
            )
            .unwrap();
            let image_ids: Vec<[f32; 4]> = (0..4)
                .map(|i| [0.0, (i / 2) as f32, (i % 2) as f32, 0.0])
                .collect();
            let text_ids: Vec<[f32; 4]> = (0..3).map(|i| [0.0, 0.0, 0.0, i as f32]).collect();
            let make_sample = || crate::SampleTokens {
                image: &image,
                image_ids: &image_ids,
                image_cond: None,
                text: &text,
                text_ids: &text_ids,
                timestep: 0.5,
                target_timestep: None,
            };

            let mut opt = TrainOptimizer::from_config("adamw", graph.vars(), 1e-2, 0.0).unwrap();
            let (first_loss, first_grads) = graph
                .loss_and_grads(&[make_sample()], &target, 1.0)
                .unwrap();
            assert!(first_loss.is_finite(), "{tag}: first loss must be finite");
            let nonzero_grads = graph
                .vars()
                .iter()
                .filter(|v| {
                    first_grads
                        .get(v.as_tensor())
                        .map(|g| {
                            let vals = g.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                            assert!(vals.iter().all(|x| x.is_finite()));
                            vals.iter().any(|x| x.abs() > 0.0)
                        })
                        .unwrap_or(false)
                })
                .count();
            assert!(
                nonzero_grads > 0,
                "{tag}: QLoRA must produce finite non-zero adapter gradients"
            );
            opt.step(&first_grads).unwrap();

            let mut last_loss = first_loss;
            for _ in 0..8 {
                let (loss, grads) = graph
                    .loss_and_grads(&[make_sample()], &target, 1.0)
                    .unwrap();
                assert!(loss.is_finite());
                opt.step(&grads).unwrap();
                last_loss = loss;
            }
            assert!(
                last_loss < first_loss,
                "{tag}: QLoRA loss must decrease: first={first_loss} last={last_loss}"
            );

            // Verify SW-7433 block swap works over packed GGML Q4/Q8 base too.
            let offloaded = graph.offload_blocks_for_training().unwrap();
            assert!(offloaded > 0);
            let (swapped_loss, _) = graph
                .loss_and_grads_checkpointed(&[make_sample()], &target, 1.0)
                .unwrap();
            assert!(swapped_loss.is_finite());

            // Verify portable LoRA safetensors export.
            let mut factor_shapes = BTreeMap::new();
            for f in &graph.factors {
                factor_shapes.insert(
                    format!("{}.lora_A.weight", f.target.native),
                    f.down.dims().to_vec(),
                );
                factor_shapes.insert(
                    format!("{}.lora_B.weight", f.target.native),
                    f.up.dims().to_vec(),
                );
            }
            let identity = ResumeIdentity {
                base_repo: gen_core_flux3::BASE_WEIGHTS_REPO.into(),
                base_revision: gen_core_flux3::BASE_WEIGHTS_REVISION.into(),
                artifacts: BTreeMap::from([("synthetic".into(), "a".repeat(64))]),
                dataset: "b".repeat(64),
                preprocessing: "c".repeat(64),
                factors: factor_shapes,
                configuration: BTreeMap::from([
                    ("optimizer".into(), "adamw".into()),
                    ("learning_rate".into(), "0.01".into()),
                    ("rank".into(), "4".into()),
                    ("alpha".into(), "4".into()),
                    ("scaling".into(), "alpha/rank".into()),
                    ("precision".into(), "f32".into()),
                    ("backend".into(), "candle".into()),
                    ("scheduler".into(), "constant".into()),
                    ("accumulation".into(), "1".into()),
                    (
                        "rng".into(),
                        gen_core_flux3::training::rng::RNG_ALGORITHM.into(),
                    ),
                ]),
            };
            let out_dir = tmp.path().join(format!("export-{tag}"));
            let exported = super::checkpoint::export_adapter(
                &graph,
                &identity,
                &out_dir,
                "qlora.safetensors",
                &CancelFlag::new(),
            )
            .unwrap();
            let loaded =
                candle_gen::candle_core::safetensors::load(&exported, &Device::Cpu).unwrap();
            assert_eq!(loaded.len(), graph.factors.len() * 2);
            for t in loaded.values() {
                let vals = t
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                assert!(vals.iter().all(|v| v.is_finite()));
            }
        }
    }
}
