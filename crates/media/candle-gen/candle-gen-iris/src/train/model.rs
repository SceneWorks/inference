//! The trainable Iris backbone on Candle — the twin of `mlx_gen_iris::train::model`: which tensors
//! are trained (every backbone tensor, or LoRA/LoKr factors over frozen Linears), how a step's
//! backbone is built from them, the rectified-flow loss and its gradient, random init, and the
//! artifact writers.
//!
//! The forward is **the inference forward**: every step builds an [`IrisDiT`] through
//! [`IrisDiT::from_checkpoint`] — from the f32 `Var` masters of a full run (an in-memory
//! [`Checkpoint`], cast to the compute dtype exactly as the provider casts a loaded checkpoint, the
//! casts on the autograd tape), or from the frozen base with each target's adapter installed as the
//! provider installs an exported adapter file: a forward-time [`Residual`] built by the same
//! [`lora_residual`] / [`lokr_residual`] the provider's loader calls. Training and inference
//! therefore cannot disagree about the graph, and a preview renders what the exported artifact
//! renders through `load_backbone_with_adapters`.
//!
//! Under autograd the backbone's fused RMSNorm / softmax kernels (no backward in candle) are swapped
//! for the same math in composable ops ([`crate::nn`]); inference never takes that branch.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use candle_gen::candle_core::{DType, Device, Tensor, TensorId, Var, D};
use candle_gen::train::lora::factorization;
use candle_gen::{CandleError as Error, Result};
use gen_core_iris::train::ac::AcPolicy;
use gen_core_iris::train::repa::{bilinear_matrix, RepaPlan, RepaVariant, PROJECTOR_PREFIX};
use gen_core_iris::train::{
    backbone_tensor_shapes, init_kind, mix_seed, FlowObjective, HostRng, InitKind, Prediction,
};
use gen_core_iris::ModelConfig;

use super::optim::{mul_s, Params, Tensors};
use crate::adapters::{lokr_residual, lora_residual};
use crate::dit::{ForwardHooks, IrisDiT, NoHooks, PixelCtx, TextBatch, TrunkCtx};
use crate::nn::{with_composable, Checkpoint, Residual};

/// The adapter parameterization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AdapterKind {
    Lora {
        rank: usize,
        alpha: f32,
    },
    Lokr {
        rank: usize,
        alpha: f32,
        factor: i32,
    },
}

impl AdapterKind {
    pub fn rank(self) -> usize {
        match self {
            AdapterKind::Lora { rank, .. } | AdapterKind::Lokr { rank, .. } => rank,
        }
    }
    pub fn alpha(self) -> f32 {
        match self {
            AdapterKind::Lora { alpha, .. } | AdapterKind::Lokr { alpha, .. } => alpha,
        }
    }
}

/// One adapted Linear.
#[derive(Clone, Debug)]
pub struct AdapterTarget {
    /// Backbone module path (`blocks.3.attn.q_proj_x`).
    pub path: String,
    pub out_f: usize,
    pub in_f: usize,
}

/// LyCORIS' low-rank-`w2` rule: `w2` is factored (`w2_a · w2_b`) when the rank is below half the
/// larger second-leg dimension.
fn lokr_w2_factored(rank: usize, out_b: usize, in_b: usize) -> bool {
    (rank as f32) < (out_b.max(in_b) as f32) / 2.0
}

impl AdapterTarget {
    /// The factor keys this target trains, in a fixed order (the MLX twin's layout).
    pub fn factor_keys(&self, kind: AdapterKind) -> Vec<String> {
        let p = &self.path;
        match kind {
            AdapterKind::Lora { .. } => {
                vec![format!("{p}.lora_A.weight"), format!("{p}.lora_B.weight")]
            }
            AdapterKind::Lokr { rank, factor, .. } => {
                let (_, out_b) = factorization(self.out_f, factor);
                let (_, in_b) = factorization(self.in_f, factor);
                if lokr_w2_factored(rank, out_b, in_b) {
                    vec![
                        format!("{p}.lokr_w1"),
                        format!("{p}.lokr_w2_a"),
                        format!("{p}.lokr_w2_b"),
                    ]
                } else {
                    vec![format!("{p}.lokr_w1"), format!("{p}.lokr_w2")]
                }
            }
        }
    }
}

/// One host-resident Iris trunk or pixel block's frozen base tensors for 1-block-window training
/// streaming (`SW-7433`).
pub struct IrisHostBlock {
    tensors: HashMap<String, Tensor>,
}

impl candle_gen::train::block_swap::SwappableBlock for IrisHostBlock {
    fn base_weight_bytes(&self) -> u64 {
        self.tensors
            .values()
            .map(candle_gen::train::block_swap::tensor_bytes)
            .sum()
    }

    fn offload_base_to_host(&mut self) -> candle_gen::Result<()> {
        for tensor in self.tensors.values_mut() {
            *tensor = tensor.to_device(&Device::Cpu)?;
        }
        Ok(())
    }

    fn stage_to_device(&self, device: &Device) -> candle_gen::Result<Self> {
        let mut staged = HashMap::with_capacity(self.tensors.len());
        for (k, v) in &self.tensors {
            staged.insert(k.clone(), v.to_device(device)?);
        }
        Ok(Self { tensors: staged })
    }
}

fn iris_block_slot(key: &str, trunk_depth: usize, pixel_depth: usize) -> Option<usize> {
    if let Some(rest) = key.strip_prefix("blocks.") {
        let idx: usize = rest.split_once('.')?.0.parse().ok()?;
        return (idx < trunk_depth).then_some(idx);
    }
    if let Some(rest) = key.strip_prefix("pixel_blocks.") {
        let idx: usize = rest.split_once('.')?.0.parse().ok()?;
        return (idx < pixel_depth).then_some(trunk_depth + idx);
    }
    None
}

/// What a run trains.
pub enum Trainable {
    /// Every backbone tensor (the trainable map holds them all, f32).
    Full,
    /// Factors over frozen Linears; `base` holds every backbone tensor at the provider's load
    /// dtypes (matrices in the compute dtype, vectors and the text position table f32). When
    /// `host_blocks` is `Some`, all `blocks.*` and `pixel_blocks.*` tensors have been offloaded
    /// to CPU host memory (`SW-7433`) and `base` holds only the always-resident trunk tensors.
    Adapter {
        kind: AdapterKind,
        targets: Vec<AdapterTarget>,
        base: HashMap<String, Tensor>,
        packs: BTreeMap<String, candle_gen::train::projection::FrozenProjectionPack>,
        host_blocks: Option<Vec<IrisHostBlock>>,
    },
}

/// The trainable backbone.
pub struct TrainModel {
    pub geometry: crate::dit::TrainingGeometry,
    pub cfg: ModelConfig,
    pub compute: DType,
    pub device: Device,
    pub trainable: Trainable,
}

/// Cast a backbone tensor the way the provider's loader does ([`crate::nn::Loader`]): matrices
/// (except the text position table) to the compute dtype, vectors kept f32.
pub fn provider_dtype(key: &str, a: &Tensor, compute: DType) -> Result<Tensor> {
    let target = if a.rank() >= 2 && key != "y_pos_embedding" {
        compute
    } else {
        DType::F32
    };
    Ok(if a.dtype() == target {
        a.clone()
    } else {
        a.to_dtype(target)?
    })
}

/// One target's residual exactly as the provider's loader installs the exported file: a LoRA via
/// [`lora_residual`] (`Aᵀ`, `Bᵀ · alpha/rank`, f32), a LoKr via [`lokr_residual`] (the structured
/// Kronecker factors, `w2` scaled by `alpha/rank`, f32 — never an `[out, in]` delta). Every op is on
/// the autograd tape, so gradients reach the f32 factors.
pub fn provider_residual(kind: AdapterKind, t: &AdapterTarget, p: &Tensors) -> Result<Residual> {
    let get = |name: &str| p.get(&format!("{}.{name}", t.path));
    let need = |name: &str| -> Result<&Tensor> {
        get(name)
            .ok_or_else(|| Error::Msg(format!("iris adapter: factor {}.{name} missing", t.path)))
    };
    match kind {
        AdapterKind::Lora { rank, alpha } => lora_residual(
            need("lora_A.weight")?,
            need("lora_B.weight")?,
            alpha,
            rank as f32,
            1.0,
        ),
        AdapterKind::Lokr { rank, alpha, .. } => lokr_residual(
            get("lokr_w1"),
            None,
            None,
            get("lokr_w2"),
            get("lokr_w2_a"),
            get("lokr_w2_b"),
            alpha,
            rank as f32,
            1.0,
            (t.out_f, t.in_f),
        ),
    }
}

/// Prepare only split GQA bases once per adapter run. Original checkpoint keys retain slices
/// of the same packed allocation; independent residual target names and widths stay intact.
/// MHA is already fused, full weights are tracked, and CPU half GEMMs retain their oracle.
pub fn prepare_adapter_projection_packs(
    base: &mut HashMap<String, Tensor>,
) -> Result<BTreeMap<String, candle_gen::train::projection::FrozenProjectionPack>> {
    if !candle_gen::train::policy::projection_enabled() {
        return Ok(BTreeMap::new());
    }
    let keys = base
        .keys()
        .filter(|key| {
            key.ends_with(".q_proj.weight")
                || key.ends_with(".q_proj_x.weight")
                || key.ends_with(".q_proj_y.weight")
        })
        .cloned()
        .collect::<Vec<_>>();
    let mut packs = BTreeMap::new();
    for q in keys {
        let k = q.replace(".q_proj", ".k_proj");
        let v = q.replace(".q_proj", ".v_proj");
        let names = [&q, &k, &v];
        let Some(weights) = names
            .iter()
            .map(|key| base.get(*key).cloned())
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        if weights
            .iter()
            .any(|w| w.track_op() || (w.device().is_cpu() && w.dtype() != DType::F32))
        {
            continue;
        }
        let mut facades = weights
            .into_iter()
            .map(|weight| {
                let (out, input) = weight.dims2()?;
                Ok(candle_gen::quant::AdaptLinear::from_dense(
                    candle_gen::candle_nn::Linear::new(weight, None),
                    input,
                    out,
                ))
            })
            .collect::<candle_gen::candle_core::Result<Vec<_>>>()?;
        if let Some(pack) = candle_gen::train::projection::FrozenProjectionPack::prepare_adapt(
            &mut facades.iter_mut().collect::<Vec<_>>(),
        )? {
            for (key, facade) in names.into_iter().zip(facades) {
                base.insert(key.clone(), facade.dense_base().unwrap().weight().clone());
            }
            packs.insert(q.trim_end_matches(".weight").to_owned(), pack);
        }
    }
    Ok(packs)
}

impl TrainModel {
    /// The backbone of one step at the compute dtype, from `trainable` (the run's tensors — `Var`
    /// tensors under autograd, or plain snapshots / the EMA for a preview).
    ///
    /// A full run builds it from the trainable tensors as the provider builds a loaded checkpoint.
    /// An adapter run builds the frozen base and installs each target's adapter as a forward-time
    /// residual (`y = base(x) + r(x)`) — never merged into the (bf16) base weight, so a delta below
    /// the base's bf16 ulp still reaches the forward, the gradient and the previews.
    pub fn dit(&self, trainable: &Tensors) -> Result<IrisDiT> {
        match &self.trainable {
            Trainable::Full => {
                let map: HashMap<String, Tensor> = trainable
                    .iter()
                    .filter(|(k, _)| !k.starts_with(PROJECTOR_PREFIX))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                let ckpt = Checkpoint::from_tensors(map, &self.device);
                IrisDiT::from_checkpoint(&ckpt, &self.cfg, self.compute, &self.device)
                    .map(|dit| dit.with_training_geometry(&self.geometry))
            }
            Trainable::Adapter {
                kind,
                targets,
                base,
                packs,
                host_blocks,
            } => {
                let mut residuals = BTreeMap::new();
                for t in targets {
                    residuals.insert(
                        t.path.clone(),
                        vec![provider_residual(*kind, t, trainable)?],
                    );
                }
                let mut map = base.clone();
                if let Some(blocks) = host_blocks {
                    for blk in blocks {
                        for (k, v) in &blk.tensors {
                            map.insert(k.clone(), v.to_device(&self.device)?);
                        }
                    }
                }
                let ckpt = Checkpoint::from_tensors(map, &self.device).with_residuals(residuals)?;
                let mut dit =
                    IrisDiT::from_checkpoint(&ckpt, &self.cfg, self.compute, &self.device)?;
                dit.install_training_projection_packs(packs);
                Ok(dit.with_training_geometry(&self.geometry))
            }
        }
    }

    /// Frozen trunk bytes and per-block frozen base bytes across all trunk + pixel blocks
    /// (`SW-7433`). Returns `None` for full fine-tune runs.
    pub fn block_residency_weights(&self) -> Option<(u64, Vec<u64>)> {
        let Trainable::Adapter {
            base, host_blocks, ..
        } = &self.trainable
        else {
            return None;
        };
        let total = self.cfg.depth + self.cfg.pixel.depth;
        if let Some(blocks) = host_blocks {
            let trunk: u64 = base
                .values()
                .map(candle_gen::train::block_swap::tensor_bytes)
                .sum();
            let per_block: Vec<u64> = blocks
                .iter()
                .map(candle_gen::train::block_swap::SwappableBlock::base_weight_bytes)
                .collect();
            return Some((trunk, per_block));
        }
        let mut trunk = 0u64;
        let mut per_block = vec![0u64; total];
        for (k, v) in base {
            let bytes = candle_gen::train::block_swap::tensor_bytes(v);
            if let Some(slot) = iris_block_slot(k, self.cfg.depth, self.cfg.pixel.depth) {
                per_block[slot] = per_block[slot].saturating_add(bytes);
            } else {
                trunk = trunk.saturating_add(bytes);
            }
        }
        Some((trunk, per_block))
    }

    /// Plan training block residency (`Resident` vs `Streamed1Block`) for Iris adapter training
    /// (`SW-7433`).
    pub fn plan_block_residency(
        &self,
        cfg: &candle_gen::gen_core::TrainingConfig,
        checkpointed: bool,
        budget_bytes: Option<u64>,
    ) -> Result<gen_core_train::block_residency::TrainerBlockResidencyPlan> {
        let (trunk, per_block) = self.block_residency_weights().unwrap_or((0, Vec::new()));
        let mut effective_cfg = cfg.clone();
        effective_cfg.gradient_checkpointing = checkpointed;
        effective_cfg.full_finetune = matches!(self.trainable, Trainable::Full);
        let input = gen_core_train::block_residency::TrainerBlockResidencyInput::from_config(
            &effective_cfg,
            trunk,
            per_block,
            0,
            budget_bytes,
        )?;
        Ok(gen_core_train::block_residency::plan_trainer_block_residency(&input)?)
    }

    /// Offload all frozen trunk and pixel block base tensors to CPU host memory while keeping
    /// trunk embedders/heads and trainable adapter `Var`s resident on `self.device` (`SW-7433`).
    pub fn offload_blocks_for_training(&mut self) -> Result<usize> {
        let Trainable::Adapter {
            base,
            packs,
            host_blocks,
            ..
        } = &mut self.trainable
        else {
            return Ok(0);
        };
        if let Some(existing) = host_blocks {
            return Ok(existing.len());
        }
        let total = self.cfg.depth + self.cfg.pixel.depth;
        let mut buckets: Vec<HashMap<String, Tensor>> =
            (0..total).map(|_| HashMap::new()).collect();
        let mut trunk = HashMap::new();
        for (k, v) in base.drain() {
            if let Some(slot) = iris_block_slot(&k, self.cfg.depth, self.cfg.pixel.depth) {
                buckets[slot].insert(k, v);
            } else {
                trunk.insert(k, v);
            }
        }
        *base = trunk;
        packs.clear();
        let mut blocks: Vec<IrisHostBlock> = buckets
            .into_iter()
            .map(|tensors| IrisHostBlock { tensors })
            .collect();
        let _moved = candle_gen::train::block_swap::offload_blocks_to_host(&mut blocks)?;
        let count = blocks.len();
        *host_blocks = Some(blocks);
        Ok(count)
    }

    /// Whether adapter training blocks are host-offloaded for 1-block-window streaming (`SW-7433`).
    pub fn is_block_swapped(&self) -> bool {
        matches!(
            &self.trainable,
            Trainable::Adapter {
                host_blocks: Some(_),
                ..
            }
        )
    }

    fn dit_deferred(&self, trainable: &Tensors) -> Result<IrisDiT> {
        let Trainable::Adapter {
            kind,
            targets,
            base,
            ..
        } = &self.trainable
        else {
            return self.dit(trainable);
        };
        let mut residuals = BTreeMap::new();
        for t in targets {
            if iris_block_slot(&t.path, self.cfg.depth, self.cfg.pixel.depth).is_none() {
                residuals.insert(
                    t.path.clone(),
                    vec![provider_residual(*kind, t, trainable)?],
                );
            }
        }
        let ckpt =
            Checkpoint::from_tensors(base.clone(), &self.device).with_residuals(residuals)?;
        Ok(
            IrisDiT::from_checkpoint_deferred(&ckpt, &self.cfg, self.compute, &self.device)?
                .with_training_geometry(&self.geometry),
        )
    }

    fn block_residuals(
        &self,
        slot: usize,
        trainable: &Tensors,
    ) -> Result<BTreeMap<String, Vec<Residual>>> {
        let Trainable::Adapter { kind, targets, .. } = &self.trainable else {
            return Ok(BTreeMap::new());
        };
        let mut residuals = BTreeMap::new();
        for t in targets {
            if iris_block_slot(&t.path, self.cfg.depth, self.cfg.pixel.depth) == Some(slot) {
                residuals.insert(
                    t.path.clone(),
                    vec![provider_residual(*kind, t, trainable)?],
                );
            }
        }
        Ok(residuals)
    }
}

impl TrainModel {
    /// [`dit`](Self::dit) on the tape plus, when `tape_free` is asked for, the same backbone off
    /// it — the activation-checkpointing regions' forward. A full run's two backbones share one
    /// set of compute-dtype weights (the tape-free one holds the tracked one's casts, detached):
    /// casting the f32 masters a second time is another half backbone resident for the whole step.
    pub fn dit_pair(
        &self,
        trainable: &Tensors,
        tape_free: bool,
    ) -> Result<(IrisDiT, Option<IrisDiT>)> {
        if !tape_free {
            return Ok((self.dit(trainable)?, None));
        }
        match &self.trainable {
            Trainable::Full => {
                let map: HashMap<String, Tensor> = trainable
                    .iter()
                    .filter(|(k, _)| !k.starts_with(PROJECTOR_PREFIX))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                let ckpt = Checkpoint::from_tensors(map, &self.device);
                let tracked =
                    IrisDiT::from_checkpoint(&ckpt, &self.cfg, self.compute, &self.device)?;
                let shared = ckpt
                    .loaded()
                    .into_iter()
                    .map(|(k, v)| (k, v.detach()))
                    .collect();
                let free = IrisDiT::from_checkpoint(
                    &Checkpoint::from_tensors(shared, &self.device),
                    &self.cfg,
                    self.compute,
                    &self.device,
                )?;
                Ok((
                    tracked.with_training_geometry(&self.geometry),
                    Some(free.with_training_geometry(&self.geometry)),
                ))
            }
            Trainable::Adapter { .. } => {
                let detached: Tensors = trainable
                    .iter()
                    .map(|(k, v)| (k.clone(), v.detach()))
                    .collect();
                Ok((self.dit(trainable)?, Some(self.dit(&detached)?)))
            }
        }
    }
}

/// One micro-batch, assembled host-side from the data walk and the positional draws.
pub struct StepBatch {
    /// `[B, C, H, W]` f32 in `[−1, 1]`.
    pub x0: Tensor,
    /// `[B, C, H, W]` f32.
    pub noise: Tensor,
    /// `[B, 1, 1, 1]` f32 — `sigmas[idx]`.
    pub sigma: Tensor,
    /// `[B]` f32 — the integer-truncated model time.
    pub t: Tensor,
    /// `[B, T, L, Dt]` f32 text states (dropped rows already replaced by the null).
    pub states: Tensor,
    pub masks: Vec<Vec<i32>>,
}

/// `RectifiedFlow.training_loss` on an already-built backbone: `x_t = (1 − σ)x0 + σε`, the
/// network at the integer model time, target `ε − x0`, per-sample MSE over `(C, H, W)` then the
/// batch mean (f32). Returns a scalar tensor.
pub fn flow_loss(dit: &IrisDiT, b: &StepBatch, obj: &FlowObjective) -> Result<Tensor> {
    let one_minus = b.sigma.affine(-1.0, 1.0)?;
    let x_t = one_minus
        .broadcast_mul(&b.x0)?
        .add(&b.sigma.broadcast_mul(&b.noise)?)?;
    let out = dit.forward(
        &x_t,
        &b.t,
        &TextBatch {
            states: &b.states,
            mask: &b.masks,
        },
    )?;
    let target = b.noise.sub(&b.x0)?;
    let pred = match obj.prediction {
        Prediction::Velocity => out,
        Prediction::Clean => {
            let floor = b.sigma.clamp(obj.x_pred_sigma_min as f32, f32::INFINITY)?;
            x_t.sub(&out)?.broadcast_div(&floor)?
        }
    };
    let err = pred.sub(&target)?.sqr()?;
    let (n, c, h, w) = err.dims4()?;
    let per_sample = err.reshape((n, c * h * w))?.mean(1)?;
    Ok(per_sample.mean(0)?)
}

/// The loss of one micro-batch and its gradient over every trainable tensor (a zero gradient for a
/// tensor the graph never reads, as the MLX twin's `keyed_value_and_grad` returns). The gradient is
/// of `loss · grad_scale` (accelerate divides the loss by the accumulation length before backward);
/// the returned loss is unscaled.
pub fn loss_and_grads(
    model: &TrainModel,
    params: &Params,
    batch: &StepBatch,
    obj: &FlowObjective,
    grad_scale: f32,
) -> Result<(f32, Tensors)> {
    let dit = model.dit(&super::optim::snapshot(params))?;
    let loss = flow_loss(&dit, batch, obj)?;
    let scaled = mul_s(&loss, grad_scale as f64)?;
    let store = scaled.backward()?;
    drop(dit);
    let mut grads = Tensors::new();
    for (k, v) in params {
        let g = match store.get(v.as_tensor()) {
            Some(g) => g.detach(),
            None => v.as_tensor().zeros_like()?.detach(),
        };
        grads.insert(k.clone(), g);
    }
    Ok((loss.to_dtype(DType::F32)?.to_vec0::<f32>()?, grads))
}

/// FNV-1a of a tensor key — the per-tensor RNG key component (shared with the MLX twin).
pub fn fnv(key: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in key.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// `n` draws of `U(−bound, bound)` from the host RNG.
fn uniform(rng: &mut HostRng, n: usize, bound: f64) -> Vec<f32> {
    (0..n)
        .map(|_| ((rng.uniform() * 2.0 - 1.0) * bound) as f32)
        .collect()
}

fn to_var(data: Vec<f32>, shape: &[usize], device: &Device) -> Result<Var> {
    Ok(Var::from_tensor(&Tensor::from_vec(data, shape, device)?)?)
}

/// Upstream `initialize_weights` for every backbone tensor (f32 `Var`s), drawn from the shared
/// host RNG keyed on `mix_seed(seed, fnv(key))` — device- and launch-portable (the torch stream is
/// not reproduced; the distribution law is).
pub fn random_init(
    cfg: &ModelConfig,
    seed: u64,
    adaln_zero_init: bool,
    device: &Device,
) -> Result<Params> {
    let shapes = backbone_tensor_shapes(cfg);
    let mut out = Params::new();
    for (key, shape) in &shapes {
        let fan_in = key
            .strip_suffix(".bias")
            .and_then(|m| shapes.iter().find(|(w, _)| *w == format!("{m}.weight")))
            .map(|(_, s)| s[1]);
        let n: usize = shape.iter().product();
        let mut rng = HostRng::new(mix_seed(&[seed, fnv(key)]));
        let data = match init_kind(key, shape, fan_in, adaln_zero_init) {
            InitKind::Zeros => vec![0f32; n],
            InitKind::Ones => vec![1f32; n],
            InitKind::Normal { std } => rng
                .normals_f32(n)
                .into_iter()
                .map(|v| v * std as f32)
                .collect(),
            InitKind::Uniform { bound } => uniform(&mut rng, n, bound),
        };
        out.insert(key.clone(), to_var(data, shape, device)?);
    }
    Ok(out)
}

/// Fresh adapter factors (PEFT init): LoRA `A ~ kaiming_uniform(a=√5) = U(±1/√in)`, `B = 0`; LoKr
/// `w1 = 0`, `w2` (or `w2_a`/`w2_b`) kaiming-uniform on its own fan-in. Every delta starts at 0.
pub fn init_adapter(
    kind: AdapterKind,
    targets: &[AdapterTarget],
    seed: u64,
    device: &Device,
) -> Result<Params> {
    let mut out = Params::new();
    let kaiming = |shape: [usize; 2], key: &str| -> Result<Var> {
        let mut rng = HostRng::new(mix_seed(&[seed, fnv(key)]));
        let bound = 1.0 / (shape[1] as f64).sqrt();
        to_var(
            uniform(&mut rng, shape[0] * shape[1], bound),
            &shape,
            device,
        )
    };
    let zeros = |shape: [usize; 2]| to_var(vec![0f32; shape[0] * shape[1]], &shape, device);
    for t in targets {
        let p = &t.path;
        match kind {
            AdapterKind::Lora { rank, .. } => {
                let a_key = format!("{p}.lora_A.weight");
                out.insert(a_key.clone(), kaiming([rank, t.in_f], &a_key)?);
                out.insert(format!("{p}.lora_B.weight"), zeros([t.out_f, rank])?);
            }
            AdapterKind::Lokr { rank, factor, .. } => {
                let (out_a, out_b) = factorization(t.out_f, factor);
                let (in_a, in_b) = factorization(t.in_f, factor);
                out.insert(format!("{p}.lokr_w1"), zeros([out_a, in_a])?);
                if lokr_w2_factored(rank, out_b, in_b) {
                    let ka = format!("{p}.lokr_w2_a");
                    let kb = format!("{p}.lokr_w2_b");
                    out.insert(ka.clone(), kaiming([out_b, rank], &ka)?);
                    out.insert(kb.clone(), kaiming([rank, in_b], &kb)?);
                } else {
                    let k2 = format!("{p}.lokr_w2");
                    out.insert(k2.clone(), kaiming([out_b, in_b], &k2)?);
                }
            }
        }
    }
    Ok(out)
}

/// Write `tensors` (with `metadata`) to `path` atomically and durably: a sibling temp file, fsync,
/// rename, then (best effort) the directory.
pub fn save_safetensors_atomic(
    path: &Path,
    tensors: &[(String, Tensor)],
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    let tmp = path.with_file_name(format!(
        ".{}.tmp{}.safetensors",
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("artifact"),
        std::process::id()
    ));
    let meta: HashMap<String, String> = metadata.clone().into_iter().collect();
    let list: Vec<(&str, &Tensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    safetensors::serialize_to_file(list, Some(meta), &tmp)
        .map_err(|e| Error::Msg(format!("iris: write {}: {e}", tmp.display())))?;
    // Write access: Windows' `FlushFileBuffers` refuses a read-only handle.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&tmp)
        .and_then(|f| f.sync_all())
        .map_err(|e| Error::Msg(format!("iris: sync {}: {e}", tmp.display())))?;
    std::fs::rename(&tmp, path)
        .map_err(|e| Error::Msg(format!("iris: publish {}: {e}", path.display())))?;
    if let Some(dir) = path.parent() {
        if let Ok(d) = std::fs::File::open(dir) {
            let _ = d.sync_all();
        }
    }
    Ok(())
}

/// The adapter artifact's tensors: the f32 factors plus a `‹path›.alpha` scalar per target.
pub fn adapter_tensors(
    kind: AdapterKind,
    targets: &[AdapterTarget],
    factors: &Tensors,
) -> Result<Vec<(String, Tensor)>> {
    let mut out = Vec::new();
    for t in targets {
        for k in t.factor_keys(kind) {
            let a = factors
                .get(&k)
                .ok_or_else(|| Error::Msg(format!("iris adapter: factor {k} missing")))?;
            out.push((k, a.to_dtype(DType::F32)?));
        }
        out.push((
            format!("{}.alpha", t.path),
            Tensor::from_vec(vec![kind.alpha()], (1,), &Device::Cpu)?,
        ));
    }
    Ok(out)
}

// =============================================================================================
// sc-25689: activation checkpointing (segmented recompute), REPA, per-sample (holdout) loss
// =============================================================================================

/// What a training forward adds to the inference graph: the REPA objective and the activation
/// checkpointing policy.
#[derive(Clone, Debug)]
pub struct TrainExtras {
    pub repa: Option<RepaPlan>,
    pub ac: AcPolicy,
}

impl Default for TrainExtras {
    fn default() -> Self {
        Self {
            repa: None,
            ac: AcPolicy::None,
        }
    }
}

/// One micro-batch's REPA targets: the frozen teacher's tokens (spatially normalized under iREPA)
/// and the student / teacher patch grids.
pub struct RepaTargets {
    /// `[B, Nt, Dt]` f32.
    pub teacher: Tensor,
    pub student_grid: (usize, usize),
    pub teacher_grid: (usize, usize),
}

/// One activation-checkpointing region, or a retained shared-conditioning frontier. Both expose
/// boundary `Var`s so all readers' cotangents accumulate before their producer is traversed once.
enum Region {
    Shared {
        inputs: Vec<Tensor>,
        outs: Vec<Var>,
    },
    Trunk {
        i: usize,
        ctx: TrunkCtx,
        inputs: Vec<Tensor>,
        has_txt: bool,
        outs: [Var; 2],
    },
    Pixel {
        i: usize,
        ctx: PixelCtx,
        inputs: Vec<Tensor>,
        out: Var,
    },
}

impl Region {
    fn outputs(&self) -> &[Var] {
        match self {
            Self::Shared { outs, .. } => outs,
            Self::Trunk { outs, .. } => outs,
            Self::Pixel { out, .. } => std::slice::from_ref(out),
        }
    }
}

thread_local! {
    static CHECKPOINTED_REGIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many activation-checkpointed regions this thread's training forwards entered — a test
/// probe: a policy's region set is otherwise invisible (the gradient is the plain graph's either
/// way).
#[doc(hidden)]
pub fn checkpointed_regions() -> usize {
    CHECKPOINTED_REGIONS.with(|c| c.get())
}

fn note_checkpointed_region() {
    CHECKPOINTED_REGIONS.with(|c| c.set(c.get() + 1));
}

struct IrisStreamCtx<'a> {
    model: &'a TrainModel,
    window: &'a candle_gen::train::block_swap::HostBlockWindow<'a, IrisHostBlock>,
    tracked_trainable: &'a Tensors,
    detached_trainable: &'a Tensors,
}

impl IrisStreamCtx<'_> {
    #[allow(clippy::too_many_arguments)]
    fn run_trunk(
        &self,
        dit: &IrisDiT,
        i: usize,
        ctx: &TrunkCtx,
        s: &Tensor,
        y: &Tensor,
        core_img: &Tensor,
        core_txt: Option<&Tensor>,
        tracked: bool,
    ) -> Result<(Tensor, Tensor)> {
        let staged = self.window.stage_block(i)?;
        let trainable = if tracked {
            self.tracked_trainable
        } else {
            self.detached_trainable
        };
        let residuals = self.model.block_residuals(i, trainable)?;
        let ckpt = Checkpoint::from_tensors(staged.tensors.clone(), &self.model.device)
            .with_residuals(residuals)?;
        let blk = IrisDiT::load_trunk_block(&ckpt, &self.model.cfg, self.model.compute, i)?;
        dit.run_external_trunk_block(&blk, ctx, s, y, core_img, core_txt)
    }

    fn run_pixel(
        &self,
        dit: &IrisDiT,
        i: usize,
        ctx: &PixelCtx,
        pixels: &Tensor,
        s_cond: &Tensor,
        tracked: bool,
    ) -> Result<Tensor> {
        let slot = self.model.cfg.depth + i;
        let staged = self.window.stage_block(slot)?;
        let trainable = if tracked {
            self.tracked_trainable
        } else {
            self.detached_trainable
        };
        let residuals = self.model.block_residuals(slot, trainable)?;
        let ckpt = Checkpoint::from_tensors(staged.tensors.clone(), &self.model.device)
            .with_residuals(residuals)?;
        let blk = IrisDiT::load_pixel_block(&ckpt, &self.model.cfg, self.model.compute, i)?;
        dit.run_external_pixel_block(&blk, ctx, pixels, s_cond)
    }
}

/// The training forward's hooks. A checkpointed region runs **off the tape** on the detached
/// backbone (`tape_free`, composable kernels forced so it computes exactly what its recompute
/// computes) and hands its outputs on as fresh boundary `Var`s; the segmented backward
/// ([`backward_segmented`]) replays it on the tape. Candle has no checkpoint primitive; this is
/// the chain rule over the region boundary — the gradient of the plain graph.
struct TrainHooks<'a> {
    tape_free: &'a IrisDiT,
    ac: AcPolicy,
    capture: Option<usize>,
    captured: Option<Tensor>,
    regions: Vec<Region>,
    stream: Option<&'a IrisStreamCtx<'a>>,
}

impl TrainHooks<'_> {
    /// Keep the small conditioning graph on the tape, but put a frontier at its fan-out. Replaying
    /// each reader through that graph separately rounds its BF16 cotangent once per reader and
    /// changes the chain rule's accumulation point (including for uncheckpointed selective blocks).
    fn shared(&mut self, input: Tensor) -> Result<Tensor> {
        if !self.ac.active() || !input.track_op() {
            return Ok(input);
        }
        // `from_tensor` otherwise reuses an existing Var's ID, aliasing two frontier entries.
        let out = Var::from_tensor(&input.detach())?;
        let result = out.as_tensor().clone();
        self.regions.push(Region::Shared {
            inputs: vec![input],
            outs: vec![out],
        });
        Ok(result)
    }
}

impl ForwardHooks for TrainHooks<'_> {
    fn timestep(&mut self, embedding: Tensor) -> Result<Tensor> {
        self.shared(embedding)
    }

    fn trunk_conditioning(
        &mut self,
        image: Tensor,
        text: Option<Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        if !self.ac.active() || (!image.track_op() && !text.as_ref().is_some_and(Tensor::track_op))
        {
            return Ok((image, text));
        }
        // The two cores share the timestep SiLU. Traverse them together, after all trunk readers,
        // so that shared ancestor also receives the sum of its cotangents before its backward.
        let image_out = Var::from_tensor(&image.detach())?;
        let text_out = text
            .as_ref()
            .map(|t| Var::from_tensor(&t.detach()))
            .transpose()?;
        let result = (
            image_out.as_tensor().clone(),
            text_out.as_ref().map(|v| v.as_tensor().clone()),
        );
        let n = 1 + usize::from(text.is_some());
        let mut inputs = Vec::with_capacity(n);
        inputs.push(image);
        inputs.extend(text);
        let mut outs = Vec::with_capacity(n);
        outs.push(image_out);
        outs.extend(text_out);
        self.regions.push(Region::Shared { inputs, outs });
        Ok(result)
    }

    fn pixel_conditioning(&mut self, conditioning: Tensor) -> Result<Tensor> {
        self.shared(conditioning)
    }

    fn trunk_block(
        &mut self,
        dit: &IrisDiT,
        i: usize,
        ctx: &TrunkCtx,
        s: &Tensor,
        y: &Tensor,
        core_img: &Tensor,
        core_txt: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let (so, yo) = if self.ac.should_checkpoint(i) {
            note_checkpointed_region();
            let (so, yo) = with_composable(|| {
                if let Some(stream) = self.stream {
                    stream.run_trunk(
                        self.tape_free,
                        i,
                        ctx,
                        &s.detach(),
                        &y.detach(),
                        &core_img.detach(),
                        core_txt.map(Tensor::detach).as_ref(),
                        false,
                    )
                } else {
                    self.tape_free.run_trunk_block(
                        i,
                        ctx,
                        &s.detach(),
                        &y.detach(),
                        &core_img.detach(),
                        core_txt.map(Tensor::detach).as_ref(),
                    )
                }
            })?;
            let sv = Var::from_tensor(&so)?;
            let yv = Var::from_tensor(&yo)?;
            let mut inputs = vec![s.clone(), y.clone(), core_img.clone()];
            if let Some(t) = core_txt {
                inputs.push(t.clone());
            }
            self.regions.push(Region::Trunk {
                i,
                ctx: ctx.clone(),
                inputs,
                has_txt: core_txt.is_some(),
                outs: [sv.clone(), yv.clone()],
            });
            (sv.as_tensor().clone(), yv.as_tensor().clone())
        } else if let Some(stream) = self.stream {
            stream.run_trunk(dit, i, ctx, s, y, core_img, core_txt, true)?
        } else {
            dit.run_trunk_block(i, ctx, s, y, core_img, core_txt)?
        };
        if self.capture == Some(i + 1) {
            self.captured = Some(so.clone());
        }
        Ok((so, yo))
    }

    fn pixel_block(
        &mut self,
        dit: &IrisDiT,
        i: usize,
        ctx: &PixelCtx,
        pixels: &Tensor,
        s_cond: &Tensor,
    ) -> Result<Tensor> {
        if !self.ac.should_checkpoint(i) {
            return if let Some(stream) = self.stream {
                stream.run_pixel(dit, i, ctx, pixels, s_cond, true)
            } else {
                dit.run_pixel_block(i, ctx, pixels, s_cond)
            };
        }
        note_checkpointed_region();
        let out = with_composable(|| {
            if let Some(stream) = self.stream {
                stream.run_pixel(
                    self.tape_free,
                    i,
                    ctx,
                    &pixels.detach(),
                    &s_cond.detach(),
                    false,
                )
            } else {
                self.tape_free
                    .run_pixel_block(i, ctx, &pixels.detach(), &s_cond.detach())
            }
        })?;
        let v = Var::from_tensor(&out)?;
        self.regions.push(Region::Pixel {
            i,
            ctx: ctx.clone(),
            inputs: vec![pixels.clone(), s_cond.clone()],
            out: v.clone(),
        });
        Ok(v.as_tensor().clone())
    }
}

/// `Σ sum(a · b)` over the pairs with a cotangent, or `None` when there is none.
fn surrogate(pairs: &[(Tensor, Option<Tensor>)]) -> Result<Option<Tensor>> {
    let mut acc: Option<Tensor> = None;
    for (a, g) in pairs {
        let Some(g) = g else { continue };
        let term = a
            .to_dtype(DType::F32)?
            .mul(&g.to_dtype(DType::F32)?)?
            .sum_all()?;
        acc = Some(match acc {
            None => term,
            Some(x) => x.add(&term)?,
        });
    }
    Ok(acc)
}

/// Add every parameter gradient of `store` into `acc`.
fn merge_params(
    acc: &mut Tensors,
    store: &candle_gen::candle_core::backprop::GradStore,
    params: &Params,
) -> Result<()> {
    for (k, v) in params {
        if let Some(g) = store.get(v.as_tensor()) {
            let g = g.detach();
            let s = match acc.remove(k) {
                Some(prev) => prev.add(&g)?,
                None => g,
            };
            acc.insert(k.clone(), s);
        }
    }
    Ok(())
}

/// Add the gradients `store` holds for the earlier regions' boundary `Var`s into `cot`.
fn merge_boundaries(
    cot: &mut HashMap<TensorId, Tensor>,
    store: &candle_gen::candle_core::backprop::GradStore,
    regions: &[Region],
) -> Result<()> {
    for r in regions {
        for v in r.outputs() {
            if let Some(g) = store.get(v.as_tensor()) {
                let id = v.as_tensor().id();
                let s = match cot.remove(&id) {
                    Some(prev) => prev.add(&g.detach())?,
                    None => g.detach(),
                };
                cot.insert(id, s);
            }
        }
    }
    Ok(())
}

/// The gradient of `loss` over `params` through a forward with checkpointed `regions`: the plain
/// backward to the last boundaries, then, region by region in reverse, its recompute on the tape
/// (the region's own parameter gradients and its input cotangents). Retained shared-conditioning
/// frontiers collect every reader's cotangent before propagating through their original graph.
///
/// `loss` is taken by value and dropped once the plain backward has run: everything downstream of
/// the last boundaries (the backbone's head, the loss, a task's own loss networks) is then off the
/// tape before the first region is replayed, instead of resident under every replay. A caller that
/// keeps another handle on that graph (a loss term to read later) keeps it alive — read scalars
/// first.
fn backward_segmented(
    loss: Tensor,
    regions: Vec<Region>,
    tracked: &IrisDiT,
    params: &Params,
    stream: Option<&IrisStreamCtx<'_>>,
) -> Result<Tensors> {
    let mut acc = Tensors::new();
    let mut cot: HashMap<TensorId, Tensor> = HashMap::new();
    let store = loss.backward()?;
    merge_params(&mut acc, &store, params)?;
    merge_boundaries(&mut cot, &store, &regions)?;
    drop(store);
    drop(loss);
    for idx in (0..regions.len()).rev() {
        let (earlier, rest) = regions.split_at(idx);
        let region = &rest[0];
        let take = |cot: &mut HashMap<TensorId, Tensor>, v: &Var| cot.remove(&v.as_tensor().id());
        let (outs, in_vars) = match region {
            Region::Shared { inputs, outs } => (
                inputs
                    .iter()
                    .zip(outs)
                    .map(|(input, out)| (input.clone(), take(&mut cot, out)))
                    .collect(),
                None,
            ),
            Region::Trunk {
                i,
                ctx,
                inputs,
                has_txt,
                outs,
            } => {
                let vars: Vec<Var> = inputs
                    .iter()
                    .map(|t| Var::from_tensor(&t.detach()))
                    .collect::<candle_gen::candle_core::Result<_>>()?;
                let (so, yo) = if let Some(stream) = stream {
                    stream.run_trunk(
                        tracked,
                        *i,
                        ctx,
                        vars[0].as_tensor(),
                        vars[1].as_tensor(),
                        vars[2].as_tensor(),
                        has_txt.then(|| vars[3].as_tensor()),
                        true,
                    )?
                } else {
                    tracked.run_trunk_block(
                        *i,
                        ctx,
                        vars[0].as_tensor(),
                        vars[1].as_tensor(),
                        vars[2].as_tensor(),
                        has_txt.then(|| vars[3].as_tensor()),
                    )?
                };
                (
                    vec![
                        (so, take(&mut cot, &outs[0])),
                        (yo, take(&mut cot, &outs[1])),
                    ],
                    Some(vars),
                )
            }
            Region::Pixel {
                i,
                ctx,
                inputs,
                out,
            } => {
                let vars: Vec<Var> = inputs
                    .iter()
                    .map(|t| Var::from_tensor(&t.detach()))
                    .collect::<candle_gen::candle_core::Result<_>>()?;
                let o = if let Some(stream) = stream {
                    stream.run_pixel(
                        tracked,
                        *i,
                        ctx,
                        vars[0].as_tensor(),
                        vars[1].as_tensor(),
                        true,
                    )?
                } else {
                    tracked.run_pixel_block(*i, ctx, vars[0].as_tensor(), vars[1].as_tensor())?
                };
                (vec![(o, take(&mut cot, out))], Some(vars))
            }
        };
        let Some(sur) = surrogate(&outs)? else {
            continue;
        };
        let st = sur.backward()?;
        merge_params(&mut acc, &st, params)?;
        let Some(in_vars) = in_vars else {
            merge_boundaries(&mut cot, &st, earlier)?;
            continue;
        };
        let inputs = match region {
            Region::Shared { inputs, .. }
            | Region::Trunk { inputs, .. }
            | Region::Pixel { inputs, .. } => inputs,
        };
        let pairs: Vec<(Tensor, Option<Tensor>)> = inputs
            .iter()
            .zip(&in_vars)
            .filter(|(orig, _)| orig.track_op())
            .map(|(orig, v)| (orig.clone(), st.get(v.as_tensor()).map(Tensor::detach)))
            .collect();
        drop(st);
        if let Some(sur2) = surrogate(&pairs)? {
            let st2 = sur2.backward()?;
            merge_params(&mut acc, &st2, params)?;
            merge_boundaries(&mut cot, &st2, earlier)?;
        }
    }
    Ok(acc)
}

/// The gradient over `params` of the scalar `loss(hooks)` computed through `tracked`'s hooked
/// forward under the activation-checkpointing policy `ac` (zero for a tensor the graph never
/// reaches) — the depth and restoration trainers' seam onto the generation trainer's regions
/// (sc-25690). `tape_free` is the same backbone off the tape ([`TrainModel::dit_pair`]); it is
/// required when `ac` is active. With `ac` none this is the plain backward. The closure hands the
/// loss over: whatever it wants to report (the unscaled terms) it reads to host values itself, so
/// no handle on the loss graph outlives the plain backward (the segmented backward drops it there).
pub fn grads_under_ac(
    tracked: &IrisDiT,
    tape_free: Option<&IrisDiT>,
    ac: AcPolicy,
    params: &Params,
    loss: impl FnOnce(&mut dyn ForwardHooks) -> Result<Tensor>,
) -> Result<Tensors> {
    if ac.active() && tape_free.is_none() {
        return Err(Error::Msg(
            "iris training: activation checkpointing needs the tape-free backbone".into(),
        ));
    }
    let mut hooks = TrainHooks {
        tape_free: tape_free.unwrap_or(tracked),
        ac,
        capture: None,
        captured: None,
        regions: Vec::new(),
        stream: None,
    };
    let loss = loss(&mut hooks)?;
    let regions = std::mem::take(&mut hooks.regions);
    let mut grads = backward_segmented(loss, regions, tracked, params, None)?;
    for (k, v) in params {
        if !grads.contains_key(k) {
            grads.insert(k.clone(), v.as_tensor().zeros_like()?.detach());
        }
    }
    Ok(grads)
}

/// `F.normalize(x, dim=-1)`: `x / max(‖x‖₂, 1e−12)`.
fn l2_normalize(x: &Tensor) -> Result<Tensor> {
    let n = x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.maximum(1e-12)?;
    Ok(x.broadcast_div(&n)?)
}

/// `_resize_token_grid`: bilinearly resample `[B, h·w, C]` tokens onto `dst`.
pub fn resize_token_grid(
    tokens: &Tensor,
    src: (usize, usize),
    dst: (usize, usize),
) -> Result<Tensor> {
    let (b, _, c) = tokens.dims3()?;
    let dev = tokens.device();
    let mh = Tensor::from_vec(bilinear_matrix(src.0, dst.0), (dst.0, src.0), dev)?;
    let mw = Tensor::from_vec(bilinear_matrix(src.1, dst.1), (dst.1, src.1), dev)?;
    let x = tokens
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b, c, src.0, src.1))?;
    let x = mh.broadcast_matmul(&x)?.broadcast_matmul(&mw.t()?)?;
    Ok(x.reshape((b, c, dst.0 * dst.1))?
        .transpose(1, 2)?
        .contiguous()?)
}

fn project(plan: &RepaPlan, p: &Tensors, x: &Tensor, grid: (usize, usize)) -> Result<Tensor> {
    let get = |leaf: &str| -> Result<&Tensor> {
        let k = format!("{PROJECTOR_PREFIX}{leaf}");
        p.get(&k)
            .ok_or_else(|| Error::Msg(format!("iris repa: projector tensor {k} missing")))
    };
    let lin = |x: &Tensor, i: usize| -> Result<Tensor> {
        Ok(x.broadcast_matmul(&get(&format!("{i}.weight"))?.t()?)?
            .broadcast_add(get(&format!("{i}.bias"))?)?)
    };
    match plan.variant {
        RepaVariant::Repa => {
            let h = lin(x, 0)?.silu()?;
            let h = lin(&h, 2)?.silu()?;
            lin(&h, 4)
        }
        RepaVariant::Irepa => {
            let (b, n, d) = x.dims3()?;
            let xs = x
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b, d, grid.0, grid.1))?;
            let y = xs.conv2d(get("weight")?, 1, 1, 1, 1)?;
            let t = y.dim(1)?;
            let y = y.broadcast_add(&get("bias")?.reshape((1, t, 1, 1))?)?;
            Ok(y.reshape((b, t, n))?.transpose(1, 2)?.contiguous()?)
        }
    }
}

/// `REPALoss.forward` given the teacher's tokens: `−mean(cos(student, teacher))`.
pub fn repa_loss(
    plan: &RepaPlan,
    p: &Tensors,
    student_tokens: &Tensor,
    t: &RepaTargets,
) -> Result<Tensor> {
    let x = student_tokens.to_dtype(DType::F32)?;
    let mut student = l2_normalize(&project(plan, p, &x, t.student_grid)?)?;
    let mut teacher = t.teacher.clone();
    if t.teacher_grid != t.student_grid {
        let nt = t.teacher_grid.0 * t.teacher_grid.1;
        let ns = t.student_grid.0 * t.student_grid.1;
        if nt > ns {
            teacher = resize_token_grid(&teacher, t.teacher_grid, t.student_grid)?;
        } else {
            student = resize_token_grid(&student, t.student_grid, t.teacher_grid)?;
        }
    }
    let teacher = l2_normalize(&teacher)?;
    let student = l2_normalize(&student)?;
    let cos = student.mul(&teacher)?.sum(D::Minus1)?;
    Ok(cos.mean_all()?.neg()?)
}

fn per_sample_loss(
    dit: &IrisDiT,
    b: &StepBatch,
    obj: &FlowObjective,
    hooks: &mut dyn ForwardHooks,
) -> Result<Tensor> {
    let one_minus = b.sigma.affine(-1.0, 1.0)?;
    let x_t = one_minus
        .broadcast_mul(&b.x0)?
        .add(&b.sigma.broadcast_mul(&b.noise)?)?;
    let out = dit.forward_hooked(
        &x_t,
        &b.t,
        &TextBatch {
            states: &b.states,
            mask: &b.masks,
        },
        hooks,
    )?;
    let target = b.noise.sub(&b.x0)?;
    let pred = match obj.prediction {
        Prediction::Velocity => out,
        Prediction::Clean => {
            let floor = b.sigma.clamp(obj.x_pred_sigma_min as f32, f32::INFINITY)?;
            x_t.sub(&out)?.broadcast_div(&floor)?
        }
    };
    let err = pred.sub(&target)?.sqr()?;
    let (n, c, h, w) = err.dims4()?;
    Ok(err.reshape((n, c * h * w))?.mean(1)?)
}

/// The per-sample rectified-flow loss `[B]` (`reduction="none"`, the holdout grid's form).
pub fn flow_loss_per_sample(dit: &IrisDiT, b: &StepBatch, obj: &FlowObjective) -> Result<Tensor> {
    per_sample_loss(dit, b, obj, &mut NoHooks)
}

/// The losses of one micro-batch and the gradient of `(flow + weight · repa) · grad_scale` over
/// every trainable tensor (backbone or adapter factors, plus the REPA projector; a zero gradient
/// for a tensor the graph never reads). Returns the unscaled flow and REPA losses.
#[allow(clippy::too_many_arguments)]
pub fn loss_and_grads_ext(
    model: &TrainModel,
    params: &Params,
    batch: &StepBatch,
    obj: &FlowObjective,
    extras: &TrainExtras,
    repa: Option<&RepaTargets>,
    grad_scale: f32,
) -> Result<(f32, Option<f32>, Tensors)> {
    let snap = super::optim::snapshot(params);
    if let Trainable::Adapter {
        host_blocks: Some(blocks),
        ..
    } = &model.trainable
    {
        let detached: Tensors = snap.iter().map(|(k, v)| (k.clone(), v.detach())).collect();
        let tracked = model.dit_deferred(&snap)?;
        let tape_free = model.dit_deferred(&detached)?;
        let window = candle_gen::train::block_swap::HostBlockWindow::new(
            blocks,
            model.device.clone(),
            gen_core_train::block_residency::ResolvedBlockResidency::Streamed1Block,
        );
        let stream_ctx = IrisStreamCtx {
            model,
            window: &window,
            tracked_trainable: &snap,
            detached_trainable: &detached,
        };
        let step_result = (|| -> Result<(f32, Option<f32>, Tensors)> {
            let mut hooks = TrainHooks {
                tape_free: &tape_free,
                ac: extras.ac,
                capture: extras.repa.as_ref().map(|r| r.layer),
                captured: None,
                regions: Vec::new(),
                stream: Some(&stream_ctx),
            };
            let flow = per_sample_loss(&tracked, batch, obj, &mut hooks)?.mean(0)?;
            let repa_l = match (&extras.repa, repa) {
                (Some(plan), Some(t)) => {
                    let feats = hooks.captured.take().ok_or_else(|| {
                        Error::Msg(format!("iris repa: block {} was never reached", plan.layer))
                    })?;
                    Some(repa_loss(plan, &snap, &feats, t)?)
                }
                (Some(_), None) => {
                    return Err(Error::Msg(
                        "iris repa: the micro-batch carries no teacher targets".into(),
                    ))
                }
                _ => None,
            };
            let total = match (&repa_l, &extras.repa) {
                (Some(r), Some(plan)) => flow.add(&mul_s(r, plan.weight)?)?,
                _ => flow.clone(),
            };
            let scaled = mul_s(&total, grad_scale as f64)?;
            let regions = std::mem::take(&mut hooks.regions);
            let scalar =
                |t: &Tensor| -> Result<f32> { Ok(t.to_dtype(DType::F32)?.to_vec0::<f32>()?) };
            let flow_value = scalar(&flow)?;
            let repa_value = repa_l.as_ref().map(scalar).transpose()?;
            drop((flow, repa_l, total));
            let mut grads =
                backward_segmented(scaled, regions, &tracked, params, Some(&stream_ctx))?;
            drop((tracked, tape_free));
            for (k, v) in params {
                if !grads.contains_key(k) {
                    grads.insert(k.clone(), v.as_tensor().zeros_like()?.detach());
                }
            }
            Ok((flow_value, repa_value, grads))
        })();
        let synced = window.finish_step();
        return match step_result {
            Err(primary) => Err(primary),
            Ok(out) => {
                synced?;
                Ok(out)
            }
        };
    }

    let (tracked, tape_free) = model.dit_pair(&snap, extras.ac.active())?;
    let dummy;
    let mut hooks = TrainHooks {
        tape_free: match &tape_free {
            Some(d) => d,
            None => {
                dummy = &tracked;
                dummy
            }
        },
        ac: extras.ac,
        capture: extras.repa.as_ref().map(|r| r.layer),
        captured: None,
        regions: Vec::new(),
        stream: None,
    };
    let flow = per_sample_loss(&tracked, batch, obj, &mut hooks)?.mean(0)?;
    let repa_l = match (&extras.repa, repa) {
        (Some(plan), Some(t)) => {
            let feats = hooks.captured.take().ok_or_else(|| {
                Error::Msg(format!("iris repa: block {} was never reached", plan.layer))
            })?;
            Some(repa_loss(plan, &snap, &feats, t)?)
        }
        (Some(_), None) => {
            return Err(Error::Msg(
                "iris repa: the micro-batch carries no teacher targets".into(),
            ))
        }
        _ => None,
    };
    let total = match (&repa_l, &extras.repa) {
        (Some(r), Some(plan)) => flow.add(&mul_s(r, plan.weight)?)?,
        _ => flow.clone(),
    };
    let scaled = mul_s(&total, grad_scale as f64)?;
    let regions = std::mem::take(&mut hooks.regions);
    // The reported losses are read before the backward, so the loss graph has one owner.
    let scalar = |t: &Tensor| -> Result<f32> { Ok(t.to_dtype(DType::F32)?.to_vec0::<f32>()?) };
    let flow_value = scalar(&flow)?;
    let repa_value = repa_l.as_ref().map(scalar).transpose()?;
    drop((flow, repa_l, total));
    let mut grads = backward_segmented(scaled, regions, &tracked, params, None)?;
    drop(tracked);
    for (k, v) in params {
        if !grads.contains_key(k) {
            grads.insert(k.clone(), v.as_tensor().zeros_like()?.detach());
        }
    }
    Ok((flow_value, repa_value, grads))
}

/// PyTorch-default init of the REPA projector (`U(±1/√fan_in)`), from the shared host RNG keyed
/// on `mix_seed(seed, fnv(key))`.
pub fn init_projector(plan: &RepaPlan, seed: u64, device: &Device) -> Result<Params> {
    let mut out = Params::new();
    for (key, shape) in plan.projector_shapes() {
        let bound = plan.projector_init_bound(&key);
        let n: usize = shape.iter().product();
        let mut rng = HostRng::new(mix_seed(&[seed, fnv(&key)]));
        out.insert(
            key.clone(),
            to_var(uniform(&mut rng, n, bound), &shape, device)?,
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_conditioning_accumulates_before_the_bf16_cast_backward() {
        // The real hooks/backward, with a scalar graph in place of the model's large regions.
        // The miniature model supplies the replay context; no checkpoint weights are downloaded.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-iris/tests/fixtures/tiny-snapshot/iris");
        let cfg = gen_core_iris::IrisConfig::from_dir(&dir).unwrap().model;
        let weights = random_init(&cfg, 0, false, &Device::Cpu).unwrap();
        let model = TrainModel {
            geometry: Default::default(),
            cfg,
            compute: DType::F32,
            device: Device::Cpu,
            trainable: Trainable::Full,
        };
        let tracked = model.dit(&super::super::optim::snapshot(&weights)).unwrap();
        let p = Var::new(1f32, &Device::Cpu).unwrap();
        let params = Params::from([("p".to_owned(), p.clone())]);
        let gradient = |ac, frontier| {
            grads_under_ac(&tracked, Some(&tracked), ac, &params, |hooks| {
                // Each reader's F32 cotangent is exactly representable in BF16. Their sum is
                // halfway between BF16 values: cast(sum) != sum(cast(each)), on every CPU.
                let source = p.to_dtype(DType::BF16)?.to_dtype(DType::F32)?;
                let source = match frontier {
                    0 => source, // Control: the old per-reader traversal of the shared graph.
                    1 => hooks.timestep(source)?,
                    2 => hooks.trunk_conditioning(source, None)?.0,
                    3 => hooks.pixel_conditioning(source)?,
                    _ => unreachable!(),
                };
                // These two small retained graphs stand in for separate region input VJPs.
                let a = hooks.pixel_conditioning(source.affine(1.0, 0.0)?)?;
                let b = hooks.pixel_conditioning(source.affine(1.0 / 256.0, 0.0)?)?;
                Ok(a.add(&b)?)
            })
            .unwrap()["p"]
                .to_vec0::<f32>()
                .unwrap()
        };
        let plain = gradient(AcPolicy::None, 0);
        assert_eq!(plain, 1.0, "round-to-even of the combined BF16 cotangent");
        assert_ne!(gradient(AcPolicy::Full, 0), plain, "discriminating control");
        for ac in [AcPolicy::Full, AcPolicy::SelectiveLayer { every: 2 }] {
            for frontier in 1..=3 {
                assert_eq!(gradient(ac, frontier), plain, "{ac:?} frontier {frontier}");
            }
            // The image/text cores share their own producer, so they must also propagate as
            // one grouped frontier, not as two independent upstream backward traversals.
            let grads = grads_under_ac(&tracked, Some(&tracked), ac, &params, |hooks| {
                let source = p.to_dtype(DType::BF16)?.to_dtype(DType::F32)?;
                let (image, text) = hooks.trunk_conditioning(
                    source.affine(1.0, 0.0)?,
                    Some(source.affine(1.0 / 256.0, 0.0)?),
                )?;
                let a = hooks.pixel_conditioning(image)?;
                let b = hooks.pixel_conditioning(text.unwrap())?;
                Ok(a.add(&b)?)
            })
            .unwrap();
            assert_eq!(grads["p"].to_vec0::<f32>().unwrap(), plain, "{ac:?} cores");
        }
    }

    /// SW-7433 AC2: Iris adapter residency planner selects Resident when budget fits all trunk +
    /// pixel blocks + trunk, and Streamed1Block (1 block + trunk) under tight budget.
    #[test]
    fn block_residency_planner_accounts_for_iris_1_block_plus_trunk() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-iris/tests/fixtures/tiny-snapshot/iris");
        let cfg = gen_core_iris::IrisConfig::from_dir(&dir).unwrap().model;
        let weights = random_init(&cfg, 0, false, &Device::Cpu).unwrap();
        let base: HashMap<String, Tensor> = weights
            .into_iter()
            .map(|(k, v)| (k, v.as_tensor().detach()))
            .collect();
        let model = TrainModel {
            geometry: Default::default(),
            cfg,
            compute: DType::F32,
            device: Device::Cpu,
            trainable: Trainable::Adapter {
                kind: AdapterKind::Lora {
                    rank: 2,
                    alpha: 4.0,
                },
                targets: Vec::new(),
                base,
                packs: BTreeMap::new(),
                host_blocks: None,
            },
        };
        let (trunk, blocks) = model.block_residency_weights().unwrap();
        let max_blk = *blocks.iter().max().unwrap();
        let all_blks: u64 = blocks.iter().sum();
        assert!(blocks.len() >= 2 && max_blk > 0 && all_blks > max_blk);

        let train_cfg = candle_gen::gen_core::TrainingConfig {
            gradient_checkpointing: true,
            ..Default::default()
        };
        let resident = model
            .plan_block_residency(&train_cfg, true, Some(trunk + all_blks + 1024))
            .unwrap();
        assert!(!resident.is_streamed());
        assert_eq!(resident.peak_device_weight_bytes, trunk + all_blks);

        let streamed = model
            .plan_block_residency(&train_cfg, true, Some(trunk + max_blk + 1))
            .unwrap();
        assert!(streamed.is_streamed());
        assert_eq!(streamed.peak_device_weight_bytes, trunk + max_blk);
        assert_eq!(streamed.window_blocks, 1);
    }

    /// SW-7433 AC1: 1-block-window streaming over Iris trunk + pixel blocks matches resident
    /// checkpointed loss and adapter gradients on the tiny synthetic Iris DiT.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn streamed_1_block_adapter_matches_resident_checkpointed_grads() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-iris/tests/fixtures/tiny-snapshot/iris");
        let cfg = gen_core_iris::IrisConfig::from_dir(&dir).unwrap().model;
        let weights = random_init(&cfg, 7, false, &Device::Cpu).unwrap();
        let base: HashMap<String, Tensor> = weights
            .into_iter()
            .map(|(k, v)| (k, v.as_tensor().detach()))
            .collect();
        let kind = AdapterKind::Lora {
            rank: 2,
            alpha: 4.0,
        };
        let targets: Vec<AdapterTarget> = base
            .iter()
            .filter_map(|(k, v)| {
                let path = k.strip_suffix(".weight")?;
                if v.rank() == 2
                    && (path.starts_with("blocks.") || path.starts_with("pixel_blocks."))
                    && (path.ends_with("proj_x")
                        || path.ends_with("attn_proj")
                        || path.ends_with("compress"))
                {
                    let (out_f, in_f) = v.dims2().ok()?;
                    Some(AdapterTarget {
                        path: path.to_owned(),
                        in_f,
                        out_f,
                    })
                } else {
                    None
                }
            })
            .collect();
        assert!(!targets.is_empty(), "expected trunk and pixel LoRA targets");

        let mut params = Params::new();
        for (idx, t) in targets.iter().enumerate() {
            let a_vals: Vec<f32> = (0..2 * t.in_f)
                .map(|j| (((idx * 17 + j * 11) % 19) as f32 - 9.0) * 0.01)
                .collect();
            let b_vals: Vec<f32> = (0..t.out_f * 2)
                .map(|j| (((idx * 23 + j * 7) % 17) as f32 - 8.0) * 0.01)
                .collect();
            params.insert(
                format!("{}.lora_A.weight", t.path),
                Var::from_tensor(&Tensor::from_vec(a_vals, (2, t.in_f), &Device::Cpu).unwrap())
                    .unwrap(),
            );
            params.insert(
                format!("{}.lora_B.weight", t.path),
                Var::from_tensor(&Tensor::from_vec(b_vals, (t.out_f, 2), &Device::Cpu).unwrap())
                    .unwrap(),
            );
        }

        let mut model = TrainModel {
            geometry: Default::default(),
            cfg: cfg.clone(),
            compute: DType::F32,
            device: Device::Cpu,
            trainable: Trainable::Adapter {
                kind,
                targets,
                base,
                packs: BTreeMap::new(),
                host_blocks: None,
            },
        };
        let p = cfg.patch_size;
        let h = p * 2;
        let w = p * 2;
        let batch = StepBatch {
            x0: Tensor::randn(0f32, 0.5f32, (1, cfg.in_channels, h, w), &Device::Cpu).unwrap(),
            noise: Tensor::randn(0f32, 0.5f32, (1, cfg.in_channels, h, w), &Device::Cpu).unwrap(),
            sigma: Tensor::from_vec(vec![0.5f32], (1, 1, 1, 1), &Device::Cpu).unwrap(),
            t: Tensor::from_vec(vec![500.0f32], (1,), &Device::Cpu).unwrap(),
            states: Tensor::randn(
                0f32,
                0.2f32,
                (1, cfg.text_len, cfg.text_lap_num_layers, cfg.text_dim),
                &Device::Cpu,
            )
            .unwrap(),
            masks: vec![vec![1i32; cfg.text_len]],
        };
        let obj = FlowObjective {
            num_train_timesteps: 1000,
            shift: 1.0,
            base_shift: 1.0,
            shift_law: "fixed".into(),
            shift_base_tokens: 256,
            sampler: gen_core_iris::train::TimestepSampler::Uniform,
            prediction: Prediction::Velocity,
            x_pred_sigma_min: 0.05,
        };
        let extras = TrainExtras {
            repa: None,
            ac: AcPolicy::Full,
        };

        let (loss_res, _, g_res) =
            loss_and_grads_ext(&model, &params, &batch, &obj, &extras, None, 1.0).unwrap();

        let offloaded = model.offload_blocks_for_training().unwrap();
        assert_eq!(offloaded, cfg.depth + cfg.pixel.depth);
        assert!(model.is_block_swapped());

        let (loss_stream, _, g_stream) =
            loss_and_grads_ext(&model, &params, &batch, &obj, &extras, None, 1.0).unwrap();

        assert!(
            (loss_res - loss_stream).abs() < 1e-5,
            "iris candle loss parity: resident={loss_res} streamed={loss_stream}"
        );
        for (k, gr) in &g_res {
            let gs = &g_stream[k];
            let diff = gr
                .sub(gs)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(
                diff < 1e-5,
                "iris candle grad mismatch on {k}: max_abs_diff={diff}"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED train::model::tests::streamed_1_block_adapter_matches_resident_checkpointed_grads"
        );
    }
}
