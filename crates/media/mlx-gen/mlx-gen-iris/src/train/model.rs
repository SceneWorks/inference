//! The trainable Iris backbone: which tensors are trained (every backbone tensor, or LoRA/LoKr
//! factors over frozen Linears), how a step's weights are assembled from them, the rectified-flow
//! loss and its gradient, random init, and the artifact writers.
//!
//! The forward is **the inference forward**: every step rebuilds an [`IrisDiT`] inside the autograd
//! trace exactly as the provider loads a checkpoint ([`IrisDiT::from_weights`] from the traced
//! tensors of a full run) or installs an exported adapter file (forward-time residuals over the
//! frozen base, [`IrisDiT::from_weights_adapted`]), so training and inference can never disagree
//! about the graph. Mixed precision is the provider's autocast policy ([`crate::nn`]): f32 master tensors,
//! matmuls/attention in the compute dtype (bf16 under `mixed_precision: bf16`), norms/residuals/loss
//! in f32; the casts are traced, so gradients reach the f32 masters.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::rc::Rc;

use gen_core_iris::train::{
    backbone_tensor_shapes, init_kind, mix_seed, FlowObjective, InitKind, Prediction,
};
use gen_core_iris::ModelConfig;
use mlx_gen::adapters::{reconstruct_lokr_delta, AdaptableLinear, Adapter};
use mlx_gen::exec_policy::{materialize, materialize_all};
use mlx_gen::train::lora::factorization;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_rs::error::Exception;
use mlx_rs::ops::{maximum, mean_axes};
use mlx_rs::transforms::keyed_value_and_grad;
use mlx_rs::{random, Array, Dtype};

use super::optim::Params;
use crate::dit::{ForwardHooks, IrisDiT, PixelCtx, TextBatch, TrunkCtx};
use crate::nn::AdaptedLinears;
use gen_core_iris::train::ac::AcPolicy;
use gen_core_iris::train::repa::{bilinear_matrix, RepaPlan, RepaVariant, PROJECTOR_PREFIX};
use mlx_rs::nn::silu;
use mlx_rs::ops::{matmul, sqrt, sum_axes};
use mlx_rs::transforms::checkpoint;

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
    pub out_f: i32,
    pub in_f: i32,
}

impl AdapterTarget {
    /// The factor keys this target trains, in a fixed order.
    pub fn factor_keys(&self, kind: AdapterKind) -> Vec<String> {
        let p = &self.path;
        match kind {
            AdapterKind::Lora { .. } => {
                vec![format!("{p}.lora_A.weight"), format!("{p}.lora_B.weight")]
            }
            AdapterKind::Lokr { rank, factor, .. } => {
                let (_, out_b) = factorization(self.out_f, factor);
                let (_, in_b) = factorization(self.in_f, factor);
                if (rank as f32) < (out_b.max(in_b) as f32) / 2.0 {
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

fn array_bytes(a: &Array) -> u64 {
    a.nbytes() as u64
}

/// What a run trains.
pub enum Trainable {
    /// Every backbone tensor (the trainable map holds them all, f32).
    Full,
    /// Factors over frozen Linears; `base` holds every backbone tensor at the provider's load
    /// dtypes (matrices in the compute dtype, vectors f32). When `block_source` is `Some`, all
    /// `blocks.*` and `pixel_blocks.*` tensors have been released from `base` and are streamed
    /// 1 block at a time (`SW-7433`).
    Adapter {
        kind: AdapterKind,
        targets: Vec<AdapterTarget>,
        base: HashMap<String, Array>,
        block_source: Option<mlx_gen::train::block_swap::LazyBlockWeights>,
    },
}

/// The trainable backbone.
pub struct TrainModel {
    pub cfg: ModelConfig,
    pub compute: Dtype,
    pub trainable: Trainable,
}

fn to_exc(e: impl std::fmt::Display) -> Exception {
    Exception::custom(e.to_string())
}

pub(crate) fn fnv(key: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in key.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Cast a backbone tensor the way [`crate::model::load_backbone`] does: matrices (except the text
/// position table) to the compute dtype, vectors kept.
pub fn provider_dtype(key: &str, a: &Array, compute: Dtype) -> Result<Array> {
    Ok(if a.ndim() >= 2 && key != "y_pos_embedding" {
        a.as_dtype(compute)?
    } else {
        a.clone()
    })
}

/// One target's adapter exactly as the provider's strict loader installs the exported file
/// (`mlx_gen::adapters::loader`): a LoRA as `Adapter::Lora { a: Aᵀ, b: Bᵀ · alpha/rank, scale: 1 }`
/// (factors at their f32 master dtype, the file's dtype); a LoKr as `Adapter::Lokr` over the
/// `[out, in]` delta reconstructed at `compute` and `scale = 1`. Under bf16 compute that is exactly
/// the provider (`apply_lokr` reconstructs in bf16, the residual runs in the bf16 activation dtype);
/// under f32 compute the delta stays f32 (the provider's bf16 reconstruction would round the
/// gradient path of an f32 run — a sub-RGB8-level difference in the render). Every op is traced, so
/// gradients reach the f32 factors.
pub fn provider_adapter(
    compute: Dtype,
    kind: AdapterKind,
    t: &AdapterTarget,
    p: &HashMap<Rc<str>, Array>,
) -> Result<Adapter> {
    let get = |k: &str| -> Result<&Array> {
        p.get(k)
            .ok_or_else(|| Error::Msg(format!("iris adapter: factor {k} missing")))
    };
    match kind {
        AdapterKind::Lora { rank, alpha } => {
            let a = get(&format!("{}.lora_A.weight", t.path))?.t();
            let b = get(&format!("{}.lora_B.weight", t.path))?
                .t()
                .multiply(Array::from_slice(&[alpha / rank as f32], &[1]))?;
            Ok(Adapter::Lora { a, b, scale: 1.0 })
        }
        AdapterKind::Lokr { rank, alpha, .. } => {
            let f = |name: &str| p.get(format!("{}.{name}", t.path).as_str());
            let delta = reconstruct_lokr_delta(
                alpha,
                rank as f32,
                &[t.out_f, t.in_f],
                f("lokr_w1"),
                None,
                None,
                f("lokr_w2"),
                f("lokr_w2_a"),
                f("lokr_w2_b"),
                compute,
            )?;
            Ok(Adapter::Lokr { delta, scale: 1.0 })
        }
    }
}

impl TrainModel {
    /// The backbone of one step at the compute dtype.
    ///
    /// A full run builds it from the (traced) trainable tensors. An adapter run builds the frozen
    /// base exactly as the provider does and installs each target's adapter as a **forward-time
    /// residual** — `y = base(x) + adapter(x)`, narrowed to the projection's output dtype — through
    /// the provider's own [`AdaptedLinears`] path, never merged into the (bf16) base weight, so a
    /// delta below the base's bf16 ulp still reaches the forward, the gradient and the previews,
    /// and a preview renders what the exported file renders in the provider.
    pub fn dit(&self, trainable: &HashMap<Rc<str>, Array>) -> Result<IrisDiT> {
        match &self.trainable {
            Trainable::Full => {
                // The REPA projector (sc-25689) trains beside the backbone; it is not a backbone
                // tensor.
                let map: HashMap<String, Array> = trainable
                    .iter()
                    .filter(|(k, _)| !k.starts_with(PROJECTOR_PREFIX))
                    .map(|(k, v)| (k.to_string(), v.clone()))
                    .collect();
                IrisDiT::from_weights(&Weights::from_map(map), &self.cfg, self.compute)
            }
            Trainable::Adapter {
                kind,
                targets,
                base,
                block_source,
            } => {
                let mut full_base = base.clone();
                if let Some(src) = block_source {
                    let view = src.open_view()?;
                    for k in view.keys() {
                        if !full_base.contains_key(k) {
                            if let Some(a) = view.get(k) {
                                full_base.insert(k.to_owned(), provider_dtype(k, a, self.compute)?);
                            }
                        }
                    }
                }
                let mut linears = BTreeMap::new();
                let mut adapted = BTreeSet::new();
                for t in targets {
                    let w = full_base
                        .get(&format!("{}.weight", t.path))
                        .ok_or_else(|| {
                            Error::Msg(format!("iris adapter: base has no {}.weight", t.path))
                        })?;
                    let bias = full_base
                        .get(&format!("{}.bias", t.path))
                        .map(|b| b.as_dtype(self.compute))
                        .transpose()?;
                    let mut lin = AdaptableLinear::dense(w.as_dtype(self.compute)?, bias);
                    lin.set_adapters(vec![provider_adapter(self.compute, *kind, t, trainable)?]);
                    linears.insert(t.path.clone(), lin);
                    adapted.insert(t.path.clone());
                }
                let adapted = AdaptedLinears::new(linears, adapted);
                IrisDiT::from_weights_adapted(
                    &Weights::from_map(full_base),
                    &self.cfg,
                    self.compute,
                    Some(&adapted),
                )
            }
        }
    }

    /// Frozen trunk bytes and per-block frozen base bytes across all trunk + pixel blocks
    /// (`SW-7433`). Returns `None` for full fine-tune runs.
    pub fn block_residency_weights(&self) -> Option<(u64, Vec<u64>)> {
        let Trainable::Adapter { base, .. } = &self.trainable else {
            return None;
        };
        let total = self.cfg.depth + self.cfg.pixel.depth;
        let mut trunk = 0u64;
        let mut per_block = vec![0u64; total];
        for (k, v) in base {
            let bytes = array_bytes(v);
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
        cfg: &mlx_gen::gen_core::TrainingConfig,
        checkpointed: bool,
        budget_bytes: Option<u64>,
    ) -> Result<gen_core_train::block_residency::TrainerBlockResidencyPlan> {
        let (trunk, per_block) = self.block_residency_weights().unwrap_or((0, Vec::new()));
        let mut effective_cfg = cfg.clone();
        effective_cfg.gradient_checkpointing = checkpointed;
        effective_cfg.full_finetune = matches!(self.trainable, Trainable::Full);
        mlx_gen::train::block_swap::plan_block_residency(
            &effective_cfg,
            trunk,
            per_block,
            0,
            budget_bytes,
        )
    }

    /// Release all `blocks.*` and `pixel_blocks.*` tensors from `base` and arm lazy 1-block-window
    /// streaming backed by `source` (`SW-7433`).
    pub fn enable_streamed_1_block(
        &mut self,
        source: mlx_gen::train::block_swap::LazyBlockWeights,
    ) -> usize {
        let Trainable::Adapter {
            base, block_source, ..
        } = &mut self.trainable
        else {
            return 0;
        };
        let before = base.len();
        base.retain(|k, _| iris_block_slot(k, self.cfg.depth, self.cfg.pixel.depth).is_none());
        let removed = before.saturating_sub(base.len());
        *block_source = Some(source);
        mlx_rs::memory::clear_cache();
        removed
    }

    /// Whether 1-block-window streaming is armed on this adapter model (`SW-7433`).
    pub fn is_block_swapped(&self) -> bool {
        matches!(
            &self.trainable,
            Trainable::Adapter {
                block_source: Some(_),
                ..
            }
        )
    }

    fn dit_deferred_trunk_upstream(&self, trainable: &HashMap<Rc<str>, Array>) -> Result<IrisDiT> {
        let Trainable::Adapter {
            kind,
            targets,
            base,
            ..
        } = &self.trainable
        else {
            return self.dit(trainable);
        };
        let mut linears = BTreeMap::new();
        let mut adapted = BTreeSet::new();
        for t in targets {
            if is_iris_upstream_target(&t.path) {
                let w = base.get(&format!("{}.weight", t.path)).ok_or_else(|| {
                    Error::Msg(format!("iris adapter: base has no {}.weight", t.path))
                })?;
                let bias = base
                    .get(&format!("{}.bias", t.path))
                    .map(|b| b.as_dtype(self.compute))
                    .transpose()?;
                let mut lin = AdaptableLinear::dense(w.as_dtype(self.compute)?, bias);
                lin.set_adapters(vec![provider_adapter(self.compute, *kind, t, trainable)?]);
                linears.insert(t.path.clone(), lin);
                adapted.insert(t.path.clone());
            }
        }
        let adapted = (!linears.is_empty()).then(|| AdaptedLinears::new(linears, adapted));
        IrisDiT::from_weights_deferred_trunk(
            &Weights::from_map(base.clone()),
            &self.cfg,
            self.compute,
            adapted.as_ref(),
        )
    }

    fn single_linear_adapted(
        &self,
        target_path: &str,
        trainable: &HashMap<Rc<str>, Array>,
    ) -> Result<Option<crate::nn::Linear>> {
        let Trainable::Adapter {
            kind,
            targets,
            base,
            ..
        } = &self.trainable
        else {
            return Ok(None);
        };
        let Some(t) = targets.iter().find(|t| t.path == target_path) else {
            return Ok(None);
        };
        let w = base
            .get(&format!("{}.weight", t.path))
            .ok_or_else(|| Error::Msg(format!("iris adapter: base has no {}.weight", t.path)))?;
        let bias = base
            .get(&format!("{}.bias", t.path))
            .map(|b| b.as_dtype(self.compute))
            .transpose()?;
        let mut lin = AdaptableLinear::dense(w.as_dtype(self.compute)?, bias);
        lin.set_adapters(vec![provider_adapter(self.compute, *kind, t, trainable)?]);
        Ok(Some(crate::nn::Linear::from_adapted(lin, self.compute)))
    }

    fn load_streamed_block_weights(
        &self,
        source: &mlx_gen::train::block_swap::LazyBlockWeights,
        prefix: &str,
    ) -> Result<HashMap<String, Array>> {
        let mut view = source.open_view()?;
        let keys: Vec<String> = view
            .keys()
            .filter(|k| k.starts_with(prefix))
            .map(str::to_owned)
            .collect();
        let mut out = HashMap::with_capacity(keys.len());
        for k in keys {
            if let Some(a) = view.get(&k) {
                out.insert(k.clone(), provider_dtype(&k, a, self.compute)?);
            }
        }
        view.materialize_accessed()?;
        view.remove_accessed();
        Ok(out)
    }

    fn block_adapted(
        &self,
        block_weights: &HashMap<String, Array>,
        prefix: &str,
        trainable: &HashMap<Rc<str>, Array>,
    ) -> Result<Option<AdaptedLinears>> {
        let Trainable::Adapter { kind, targets, .. } = &self.trainable else {
            return Ok(None);
        };
        let mut linears = BTreeMap::new();
        let mut adapted = BTreeSet::new();
        for t in targets {
            if !t.path.starts_with(prefix) {
                continue;
            }
            let w = block_weights
                .get(&format!("{}.weight", t.path))
                .ok_or_else(|| Error::Msg(format!("iris block swap: missing {}.weight", t.path)))?;
            let bias = block_weights
                .get(&format!("{}.bias", t.path))
                .map(|b| b.as_dtype(self.compute))
                .transpose()?;
            let mut lin = AdaptableLinear::dense(w.as_dtype(self.compute)?, bias);
            lin.set_adapters(vec![provider_adapter(self.compute, *kind, t, trainable)?]);
            linears.insert(t.path.clone(), lin);
            adapted.insert(t.path.clone());
        }
        Ok((!linears.is_empty()).then(|| AdaptedLinears::new(linears, adapted)))
    }
}

/// One micro-batch, assembled host-side from the data walk and the positional draws.
pub struct StepBatch {
    /// `[B, C, H, W]` f32 in `[−1, 1]`.
    pub x0: Array,
    /// `[B, C, H, W]` f32.
    pub noise: Array,
    /// `[B, 1, 1, 1]` f32 — `sigmas[idx]`.
    pub sigma: Array,
    /// `[B]` f32 — the integer-truncated model time.
    pub t: Array,
    /// `[B, T, L, Dt]` f32 text states (dropped rows already replaced by the null).
    pub states: Array,
    pub masks: Vec<Vec<i32>>,
}

/// `RectifiedFlow.training_loss` on an already-built backbone: `x_t = (1 − σ)x0 + σε`, the
/// network at the integer model time, target `ε − x0`, per-sample MSE over `(C, H, W)` then the
/// batch mean (f32).
pub fn flow_loss(dit: &IrisDiT, b: &StepBatch, obj: &FlowObjective) -> Result<Array> {
    let one = Array::from_f32(1.0);
    let x_t = one
        .subtract(&b.sigma)?
        .multiply(&b.x0)?
        .add(&b.sigma.multiply(&b.noise)?)?;
    let out = dit.forward(
        &x_t,
        &b.t,
        &TextBatch {
            states: &b.states,
            mask: &b.masks,
        },
    )?;
    let target = b.noise.subtract(&b.x0)?;
    let pred = match obj.prediction {
        Prediction::Velocity => out,
        Prediction::Clean => {
            let floor = Array::from_f32(obj.x_pred_sigma_min as f32);
            x_t.subtract(&out)?.divide(&maximum(&b.sigma, &floor)?)?
        }
    };
    let err = pred.subtract(&target)?.square()?;
    let per_sample = mean_axes(&err, &[1, 2, 3], false)?;
    Ok(per_sample.mean(None)?)
}

/// The loss of one micro-batch and its gradient over every trainable tensor. The gradient is of
/// `loss · grad_scale` (accelerate divides the loss by the accumulation length before backward);
/// the returned loss is unscaled.
pub fn loss_and_grads(
    model: &TrainModel,
    trainable: &Params,
    batch: &StepBatch,
    obj: &FlowObjective,
    grad_scale: f32,
) -> Result<(f32, Params)> {
    let loss_fn = |p: HashMap<Rc<str>, Array>, _: i32| -> mlx_rs::error::Result<Vec<Array>> {
        // Never poll cancellation in here: the trace is one atomic unit.
        let dit = model.dit(&p).map_err(to_exc)?;
        let loss = flow_loss(&dit, batch, obj).map_err(to_exc)?;
        let scaled = loss.multiply(Array::from_f32(grad_scale))?;
        Ok(vec![scaled, loss])
    };
    let mut vg = keyed_value_and_grad(loss_fn);
    let (vals, grads) =
        vg(trainable.clone(), 0).map_err(|e| Error::Msg(format!("iris train step: {e}")))?;
    let loss = vals[1].clone();
    let mut refs: Vec<&Array> = vec![&loss];
    refs.extend(grads.values());
    for chunk in refs.chunks(256) {
        materialize_all(chunk.iter().copied())?;
    }
    Ok((super::scalar_f32(&loss)?, grads))
}

/// Upstream `initialize_weights` for every backbone tensor (f32), drawn from MLX's RNG keyed on
/// `mix_seed(seed, fnv(key))` (the torch stream is not reproduced; the distribution law is).
pub fn random_init(cfg: &ModelConfig, seed: u64, adaln_zero_init: bool) -> Result<Params> {
    let shapes = backbone_tensor_shapes(cfg);
    let mut out = Params::with_capacity(shapes.len());
    for (key, shape) in &shapes {
        let fan_in = key
            .strip_suffix(".bias")
            .and_then(|m| shapes.iter().find(|(w, _)| *w == format!("{m}.weight")))
            .map(|(_, s)| s[1]);
        let dims: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
        let rng = random::key(mix_seed(&[seed, fnv(key)]))?;
        let a = match init_kind(key, shape, fan_in, adaln_zero_init) {
            InitKind::Zeros => Array::zeros::<f32>(&dims)?,
            InitKind::Ones => Array::ones::<f32>(&dims)?,
            InitKind::Normal { std } => {
                random::normal::<f32>(&dims[..], None, Some(std as f32), Some(&rng))?
            }
            InitKind::Uniform { bound } => {
                random::uniform::<_, f32>(-(bound as f32), bound as f32, &dims[..], Some(&rng))?
            }
        };
        materialize(&a)?;
        out.insert(Rc::from(key.as_str()), a);
    }
    Ok(out)
}

/// Fresh adapter factors (PEFT init): LoRA `A ~ kaiming_uniform(a=√5) = U(±1/√in)`, `B = 0`; LoKr
/// `w1 = 0`, `w2` (or `w2_a`/`w2_b`) kaiming-uniform on its own fan-in. Every delta starts at 0.
pub fn init_adapter(kind: AdapterKind, targets: &[AdapterTarget], seed: u64) -> Result<Params> {
    let mut out = Params::new();
    let kaiming = |shape: [i32; 2], key: &str| -> Result<Array> {
        let bound = 1.0f32 / (shape[1] as f32).sqrt();
        let k = random::key(mix_seed(&[seed, fnv(key)]))?;
        Ok(random::uniform::<_, f32>(
            -bound,
            bound,
            &shape[..],
            Some(&k),
        )?)
    };
    for t in targets {
        let p = &t.path;
        match kind {
            AdapterKind::Lora { rank, .. } => {
                let r = rank as i32;
                let a_key = format!("{p}.lora_A.weight");
                out.insert(Rc::from(a_key.as_str()), kaiming([r, t.in_f], &a_key)?);
                out.insert(
                    Rc::from(format!("{p}.lora_B.weight").as_str()),
                    Array::zeros::<f32>(&[t.out_f, r])?,
                );
            }
            AdapterKind::Lokr { rank, factor, .. } => {
                let (out_a, out_b) = factorization(t.out_f, factor);
                let (in_a, in_b) = factorization(t.in_f, factor);
                out.insert(
                    Rc::from(format!("{p}.lokr_w1").as_str()),
                    Array::zeros::<f32>(&[out_a, in_a])?,
                );
                let r = rank as i32;
                if (rank as f32) < (out_b.max(in_b) as f32) / 2.0 {
                    let ka = format!("{p}.lokr_w2_a");
                    let kb = format!("{p}.lokr_w2_b");
                    out.insert(Rc::from(ka.as_str()), kaiming([out_b, r], &ka)?);
                    out.insert(Rc::from(kb.as_str()), kaiming([r, in_b], &kb)?);
                } else {
                    let k2 = format!("{p}.lokr_w2");
                    out.insert(Rc::from(k2.as_str()), kaiming([out_b, in_b], &k2)?);
                }
            }
        }
    }
    let refs: Vec<&Array> = out.values().collect();
    materialize_all(refs)?;
    Ok(out)
}

/// Write `tensors` to `path` atomically (a sibling temp `.safetensors`, then rename).
pub fn save_safetensors_atomic(
    path: &Path,
    tensors: &[(String, Array)],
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
    Array::save_safetensors(
        tensors.iter().map(|(k, v)| (k.as_str(), v)),
        Some(&meta),
        &tmp,
    )?;
    std::fs::rename(&tmp, path)
        .map_err(|e| Error::Msg(format!("iris: publish {}: {e}", path.display())))?;
    Ok(())
}

/// The adapter artifact's tensors: the factors plus a `‹path›.alpha` scalar per target.
pub fn adapter_tensors(
    kind: AdapterKind,
    targets: &[AdapterTarget],
    factors: &Params,
) -> Result<Vec<(String, Array)>> {
    let mut out = Vec::new();
    for t in targets {
        for k in t.factor_keys(kind) {
            let a = factors
                .get(k.as_str())
                .ok_or_else(|| Error::Msg(format!("iris adapter: factor {k} missing")))?;
            out.push((k, a.as_dtype(Dtype::Float32)?));
        }
        out.push((
            format!("{}.alpha", t.path),
            Array::from_slice(&[kind.alpha()], &[1]),
        ));
    }
    Ok(out)
}

// =============================================================================================
// sc-25689: activation checkpointing, REPA, per-sample (holdout) loss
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
    pub teacher: Array,
    pub student_grid: (usize, usize),
    pub teacher_grid: (usize, usize),
}

/// The trainable keys under `prefix`, sorted (one region's inputs).
fn region_keys(p: &HashMap<Rc<str>, Array>, prefix: &str) -> Vec<Rc<str>> {
    let mut keys: Vec<Rc<str>> = p
        .keys()
        .filter(|k| k.starts_with(prefix))
        .cloned()
        .collect();
    keys.sort();
    keys
}

impl TrainModel {
    /// The weights + adapter install of the block under `prefix`, built from `arrays` (the
    /// region's trainable inputs under `keys`) exactly as [`TrainModel::dit`] builds the whole
    /// backbone.
    fn region_source(
        &self,
        prefix: &str,
        keys: &[Rc<str>],
        arrays: &[Array],
    ) -> Result<(Weights, Option<AdaptedLinears>)> {
        match &self.trainable {
            Trainable::Full => {
                let map: HashMap<String, Array> = keys
                    .iter()
                    .zip(arrays)
                    .map(|(k, a)| (k.to_string(), a.clone()))
                    .collect();
                Ok((Weights::from_map(map), None))
            }
            Trainable::Adapter {
                kind,
                targets,
                base,
                ..
            } => {
                let factors: HashMap<Rc<str>, Array> = keys
                    .iter()
                    .zip(arrays)
                    .map(|(k, a)| (k.clone(), a.clone()))
                    .collect();
                let base_map: HashMap<String, Array> = base
                    .iter()
                    .filter(|(k, _)| k.starts_with(prefix))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                let mut linears = BTreeMap::new();
                let mut adapted = BTreeSet::new();
                for t in targets.iter().filter(|t| t.path.starts_with(prefix)) {
                    let w = base.get(&format!("{}.weight", t.path)).ok_or_else(|| {
                        Error::Msg(format!("iris adapter: base has no {}.weight", t.path))
                    })?;
                    let bias = base
                        .get(&format!("{}.bias", t.path))
                        .map(|b| b.as_dtype(self.compute))
                        .transpose()?;
                    let mut lin = AdaptableLinear::dense(w.as_dtype(self.compute)?, bias);
                    lin.set_adapters(vec![provider_adapter(self.compute, *kind, t, &factors)?]);
                    linears.insert(t.path.clone(), lin);
                    adapted.insert(t.path.clone());
                }
                Ok((
                    Weights::from_map(base_map),
                    Some(AdaptedLinears::new(linears, adapted)),
                ))
            }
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

/// The training forward's hooks: activation-checkpointing regions (MLX's own checkpoint
/// transform — the region's trainable tensors and activations are its inputs, so the recompute
/// rebuilds the block from them) and the REPA capture of block `capture` (1-based).
struct TrainHooks<'a> {
    model: &'a TrainModel,
    p: &'a HashMap<Rc<str>, Array>,
    ac: AcPolicy,
    capture: Option<usize>,
    captured: Option<Array>,
}

/// The activation-checkpointing hooks of a **task** trainer's forward (sc-25690): the generation
/// trainer's regions — one per trunk block and per PiT block that `ac` selects, each MLX's own
/// checkpoint transform over the block's trainable tensors and input activations — around a
/// backbone the task builds itself (depth's widened one, restoration's generator). `model` names
/// what a region rebuilds its block from and `p` holds the traced tensors of the step; whatever the
/// task computes downstream of the backbone (the depth reducer and Eq. 5, restoration's L2 / LPIPS
/// / critic terms) stays outside every region.
pub(crate) fn region_hooks<'a>(
    model: &'a TrainModel,
    p: &'a HashMap<Rc<str>, Array>,
    ac: AcPolicy,
) -> impl ForwardHooks + 'a {
    TrainHooks {
        model,
        p,
        ac,
        capture: None,
        captured: None,
    }
}

impl<'a> ForwardHooks for TrainHooks<'a> {
    fn trunk_block(
        &mut self,
        dit: &IrisDiT,
        i: usize,
        ctx: &TrunkCtx,
        s: &Array,
        y: &Array,
        core_img: &Array,
        core_txt: Option<&Array>,
    ) -> Result<(Array, Array)> {
        let (so, yo) = if self.ac.should_checkpoint(i) {
            note_checkpointed_region();
            let prefix = format!("blocks.{i}.");
            let keys = region_keys(self.p, &prefix);
            let has_txt = core_txt.is_some();
            let mut inputs = vec![
                s.clone(),
                y.clone(),
                core_img.clone(),
                core_txt.cloned().unwrap_or_else(|| core_img.clone()),
            ];
            inputs.extend(keys.iter().map(|k| self.p[k].clone()));
            // The recompute runs during the backward, after this forward returned: it owns its
            // context and borrows only the model (alive for the whole value-and-grad call).
            let model: &'a TrainModel = self.model;
            let ctx = ctx.clone();
            let mut region = checkpoint(move |xs: &[Array]| -> mlx_rs::error::Result<Vec<Array>> {
                let (w, adapted) = model
                    .region_source(&prefix, &keys, &xs[4..])
                    .map_err(to_exc)?;
                let blk =
                    IrisDiT::load_trunk_block(&w, &model.cfg, model.compute, i, adapted.as_ref())
                        .map_err(to_exc)?;
                let (so, yo) = blk
                    .run(&ctx, &xs[0], &xs[1], &xs[2], has_txt.then(|| &xs[3]))
                    .map_err(to_exc)?;
                Ok(vec![so, yo])
            });
            let mut out = region(&inputs)?;
            let yo = out.pop().expect("two outputs");
            (out.pop().expect("two outputs"), yo)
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
        pixels: &Array,
        s_cond: &Array,
    ) -> Result<Array> {
        if !self.ac.should_checkpoint(i) {
            return dit.run_pixel_block(i, ctx, pixels, s_cond);
        }
        note_checkpointed_region();
        let prefix = format!("pixel_blocks.{i}.");
        let keys = region_keys(self.p, &prefix);
        let mut inputs = vec![pixels.clone(), s_cond.clone()];
        inputs.extend(keys.iter().map(|k| self.p[k].clone()));
        let model: &'a TrainModel = self.model;
        let ctx = ctx.clone();
        let mut region = checkpoint(move |xs: &[Array]| -> mlx_rs::error::Result<Vec<Array>> {
            let (w, adapted) = model
                .region_source(&prefix, &keys, &xs[2..])
                .map_err(to_exc)?;
            let blk = IrisDiT::load_pixel_block(&w, &model.cfg, model.compute, i, adapted.as_ref())
                .map_err(to_exc)?;
            Ok(vec![blk.run(&ctx, &xs[0], &xs[1]).map_err(to_exc)?])
        });
        Ok(region(&inputs)?.pop().expect("one output"))
    }
}

/// `F.normalize(x, dim=-1)`: `x / max(‖x‖₂, 1e−12)`.
fn l2_normalize(x: &Array) -> Result<Array> {
    let n = sqrt(&sum_axes(&x.square()?, &[-1], true)?)?;
    Ok(x.divide(&maximum(&n, Array::from_f32(1e-12))?)?)
}

/// `_resize_token_grid`: bilinearly resample `[B, h·w, C]` tokens onto `dst`.
pub fn resize_token_grid(
    tokens: &Array,
    src: (usize, usize),
    dst: (usize, usize),
) -> Result<Array> {
    let sh = tokens.shape();
    let (b, c) = (sh[0], sh[2]);
    let mh = Array::from_slice(
        &bilinear_matrix(src.0, dst.0),
        &[dst.0 as i32, src.0 as i32],
    );
    let mw = Array::from_slice(
        &bilinear_matrix(src.1, dst.1),
        &[dst.1 as i32, src.1 as i32],
    );
    let x = tokens
        .transpose_axes(&[0, 2, 1])?
        .reshape(&[b, c, src.0 as i32, src.1 as i32])?;
    let x = matmul(&matmul(&mh, &x)?, mw.t())?;
    Ok(x.reshape(&[b, c, (dst.0 * dst.1) as i32])?
        .transpose_axes(&[0, 2, 1])?)
}

/// The projector (`REPALoss._project`) in fp32: the 3-layer SiLU MLP, or iREPA's 3×3 conv on the
/// student grid.
fn project(
    plan: &RepaPlan,
    p: &HashMap<Rc<str>, Array>,
    x: &Array,
    grid: (usize, usize),
) -> Result<Array> {
    let get = |leaf: &str| -> Result<&Array> {
        let k = format!("{PROJECTOR_PREFIX}{leaf}");
        p.get(k.as_str())
            .ok_or_else(|| Error::Msg(format!("iris repa: projector tensor {k} missing")))
    };
    let lin = |x: &Array, i: usize| -> Result<Array> {
        Ok(matmul(x, get(&format!("{i}.weight"))?.t())?.add(get(&format!("{i}.bias"))?)?)
    };
    match plan.variant {
        RepaVariant::Repa => {
            let h = silu(lin(x, 0)?)?;
            let h = silu(lin(&h, 2)?)?;
            lin(&h, 4)
        }
        RepaVariant::Irepa => {
            let sh = x.shape();
            let (b, d) = (sh[0], sh[2]);
            let (gh, gw) = (grid.0 as i32, grid.1 as i32);
            // NHWC input, OHWI weight.
            let xs = x.reshape(&[b, gh, gw, d])?;
            let w = get("weight")?.transpose_axes(&[0, 2, 3, 1])?;
            let y = mlx_rs::ops::conv2d(&xs, &w, (1, 1), (1, 1), (1, 1), 1)?.add(get("bias")?)?;
            Ok(y.reshape(&[b, gh * gw, -1])?)
        }
    }
}

/// `REPALoss.forward` given the teacher's tokens: `−mean(cos(student, teacher))`.
pub fn repa_loss(
    plan: &RepaPlan,
    p: &HashMap<Rc<str>, Array>,
    student_tokens: &Array,
    t: &RepaTargets,
) -> Result<Array> {
    let x = student_tokens.as_dtype(Dtype::Float32)?;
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
    let cos = sum_axes(&student.multiply(&teacher)?, &[-1], false)?;
    Ok(cos.mean(None)?.negative()?)
}

/// The per-sample rectified-flow loss `[B]` (`reduction="none"`, the holdout grid's form).
pub fn flow_loss_per_sample(dit: &IrisDiT, b: &StepBatch, obj: &FlowObjective) -> Result<Array> {
    per_sample_loss(dit, b, obj, &mut crate::dit::NoHooks)
}

fn per_sample_loss(
    dit: &IrisDiT,
    b: &StepBatch,
    obj: &FlowObjective,
    hooks: &mut dyn ForwardHooks,
) -> Result<Array> {
    let one = Array::from_f32(1.0);
    let x_t = one
        .subtract(&b.sigma)?
        .multiply(&b.x0)?
        .add(&b.sigma.multiply(&b.noise)?)?;
    let out = dit.forward_hooked(
        &x_t,
        &b.t,
        &TextBatch {
            states: &b.states,
            mask: &b.masks,
        },
        hooks,
    )?;
    let target = b.noise.subtract(&b.x0)?;
    let pred = match obj.prediction {
        Prediction::Velocity => out,
        Prediction::Clean => {
            let floor = Array::from_f32(obj.x_pred_sigma_min as f32);
            x_t.subtract(&out)?.divide(&maximum(&b.sigma, &floor)?)?
        }
    };
    let err = pred.subtract(&target)?.square()?;
    Ok(mean_axes(&err, &[1, 2, 3], false)?)
}

/// The training forward of one micro-batch: the flow loss (batch mean) and, under REPA, the
/// alignment loss — with the activation-checkpointing regions of `extras.ac`.
pub fn forward_losses(
    model: &TrainModel,
    p: &HashMap<Rc<str>, Array>,
    batch: &StepBatch,
    obj: &FlowObjective,
    extras: &TrainExtras,
    repa: Option<&RepaTargets>,
) -> Result<(Array, Option<Array>)> {
    let dit = model.dit(p)?;
    let mut hooks = TrainHooks {
        model,
        p,
        ac: extras.ac,
        capture: extras.repa.as_ref().map(|r| r.layer),
        captured: None,
    };
    let flow = per_sample_loss(&dit, batch, obj, &mut hooks)?.mean(None)?;
    let repa_l = match (&extras.repa, repa) {
        (Some(plan), Some(t)) => {
            let feats = hooks.captured.take().ok_or_else(|| {
                Error::Msg(format!("iris repa: block {} was never reached", plan.layer))
            })?;
            Some(repa_loss(plan, p, &feats, t)?)
        }
        (Some(_), None) => {
            return Err(Error::Msg(
                "iris repa: the micro-batch carries no teacher targets".into(),
            ))
        }
        _ => None,
    };
    Ok((flow, repa_l))
}

/// The losses of one micro-batch and the gradient of `(flow + weight · repa) · grad_scale` over
/// every trainable tensor (backbone or adapter factors, plus the REPA projector). Returns the
/// unscaled flow and REPA losses.
pub fn loss_and_grads_ext(
    model: &TrainModel,
    trainable: &Params,
    batch: &StepBatch,
    obj: &FlowObjective,
    extras: &TrainExtras,
    repa: Option<&RepaTargets>,
    grad_scale: f32,
) -> Result<(f32, Option<f32>, Params)> {
    if let Trainable::Adapter {
        block_source: Some(src),
        ..
    } = &model.trainable
    {
        if extras.ac.active() {
            let (flow, rl, grads, _diag) = loss_and_grads_streamed(
                model, src, trainable, batch, obj, extras, repa, grad_scale,
            )?;
            return Ok((flow, rl, grads));
        }
    }
    let loss_fn = |p: HashMap<Rc<str>, Array>, _: i32| -> mlx_rs::error::Result<Vec<Array>> {
        let (flow, rl) = forward_losses(model, &p, batch, obj, extras, repa).map_err(to_exc)?;
        let total = match (&rl, &extras.repa) {
            (Some(r), Some(plan)) => flow.add(&r.multiply(Array::from_f32(plan.weight as f32))?)?,
            _ => flow.clone(),
        };
        let scaled = total.multiply(Array::from_f32(grad_scale))?;
        let mut out = vec![scaled, flow];
        if let Some(r) = rl {
            out.push(r);
        }
        Ok(out)
    };
    let mut vg = keyed_value_and_grad(loss_fn);
    let (vals, grads) =
        vg(trainable.clone(), 0).map_err(|e| Error::Msg(format!("iris train step: {e}")))?;
    let flow = vals[1].clone();
    let rl = vals.get(2).cloned();
    let mut refs: Vec<&Array> = vec![&flow];
    refs.extend(rl.iter());
    refs.extend(grads.values());
    for chunk in refs.chunks(256) {
        materialize_all(chunk.iter().copied())?;
    }
    let rl = rl.as_ref().map(super::scalar_f32).transpose()?;
    Ok((super::scalar_f32(&flow)?, rl, grads))
}

fn is_iris_upstream_target(path: &str) -> bool {
    path.starts_with("s_embedder.")
        || path.starts_with("t_embedder.")
        || path.starts_with("modulation_cores.")
        || path.starts_with("y_embedder.")
}

fn is_iris_pixel_embed_target(path: &str) -> bool {
    path.starts_with("pixel_embedder.")
}

fn is_iris_tail_target(path: &str) -> bool {
    path.starts_with("final_layer.") || path.starts_with(PROJECTOR_PREFIX)
}

/// 1-block-window streamed checkpointed forward + reverse-order VJP backward for Iris adapter
/// training (`SW-7433`): keeps at most 1 frozen trunk or pixel block materialized on device at
/// a time while all trainable adapter factors stay resident.
#[allow(clippy::too_many_arguments)]
pub fn loss_and_grads_streamed(
    model: &TrainModel,
    source: &mlx_gen::train::block_swap::LazyBlockWeights,
    trainable: &Params,
    batch: &StepBatch,
    obj: &FlowObjective,
    extras: &TrainExtras,
    repa: Option<&RepaTargets>,
    grad_scale: f32,
) -> Result<(
    f32,
    Option<f32>,
    Params,
    mlx_gen::train::block_swap::BlockSwapDiagnostics,
)> {
    let cfg = &model.cfg;
    let trunk_depth = cfg.depth;
    let pixel_depth = cfg.pixel.depth;
    let total_blocks = trunk_depth + pixel_depth;
    if trunk_depth == 0 {
        return Err(Error::Msg(
            "iris streamed block swap requires at least 1 trunk block".into(),
        ));
    }

    let one_minus = Array::from_f32(1.0).subtract(&batch.sigma)?;
    let x_t = one_minus
        .multiply(&batch.x0)?
        .add(&batch.sigma.multiply(&batch.noise)?)?;
    let target = batch.noise.subtract(&batch.x0)?;
    let sh = x_t.shape();
    let (b_dim, h_dim, w_dim) = (sh[0], sh[2], sh[3]);
    let p = cfg.patch_size as i32;
    let (hp, wp) = (h_dim / p, w_dim / p);

    let dit = model.dit_deferred_trunk_upstream(trainable)?;
    let emb = dit.embed_body(&x_t, &batch.t)?;
    let y0 = dit.text_positions(&dit.text_adapter(&TextBatch {
        states: &batch.states,
        mask: &batch.masks,
    })?)?;
    let n_txt = y0.shape()[1];
    let has_core_txt = emb.core_txt.is_some();
    let trunk_base_arity = if has_core_txt { 5 } else { 4 };
    let mut initial_state = vec![
        emb.s.clone(),
        y0.clone(),
        emb.t_emb.clone(),
        emb.core_img.clone(),
    ];
    if let Some(ref ct) = emb.core_txt {
        initial_state.push(ct.clone());
    }
    materialize_all(initial_state.iter())?;

    let tctx = dit.trunk_ctx(hp, wp, n_txt, mlx_gen::AttentionPlan::UNBOUNDED);
    let pctx = dit.pixel_ctx(b_dim, hp, wp, mlx_gen::AttentionPlan::UNBOUNDED);

    let mut prefixes: Vec<String> = Vec::with_capacity(total_blocks);
    for i in 0..trunk_depth {
        prefixes.push(format!("blocks.{i}."));
    }
    for j in 0..pixel_depth {
        prefixes.push(format!("pixel_blocks.{j}."));
    }
    let (mut block_slices, residual_slice) =
        mlx_gen::train::block_swap::partition_params_by_prefix(trainable, &prefixes);

    let mut tail_slice = mlx_gen::train::block_swap::BlockParamSlice::default();
    let mut upstream_slice = mlx_gen::train::block_swap::BlockParamSlice::default();
    for key in residual_slice.keys {
        if is_iris_tail_target(key.as_ref()) {
            tail_slice.keys.push(key);
        } else if is_iris_pixel_embed_target(key.as_ref()) {
            block_slices[trunk_depth - 1].keys.push(key);
        } else if is_iris_upstream_target(key.as_ref()) {
            upstream_slice.keys.push(key);
        } else {
            return Err(Error::Msg(format!(
                "iris streamed block swap: unsupported non-block trainable key '{key}'"
            )));
        }
    }

    let capture_layer = extras.repa.as_ref().map(|r| r.layer);

    let out = mlx_gen::train::block_swap::streamed_checkpointed_vjp_with_aux(
        total_blocks,
        initial_state,
        trainable,
        &block_slices,
        &tail_slice,
        true,
        2,
        |layer| model.load_streamed_block_weights(source, &prefixes[layer]),
        |layer, block_weights, state, bparams| {
            let prefix = &prefixes[layer];
            let adapted = model
                .block_adapted(block_weights, prefix, bparams)
                .map_err(to_exc)?;
            let w = Weights::from_map(block_weights.clone());
            if layer < trunk_depth {
                let blk =
                    IrisDiT::load_trunk_block(&w, cfg, model.compute, layer, adapted.as_ref())
                        .map_err(to_exc)?;
                let core_txt = has_core_txt.then(|| &state[4]);
                let (so, yo) = blk
                    .run(&tctx, &state[0], &state[1], &state[3], core_txt)
                    .map_err(to_exc)?;
                let captured = if capture_layer == Some(layer + 1) {
                    Some(so.clone())
                } else {
                    state.get(trunk_base_arity).cloned()
                };
                if layer + 1 == trunk_depth {
                    let pixel_proj = model
                        .single_linear_adapted("pixel_embedder.proj", bparams)
                        .map_err(to_exc)?;
                    let (s_cond, pixels0) = dit
                        .pixel_embed_body_with_proj(&x_t, &state[2], &so, pixel_proj.as_ref())
                        .map_err(to_exc)?;
                    let mut next = vec![pixels0, s_cond];
                    if let Some(c) = captured {
                        next.push(c);
                    }
                    Ok(next)
                } else {
                    let mut next = vec![so, yo, state[2].clone(), state[3].clone()];
                    if has_core_txt {
                        next.push(state[4].clone());
                    }
                    if let Some(c) = captured {
                        next.push(c);
                    }
                    Ok(next)
                }
            } else {
                let pix_idx = layer - trunk_depth;
                let blk =
                    IrisDiT::load_pixel_block(&w, cfg, model.compute, pix_idx, adapted.as_ref())
                        .map_err(to_exc)?;
                let pixels = blk.run(&pctx, &state[0], &state[1]).map_err(to_exc)?;
                let mut next = vec![pixels, state[1].clone()];
                if let Some(c) = state.get(2) {
                    next.push(c.clone());
                }
                Ok(next)
            }
        },
        |final_state, tail_params| {
            let final_linear = model
                .single_linear_adapted("final_layer.linear", tail_params)
                .map_err(to_exc)?;
            let pred_raw = dit
                .output_body_with_linear(
                    &final_state[0],
                    b_dim,
                    h_dim,
                    w_dim,
                    final_linear.as_ref(),
                )
                .map_err(to_exc)?;
            let pred = match obj.prediction {
                Prediction::Velocity => pred_raw,
                Prediction::Clean => {
                    let floor = Array::from_f32(obj.x_pred_sigma_min as f32);
                    x_t.subtract(&pred_raw)?
                        .divide(&maximum(&batch.sigma, &floor)?)?
                }
            };
            let err = pred.subtract(&target)?.square()?;
            let flow = mean_axes(&err, &[1, 2, 3], false)?.mean(None)?;
            let repa_l = match (&extras.repa, repa) {
                (Some(plan), Some(t)) => {
                    let feats = final_state.get(2).ok_or_else(|| {
                        to_exc(format!("iris repa: block {} was never reached", plan.layer))
                    })?;
                    Some(repa_loss(plan, tail_params, feats, t).map_err(to_exc)?)
                }
                (Some(_), None) => {
                    return Err(to_exc(
                        "iris repa: the micro-batch carries no teacher targets",
                    ));
                }
                _ => None,
            };
            let total = match (&repa_l, &extras.repa) {
                (Some(r), Some(plan)) => {
                    flow.add(&r.multiply(Array::from_f32(plan.weight as f32))?)?
                }
                _ => flow.clone(),
            };
            let scaled = total.multiply(Array::from_f32(grad_scale))?;
            let repa_out = repa_l.unwrap_or_else(|| Array::from_f32(0.0));
            Ok(vec![scaled, flow, repa_out])
        },
    )?;

    let mut grads = out.grads;
    if !upstream_slice.is_empty() {
        let up_grads = mlx_gen::train::block_swap::upstream_vjp(
            trainable,
            &upstream_slice,
            &out.input_cotangents,
            |up_params| {
                let dit_up = model
                    .dit_deferred_trunk_upstream(up_params)
                    .map_err(to_exc)?;
                let emb_up = dit_up.embed_body(&x_t, &batch.t).map_err(to_exc)?;
                let y_up = dit_up
                    .text_positions(
                        &dit_up
                            .text_adapter(&TextBatch {
                                states: &batch.states,
                                mask: &batch.masks,
                            })
                            .map_err(to_exc)?,
                    )
                    .map_err(to_exc)?;
                let mut outs = vec![emb_up.s, y_up, emb_up.t_emb, emb_up.core_img];
                if let Some(ct) = emb_up.core_txt {
                    outs.push(ct);
                }
                Ok(outs)
            },
        )?;
        for (k, v) in up_grads {
            grads.insert(k, v);
        }
    }
    for (k, v) in trainable {
        if !grads.contains_key(k) {
            grads.insert(k.clone(), Array::zeros::<f32>(v.shape())?);
        }
    }
    let flow_val = out.aux_scalars[0];
    let repa_val = extras.repa.is_some().then(|| out.aux_scalars[1]);
    Ok((flow_val, repa_val, grads, out.diagnostics))
}

/// PyTorch-default init of the REPA projector (`U(±1/√fan_in)` weights and biases), from MLX's RNG
/// keyed on `mix_seed(seed, fnv(key))`.
pub fn init_projector(plan: &RepaPlan, seed: u64) -> Result<Params> {
    let mut out = Params::new();
    for (key, shape) in plan.projector_shapes() {
        let bound = plan.projector_init_bound(&key) as f32;
        let dims: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
        let k = random::key(mix_seed(&[seed, fnv(&key)]))?;
        let a = random::uniform::<_, f32>(-bound, bound, &dims[..], Some(&k))?;
        materialize(&a)?;
        out.insert(Rc::from(key.as_str()), a);
    }
    Ok(out)
}

#[cfg(test)]
mod block_swap_tests {
    use super::*;
    use std::path::Path;

    /// SW-7433 AC2: MLX Iris adapter residency planner selects Resident when budget covers all
    /// trunk + pixel blocks + trunk, and Streamed1Block (1 block + trunk) under tight budget.
    #[test]
    fn block_residency_planner_accounts_for_mlx_iris_1_block_plus_trunk() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-snapshot/iris");
        let cfg = gen_core_iris::IrisConfig::from_dir(&dir).unwrap().model;
        let weights = random_init(&cfg, 0, false).unwrap();
        let base: HashMap<String, Array> = weights
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        let model = TrainModel {
            cfg,
            compute: Dtype::Float32,
            trainable: Trainable::Adapter {
                kind: AdapterKind::Lora {
                    rank: 2,
                    alpha: 4.0,
                },
                targets: Vec::new(),
                base,
                block_source: None,
            },
        };
        let (trunk, blocks) = model.block_residency_weights().unwrap();
        let max_blk = *blocks.iter().max().unwrap();
        let all_blks: u64 = blocks.iter().sum();
        assert!(blocks.len() >= 2 && max_blk > 0 && all_blks > max_blk);

        let train_cfg = mlx_gen::gen_core::TrainingConfig {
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

    /// SW-7433 AC1: 1-block-window streaming over deferred Iris trunk + pixel blocks backed by
    /// `LazyBlockWeights` matches resident checkpointed loss and adapter gradients on MLX.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn streamed_1_block_adapter_matches_resident_checkpointed_grads() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-snapshot/iris");
        let cfg = gen_core_iris::IrisConfig::from_dir(&dir).unwrap().model;
        let weights = random_init(&cfg, 7, false).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let ckpt_path = tmp.path().join("tiny_iris.safetensors");
        let pairs: Vec<(String, Array)> = weights
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        save_safetensors_atomic(&ckpt_path, &pairs, &BTreeMap::new()).unwrap();

        let base: HashMap<String, Array> = weights
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        let kind = AdapterKind::Lora {
            rank: 2,
            alpha: 4.0,
        };
        let targets: Vec<AdapterTarget> = base
            .iter()
            .filter_map(|(k, v)| {
                let path = k.strip_suffix(".weight")?;
                let is_block_target = (path.starts_with("blocks.")
                    || path.starts_with("pixel_blocks."))
                    && (path.ends_with("proj_x")
                        || path.ends_with("attn_proj")
                        || path.ends_with("compress"));
                let is_boundary_target = matches!(
                    path,
                    "final_layer.linear"
                        | "pixel_embedder.proj"
                        | "s_embedder.proj"
                        | "t_embedder.mlp.0"
                        | "modulation_cores.adaln_img"
                        | "modulation_cores.adaln_txt"
                        | "y_embedder.layer_pool"
                );
                if v.shape().len() == 2 && (is_block_target || is_boundary_target) {
                    let sh = v.shape();
                    Some(AdapterTarget {
                        path: path.to_owned(),
                        out_f: sh[0],
                        in_f: sh[1],
                    })
                } else {
                    None
                }
            })
            .collect();
        assert!(targets.iter().any(|t| t.path == "final_layer.linear"));
        assert!(targets.iter().any(|t| t.path == "s_embedder.proj"));
        assert!(targets.iter().any(|t| t.path == "t_embedder.mlp.0"));
        assert!(targets
            .iter()
            .any(|t| t.path == "modulation_cores.adaln_img"));
        assert!(targets.iter().any(|t| t.path == "pixel_embedder.proj"));

        let mut params = Params::new();
        for (idx, t) in targets.iter().enumerate() {
            let a_vals: Vec<f32> = (0..(2 * t.in_f as usize))
                .map(|j| (((idx * 17 + j * 11) % 19) as f32 - 9.0) * 0.01)
                .collect();
            let b_vals: Vec<f32> = (0..(t.out_f as usize * 2))
                .map(|j| (((idx * 23 + j * 7) % 17) as f32 - 8.0) * 0.01)
                .collect();
            params.insert(
                Rc::from(format!("{}.lora_A.weight", t.path)),
                Array::from_slice(&a_vals, &[2, t.in_f]),
            );
            params.insert(
                Rc::from(format!("{}.lora_B.weight", t.path)),
                Array::from_slice(&b_vals, &[t.out_f, 2]),
            );
        }

        let mut model = TrainModel {
            cfg: cfg.clone(),
            compute: Dtype::Float32,
            trainable: Trainable::Adapter {
                kind,
                targets,
                base,
                block_source: None,
            },
        };
        let p = cfg.patch_size as i32;
        let (h, w) = (p * 2, p * 2);
        let batch = StepBatch {
            x0: random::normal::<f32>(
                &[1, cfg.in_channels as i32, h, w],
                None,
                None,
                Some(&random::key(11).unwrap()),
            )
            .unwrap(),
            noise: random::normal::<f32>(
                &[1, cfg.in_channels as i32, h, w],
                None,
                None,
                Some(&random::key(12).unwrap()),
            )
            .unwrap(),
            sigma: Array::from_slice(&[0.5f32], &[1, 1, 1, 1]),
            t: Array::from_slice(&[500.0f32], &[1]),
            states: random::normal::<f32>(
                &[
                    1,
                    cfg.text_len as i32,
                    cfg.text_lap_num_layers as i32,
                    cfg.text_dim as i32,
                ],
                None,
                None,
                Some(&random::key(13).unwrap()),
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

        let lazy = mlx_gen::train::block_swap::LazyBlockWeights::from_file(&ckpt_path);
        let removed = model.enable_streamed_1_block(lazy.clone());
        assert!(removed > 0 && model.is_block_swapped());

        let (loss_stream, _, g_stream, diag) =
            loss_and_grads_streamed(&model, &lazy, &params, &batch, &obj, &extras, None, 1.0)
                .unwrap();

        assert_eq!(diag.peak_live_blocks, 1);
        assert_eq!(diag.forward_stages, cfg.depth + cfg.pixel.depth);
        assert_eq!(diag.backward_stages, cfg.depth + cfg.pixel.depth);
        assert!(
            (loss_res - loss_stream).abs() < 1e-4,
            "iris mlx loss parity: resident={loss_res} streamed={loss_stream}"
        );
        for (k, gr) in &g_res {
            let gs = &g_stream[k];
            let diff = gr
                .subtract(gs)
                .unwrap()
                .abs()
                .unwrap()
                .max(None)
                .unwrap()
                .item::<f32>();
            assert!(
                diff < 1e-4,
                "iris mlx grad mismatch on {k}: max_abs_diff={diff}"
            );
        }

        for required_nonzero in [
            "final_layer.linear.lora_A.weight",
            "s_embedder.proj.lora_A.weight",
            "t_embedder.mlp.0.lora_A.weight",
            "modulation_cores.adaln_img.lora_A.weight",
            "pixel_embedder.proj.lora_A.weight",
        ] {
            let max_abs = g_stream[required_nonzero]
                .abs()
                .unwrap()
                .max(None)
                .unwrap()
                .item::<f32>();
            assert!(
                max_abs > 1e-7,
                "iris mlx streamed grad unexpectedly zero on {required_nonzero}: {max_abs}"
            );
        }

        #[cfg(target_os = "macos")]
        crate::test_metal_guard::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        eprintln!(
            "\nMODEL_INFERENCE_BODY_COMPLETED train::model::block_swap_tests::streamed_1_block_adapter_matches_resident_checkpointed_grads"
        );
    }
}
