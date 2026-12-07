//! The Iris training optimizers on Candle — the twin of `mlx_gen_iris::train::optim`, op for op:
//! `torch.optim.AdamW` and the hybrid Dion Muon of `iris3b/train/optim.py`
//! (`microsoft/dion@58d38adb` `Muon`, `use_triton=True, use_polar_express=False` ⇒ the quintic
//! Newton–Schulz of `newton_schulz_triton`), with the backend-neutral routing of
//! [`full_param_route`] / [`adapter_param_route`].
//!
//! * **AdamW**: `p ← p·(1 − lr·wd)`; `m ← β₁m + (1−β₁)g`; `v ← β₂v + (1−β₂)g²`;
//!   `p ← p − (lr / (1 − β₁ᵗ)) · m / (√v / √(1 − β₂ᵗ) + ε)`, all f32.
//! * **Muon**: `M ← μM + G` (f32); `U = μM + G` under Nesterov, else `M`; `U → bf16`; orthogonalize
//!   in bf16 like upstream (per row block for a fused matrix, each block rescaled by its own
//!   adjusted-lr ratio over the whole matrix's); `p ← p·(1 − lr·wd)`; `p ← p − (lr·adjust)·U` (the
//!   product rounded to bf16 as torch's `_foreach_mul(U_bf16, lr)` is).
//!
//! Every scalar product runs against an f32 scalar tensor (`x · s`, `x / s` — torch's opmath and
//! MLX's f32 scalar), never candle's `affine` (which multiplies by a reciprocal for a division).
//! The bf16 Newton–Schulz GEMMs run as native bf16 GEMMs (f32 accumulation, one rounding — torch's
//! bf16 `@`) on a GPU; Candle's CPU backend has no half GEMM, so there they run as exactly that
//! contract spelled out (bf16 operands promoted, f32 product, one rounding).
//!
//! [`full_param_route`]: gen_core_iris::train::full_param_route
//! [`adapter_param_route`]: gen_core_iris::train::adapter_param_route

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use candle_gen::candle_core::{DType, Device, Tensor, Var};
use candle_gen::train::optim::{AdamW8BitState, ADAMW8BIT_DEFAULT_BLOCK_SIZE};
use candle_gen::{CandleError as Error, Result};
use gen_core_iris::train::{
    clip_coefficient, muon_split_scales, MuonAdjustLr, OptimizerKind, OptimizerOffload,
    OptimizerPlan, OptimizerPrecision, ParamRoute, ADAMW_EPSILON, MUON_EPSILON,
    NEWTON_SCHULZ_COEFFS,
};

/// The trainable tensors of a run (f32 `Var` masters), keyed and ordered by name.
pub type Params = BTreeMap<String, Var>;
/// A keyed tensor map (gradients, EMA, snapshots).
pub type Tensors = BTreeMap<String, Tensor>;

/// `x · v` against an f32 scalar.
pub fn mul_s(x: &Tensor, v: f64) -> Result<Tensor> {
    let s = Tensor::new(v as f32, x.device())?.to_dtype(x.dtype())?;
    Ok(x.broadcast_mul(&s)?)
}

/// `x / v` against an f32 scalar (a true division).
pub fn div_s(x: &Tensor, v: f64) -> Result<Tensor> {
    let s = Tensor::new(v as f32, x.device())?.to_dtype(x.dtype())?;
    Ok(x.broadcast_div(&s)?)
}

/// `x + v` against an f32 scalar.
pub fn add_s(x: &Tensor, v: f64) -> Result<Tensor> {
    let s = Tensor::new(v as f32, x.device())?.to_dtype(x.dtype())?;
    Ok(x.broadcast_add(&s)?)
}

/// The tensors behind `params` (shared storage, same autograd identity).
pub fn snapshot(params: &Params) -> Tensors {
    params
        .iter()
        .map(|(k, v)| (k.clone(), v.as_tensor().clone()))
        .collect()
}

/// Deep copies of `params`' current values (an EMA seed or a saved snapshot — never aliased to a
/// `Var` the optimizer later overwrites in place).
pub fn detached_copy(params: &Params) -> Result<Tensors> {
    params
        .iter()
        .map(|(k, v)| Ok((k.clone(), v.as_tensor().detach().copy()?)))
        .collect()
}

/// Deep FP32 copies of `params`' current values placed on `device` (e.g., `Device::Cpu` for
/// CPU-offloaded EMA master weights — never aliased to a `Var`).
pub fn detached_copy_on(params: &Params, device: &Device) -> Result<Tensors> {
    params
        .iter()
        .map(|(k, v)| {
            let t = v.as_tensor().detach().to_dtype(DType::F32)?;
            let copied = if t.device().same_device(device) {
                t.copy()?
            } else {
                t.to_device(device)?
            };
            Ok((k.clone(), copied))
        })
        .collect()
}

/// Ensure every tensor in `tensors` resides on `device` (cheap clone when already on `device`).
pub fn tensors_to_device(tensors: &Tensors, device: &Device) -> Result<Tensors> {
    tensors
        .iter()
        .map(|(k, v)| {
            let t = if v.device().same_device(device) {
                v.clone()
            } else {
                v.to_device(device)?
            };
            Ok((k.clone(), t))
        })
        .collect()
}

/// torch's bf16-tensor-times-python-scalar (plus an optional scalar offset): computed in f32
/// ("opmath") from the exact bf16 values, rounded once to bf16.
fn scale_bf16(x: &Tensor, mul: f64, add: f64) -> Result<Tensor> {
    let y = mul_s(&x.to_dtype(DType::F32)?, mul)?;
    let y = if add != 0.0 { add_s(&y, add)? } else { y };
    Ok(y.to_dtype(DType::BF16)?)
}

/// A bf16 GEMM with f32 accumulation and one rounding of the result (torch's bf16 `@`).
fn mm_bf16(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.device().is_cpu() {
        // No CPU half GEMM: the products of two bf16 values are exact in f32, so promoting the
        // operands and rounding the f32 product is that GEMM up to summation order.
        Ok(a.to_dtype(DType::F32)?
            .matmul(&b.to_dtype(DType::F32)?)?
            .to_dtype(DType::BF16)?)
    } else {
        Ok(a.to_dtype(DType::BF16)?
            .contiguous()?
            .matmul(&b.to_dtype(DType::BF16)?.contiguous()?)?)
    }
}

/// bf16 + bf16, rounded once.
fn add_bf16(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(a.to_dtype(DType::F32)?
        .add(&b.to_dtype(DType::F32)?)?
        .to_dtype(DType::BF16)?)
}

/// Dion's Newton–Schulz orthogonalization of one matrix `g` (any float dtype): bf16 throughout,
/// wide orientation, Frobenius pre-normalisation by `‖X‖ + eps`, five quintic steps. Returns bf16 in
/// `g`'s orientation.
pub fn newton_schulz(g: &Tensor, eps: f64) -> Result<Tensor> {
    let (rows, cols) = g.dims2()?;
    let mut x = g.to_dtype(DType::BF16)?;
    let tall = rows > cols;
    if tall {
        x = x.t()?.contiguous()?;
    }
    // torch `X.norm(dim=(-2,-1))` on bf16 accumulates in f32 and rounds the result to bf16; the
    // f32 `epsilon` tensor is a 0-d operand, so the sum stays bf16.
    let norm = x
        .to_dtype(DType::F32)?
        .sqr()?
        .sum_all()?
        .sqrt()?
        .to_dtype(DType::BF16)?;
    let denom = scale_bf16(&norm, 1.0, eps)?;
    x = x
        .to_dtype(DType::F32)?
        .broadcast_div(&denom.to_dtype(DType::F32)?)?
        .to_dtype(DType::BF16)?;
    for (a, b, c) in NEWTON_SCHULZ_COEFFS {
        let a_mat = mm_bf16(&x, &x.t()?)?;
        let bb = add_bf16(
            &scale_bf16(&a_mat, b as f64, 0.0)?,
            &scale_bf16(&mm_bf16(&a_mat, &a_mat)?, c as f64, 0.0)?,
        )?;
        x = add_bf16(&scale_bf16(&x, a as f64, 0.0)?, &mm_bf16(&bb, &x)?)?;
    }
    if tall {
        x = x.t()?.contiguous()?;
    }
    Ok(x)
}

/// Orthogonalize `u` (`[rows, cols]`), independently per equal row block when `split` is set,
/// each block scaled by its split scale (`_newton_schulz_row_blocks`).
fn orthogonalize(u: &Tensor, split: Option<usize>, adjust: MuonAdjustLr) -> Result<Tensor> {
    let Some(n) = split else {
        return newton_schulz(u, MUON_EPSILON);
    };
    let (rows, cols) = u.dims2()?;
    if !rows.is_multiple_of(n) {
        return Err(Error::Msg(format!(
            "iris muon: a {rows}-row matrix does not split into {n} equal blocks"
        )));
    }
    let block = rows / n;
    let scales = muon_split_scales(adjust, &vec![block; n], cols);
    let mut out = Vec::with_capacity(n);
    for (i, scale) in scales.into_iter().enumerate() {
        let o = newton_schulz(&u.narrow(0, i * block, block)?, MUON_EPSILON)?;
        // `block * split_scales[i]`: a bf16 tensor times a python float stays bf16.
        out.push(scale_bf16(&o, scale, 0.0)?);
    }
    Ok(Tensor::cat(&out, 0)?)
}

/// One tensor's optimizer slots.
enum Slot {
    Adam {
        m: Tensor,
        v: Tensor,
    },
    Adam8Bit(AdamW8BitState),
    Muon {
        momentum: Tensor,
        split: Option<usize>,
        /// The full matrix `(rows, cols)` (a sharded run holds only some rows of `momentum`).
        full: (usize, usize),
    },
    Frozen,
}

/// A sharded run's Muon seam (sc-25689): Dion orthogonalizes each matrix **whole**, so the
/// optimizer gathers every shard's rows of the update, orthogonalizes the full matrix, and keeps
/// its own rows.
pub trait MuonShards {
    /// The full `[rows, cols]` matrix assembled from every shard's `rows` of `key`.
    fn gather(&mut self, key: &str, rows: &Tensor) -> Result<Tensor>;
    /// This rank's rows of a full matrix of `key`.
    fn own_rows(&self, key: &str, full: &Tensor) -> Result<Tensor>;
}

/// The run's optimizer over a keyed parameter map.
pub struct IrisOptimizer {
    plan: OptimizerPlan,
    offload: OptimizerOffload,
    precision: OptimizerPrecision,
    slots: BTreeMap<String, Slot>,
    /// Optimizer steps taken (the AdamW bias-correction step `t` after the next increment).
    pub t: u64,
}

impl IrisOptimizer {
    /// Build zero state for `params` with each key's route (resident on `params`' device).
    pub fn new(
        plan: &OptimizerPlan,
        params: &Params,
        route: impl Fn(&str, usize) -> ParamRoute,
    ) -> Result<Self> {
        Self::new_sharded_with_options(
            plan,
            params,
            &HashMap::new(),
            OptimizerOffload::None,
            OptimizerPrecision::Fp32,
            route,
        )
    }

    /// Build zero state for `params` with explicit [`OptimizerOffload`] placement.
    pub fn new_with_offload(
        plan: &OptimizerPlan,
        params: &Params,
        offload: OptimizerOffload,
        route: impl Fn(&str, usize) -> ParamRoute,
    ) -> Result<Self> {
        Self::new_sharded_with_options(
            plan,
            params,
            &HashMap::new(),
            offload,
            OptimizerPrecision::Fp32,
            route,
        )
    }

    /// Build zero state for `params` with explicit [`OptimizerOffload`] and [`OptimizerPrecision`].
    pub fn new_with_options(
        plan: &OptimizerPlan,
        params: &Params,
        offload: OptimizerOffload,
        precision: OptimizerPrecision,
        route: impl Fn(&str, usize) -> ParamRoute,
    ) -> Result<Self> {
        Self::new_sharded_with_options(plan, params, &HashMap::new(), offload, precision, route)
    }

    /// [`Self::new`] over a sharded run's parameter **rows**; `full_rows[k]` is the full row count
    /// of a sharded matrix (absent = `params[k]` is the whole tensor).
    pub fn new_sharded(
        plan: &OptimizerPlan,
        params: &Params,
        full_rows: &HashMap<String, usize>,
        route: impl Fn(&str, usize) -> ParamRoute,
    ) -> Result<Self> {
        Self::new_sharded_with_options(
            plan,
            params,
            full_rows,
            OptimizerOffload::None,
            OptimizerPrecision::Fp32,
            route,
        )
    }

    /// [`Self::new_sharded`] with explicit [`OptimizerOffload`] placement (FP32 precision).
    pub fn new_sharded_with_offload(
        plan: &OptimizerPlan,
        params: &Params,
        full_rows: &HashMap<String, usize>,
        offload: OptimizerOffload,
        route: impl Fn(&str, usize) -> ParamRoute,
    ) -> Result<Self> {
        Self::new_sharded_with_options(
            plan,
            params,
            full_rows,
            offload,
            OptimizerPrecision::Fp32,
            route,
        )
    }

    /// [`Self::new_sharded`] with explicit [`OptimizerOffload`] and [`OptimizerPrecision`]
    /// (`SW-7435` OPT-8 + `SW-7436` OPT-9).
    pub fn new_sharded_with_options(
        plan: &OptimizerPlan,
        params: &Params,
        full_rows: &HashMap<String, usize>,
        offload: OptimizerOffload,
        precision: OptimizerPrecision,
        route: impl Fn(&str, usize) -> ParamRoute,
    ) -> Result<Self> {
        let mut slots = BTreeMap::new();
        for (k, p) in params {
            let p = p.as_tensor();
            let state_device = match offload {
                OptimizerOffload::None => p.device().clone(),
                OptimizerOffload::Cpu => Device::Cpu,
            };
            let zeros = || Tensor::zeros(p.dims(), DType::F32, &state_device);
            let slot = match route(k, p.rank()) {
                ParamRoute::Frozen => Slot::Frozen,
                ParamRoute::AdamW => match precision {
                    OptimizerPrecision::Fp32 => Slot::Adam {
                        m: zeros()?,
                        v: zeros()?,
                    },
                    OptimizerPrecision::Int8 => Slot::Adam8Bit(AdamW8BitState::zeros(
                        p.dims(),
                        &state_device,
                        ADAMW8BIT_DEFAULT_BLOCK_SIZE,
                    )?),
                },
                ParamRoute::Muon { split } => {
                    if p.rank() != 2 {
                        return Err(Error::Msg(format!(
                            "iris muon: {k} is not a matrix ({:?})",
                            p.dims()
                        )));
                    }
                    let (rows, cols) = p.dims2()?;
                    Slot::Muon {
                        momentum: zeros()?,
                        split,
                        full: (full_rows.get(k).copied().unwrap_or(rows), cols),
                    }
                }
            };
            slots.insert(k.clone(), slot);
        }
        Ok(Self {
            plan: plan.clone(),
            offload,
            precision,
            slots,
            t: 0,
        })
    }

    pub fn kind(&self) -> OptimizerKind {
        self.plan.kind
    }

    pub fn offload(&self) -> OptimizerOffload {
        self.offload
    }

    pub fn precision(&self) -> OptimizerPrecision {
        self.precision
    }

    /// Total optimizer moment bytes currently resident in this optimizer.
    pub fn state_bytes(&self) -> u64 {
        self.slots
            .values()
            .map(|slot| match slot {
                Slot::Adam { m, v } => (m.elem_count() + v.elem_count()) as u64 * 4,
                Slot::Adam8Bit(st) => st.state_bytes(),
                Slot::Muon { momentum, .. } => momentum.elem_count() as u64 * 4,
                Slot::Frozen => 0,
            })
            .sum()
    }

    /// Whether every trained optimizer state slot resides on `Device::Cpu`.
    pub fn all_states_on_cpu(&self) -> bool {
        self.slots.values().all(|slot| match slot {
            Slot::Adam { m, v } => m.device().is_cpu() && v.device().is_cpu(),
            Slot::Adam8Bit(st) => st.device().is_cpu(),
            Slot::Muon { momentum, .. } => momentum.device().is_cpu(),
            Slot::Frozen => true,
        })
    }

    /// Whether `key` is updated (not frozen).
    pub fn is_trained(&self, key: &str) -> bool {
        !matches!(self.slots.get(key), Some(Slot::Frozen) | None)
    }

    /// One optimizer step at learning rate `lr` over (clipped) `grads`, in place.
    pub fn step(&mut self, params: &Params, grads: &Tensors, lr: f64) -> Result<()> {
        self.step_sharded(params, grads, lr, None)
    }

    /// [`Self::step`] over a sharded run's rows: AdamW, the momentum and the weight decay are
    /// elementwise on the rows; each Muon update is orthogonalized whole through `shards`.
    pub fn step_sharded(
        &mut self,
        params: &Params,
        grads: &Tensors,
        lr: f64,
        mut shards: Option<&mut dyn MuonShards>,
    ) -> Result<()> {
        self.t += 1;
        let (b1, b2) = self.plan.betas;
        let wd = self.plan.weight_decay;
        let eps = match self.plan.kind {
            OptimizerKind::AdamW => ADAMW_EPSILON,
            OptimizerKind::Muon => MUON_EPSILON,
        };
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        let mu = self.plan.muon_momentum;
        let adjust = self.plan.muon_adjust_lr;
        let nesterov = self.plan.muon_nesterov;
        for (k, var) in params {
            let Some(slot) = self.slots.get_mut(k) else {
                return Err(Error::Msg(format!("iris optimizer: no state for {k}")));
            };
            if matches!(slot, Slot::Frozen) {
                continue;
            }
            let g = grads
                .get(k)
                .ok_or_else(|| Error::Msg(format!("iris optimizer: no gradient for {k}")))?
                .to_dtype(DType::F32)?;
            let p = var.as_tensor().detach();
            let new_p = match slot {
                Slot::Frozen => unreachable!(),
                Slot::Adam { m, v } => {
                    let state_dev = m.device().clone();
                    let g_state = if g.device().same_device(&state_dev) {
                        g
                    } else {
                        g.to_device(&state_dev)?
                    };
                    let p_state = if p.device().same_device(&state_dev) {
                        p
                    } else {
                        p.to_device(&state_dev)?
                    };
                    let p_state = if wd != 0.0 {
                        mul_s(&p_state, 1.0 - lr * wd)?
                    } else {
                        p_state
                    };
                    *m = mul_s(m, b1)?.add(&mul_s(&g_state, 1.0 - b1)?)?;
                    *v = mul_s(v, b2)?.add(&mul_s(&g_state.sqr()?, 1.0 - b2)?)?;
                    let denom = add_s(&div_s(&v.sqrt()?, bc2.sqrt())?, eps)?;
                    let updated = p_state.sub(&mul_s(&m.div(&denom)?, lr / bc1)?)?;
                    if updated.device().same_device(var.device()) {
                        updated
                    } else {
                        updated.to_device(var.device())?
                    }
                }
                Slot::Adam8Bit(st) => st.step_update(&p, &g, self.t, lr, b1, b2, eps, wd)?,
                Slot::Muon {
                    momentum,
                    split,
                    full,
                } => {
                    let state_dev = momentum.device().clone();
                    let g_state = if g.device().same_device(&state_dev) {
                        g
                    } else {
                        g.to_device(&state_dev)?
                    };
                    *momentum = mul_s(momentum, mu)?.add(&g_state)?;
                    let u_state = if nesterov {
                        mul_s(momentum, mu)?.add(&g_state)?
                    } else {
                        momentum.clone()
                    };
                    let u_dev = if u_state.device().same_device(var.device()) {
                        u_state
                    } else {
                        u_state.to_device(var.device())?
                    };
                    let u = match shards.as_deref_mut() {
                        None => orthogonalize(&u_dev.to_dtype(DType::BF16)?, *split, adjust)?,
                        Some(sh) => {
                            let whole = sh.gather(k, &u_dev)?;
                            let o = orthogonalize(&whole.to_dtype(DType::BF16)?, *split, adjust)?;
                            sh.own_rows(k, &o)?
                        }
                    };
                    let adjusted = lr * adjust.ratio(full.0, full.1);
                    let p_state = if p.device().same_device(&state_dev) {
                        p
                    } else {
                        p.to_device(&state_dev)?
                    };
                    let step = scale_bf16(&u, adjusted, 0.0)?.to_dtype(DType::F32)?;
                    let step_state = if step.device().same_device(&state_dev) {
                        step
                    } else {
                        step.to_device(&state_dev)?
                    };
                    let updated = mul_s(&p_state, 1.0 - lr * wd)?.sub(&step_state)?;
                    if updated.device().same_device(var.device()) {
                        updated
                    } else {
                        updated.to_device(var.device())?
                    }
                }
            };
            if var.elem_count() > 0 {
                // A zero-row shard (more shards than rows) has nothing to update (and candle hands
                // its empty input back from the update arithmetic).
                var.set(&new_p)?;
            }
        }
        Ok(())
    }

    /// Every state tensor under its checkpoint key (`‹key›::m`, `‹key›::v`, `‹key›::momentum`) plus
    /// the step counter `__t` — the MLX twin's layout, key for key.
    pub fn state_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        let device = self
            .slots
            .values()
            .find_map(|s| match s {
                Slot::Adam { m, .. } => Some(m.device().clone()),
                Slot::Adam8Bit(st) => Some(st.device().clone()),
                Slot::Muon { momentum, .. } => Some(momentum.device().clone()),
                Slot::Frozen => None,
            })
            .unwrap_or(candle_gen::candle_core::Device::Cpu);
        let mut out = vec![(
            "__t".to_string(),
            Tensor::from_vec(vec![self.t as f32], (1,), &device)?,
        )];
        for (k, slot) in &self.slots {
            match slot {
                Slot::Adam { m, v } => {
                    out.push((format!("{k}::m"), m.clone()));
                    out.push((format!("{k}::v"), v.clone()));
                }
                Slot::Adam8Bit(st) => {
                    out.push((format!("{k}::m_q"), st.m_q().clone()));
                    out.push((format!("{k}::m_scale"), st.m_scale().clone()));
                    out.push((format!("{k}::v_q"), st.v_q().clone()));
                    out.push((format!("{k}::v_scale"), st.v_scale().clone()));
                }
                Slot::Muon { momentum, .. } => {
                    out.push((format!("{k}::momentum"), momentum.clone()))
                }
                Slot::Frozen => {}
            }
        }
        Ok(out)
    }

    /// Restore state written by [`state_tensors`](Self::state_tensors) (by either backend) into
    /// this (identically routed) optimizer.
    pub fn load_state(&mut self, tensors: &HashMap<String, Tensor>) -> Result<()> {
        let t = tensors
            .get("__t")
            .ok_or_else(|| Error::Msg("iris optimizer state: missing __t".into()))?;
        self.t = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?[0] as u64;
        for (k, slot) in self.slots.iter_mut() {
            let need = |suffix: &str, like: &Tensor| -> Result<Tensor> {
                let t = tensors.get(&format!("{k}::{suffix}")).ok_or_else(|| {
                    Error::Msg(format!(
                        "iris optimizer state: missing {k}::{suffix} (the checkpoint was written \
                         by a differently routed or differently precisioned optimizer)"
                    ))
                })?;
                if t.dims() != like.dims() {
                    return Err(Error::Msg(format!(
                        "iris optimizer state: {k}::{suffix} is {:?}, the run's is {:?}",
                        t.dims(),
                        like.dims()
                    )));
                }
                Ok(t.to_dtype(DType::F32)?.to_device(like.device())?)
            };
            match slot {
                Slot::Adam { m, v } => {
                    *m = need("m", m)?;
                    *v = need("v", v)?;
                }
                Slot::Adam8Bit(st) => {
                    let raw = |suffix: &str| -> Result<&Tensor> {
                        tensors.get(&format!("{k}::{suffix}")).ok_or_else(|| {
                            Error::Msg(format!(
                                "iris optimizer state: missing {k}::{suffix} (checkpoint is not \
                                 8-bit AdamW or was written by a differently routed optimizer)"
                            ))
                        })
                    };
                    st.load_tensors(raw("m_q")?, raw("m_scale")?, raw("v_q")?, raw("v_scale")?)?;
                }
                Slot::Muon { momentum, .. } => *momentum = need("momentum", momentum)?,
                Slot::Frozen => {}
            }
        }
        Ok(())
    }
}

/// The global L2 norm over every gradient (f32, accumulated in key order as the MLX twin does),
/// without building a gradient map.
pub fn grad_norm(grads: &Tensors) -> Result<f64> {
    let mut total = 0f32;
    for g in grads.values() {
        let sq = g.to_dtype(DType::F32)?.sqr()?.sum_all()?.to_vec0::<f32>()?;
        total += sq;
    }
    Ok(total.sqrt() as f64)
}

/// `clip_grad_norm_(params, max_norm)`: the global L2 norm over every gradient (f32, accumulated
/// in key order as the MLX twin does) and the clipped map. Returns `(total_norm, clipped)`.
pub fn clip_grads(grads: Tensors, max_norm: f64) -> Result<(f64, Tensors)> {
    let total = grad_norm(&grads)?;
    let coef = clip_coefficient(max_norm, total);
    let mut out = BTreeMap::new();
    for (k, g) in grads {
        out.insert(k, mul_s(&g.to_dtype(DType::F32)?, coef)?);
    }
    Ok((total, out))
}

/// `EMA.update`: `e ← decay·e + (1 − decay)·p` for every key of `ema`.
///
/// When `ema` is CPU-offloaded (`e.device()` is `Device::Cpu` while `p` lives on a discrete GPU),
/// each parameter is transferred to `e.device()` one tensor at a time so EMA master weights never
/// occupy discrete VRAM and execute identical FP32 arithmetic.
pub fn ema_update(ema: &mut Tensors, params: &Params, decay: f64) -> Result<()> {
    for (k, e) in ema.iter_mut() {
        let p = params
            .get(k)
            .ok_or_else(|| Error::Msg(format!("iris ema: no parameter {k}")))?;
        // Detached: the EMA is plain data, never a node of the next step's autograd graph.
        let p_det = p.as_tensor().detach();
        let p_on_ema_dev = if p_det.device().same_device(e.device()) {
            p_det
        } else {
            p_det.to_device(e.device())?
        };
        *e = mul_s(e, decay)?.add(&mul_s(&p_on_ema_dev, 1.0 - decay)?)?;
    }
    Ok(())
}

/// Save keyed tensors to a safetensors file (sorted keys, no metadata) — a checkpoint member,
/// published by [`gen_core_iris::train::publish_checkpoint`]'s fsync + rename.
///
/// [`gen_core_iris::train::publish_checkpoint`]: gen_core_iris::train::publish_checkpoint
pub fn save_tensors(path: &Path, tensors: &[(String, Tensor)]) -> Result<()> {
    let mut list: Vec<(&str, &Tensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    list.sort_by(|a, b| a.0.cmp(b.0));
    safetensors::serialize_to_file(list, None, path)
        .map_err(|e| Error::Msg(format!("iris checkpoint: write {}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;

    /// Five quintic steps bring a well-conditioned dense fixture near orthogonal, in bf16,
    /// across every factor shape the miniature exercises and in its own orientation.
    #[test]
    fn newton_schulz_orthogonalizes_every_factor_shape() {
        let dev = Device::Cpu;
        for (r, c) in [(17, 2), (2, 8), (10, 8), (8, 8), (2, 17), (17, 10), (1, 4)] {
            // G = D + E: D's nonzero singular values lie in [1, 1.5), and the dense modular
            // perturbation has ||E||_2 <= ||E||_F <= 5/128. Thus sigma_min(G) >= 123/128
            // before dtype conversion; unlike an unseeded Gaussian, the fixture stays conditioned.
            let scale = 128.0 * ((r * c) as f32).sqrt();
            let values: Vec<f32> = (0..r * c)
                .map(|index| {
                    let (i, j) = (index / c, index % c);
                    let diagonal = if i == j {
                        1.0 + i as f32 / (2 * r.min(c)) as f32
                    } else {
                        0.0
                    };
                    let perturbation = ((7 * i + 3 * j) % 11) as f32 - 5.0;
                    diagonal + perturbation / scale
                })
                .collect();
            let g = Tensor::from_vec(values, (r, c), &dev).unwrap();
            let o = newton_schulz(&g, 1e-8).unwrap();
            assert_eq!(o.dtype(), DType::BF16);
            assert_eq!(o.dims(), [r, c]);
            let o = o.to_dtype(DType::F32).unwrap();
            let wide = if r > c { o.t().unwrap() } else { o.clone() };
            let gram = wide.matmul(&wide.t().unwrap()).unwrap();
            let k = r.min(c);
            let diag: Vec<f32> = (0..k)
                .map(|i| {
                    gram.get(i)
                        .unwrap()
                        .get(i)
                        .unwrap()
                        .to_vec0::<f32>()
                        .unwrap()
                })
                .collect();
            assert!(
                diag.iter().all(|d| (0.5..1.4).contains(d)),
                "{r}x{c}: gram diagonal {diag:?}"
            );
        }
    }

    /// Clipping scales every gradient by `max_norm / (‖g‖ + 1e-6)` when over, and leaves it when
    /// under.
    #[test]
    fn clip_grads_uses_the_global_norm() {
        let dev = Device::Cpu;
        let mut g = Tensors::new();
        g.insert("a".into(), Tensor::new(&[3f32, 0.0], &dev).unwrap());
        g.insert("b".into(), Tensor::new(&[4f32], &dev).unwrap());
        let (norm, clipped) = clip_grads(g.clone(), 0.5).unwrap();
        assert!((norm - 5.0).abs() < 1e-6);
        let a = clipped["a"].to_vec1::<f32>().unwrap();
        assert!((a[0] - 0.3).abs() < 1e-5, "{a:?}");
        let (_, kept) = clip_grads(g, 10.0).unwrap();
        assert_eq!(kept["b"].to_vec1::<f32>().unwrap(), [4.0]);
    }

    /// CPU-offloaded FP32 AdamW + EMA places every slot and EMA master on `Device::Cpu`, matches
    /// resident FP32 weights and EMA within 1e-6 across multiple steps, and round-trips through
    /// `state_tensors` / `load_state`.
    #[test]
    fn cpu_offloaded_fp32_adamw_and_ema_match_resident_and_round_trip() {
        let dev = Device::Cpu;
        let plan = OptimizerPlan {
            kind: OptimizerKind::AdamW,
            base_lr: 1e-2,
            lr: 1e-2,
            weight_decay: 0.05,
            betas: (0.9, 0.95),
            muon_momentum: 0.95,
            muon_nesterov: true,
            muon_adjust_lr: MuonAdjustLr::RmsNorm,
            auto_lr: "none".into(),
            base_batch_size: 256,
        };
        let make_params = || -> Params {
            let mut m = Params::new();
            m.insert(
                "w".into(),
                Var::from_tensor(
                    &Tensor::from_vec(vec![0.5f32, -1.25, 0.75, 2.0, -0.3, 0.1], (2, 3), &dev)
                        .unwrap(),
                )
                .unwrap(),
            );
            m.insert(
                "b".into(),
                Var::from_tensor(&Tensor::from_vec(vec![0.2f32, -0.4], (2,), &dev).unwrap())
                    .unwrap(),
            );
            m
        };
        let p_res = make_params();
        let p_cpu = make_params();
        let mut opt_res = IrisOptimizer::new(&plan, &p_res, |_, _| ParamRoute::AdamW).unwrap();
        let mut opt_cpu =
            IrisOptimizer::new_with_offload(&plan, &p_cpu, OptimizerOffload::Cpu, |_, _| {
                ParamRoute::AdamW
            })
            .unwrap();
        assert_eq!(opt_cpu.offload(), OptimizerOffload::Cpu);
        assert!(opt_cpu.all_states_on_cpu());

        let mut ema_res = detached_copy(&p_res).unwrap();
        let mut ema_cpu = detached_copy_on(&p_cpu, &Device::Cpu).unwrap();
        assert!(ema_cpu.values().all(|t| t.device().is_cpu()));

        let grads_seq = [
            (
                vec![0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6],
                vec![0.05f32, -0.15],
            ),
            (
                vec![-0.25f32, 0.4, -0.1, 0.2, -0.35, 0.45],
                vec![-0.08f32, 0.12],
            ),
            (
                vec![0.3f32, 0.1, -0.5, 0.25, 0.15, -0.2],
                vec![0.03f32, -0.04],
            ),
        ];
        for (gw, gb) in &grads_seq {
            let mut g = Tensors::new();
            g.insert(
                "w".into(),
                Tensor::from_vec(gw.clone(), (2, 3), &dev).unwrap(),
            );
            g.insert(
                "b".into(),
                Tensor::from_vec(gb.clone(), (2,), &dev).unwrap(),
            );
            ema_update(&mut ema_res, &p_res, 0.99).unwrap();
            ema_update(&mut ema_cpu, &p_cpu, 0.99).unwrap();
            opt_res.step(&p_res, &g, plan.lr).unwrap();
            opt_cpu.step(&p_cpu, &g, plan.lr).unwrap();
        }
        assert!(opt_cpu.all_states_on_cpu());
        assert!(ema_cpu.values().all(|t| t.device().is_cpu()));

        for k in ["w", "b"] {
            let a = p_res[k]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let b = p_cpu[k]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() < 1e-6, "param {k}: {x} vs {y}");
            }
            let ea = ema_res[k].flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let eb = ema_cpu[k].flatten_all().unwrap().to_vec1::<f32>().unwrap();
            for (x, y) in ea.iter().zip(&eb) {
                assert!((x - y).abs() < 1e-6, "ema {k}: {x} vs {y}");
            }
        }

        // State checkpoint round-trip keeps slots on CPU and reproduces the next step identically.
        let saved: HashMap<String, Tensor> = opt_cpu.state_tensors().unwrap().into_iter().collect();
        let p_restored: Params = p_cpu
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    Var::from_tensor(&v.as_tensor().detach().copy().unwrap()).unwrap(),
                )
            })
            .collect();
        let mut restored =
            IrisOptimizer::new_with_offload(&plan, &p_restored, OptimizerOffload::Cpu, |_, _| {
                ParamRoute::AdamW
            })
            .unwrap();
        restored.load_state(&saved).unwrap();
        assert!(restored.all_states_on_cpu());
        assert_eq!(restored.t, opt_res.t);

        let mut next_g = Tensors::new();
        next_g.insert(
            "w".into(),
            Tensor::from_vec(vec![-0.15f32, 0.22, -0.31, 0.18, -0.09, 0.27], (2, 3), &dev).unwrap(),
        );
        next_g.insert(
            "b".into(),
            Tensor::from_vec(vec![-0.06f32, 0.11], (2,), &dev).unwrap(),
        );
        opt_res.step(&p_res, &next_g, plan.lr).unwrap();
        opt_cpu.step(&p_cpu, &next_g, plan.lr).unwrap();
        restored.step(&p_restored, &next_g, plan.lr).unwrap();
        assert!(restored.all_states_on_cpu());
        assert_eq!(restored.t, opt_res.t);
        for k in ["w", "b"] {
            let a = p_res[k]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let b = p_cpu[k]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let c = p_restored[k]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for ((x, y), z) in a.iter().zip(&b).zip(&c) {
                assert!((x - y).abs() < 1e-6, "next-step cpu {k}: {x} vs {y}");
                assert!((x - z).abs() < 1e-6, "next-step restored {k}: {x} vs {z}");
            }
        }
    }

    /// CPU-offloaded hybrid Muon (both unsplit and row-block-split Muon matrices plus AdamW
    /// fallback and frozen tensors) keeps every optimizer slot on `Device::Cpu`, matches resident
    /// weights within 1e-6 across multiple steps, and round-trips through `state_tensors` /
    /// `load_state`.
    #[test]
    fn cpu_offloaded_muon_matches_resident_and_round_trips() {
        let dev = Device::Cpu;
        let plan = OptimizerPlan {
            kind: OptimizerKind::Muon,
            base_lr: 1e-2,
            lr: 1e-2,
            weight_decay: 0.05,
            betas: (0.9, 0.95),
            muon_momentum: 0.95,
            muon_nesterov: true,
            muon_adjust_lr: MuonAdjustLr::RmsNorm,
            auto_lr: "none".into(),
            base_batch_size: 256,
        };
        let route = |k: &str, rank: usize| match k {
            "proj" => ParamRoute::Muon { split: None },
            "qkv" => ParamRoute::Muon { split: Some(3) },
            "frozen" => ParamRoute::Frozen,
            _ if rank == 1 => ParamRoute::AdamW,
            _ => ParamRoute::AdamW,
        };
        let make_matrix = |rows: usize, cols: usize, salt: usize| -> Tensor {
            let vals: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    let v = ((i * 17 + salt * 31) % 23) as f32 - 11.0;
                    v * 0.08
                })
                .collect();
            Tensor::from_vec(vals, (rows, cols), &dev).unwrap()
        };
        let make_params = || -> Params {
            let mut m = Params::new();
            m.insert(
                "proj".into(),
                Var::from_tensor(&make_matrix(4, 6, 1)).unwrap(),
            );
            m.insert(
                "qkv".into(),
                Var::from_tensor(&make_matrix(6, 4, 2)).unwrap(),
            );
            m.insert(
                "bias".into(),
                Var::from_tensor(
                    &Tensor::from_vec(vec![0.15f32, -0.25, 0.35, -0.05], (4,), &dev).unwrap(),
                )
                .unwrap(),
            );
            m.insert(
                "frozen".into(),
                Var::from_tensor(&Tensor::from_vec(vec![1.25f32, -0.75], (2,), &dev).unwrap())
                    .unwrap(),
            );
            m
        };
        let p_res = make_params();
        let p_cpu = make_params();
        let mut opt_res = IrisOptimizer::new(&plan, &p_res, route).unwrap();
        let mut opt_cpu =
            IrisOptimizer::new_with_offload(&plan, &p_cpu, OptimizerOffload::Cpu, route).unwrap();
        assert_eq!(opt_cpu.kind(), OptimizerKind::Muon);
        assert_eq!(opt_cpu.offload(), OptimizerOffload::Cpu);
        assert!(opt_cpu.all_states_on_cpu());

        let make_grads = |step: usize| -> Tensors {
            let mut g = Tensors::new();
            g.insert("proj".into(), make_matrix(4, 6, 10 + step));
            g.insert("qkv".into(), make_matrix(6, 4, 20 + step));
            g.insert(
                "bias".into(),
                Tensor::from_vec(
                    vec![
                        0.05 * (step as f32 + 1.0),
                        -0.08 * (step as f32 + 1.0),
                        0.03 * (step as f32 + 1.0),
                        -0.04 * (step as f32 + 1.0),
                    ],
                    (4,),
                    &dev,
                )
                .unwrap(),
            );
            g.insert(
                "frozen".into(),
                Tensor::from_vec(vec![0.5f32, -0.5], (2,), &dev).unwrap(),
            );
            g
        };

        for step in 0..3 {
            let g = make_grads(step);
            opt_res.step(&p_res, &g, plan.lr).unwrap();
            opt_cpu.step(&p_cpu, &g, plan.lr).unwrap();
        }
        assert!(opt_cpu.all_states_on_cpu());

        for k in ["proj", "qkv", "bias", "frozen"] {
            let a = p_res[k]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let b = p_cpu[k]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() < 1e-6, "muon param {k}: {x} vs {y}");
            }
        }
        assert_eq!(
            p_cpu["frozen"].as_tensor().to_vec1::<f32>().unwrap(),
            vec![1.25f32, -0.75]
        );

        let saved: HashMap<String, Tensor> = opt_cpu.state_tensors().unwrap().into_iter().collect();
        assert!(saved.contains_key("proj::momentum"));
        assert!(saved.contains_key("qkv::momentum"));
        assert!(saved.contains_key("bias::m"));
        assert!(saved.contains_key("bias::v"));
        assert!(!saved.contains_key("frozen::momentum"));

        let p_restored: Params = p_cpu
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    Var::from_tensor(&v.as_tensor().detach().copy().unwrap()).unwrap(),
                )
            })
            .collect();
        let mut restored =
            IrisOptimizer::new_with_offload(&plan, &p_restored, OptimizerOffload::Cpu, route)
                .unwrap();
        restored.load_state(&saved).unwrap();
        assert!(restored.all_states_on_cpu());
        assert_eq!(restored.t, opt_res.t);

        let next_g = make_grads(3);
        opt_res.step(&p_res, &next_g, plan.lr).unwrap();
        opt_cpu.step(&p_cpu, &next_g, plan.lr).unwrap();
        restored.step(&p_restored, &next_g, plan.lr).unwrap();
        assert!(restored.all_states_on_cpu());
        assert_eq!(restored.t, opt_res.t);

        for k in ["proj", "qkv", "bias", "frozen"] {
            let a = p_res[k]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let b = p_cpu[k]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let c = p_restored[k]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for ((x, y), z) in a.iter().zip(&b).zip(&c) {
                assert!((x - y).abs() < 1e-6, "muon next-step cpu {k}: {x} vs {y}");
                assert!(
                    (x - z).abs() < 1e-6,
                    "muon next-step restored {k}: {x} vs {z}"
                );
            }
        }
    }

    #[test]
    fn opt9_iris_full_finetune_int8_adamw_converges_saves_resumes_and_exports_portable_checkpoint()
    {
        use gen_core_iris::train::full_param_route;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-iris/tests/fixtures/tiny-snapshot/iris");
        let cfg = gen_core_iris::IrisConfig::from_dir(&dir).unwrap().model;
        let build_params = || -> Params {
            super::super::model::random_init(&cfg, 7, false, &Device::Cpu).unwrap()
        };
        let p_fp32 = build_params();
        let p_int8 = build_params();
        let p_int8_cpu = build_params();

        let plan = OptimizerPlan {
            kind: OptimizerKind::AdamW,
            base_lr: 0.05,
            lr: 0.05,
            betas: (0.9, 0.95),
            weight_decay: 0.01,
            muon_momentum: 0.95,
            muon_nesterov: true,
            muon_adjust_lr: MuonAdjustLr::RmsNorm,
            auto_lr: "none".into(),
            base_batch_size: 1,
        };
        let route = |k: &str, nd: usize| full_param_route(k, nd, OptimizerKind::AdamW, &cfg);
        let mut opt_fp32 = IrisOptimizer::new(&plan, &p_fp32, route).unwrap();
        let mut opt_int8 = IrisOptimizer::new_with_options(
            &plan,
            &p_int8,
            OptimizerOffload::None,
            OptimizerPrecision::Int8,
            route,
        )
        .unwrap();
        let mut opt_int8_cpu = IrisOptimizer::new_with_options(
            &plan,
            &p_int8_cpu,
            OptimizerOffload::Cpu,
            OptimizerPrecision::Int8,
            route,
        )
        .unwrap();
        assert_eq!(opt_fp32.precision(), OptimizerPrecision::Fp32);
        assert_eq!(opt_int8.precision(), OptimizerPrecision::Int8);
        assert!(opt_int8_cpu.all_states_on_cpu());

        // 8-bit AdamW cuts optimizer moment memory dramatically vs FP32 over the full backbone.
        let fp32_bytes = opt_fp32.state_bytes();
        let int8_bytes = opt_int8.state_bytes();
        assert!(
            fp32_bytes > int8_bytes * 3,
            "expected >3x moment compression across Iris backbone, got fp32={fp32_bytes} int8={int8_bytes}"
        );

        // Synthetic target (shifted initial weights) — verify multi-step convergence on all
        // trained full-finetune backbone parameters.
        let targets: Tensors = p_int8
            .iter()
            .map(|(k, v)| (k.clone(), (v.as_tensor().detach() + 0.25).unwrap()))
            .collect();
        let trained_keys: std::collections::HashSet<String> = p_int8
            .keys()
            .filter(|k| opt_int8.is_trained(k))
            .cloned()
            .collect();
        let loss_of = |params: &Params| -> f32 {
            let mut sum = 0.0f64;
            let mut count = 0usize;
            for (k, v) in params {
                if !trained_keys.contains(k) {
                    continue;
                }
                let d = (v.as_tensor() - &targets[k]).unwrap();
                sum += d
                    .sqr()
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap() as f64;
                count += v.elem_count();
            }
            (0.5 * sum / count as f64) as f32
        };

        let init_loss = loss_of(&p_int8);
        for _ in 0..15 {
            let grads_of = |params: &Params| -> Tensors {
                params
                    .iter()
                    .map(|(k, v)| (k.clone(), (v.as_tensor().detach() - &targets[k]).unwrap()))
                    .collect()
            };
            opt_fp32.step(&p_fp32, &grads_of(&p_fp32), plan.lr).unwrap();
            opt_int8.step(&p_int8, &grads_of(&p_int8), plan.lr).unwrap();
            opt_int8_cpu
                .step(&p_int8_cpu, &grads_of(&p_int8_cpu), plan.lr)
                .unwrap();
        }
        let final_int8_loss = loss_of(&p_int8);
        let final_fp32_loss = loss_of(&p_fp32);
        assert!(
            final_int8_loss < init_loss * 0.1,
            "Iris 8-bit AdamW failed to converge: init={init_loss} final={final_int8_loss} fp32={final_fp32_loss}"
        );

        // Save/restore 8-bit state + explicit cross-precision mismatch refusal.
        let saved_int8: HashMap<String, Tensor> =
            opt_int8.state_tensors().unwrap().into_iter().collect();
        let saved_fp32: HashMap<String, Tensor> =
            opt_fp32.state_tensors().unwrap().into_iter().collect();
        let mut fresh_int8 = IrisOptimizer::new_with_options(
            &plan,
            &p_int8,
            OptimizerOffload::None,
            OptimizerPrecision::Int8,
            route,
        )
        .unwrap();
        fresh_int8.load_state(&saved_int8).unwrap();
        assert_eq!(fresh_int8.t, opt_int8.t);
        assert!(fresh_int8.load_state(&saved_fp32).is_err());

        let mut fresh_fp32 = IrisOptimizer::new(&plan, &p_fp32, route).unwrap();
        assert!(fresh_fp32.load_state(&saved_int8).is_err());

        // Portable full-checkpoint export: standard safetensors with every backbone tensor finite.
        let tmp = tempfile::tempdir().unwrap();
        let export_path = tmp.path().join("model.safetensors");
        let export_tensors: Vec<(String, Tensor)> = p_int8
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    v.as_tensor().detach().to_dtype(DType::F32).unwrap(),
                )
            })
            .collect();
        save_tensors(&export_path, &export_tensors).unwrap();
        let reloaded =
            candle_gen::candle_core::safetensors::load(&export_path, &Device::Cpu).unwrap();
        assert_eq!(reloaded.len(), p_int8.len());
        for (k, t) in &reloaded {
            let vals = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "non-finite exported weight for {k}"
            );
        }
    }
}
