//! The Iris training optimizers, native: `torch.optim.AdamW` and the hybrid Dion Muon of
//! `iris3b/train/optim.py` (`microsoft/dion@58d38adb` `Muon`, `use_triton=True,
//! use_polar_express=False` ⇒ the quintic Newton–Schulz of `newton_schulz_triton`, identical math to
//! `zeropower_via_newtonschulz5`), with the backend-neutral routing of
//! [`gen_core_iris::train::full_param_route`] / [`adapter_param_route`].
//!
//! * **AdamW** (both the plain optimizer and Muon's AdamW groups — Dion's fused AdamW is the same
//!   update): `p ← p·(1 − lr·wd)`; `m ← β₁m + (1−β₁)g`; `v ← β₂v + (1−β₂)g²`;
//!   `p ← p − (lr / (1 − β₁ᵗ)) · m / (√v / √(1 − β₂ᵗ) + ε)`, all f32.
//! * **Muon**: `M ← μM + G` (f32); `U = μM + G` under Nesterov, else `M`; `U → bf16`; orthogonalize
//!   (per row block for a fused matrix, each block rescaled by its own adjusted-lr ratio over the
//!   whole matrix's); `p ← p·(1 − lr·wd)`; `p ← p − (lr · adjust(shape)) · U` (the product rounded
//!   to bf16 as torch's `_foreach_mul(U_bf16, lr)` is, then subtracted from the f32 parameter).
//!
//! [`adapter_param_route`]: gen_core_iris::train::adapter_param_route

use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

use gen_core_iris::train::{
    muon_split_scales, MuonAdjustLr, OptimizerKind, OptimizerPlan, OptimizerPrecision, ParamRoute,
    ADAMW_EPSILON, MUON_EPSILON, NEWTON_SCHULZ_COEFFS,
};
use mlx_gen::exec_policy::materialize_all;
use mlx_gen::train::optim::{AdamW8BitState, ADAMW8BIT_DEFAULT_BLOCK_SIZE};
use mlx_gen::{Error, Result};
use mlx_rs::ops::{concatenate_axis, matmul, sqrt, sum_axes};
use mlx_rs::{Array, Dtype};

/// A keyed tensor map (parameters, gradients, EMA, optimizer slots).
pub type Params = HashMap<Rc<str>, Array>;

fn s(v: f64) -> Array {
    Array::from_f32(v as f32)
}

/// Dion's Newton–Schulz orthogonalization of one matrix `g` (any float dtype): bf16 throughout,
/// wide orientation, Frobenius pre-normalisation by `‖X‖ + eps`, five quintic steps. Returns bf16 in
/// `g`'s orientation.
pub fn newton_schulz(g: &Array, eps: f64) -> Result<Array> {
    let sh = g.shape();
    let (rows, cols) = (sh[sh.len() - 2], sh[sh.len() - 1]);
    let mut x = g.as_dtype(Dtype::Bfloat16)?;
    let tall = rows > cols;
    if tall {
        x = x.t();
    }
    // torch `X.norm(dim=(-2,-1))` on bf16 accumulates in f32 and rounds the result to bf16; the
    // f32 `epsilon` tensor is a 0-d operand, so the sum stays bf16.
    let xf = x.as_dtype(Dtype::Float32)?;
    let norm = sqrt(&sum_axes(&xf.square()?, &[-2, -1], true)?)?.as_dtype(Dtype::Bfloat16)?;
    let denom = scale_bf16(&norm, 1.0, eps)?;
    x = x
        .as_dtype(Dtype::Float32)?
        .divide(&denom.as_dtype(Dtype::Float32)?)?
        .as_dtype(Dtype::Bfloat16)?;
    for (a, b, c) in NEWTON_SCHULZ_COEFFS {
        let a_mat = mm_bf16(&x, &x.t())?;
        let bb = add_bf16(
            &scale_bf16(&a_mat, b as f64, 0.0)?,
            &scale_bf16(&mm_bf16(&a_mat, &a_mat)?, c as f64, 0.0)?,
        )?;
        x = add_bf16(&scale_bf16(&x, a as f64, 0.0)?, &mm_bf16(&bb, &x)?)?;
    }
    if tall {
        x = x.t();
    }
    Ok(x)
}

/// torch's bf16-tensor-times-python-scalar (plus an optional scalar offset): computed in f32
/// ("opmath") from the exact bf16 values, rounded once to bf16.
fn scale_bf16(x: &Array, mul: f64, add: f64) -> Result<Array> {
    let y = x.as_dtype(Dtype::Float32)?.multiply(s(mul))?;
    let y = if add != 0.0 { y.add(s(add))? } else { y };
    Ok(y.as_dtype(Dtype::Bfloat16)?)
}

/// A bf16 GEMM with f32 accumulation and one rounding of the result (torch's bf16 `@` on CPU and
/// CUDA). The products of two bf16 values are exact in f32, so promoting the operands and rounding
/// the f32 product is that GEMM up to summation order — and it never touches MLX's CPU bf16 GEMM
/// path, which faults on some transposed narrow shapes.
fn mm_bf16(a: &Array, b: &Array) -> Result<Array> {
    Ok(
        matmul(&a.as_dtype(Dtype::Float32)?, &b.as_dtype(Dtype::Float32)?)?
            .as_dtype(Dtype::Bfloat16)?,
    )
}

/// bf16 + bf16, rounded once.
fn add_bf16(a: &Array, b: &Array) -> Result<Array> {
    Ok(a.as_dtype(Dtype::Float32)?
        .add(&b.as_dtype(Dtype::Float32)?)?
        .as_dtype(Dtype::Bfloat16)?)
}

/// Orthogonalize `u` (`[rows, cols]`), independently per equal row block when `split` is set,
/// each block scaled by its split scale (`_newton_schulz_row_blocks`).
fn orthogonalize(u: &Array, split: Option<usize>, adjust: MuonAdjustLr) -> Result<Array> {
    let Some(n) = split else {
        return newton_schulz(u, MUON_EPSILON);
    };
    let sh = u.shape();
    let (rows, cols) = (sh[0] as usize, sh[1] as usize);
    if !rows.is_multiple_of(n) {
        return Err(Error::Msg(format!(
            "iris muon: a {rows}-row matrix does not split into {n} equal blocks"
        )));
    }
    let block = rows / n;
    let scales = muon_split_scales(adjust, &vec![block; n], cols);
    let parts = u.split(n as i32, 0)?;
    let mut out = Vec::with_capacity(n);
    for (part, scale) in parts.iter().zip(scales) {
        let o = newton_schulz(part, MUON_EPSILON)?;
        // `block * split_scales[i]`: a bf16 tensor times a python float stays bf16.
        out.push(scale_bf16(&o, scale, 0.0)?);
    }
    Ok(concatenate_axis(&out, 0)?)
}

/// One tensor's optimizer slots.
enum Slot {
    Adam {
        m: Array,
        v: Array,
    },
    Adam8Bit(AdamW8BitState),
    Muon {
        momentum: Array,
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
    fn gather(&mut self, key: &str, rows: &Array) -> Result<Array>;
    /// This rank's rows of a full matrix of `key`.
    fn own_rows(&self, key: &str, full: &Array) -> Result<Array>;
}

/// The run's optimizer over a keyed parameter map.
pub struct IrisOptimizer {
    plan: OptimizerPlan,
    precision: OptimizerPrecision,
    slots: HashMap<Rc<str>, Slot>,
    /// Optimizer steps taken (the AdamW bias-correction step `t` after the next increment).
    pub t: u64,
}

impl IrisOptimizer {
    /// Build zero state for `params` with each key's route (FP32 precision).
    pub fn new(
        plan: &OptimizerPlan,
        params: &Params,
        route: impl Fn(&str, usize) -> ParamRoute,
    ) -> Result<Self> {
        Self::new_sharded_with_precision(
            plan,
            params,
            &HashMap::new(),
            OptimizerPrecision::Fp32,
            route,
        )
    }

    /// Build zero state for `params` with explicit [`OptimizerPrecision`] (`SW-7436` / OPT-9).
    pub fn new_with_precision(
        plan: &OptimizerPlan,
        params: &Params,
        precision: OptimizerPrecision,
        route: impl Fn(&str, usize) -> ParamRoute,
    ) -> Result<Self> {
        Self::new_sharded_with_precision(plan, params, &HashMap::new(), precision, route)
    }

    /// [`Self::new`] over a sharded run's parameter **rows**; `full_rows[k]` is the full row count
    /// of a sharded matrix (absent = `params[k]` is the whole tensor).
    pub fn new_sharded(
        plan: &OptimizerPlan,
        params: &Params,
        full_rows: &HashMap<Rc<str>, usize>,
        route: impl Fn(&str, usize) -> ParamRoute,
    ) -> Result<Self> {
        Self::new_sharded_with_precision(plan, params, full_rows, OptimizerPrecision::Fp32, route)
    }

    /// [`Self::new_sharded`] with explicit [`OptimizerPrecision`] (`SW-7436` / OPT-9).
    pub fn new_sharded_with_precision(
        plan: &OptimizerPlan,
        params: &Params,
        full_rows: &HashMap<Rc<str>, usize>,
        precision: OptimizerPrecision,
        route: impl Fn(&str, usize) -> ParamRoute,
    ) -> Result<Self> {
        let mut slots = HashMap::with_capacity(params.len());
        for (k, p) in params {
            let slot = match route(k, p.ndim()) {
                ParamRoute::Frozen => Slot::Frozen,
                ParamRoute::AdamW => match precision {
                    OptimizerPrecision::Fp32 => Slot::Adam {
                        m: Array::zeros::<f32>(p.shape())?,
                        v: Array::zeros::<f32>(p.shape())?,
                    },
                    OptimizerPrecision::Int8 => Slot::Adam8Bit(AdamW8BitState::zeros(
                        p.shape(),
                        ADAMW8BIT_DEFAULT_BLOCK_SIZE,
                    )?),
                },
                ParamRoute::Muon { split } => {
                    if p.ndim() != 2 {
                        return Err(Error::Msg(format!(
                            "iris muon: {k} is not a matrix ({:?})",
                            p.shape()
                        )));
                    }
                    let sh = p.shape();
                    Slot::Muon {
                        momentum: Array::zeros::<f32>(sh)?,
                        split,
                        full: (
                            full_rows.get(k).copied().unwrap_or(sh[0] as usize),
                            sh[1] as usize,
                        ),
                    }
                }
            };
            slots.insert(k.clone(), slot);
        }
        Ok(Self {
            plan: plan.clone(),
            precision,
            slots,
            t: 0,
        })
    }

    pub fn kind(&self) -> OptimizerKind {
        self.plan.kind
    }

    pub fn precision(&self) -> OptimizerPrecision {
        self.precision
    }

    /// Total optimizer moment bytes currently stored in this optimizer.
    pub fn state_bytes(&self) -> u64 {
        self.slots
            .values()
            .map(|slot| match slot {
                Slot::Adam { m, v } => (m.size() + v.size()) as u64 * 4,
                Slot::Adam8Bit(st) => st.state_bytes(),
                Slot::Muon { momentum, .. } => momentum.size() as u64 * 4,
                Slot::Frozen => 0,
            })
            .sum()
    }

    /// Whether `key` is updated (not frozen).
    pub fn is_trained(&self, key: &str) -> bool {
        !matches!(self.slots.get(key), Some(Slot::Frozen) | None)
    }

    /// One optimizer step at learning rate `lr` over (clipped) `grads`, in place.
    pub fn step(&mut self, params: &mut Params, grads: &Params, lr: f64) -> Result<()> {
        self.step_sharded(params, grads, lr, None)
    }

    /// [`Self::step`] over a sharded run's rows: AdamW, the momentum and the weight decay are
    /// elementwise on the rows; each Muon update is orthogonalized whole through `shards`.
    pub fn step_sharded(
        &mut self,
        params: &mut Params,
        grads: &Params,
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
        let mut keys: Vec<Rc<str>> = params.keys().cloned().collect();
        keys.sort();
        let mut touched: Vec<Rc<str>> = Vec::with_capacity(keys.len());
        for k in keys {
            let Some(slot) = self.slots.get_mut(&k) else {
                return Err(Error::Msg(format!("iris optimizer: no state for {k}")));
            };
            if matches!(slot, Slot::Frozen) {
                continue;
            }
            let g = grads
                .get(&k)
                .ok_or_else(|| Error::Msg(format!("iris optimizer: no gradient for {k}")))?
                .as_dtype(Dtype::Float32)?;
            let p = params[&k].clone();
            let new_p = match slot {
                Slot::Frozen => unreachable!(),
                Slot::Adam { m, v } => {
                    let p = if wd != 0.0 {
                        p.multiply(s(1.0 - lr * wd))?
                    } else {
                        p
                    };
                    *m = m.multiply(s(b1))?.add(&g.multiply(s(1.0 - b1))?)?;
                    *v = v
                        .multiply(s(b2))?
                        .add(&g.square()?.multiply(s(1.0 - b2))?)?;
                    let denom = sqrt(&*v)?.divide(s(bc2.sqrt()))?.add(s(eps))?;
                    p.subtract(&m.divide(&denom)?.multiply(s(lr / bc1))?)?
                }
                Slot::Adam8Bit(st) => st.step_update(&p, &g, self.t, lr, b1, b2, eps, wd)?,
                Slot::Muon {
                    momentum,
                    split,
                    full,
                } => {
                    *momentum = momentum.multiply(s(mu))?.add(&g)?;
                    let u = if self.plan.muon_nesterov {
                        momentum.multiply(s(mu))?.add(&g)?
                    } else {
                        momentum.clone()
                    };
                    let u = match shards.as_deref_mut() {
                        None => orthogonalize(&u.as_dtype(Dtype::Bfloat16)?, *split, adjust)?,
                        Some(sh) => {
                            let whole = sh.gather(&k, &u)?;
                            let o =
                                orthogonalize(&whole.as_dtype(Dtype::Bfloat16)?, *split, adjust)?;
                            sh.own_rows(&k, &o)?
                        }
                    };
                    let adjusted = lr * adjust.ratio(full.0, full.1);
                    let p = p.multiply(s(1.0 - lr * wd))?;
                    let step = scale_bf16(&u, adjusted, 0.0)?;
                    p.subtract(&step.as_dtype(Dtype::Float32)?)?
                }
            };
            params.insert(k.clone(), new_p);
            touched.push(k);
        }
        // Materialize parameters + state so the lazy graph never spans steps.
        let mut refs: Vec<&Array> = Vec::with_capacity(touched.len() * 5);
        for k in &touched {
            refs.push(&params[k]);
            match &self.slots[k] {
                Slot::Adam { m, v } => {
                    refs.push(m);
                    refs.push(v);
                }
                Slot::Adam8Bit(st) => refs.extend(st.arrays()),
                Slot::Muon { momentum, .. } => refs.push(momentum),
                Slot::Frozen => {}
            }
        }
        for chunk in refs.chunks(256) {
            materialize_all(chunk.iter().copied())?;
        }
        Ok(())
    }

    /// Every state tensor under its checkpoint key (`‹key›::m`, `‹key›::v`, `‹key›::momentum`, or
    /// `‹key›::{m_q,m_scale,v_q,v_scale}` for 8-bit AdamW) plus the step counter `__t`.
    pub fn state_tensors(&self) -> Vec<(String, Array)> {
        let mut out = vec![("__t".to_string(), Array::from_slice(&[self.t as f32], &[1]))];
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
        // Name order: a sharded checkpoint gathers these collectively, so every rank must visit
        // them in the same sequence (the slot map's iteration order is per-process).
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Restore state written by [`state_tensors`](Self::state_tensors) into this (identically
    /// routed) optimizer.
    pub fn load_state(&mut self, tensors: &HashMap<String, Array>) -> Result<()> {
        let t = tensors
            .get("__t")
            .ok_or_else(|| Error::Msg("iris optimizer state: missing __t".into()))?;
        self.t = t.as_dtype(Dtype::Float32)?.item::<f32>() as u64;
        for (k, slot) in self.slots.iter_mut() {
            let need = |suffix: &str| -> Result<Array> {
                tensors
                    .get(&format!("{k}::{suffix}"))
                    .cloned()
                    .ok_or_else(|| {
                        Error::Msg(format!(
                        "iris optimizer state: missing {k}::{suffix} (the checkpoint was written \
                         by a differently routed or differently precisioned optimizer)"
                    ))
                    })
            };
            match slot {
                Slot::Adam { m, v } => {
                    *m = need("m")?;
                    *v = need("v")?;
                }
                Slot::Adam8Bit(st) => {
                    let raw = |suffix: &str| -> Result<&Array> {
                        tensors.get(&format!("{k}::{suffix}")).ok_or_else(|| {
                            Error::Msg(format!(
                                "iris optimizer state: missing {k}::{suffix} (checkpoint is not \
                                 8-bit AdamW or was written by a differently routed optimizer)"
                            ))
                        })
                    };
                    st.load_arrays(raw("m_q")?, raw("m_scale")?, raw("v_q")?, raw("v_scale")?)?;
                }
                Slot::Muon { momentum, .. } => *momentum = need("momentum")?,
                Slot::Frozen => {}
            }
        }
        Ok(())
    }

    /// Save the state to a safetensors file.
    pub fn save(&self, path: &Path) -> Result<()> {
        let tensors = self.state_tensors();
        Array::save_safetensors(
            tensors.iter().map(|(k, v)| (k.as_str(), v)),
            None::<&HashMap<String, String>>,
            path,
        )?;
        Ok(())
    }
}

/// `clip_grad_norm_(params, max_norm)`: the global L2 norm over every gradient (f32) and the
/// clipped map. Returns `(total_norm, clipped)`.
pub fn clip_grads(grads: Params, max_norm: f64) -> Result<(f64, Params)> {
    let mut total = Array::from_f32(0.0);
    let mut keys: Vec<Rc<str>> = grads.keys().cloned().collect();
    keys.sort();
    for k in &keys {
        let g = grads[k].as_dtype(Dtype::Float32)?;
        let axes: Vec<i32> = (0..g.ndim() as i32).collect();
        total = total.add(&sum_axes(&g.square()?, &axes[..], false)?)?;
    }
    let total = super::scalar_f32(&sqrt(&total)?)? as f64;
    let coef = gen_core_iris::train::clip_coefficient(max_norm, total);
    let c = s(coef);
    let mut out = HashMap::with_capacity(grads.len());
    for (k, g) in grads {
        out.insert(k, g.as_dtype(Dtype::Float32)?.multiply(&c)?);
    }
    Ok((total, out))
}

/// `EMA.update`: `e ← decay·e + (1 − decay)·p` for every key of `ema`.
pub fn ema_update(ema: &mut Params, params: &Params, decay: f64) -> Result<()> {
    let keys: Vec<Rc<str>> = ema.keys().cloned().collect();
    for k in &keys {
        let p = params
            .get(k)
            .ok_or_else(|| Error::Msg(format!("iris ema: no parameter {k}")))?;
        let e = ema[k]
            .multiply(s(decay))?
            .add(&p.multiply(s(1.0 - decay))?)?;
        ema.insert(k.clone(), e);
    }
    let refs: Vec<&Array> = ema.values().collect();
    for chunk in refs.chunks(256) {
        materialize_all(chunk.iter().copied())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core_iris::train::full_param_route;

    #[test]
    fn opt9_mlx_iris_full_finetune_int8_adamw_converges_saves_resumes_and_exports() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-snapshot/iris");
        let cfg = gen_core_iris::IrisConfig::from_dir(&dir).unwrap().model;
        let build_params =
            || -> Params { super::super::model::random_init(&cfg, 7, false).unwrap() };
        let mut p_fp32 = build_params();
        let mut p_int8 = build_params();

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
        let mut opt_int8 =
            IrisOptimizer::new_with_precision(&plan, &p_int8, OptimizerPrecision::Int8, route)
                .unwrap();
        assert_eq!(opt_fp32.precision(), OptimizerPrecision::Fp32);
        assert_eq!(opt_int8.precision(), OptimizerPrecision::Int8);

        let fp32_bytes = opt_fp32.state_bytes();
        let int8_bytes = opt_int8.state_bytes();
        assert!(
            fp32_bytes > int8_bytes * 3,
            "expected >3x moment compression across MLX Iris backbone, got fp32={fp32_bytes} int8={int8_bytes}"
        );

        let targets: Params = p_int8
            .iter()
            .map(|(k, v)| (k.clone(), v.add(Array::from_f32(0.25)).unwrap()))
            .collect();
        let trained_keys: std::collections::HashSet<Rc<str>> = p_int8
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
                let d = v.subtract(&targets[k]).unwrap();
                let sq = d.square().unwrap().sum(None).unwrap();
                materialize_all([&sq]).unwrap();
                sum += sq.item::<f32>() as f64;
                count += v.size();
            }
            (0.5 * sum / count as f64) as f32
        };

        let init_loss = loss_of(&p_int8);
        for _ in 0..15 {
            let grads_of = |params: &Params| -> Params {
                params
                    .iter()
                    .map(|(k, v)| (k.clone(), v.subtract(&targets[k]).unwrap()))
                    .collect()
            };
            let g_fp32 = grads_of(&p_fp32);
            let g_int8 = grads_of(&p_int8);
            opt_fp32.step(&mut p_fp32, &g_fp32, plan.lr).unwrap();
            opt_int8.step(&mut p_int8, &g_int8, plan.lr).unwrap();
        }
        let final_int8_loss = loss_of(&p_int8);
        let final_fp32_loss = loss_of(&p_fp32);
        assert!(
            final_int8_loss < init_loss * 0.1,
            "MLX Iris 8-bit AdamW failed to converge: init={init_loss} final={final_int8_loss} fp32={final_fp32_loss}"
        );

        // Save/restore round-trip + explicit cross-precision mismatch refusal.
        let tmp = tempfile::tempdir().unwrap();
        let ckpt_int8 = tmp.path().join("optim_int8.safetensors");
        opt_int8.save(&ckpt_int8).unwrap();
        let (loaded_int8, _) = mlx_gen::weights::load_safetensors_on_cpu(&ckpt_int8).unwrap();
        mlx_rs::transforms::eval_pending_loads(loaded_int8.values()).unwrap();

        let saved_fp32: HashMap<String, Array> = opt_fp32.state_tensors().into_iter().collect();
        let mut fresh_int8 =
            IrisOptimizer::new_with_precision(&plan, &p_int8, OptimizerPrecision::Int8, route)
                .unwrap();
        fresh_int8.load_state(&loaded_int8).unwrap();
        assert_eq!(fresh_int8.t, opt_int8.t);
        assert!(fresh_int8.load_state(&saved_fp32).is_err());

        let mut fresh_fp32 = IrisOptimizer::new(&plan, &p_fp32, route).unwrap();
        assert!(fresh_fp32.load_state(&loaded_int8).is_err());

        // Portable full-checkpoint safetensors export.
        let export_path = tmp.path().join("model.safetensors");
        Array::save_safetensors(
            p_int8.iter().map(|(k, v)| (k.as_ref(), v)),
            None::<&HashMap<String, String>>,
            &export_path,
        )
        .unwrap();
        let (reloaded, _) = mlx_gen::weights::load_safetensors_on_cpu(&export_path).unwrap();
        mlx_rs::transforms::eval_pending_loads(reloaded.values()).unwrap();
        assert_eq!(reloaded.len(), p_int8.len());
        for (k, v) in &reloaded {
            assert!(
                v.is_finite().unwrap().all(None).unwrap().item::<bool>(),
                "non-finite exported MLX weight for {k}"
            );
        }
    }
}
