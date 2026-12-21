//! The frozen MOSS graph. The small geometry constructor is private to numerical tests.
use candle_gen::candle_core::{DType, Device, IndexOp, Tensor};
use candle_gen::candle_layers::attention::{
    AttentionOp, AttnInputs, AttnPerturbation, AttnPolicy, PagSpan,
};
use candle_gen::candle_nn::{self, Module};
use candle_gen::elementwise::{add_scaled, AddScale};
use candle_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan, NagTextShift};
use candle_gen::gen_core::{CancelFlag, NagConfig};
use candle_gen::rope::{RopeLayout, RopeMath, RopeSpec};
use candle_gen::train::projection::FrozenProjectionPack;
use candle_gen::weights::Weights;
use candle_gen::{CandleError, Result};
use gen_core_moss_image::moss_image::{MossImageConfig, PEFT_KEY_PREFIX};
use std::collections::BTreeSet;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    pub dim: usize,
    pub ffn: usize,
    pub heads: usize,
    pub layers: usize,
    pub text: usize,
    pub freq: usize,
    pub channels: usize,
}
impl From<&MossImageConfig> for Geometry {
    fn from(c: &MossImageConfig) -> Self {
        Self {
            dim: c.dim,
            ffn: c.ffn_dim,
            heads: c.num_heads,
            layers: c.num_layers,
            text: c.text_dim,
            freq: c.freq_dim,
            channels: c.latent_channels,
        }
    }
}

pub(crate) fn check_cancel(cancel: &CancelFlag) -> Result<()> {
    if cancel.is_cancelled() {
        Err(CandleError::Canceled)
    } else {
        Ok(())
    }
}

thread_local! {
    static REQUEST_ATTN_SCORES_BUDGET: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Scope an explicit attention score-element budget for Candle MOSS-Image DiT attention.
pub(crate) fn with_attention_budget<T>(budget: Option<usize>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<usize>);
    impl Drop for Guard {
        fn drop(&mut self) {
            REQUEST_ATTN_SCORES_BUDGET.set(self.0);
        }
    }
    let clamped = budget.map(|b| b.min(candle_gen::ATTN_SCORES_BUDGET));
    let previous = REQUEST_ATTN_SCORES_BUDGET.replace(clamped);
    let _guard = Guard(previous);
    f()
}

fn active_attn_scores_budget() -> usize {
    REQUEST_ATTN_SCORES_BUDGET
        .get()
        .unwrap_or(candle_gen::ATTN_SCORES_BUDGET)
}

pub(super) fn ordinary_time_silu(x: &Tensor) -> Result<Tensor> {
    // Reuse the edit graph's author nn.SiLU boundary only for BF16.
    // Other dtype arithmetic remains unchanged.
    if x.dtype() == DType::BF16 {
        edit::silu(x)
    } else {
        Ok(candle_nn::ops::silu(x)?)
    }
}

#[derive(Clone)]
struct LowRank {
    down: Tensor,
    up: Tensor,
    scale: f64,
}
impl LowRank {
    fn load(a: &Weights, name: &str, input: usize, output: usize) -> Result<Self> {
        // The two published key conventions. The PEFT file is BF16 and carries no alpha tensor:
        // its alpha equals its rank.
        let peft = format!("{PEFT_KEY_PREFIX}{name}");
        let (prefix, down, up, alpha) = if a.contains(&format!("{peft}.lora_A.weight")) {
            let down = a
                .require(&format!("{peft}.lora_A.weight"))?
                .to_dtype(DType::F32)?;
            let up = a
                .require(&format!("{peft}.lora_B.weight"))?
                .to_dtype(DType::F32)?;
            (peft, down, up, None)
        } else {
            let prefix = format!("diffusion_model.{name}");
            let down = a.require(&format!("{prefix}.lora_down.weight"))?;
            let up = a.require(&format!("{prefix}.lora_up.weight"))?;
            let alpha = a
                .require(&format!("{prefix}.alpha"))?
                .flatten_all()?
                .to_vec1::<f32>()?;
            (prefix, down, up, Some(alpha))
        };
        let rank = down.dim(0)?;
        if down.dims() != [rank, input]
            || up.dims() != [output, rank]
            || alpha
                .as_ref()
                .is_some_and(|alpha| alpha.len() != 1 || !alpha[0].is_finite())
            || rank == 0
            || down.dtype() != DType::F32
            || up.dtype() != DType::F32
        {
            return Err(CandleError::Msg(format!(
                "MOSS invalid low rank projection {prefix}"
            )));
        }
        Ok(LowRank {
            down,
            up,
            scale: alpha.map_or(1.0, |alpha| f64::from(alpha[0]) / rank as f64),
        })
    }
    fn bytes(&self) -> u64 {
        [&self.down, &self.up]
            .iter()
            .map(|t| (t.elem_count() * t.dtype().size_in_bytes()) as u64)
            .sum()
    }
    fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            down: self.down.to_device(device)?,
            up: self.up.to_device(device)?,
            scale: self.scale,
        })
    }
}
#[derive(Clone)]
struct Linear {
    base: candle_nn::Linear,
    low_rank: Option<LowRank>,
    residuals: Vec<crate::adapters::Residual>,
    residuals_frozen: bool,
    /// Round adapter residuals to the base dtype. Set outside the blocks, where an FP32 sum would
    /// widen the time modulation and with it the arithmetic of every block.
    residuals_in_base_dtype: bool,
    /// Round the low-rank delta to the base dtype and add it there, as the published edit and
    /// four-step loaders do. Distillation modes choose through
    /// `MossImageAcceleration::rounds_lora_residual`; otherwise the sum is promoted to FP32.
    low_rank_in_base_dtype: bool,
    /// The frozen edit adapter, stacked on any published distillation LoRA in `low_rank`. Its delta
    /// is always rounded to the base dtype and added there, as the published edit loader does.
    edit_low_rank: Option<LowRank>,
    edit_fused_bias: bool,
}
impl Linear {
    fn load_vb(
        vb: &candle_nn::VarBuilder<'_>,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<Self> {
        let weight = vb.get((output, input), &format!("{name}.weight"))?;
        let bias = if bias {
            Some(vb.get(output, &format!("{name}.bias"))?)
        } else {
            None
        };
        Ok(Self {
            base: candle_nn::Linear::new(weight, bias),
            low_rank: None,
            residuals: Vec::new(),
            residuals_frozen: false,
            residuals_in_base_dtype: false,
            low_rank_in_base_dtype: false,
            edit_low_rank: None,
            edit_fused_bias: false,
        })
    }
    fn from_weight_tensor(weight: Tensor) -> Self {
        Self {
            base: candle_nn::Linear::new(weight, None),
            low_rank: None,
            residuals: Vec::new(),
            residuals_frozen: false,
            residuals_in_base_dtype: false,
            low_rank_in_base_dtype: false,
            edit_low_rank: None,
            edit_fused_bias: false,
        }
    }
    fn load(
        w: &Weights,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
        adapter: Option<&Weights>,
        consumed: &mut BTreeSet<String>,
    ) -> Result<Self> {
        let weight_name = format!("{name}.weight");
        let base = w.linear(name, bias)?;
        if base.weight_dims()? != (output, input) {
            return Err(CandleError::Msg(format!("MOSS shape {weight_name}")));
        }
        consumed.insert(weight_name);
        if let Some(b) = base.bias() {
            let key = format!("{name}.bias");
            if b.dims() != [output] {
                return Err(CandleError::Msg(format!("MOSS shape {key}")));
            }
            consumed.insert(key);
        }
        let low_rank = adapter
            .map(|a| LowRank::load(a, name, input, output))
            .transpose()?;
        Ok(Self {
            base,
            low_rank,
            residuals: Vec::new(),
            residuals_frozen: false,
            residuals_in_base_dtype: false,
            low_rank_in_base_dtype: false,
            edit_low_rank: None,
            edit_fused_bias: false,
        })
    }
    fn prepare_frozen_group(layers: &mut [&mut Self]) -> Result<Option<FrozenProjectionPack>> {
        if layers.iter().any(|l| {
            l.base.is_native()
                || l.low_rank.is_some()
                || l.edit_low_rank.is_some()
                || l.edit_fused_bias
                || (l.dtype() == DType::BF16 && l.base.device().is_cpu())
        }) {
            return Ok(None);
        }
        let mut facades = layers
            .iter()
            .map(|l| {
                let (out, input) = l.base.weight_dims()?;
                Ok(candle_gen::quant::AdaptLinear::from_dense(
                    l.base.clone(),
                    input,
                    out,
                ))
            })
            .collect::<candle_gen::candle_core::Result<Vec<_>>>()?;
        let pack =
            FrozenProjectionPack::prepare_adapt(&mut facades.iter_mut().collect::<Vec<_>>())?;
        if pack.is_some() {
            for (layer, facade) in layers.iter_mut().zip(&facades) {
                layer.base = facade.dense_base().unwrap().clone();
            }
        }
        Ok(pack)
    }

    fn forward_frozen_group(
        pack: &FrozenProjectionPack,
        x: &Tensor,
        layers: &[&Self],
    ) -> Result<Vec<Tensor>> {
        let facades = layers
            .iter()
            .map(|l| {
                let (out, input) = l.base.weight_dims()?;
                Ok(candle_gen::quant::AdaptLinear::from_dense(
                    l.base.clone(),
                    input,
                    out,
                ))
            })
            .collect::<candle_gen::candle_core::Result<Vec<_>>>()?;
        pack.forward_adapt(x, &facades.iter().collect::<Vec<_>>())?
            .into_iter()
            .zip(layers)
            .map(|(y, l)| l.apply_residuals(x, y))
            .collect()
    }

    fn dtype(&self) -> DType {
        self.base.weight_dtype()
    }
    fn base_weight_bytes(&self) -> u64 {
        let base = if self.base.is_native() {
            0
        } else {
            candle_gen::train::block_swap::linear_bytes(&self.base)
        };
        base.saturating_add(self.low_rank.as_ref().map_or(0, LowRank::bytes))
            .saturating_add(self.edit_low_rank.as_ref().map_or(0, LowRank::bytes))
    }
    fn offload_base_to_host(&mut self) -> Result<()> {
        if !self.base.is_native() {
            self.base = candle_gen::train::block_swap::linear_to_device(&self.base, &Device::Cpu)?;
        }
        for lr in [&mut self.low_rank, &mut self.edit_low_rank]
            .into_iter()
            .flatten()
        {
            *lr = lr.to_device(&Device::Cpu)?;
        }
        Ok(())
    }
    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        let base = if self.base.is_native() {
            self.base.clone()
        } else {
            candle_gen::train::block_swap::linear_to_device(&self.base, device)?
        };
        let low_rank = self
            .low_rank
            .as_ref()
            .map(|lr| lr.to_device(device))
            .transpose()?;
        Ok(Self {
            base,
            low_rank,
            residuals: self.residuals.clone(),
            residuals_frozen: self.residuals_frozen,
            residuals_in_base_dtype: self.residuals_in_base_dtype,
            low_rank_in_base_dtype: self.low_rank_in_base_dtype,
            edit_low_rank: self
                .edit_low_rank
                .as_ref()
                .map(|lr| lr.to_device(device))
                .transpose()?,
            edit_fused_bias: self.edit_fused_bias,
        })
    }
    fn base_forward(&self, x: &Tensor) -> Result<Tensor> {
        // Candle's CPU matmul has no BF16 kernel. This explicit FP32 accumulation over the
        // already-rounded BF16 operands, followed by BF16 rounding, is the CPU numerical oracle.
        // Editing also widens biased GPU projections until after bias addition: the frozen
        // source rounds its fused linear once, not once before and again after the bias.
        if !self.base.is_native()
            && self.dtype() == DType::BF16
            && (x.device().is_cpu() || (self.edit_fused_bias && self.base.bias().is_some()))
        {
            let linear = candle_nn::Linear::new(
                self.base.try_weight()?.to_dtype(DType::F32)?,
                self.base
                    .bias()
                    .map(|b| b.to_dtype(DType::F32))
                    .transpose()?,
            );
            Ok(linear
                .forward(&x.to_dtype(DType::F32)?)?
                .to_dtype(DType::BF16)?)
        } else {
            Ok(self.base.forward(x)?)
        }
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.apply_residuals(x, self.forward_dmd(x, None)?)
    }
    /// The three projections of one activation. Checkpoint-native (INT8) bases rotate and quantize
    /// it once; everything else is the separate [`Self::forward`] calls.
    fn forward_shared(layers: [&Self; 3], x: &Tensor) -> Result<[Tensor; 3]> {
        let [q, k, v] = layers;
        if layers
            .iter()
            .any(|l| !l.base.is_native() || l.dtype() != q.dtype())
            || x.track_op()
        {
            return Ok([q.forward(x)?, k.forward(x)?, v.forward(x)?]);
        }
        let bases = layers.map(|l| &l.base);
        let mut bases =
            candle_nn::Linear::forward_shared_input(&bases, &x.to_dtype(q.dtype())?)?.into_iter();
        let mut next =
            |l: &Self| -> Result<Tensor> { l.apply_residuals(x, l.forward_dmd(x, bases.next())?) };
        Ok([next(q)?, next(k)?, next(v)?])
    }
    fn apply_residuals(&self, x: &Tensor, mut output: Tensor) -> Result<Tensor> {
        let base_dtype = output.dtype();
        for residual in &self.residuals {
            let frozen;
            let residual = if self.residuals_frozen {
                frozen = residual.detached();
                &frozen
            } else {
                residual
            };
            if let Some(value) = residual.forward(x)? {
                output = output.to_dtype(DType::F32)?.add(&value)?;
            }
        }
        if self.residuals_in_base_dtype {
            output = output.to_dtype(base_dtype)?;
        }
        Ok(output)
    }
    /// The base projection (`base`, when the caller already ran it) plus the published low-rank
    /// delta, then the edit adapter's delta when one is installed.
    fn forward_dmd(&self, x: &Tensor, base: Option<Tensor>) -> Result<Tensor> {
        let base = match base {
            Some(base) => base,
            None => self.base_forward(&x.to_dtype(self.dtype())?)?,
        };
        let base = match &self.low_rank {
            Some(a) => add_low_rank(x, base, a, self.low_rank_in_base_dtype)?,
            None => base,
        };
        match &self.edit_low_rank {
            Some(a) => add_low_rank(x, base, a, true),
            None => Ok(base),
        }
    }
}

/// `base` plus one low-rank delta of `x`: rounded to the base dtype and added there when
/// `in_base_dtype`, otherwise computed and summed in FP32.
fn add_low_rank(x: &Tensor, base: Tensor, a: &LowRank, in_base_dtype: bool) -> Result<Tensor> {
    if in_base_dtype {
        let project = |input: &Tensor, weight: &Tensor| -> Result<Tensor> {
            let dtype = weight.dtype();
            let input = input.to_dtype(dtype)?;
            if input.device().is_cpu() && dtype == DType::BF16 {
                Ok(candle_nn::Linear::new(weight.to_dtype(DType::F32)?, None)
                    .forward(&input.to_dtype(DType::F32)?)?
                    .to_dtype(dtype)?)
            } else {
                Ok(candle_nn::Linear::new(weight.clone(), None).forward(&input)?)
            }
        };
        let residual = project(&project(x, &a.down)?, &a.up)?;
        // `base + (residual * scale).to_dtype(base)`: without the full-size FP32 scaled
        // copy and its cast, which cost more than the two low-rank products.
        return Ok(add_scaled(
            &base,
            &residual,
            AddScale::Scalar(a.scale),
            residual.dtype(),
            base.dtype(),
        )?);
    }
    let low = candle_nn::Linear::new(a.down.clone(), None).forward(&x.to_dtype(DType::F32)?)?;
    let low = candle_nn::Linear::new(a.up.clone(), None).forward(&low)?;
    Ok(add_scaled(
        &base,
        &low,
        AddScale::Scalar(a.scale),
        DType::F32,
        DType::F32,
    )?)
}

#[derive(Clone)]
struct Norm(Tensor);
impl Norm {
    fn load_vb(vb: &candle_nn::VarBuilder<'_>, name: &str, dim: usize) -> Result<Self> {
        Ok(Self(vb.get(dim, &format!("{name}.weight"))?))
    }
    fn bytes(&self) -> u64 {
        candle_gen::train::block_swap::tensor_bytes(&self.0)
    }
    fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self(self.0.to_device(device)?))
    }
    fn load(w: &Weights, name: &str, dim: usize, keys: &mut BTreeSet<String>) -> Result<Self> {
        let key = format!("{name}.weight");
        let t = w.require(&key)?;
        if t.dims() != [dim] {
            return Err(CandleError::Msg(format!("MOSS norm shape {key}")));
        }
        keys.insert(key);
        Ok(Self(t))
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let composable = self.composable(&[x]);
        if !composable {
            // `forward_composable`'s untracked inference arm in one launch: FP32 RMS, the cast back
            // to `x`'s dtype, then the weight in the promoted dtype.
            use candle_gen::modulate::adaln_chain_scale_only;
            let dtype = self.out_dtype(x.dtype());
            let (lead, width) = (x.elem_count() / self.0.dim(0)?, self.0.dim(0)?);
            let spec = Self::rms_chain()
                .cast_through(x.dtype())
                .modulate_in(dtype)
                .direct_scale();
            return Ok(adaln_chain_scale_only(
                &x.reshape((1, lead, width))?,
                &spec,
                &self.0.to_dtype(dtype)?.reshape((1, 1, width))?,
            )?
            .reshape(x.shape())?);
        }
        self.forward_composable(x)
    }

    /// Whether a training, comparison or gradient-carrying call must keep the composable chain.
    fn composable(&self, operands: &[&Tensor]) -> bool {
        candle_gen::train::policy::legacy_e1()
            || candle_gen::train::comparison::active_stage().is_some()
            || candle_gen::candle_core::backprop::grad_do_not_detach()
            || self.0.track_op()
            || operands.iter().any(|t| t.track_op())
    }

    /// The untracked inference RMS norm: `/ rms` under `reference_math()`, else `* recip(rms)`.
    fn rms_chain<'a>() -> candle_gen::modulate::AdaLnChain<'a> {
        if candle_gen::train::profile::reference_math() {
            candle_gen::modulate::AdaLnChain::rms(1e-6)
        } else {
            candle_gen::modulate::AdaLnChain::rms_recip(1e-6)
        }
    }

    fn forward_composable(&self, x: &Tensor) -> Result<Tensor> {
        // The comparison's legacy arm is the pre-epic composable operator sequence
        // (bfc367a631^), including its activation/FP32-island rounding below.
        let normalized = if candle_gen::train::policy::legacy_e1() {
            candle_gen::train::profile::cohort_reuse("moss:comparison-legacy-rms");
            if candle_gen::train::comparison::active_stage().is_some() {
                candle_gen::train::profile::cohort_reuse("comparison:e1-norm:legacy");
            }
            let f = x.to_dtype(DType::F32)?;
            f.broadcast_mul(
                &((f.sqr()?.mean_keepdim(candle_gen::candle_core::D::Minus1)? + 1e-6)?
                    .sqrt()?
                    .recip()?),
            )?
        } else {
            if candle_gen::train::comparison::active_stage().is_some() {
                candle_gen::train::profile::cohort_reuse("moss:comparison-shared-rms");
            }
            candle_gen::train::norm::rms_normalize_f32(x, 1e-6)?
        };
        // PyTorch promotes the normalized activation when the norm weight is an FP32 island.
        let dtype = if x.dtype() == DType::F32 || self.0.dtype() == DType::F32 {
            DType::F32
        } else {
            x.dtype()
        };
        Ok(normalized
            .to_dtype(x.dtype())?
            .to_dtype(dtype)?
            .broadcast_mul(&self.0.to_dtype(dtype)?)?)
    }

    /// The dtype [`Norm::forward`] returns for an `x` of `x_dtype` (f32 when `x` or the weight is).
    fn out_dtype(&self, x_dtype: DType) -> DType {
        if x_dtype == DType::F32 || self.0.dtype() == DType::F32 {
            DType::F32
        } else {
            x_dtype
        }
    }

    /// `modulate(forward(x).to_dtype(m), scale.to_dtype(m), shift.to_dtype(m)).to_dtype(out)` —
    /// this RMSNorm then the AdaLN modulation in the promoted dtype `m` — through the shared fused
    /// AdaLN (SW-6129). The untracked inference norm is `normalize_composable` (f32
    /// `sum_keepdim / width`, `+ eps`, `sqrt`, then `/ rms` under `reference_math()` else
    /// `* recip(rms)`), cast to `x`'s dtype, cast to the weight-promoted dtype, `· weight` there:
    /// `AdaLnChain::rms` / `rms_recip(1e-6).cast_through(x).with_post_weight(w)` op for op, then
    /// modulated in `m` and cast to `out`. The comparison / legacy-E1 arms, a graph-retaining
    /// backward, or any gradient-tracked operand keep [`Norm::forward`] and the composable modulate.
    fn norm_modulate(
        &self,
        x: &Tensor,
        scale: &Tensor,
        shift: &Tensor,
        m: DType,
        out: DType,
    ) -> Result<Tensor> {
        if self.composable(&[x, scale, shift]) {
            return Ok(candle_gen::modulate::modulate(
                &self.forward(x)?.to_dtype(m)?,
                &scale.to_dtype(m)?,
                &shift.to_dtype(m)?,
            )?
            .to_dtype(out)?);
        }
        use candle_gen::modulate::adaln_chain;
        let weight = self.0.to_dtype(self.out_dtype(x.dtype()))?;
        let spec = Self::rms_chain()
            .cast_through(x.dtype())
            .with_post_weight(&weight)
            .modulate_in(m)
            .output(out);
        Ok(adaln_chain(
            x,
            &spec,
            &scale.to_dtype(m)?,
            &shift.to_dtype(m)?,
        )?)
    }
}
pub(crate) fn situ(hidden: &Tensor, gate: &Tensor) -> Result<Tensor> {
    Ok(candle_gen::elementwise::situ(hidden, gate)?)
}

/// `x + y * m` for a gated residual, each op in the dtype PyTorch promotes its operands to.
fn gated_residual(x: &Tensor, y: &Tensor, m: &Tensor) -> Result<Tensor> {
    let product = promoted(y.dtype(), m.dtype());
    let out = promoted(x.dtype(), product);
    Ok(add_scaled(x, y, AddScale::Row(m), product, out)?)
}
fn promoted(a: DType, b: DType) -> DType {
    if a == DType::F32 || b == DType::F32 {
        DType::F32
    } else {
        a
    }
}

/// Source FP32 frequency construction, coordinates and sin/cos, then activation cast.
pub(crate) fn rope(
    height: usize,
    width: usize,
    text: usize,
    head_dim: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let bands = head_dim / 8;
    let frequencies: Vec<f32> = (0..bands)
        .map(|i| 1.0 / 10000_f32.powf(i as f32 / bands as f32))
        .collect();
    let mut values = Vec::with_capacity((height * width + text) * head_dim);
    for n in 0..height * width + text {
        let coordinate = if n < height * width {
            [
                0.0,
                text as f32,
                n.div_euclid(width) as f32 - (height - 1) as f32 / 2.0,
                (n % width) as f32 - (width - 1) as f32 / 2.0,
            ]
        } else {
            [0.0, (n - height * width) as f32, 0.0, 0.0]
        };
        for trig in 0..2 {
            for c in coordinate {
                for f in &frequencies {
                    let p = c * f;
                    values.push(if trig == 0 { p.sin() } else { p.cos() });
                }
            }
        }
    }
    Ok(Tensor::from_vec(values, (1, height * width + text, head_dim), device)?.to_dtype(dtype)?)
}
/// MOSS-Image's RoPE convention: rotate-half pairs on `[B, S, H, D]`, products and sums in the
/// activation dtype (the source multiplication promotes a BF16 rope when a widened DMD Q/K enters).
const MOSS_ROPE: RopeSpec = RopeSpec::split_half(RopeLayout::Bshd).with_math(RopeMath::Native);

/// `x·cos + rotate_half(x)·sin` with the `[1, S, D]` `[sin | cos]` table (each half duplicated across
/// both lane halves): the shared [`candle_gen::rope::apply_rope`] (SW-6129) on the two half-width
/// views — the fused strided kernel on CUDA, and everywhere else the shared reference chain,
/// bit-identical to the duplicate / cast / rotate-half chain this used to carry.
fn rotate(x: &Tensor, rope: &Tensor) -> Result<Tensor> {
    let half = x.dim(3)? / 2;
    let sin = rope.narrow(2, 0, half)?;
    let cos = rope.narrow(2, half, half)?;
    Ok(candle_gen::rope::apply_rope(x, &cos, &sin, &MOSS_ROPE)?)
}
/// `[B, S, D]` -> rotated `[B, H, S, W]` heads in the value dtype, the source's SDPA operand dtype.
fn rotated_heads(x: &Tensor, value_dtype: DType, r: &Tensor, heads: usize) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    Ok(rotate(&x.reshape((b, s, heads, d / heads))?, r)?
        .transpose(1, 2)?
        .to_dtype(value_dtype)?)
}
fn pack_qk_operands(q: &Tensor, k: &Tensor) -> Result<(Tensor, Tensor)> {
    // CUDA batched GEMM needs packed heads. BF16 -> FP32 already packs these views,
    // but DMD's FP32 -> FP32 is a no-op and retains the interleaved head strides.
    // Pack K before its final matrix transpose, which cuBLAS supports directly.
    Ok((
        q.to_dtype(DType::F32)?.contiguous()?,
        k.to_dtype(DType::F32)?.contiguous()?.transpose(2, 3)?,
    ))
}
/// `[B, H, S, W]` value heads as the packed FP32 operand of the value GEMM, which has the same
/// FP32 no-op-cast layout hazard as Q/K.
fn pack_value_operand(vh: &Tensor) -> Result<Tensor> {
    Ok(vh.to_dtype(DType::F32)?.contiguous()?)
}
/// FlashAttention for an inference call on `[B, H, S, W]` heads, or `None` when the caller must run
/// its own materialized FP32 path (CPU, training, a build or GPU without the kernel).
///
/// The kernel takes BF16 operands and accumulates in FP32. That is the source's own CUDA arithmetic:
/// `F.scaled_dot_product_attention` on BF16 Q/K/V, which the published few-step adapters were
/// evaluated with too. The published FP32 checkpoints need FP32 *weights* (their distillation delta
/// is below BF16's rounding step); those projections are untouched, only their Q/K/V are rounded.
/// The materialized path writes every `[H, Sq, Sk]` score, 342 ms a layer against 16 ms here for a
/// 1664x2496 canvas.
fn fused_inference_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Option<Tensor>> {
    use candle_gen::fused_attention as fused;
    if !fused::FLASH_ATTN_COMPILED
        || !q.device().is_cuda()
        || fused::in_materialized_attention_scope()
        || [q, k, v].iter().any(|t| t.track_op())
    {
        return Ok(None);
    }
    let (q, k) = (q.to_dtype(DType::BF16)?, k.to_dtype(DType::BF16)?);
    let values = v.to_dtype(DType::BF16)?;
    if !fused::route_attention_kernel(&q, &k, &values, None).is_fused() {
        return Ok(None);
    }
    let out = candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_budgeted(
        &q,
        &k,
        &values,
        1.0 / (q.dim(3)? as f64).sqrt(),
        None,
        candle_nn::ops::softmax_last_dim,
        active_attn_scores_budget(),
    )?;
    Ok(Some(out.to_dtype(v.dtype())?))
}
fn attention(q: &Tensor, k: &Tensor, v: &Tensor, r: &Tensor, heads: usize) -> Result<Tensor> {
    attention_with_pag(q, k, v, r, heads, None)
}
/// The attention plan of the active scores budget.
fn active_attention_plan() -> candle_gen::attention::AttentionPlan<'static> {
    candle_gen::attention::AttentionPlan::budgeted(
        candle_gen::attention::attention_budget_from_usize(active_attn_scores_budget()),
    )
}
/// Normalized attention guidance over `[B, H, S, W]` heads through the shared op; `nag` maps the
/// packed query and key rows to their guidance branches. Operands stay in the value dtype.
pub(crate) fn nag_heads_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    nag: AttnNag<'_>,
) -> Result<Tensor> {
    candle_gen::attention::attend_nag(
        "moss-image",
        candle_gen::attention::AttnInputs::new(q, k, v).with_nag(nag),
        candle_gen::attention::AttnPolicy::dense().with_plan(active_attention_plan()),
    )
}
/// Joint NAG self-attention on `[B, S, D]` rows `[video, positive text, negative text]`.
fn nag_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    r: &Tensor,
    heads: usize,
    nag: AttnNag<'_>,
) -> Result<Tensor> {
    let (b, s, d) = q.dims3()?;
    let output_dtype = v.dtype();
    let qh = rotated_heads(q, output_dtype, r, heads)?;
    let kh = rotated_heads(k, output_dtype, r, heads)?;
    let vh = v.reshape((b, s, heads, d / heads))?.transpose(1, 2)?;
    Ok(nag_heads_attention(&qh, &kh, &vh, nag)?
        .to_dtype(output_dtype)?
        .transpose(1, 2)?
        .reshape((b, s, d))?)
}
/// One single-stream block's attention: ordinary, video-perturbed (PAG), or NAG-guided.
#[derive(Clone, Copy)]
pub(crate) enum BlockGuidance<'a> {
    Ordinary,
    Pag { video_len: usize },
    Nag(AttnNag<'a>),
}
/// The negative caption that normalized attention guidance steers away from, for one forward.
#[derive(Clone, Copy)]
pub(crate) struct NagText<'a> {
    /// Negative caption embeds `[1, N, text_dim]`, every row valid.
    pub negative: &'a Tensor,
    /// Active, resolved NAG settings.
    pub config: &'a NagConfig,
}
/// Caption rope rows for a text-to-image NAG pair, whose media origin follows the caption length:
/// both captions move to the later origin ([`NagTextShift::later_origin`]), so the rotated video
/// rows are one set shared by both branches and every text-to-video offset is kept. `table` is the
/// [`rope`] table at the longer caption length. Edits use [`nag_edit_negative_ropes`].
pub(crate) fn nag_caption_ropes(
    table: &Tensor,
    video_len: usize,
    positive: usize,
    negative: usize,
) -> Result<(Tensor, Tensor)> {
    let shift = NagTextShift::later_origin(positive, negative);
    Ok((
        table.narrow(1, video_len + shift.positive, positive)?,
        table.narrow(1, video_len + shift.negative, negative)?,
    ))
}
/// Caption rows of the [`rope`] table at temporal positions `start..start + rows`, built the same
/// way: the text rows of `rope(h, w, text, ..)` are `caption_rope(0, text, ..)`. `start` may be
/// negative.
pub(crate) fn caption_rope(
    start: i64,
    rows: usize,
    head_dim: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let bands = head_dim / 8;
    let frequencies: Vec<f32> = (0..bands)
        .map(|i| 1.0 / 10000_f32.powf(i as f32 / bands as f32))
        .collect();
    let mut values = Vec::with_capacity(rows * head_dim);
    for row in 0..rows {
        let coordinate = [0.0, (start + row as i64) as f32, 0.0, 0.0];
        for trig in 0..2 {
            for c in coordinate {
                for f in &frequencies {
                    let p = c * f;
                    values.push(if trig == 0 { p.sin() } else { p.cos() });
                }
            }
        }
    }
    Ok(Tensor::from_vec(values, (1, rows, head_dim), device)?.to_dtype(dtype)?)
}
/// Rope rows of an edit's NAG negative caption: `(refiner, joint)`. The edit references carry
/// absolute positions, so the video and the positive caption keep their ordinary table
/// ([`NagTextShift::keep_positive`]) and only the negative caption moves, keeping its own
/// text-to-video offsets. Its refiner rows are those of the negative caption alone.
pub(crate) fn nag_edit_negative_ropes(
    positive: usize,
    negative: usize,
    head_dim: usize,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let shift = NagTextShift::keep_positive(positive, negative);
    Ok((
        caption_rope(0, negative, head_dim, dtype, device)?,
        caption_rope(shift, negative, head_dim, dtype, device)?,
    ))
}
/// Text-to-image self-attention on `[B, S, D]` rows `[video, text]`. PAG perturbs the leading
/// `perturbed_video_len` video rows through the shared op ([`PagSpan::leading`]): they take their
/// own values, while the text rows attend over every key with [`heads_attention`].
///
/// The PAG text rows therefore follow the same precision routing as unperturbed attention,
/// training scopes included: under autograd or a materialized-attention / streaming-training scope
/// they take [`heads_attention`]'s training kernels, where the private split retired in SW-F405
/// always took the budgeted materialized kernel. Outside those scopes the two are bit-identical.
pub(crate) fn attention_with_pag(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    r: &Tensor,
    heads: usize,
    perturbed_video_len: Option<usize>,
) -> Result<Tensor> {
    let (b, s, d) = q.dims3()?;
    let output_dtype = v.dtype();
    let qh = rotated_heads(q, output_dtype, r, heads)?;
    let kh = rotated_heads(k, output_dtype, r, heads)?;
    let vh = v.reshape((b, s, heads, d / heads))?.transpose(1, 2)?;
    let out = AttentionOp::attend_with_kernel(
        AttnInputs::new(&qh, &kh, &vh),
        AttnPolicy::dense()
            .with_plan(active_attention_plan())
            .with_perturbation(
                perturbed_video_len.map_or(AttnPerturbation::None, |video_len| {
                    AttnPerturbation::PagSpan(PagSpan::leading(video_len))
                }),
            ),
        |rows| heads_attention(rows.q, rows.k, rows.v),
    )?;
    Ok(out.transpose(1, 2)?.reshape((b, s, d))?)
}
/// MOSS's attention precision over `[B, H, Sq, W]` heads, returned in the value dtype: the fused
/// BF16 kernel for inference where it runs ([`fused_inference_attention`]), else explicit FP32
/// score and value accumulation rounded to the value dtype.
fn heads_attention(qh: &Tensor, kh: &Tensor, vh: &Tensor) -> Result<Tensor> {
    let output_dtype = vh.dtype();
    if let Some(out) = fused_inference_attention(qh, kh, vh)? {
        return Ok(out);
    }
    let (qh, kt) = pack_qk_operands(qh, kh)?;
    let vh = pack_value_operand(vh)?;
    let kh = kt.transpose(2, 3)?;
    let scale = 1.0 / (qh.dim(3)? as f64).sqrt();
    if qh.track_op()
        || kh.track_op()
        || vh.track_op()
        || candle_gen::fused_attention::in_materialized_attention_scope()
    {
        let out = candle_gen::fused_attention::training_sdpa_standard_bhsd(
            &qh,
            &kh,
            &vh,
            scale,
            None,
            candle_gen::attention::AttentionPlan::budgeted(
                candle_gen::attention::attention_budget_from_usize(active_attn_scores_budget()),
            ),
        )?;
        return Ok(out.to_dtype(output_dtype)?);
    }
    if let Some(out) =
        candle_gen::fused_attention::try_training_sdpa_bhsd(&qh, &kh, &vh, scale, None)?
    {
        return Ok(out.to_dtype(output_dtype)?);
    }
    if candle_gen::train::comparison::active_stage().is_some() {
        candle_gen::train::profile::cohort_reuse("moss:preexisting-composable-reference-attention");
    }
    // The optimized inference kernel uses apply_op1_no_bwd and severs every Q/K adapter
    // gradient. Recorded training/recomputation graphs must use differentiable FP32 softmax.
    let out = candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_budgeted_materialized(
        &qh,
        &kh,
        &vh,
        scale,
        None,
        |scores| {
            if scores.track_op() {
                candle_nn::ops::softmax(scores, candle_gen::candle_core::D::Minus1)
            } else {
                candle_nn::ops::softmax_last_dim(scores)
            }
        },
        active_attn_scores_budget(),
    )?;
    Ok(out.to_dtype(output_dtype)?)
}
#[derive(Clone)]
struct TextBlock {
    n1: Norm,
    n2: Norm,
    qn: Norm,
    kn: Norm,
    qkv: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    heads: usize,
}
impl TextBlock {
    fn load_vb(vb: &candle_nn::VarBuilder<'_>, p: &str, g: Geometry) -> Result<Self> {
        Ok(Self {
            n1: Norm::load_vb(vb, &format!("{p}.norm1"), g.dim)?,
            n2: Norm::load_vb(vb, &format!("{p}.norm2"), g.dim)?,
            qn: Norm::load_vb(vb, &format!("{p}.q_norm"), g.dim / g.heads)?,
            kn: Norm::load_vb(vb, &format!("{p}.k_norm"), g.dim / g.heads)?,
            qkv: Linear::load_vb(vb, &format!("{p}.qkv"), g.dim, 3 * g.dim, true)?,
            o: Linear::load_vb(vb, &format!("{p}.proj"), g.dim, g.dim, true)?,
            gate: Linear::load_vb(vb, &format!("{p}.ffn_gate"), g.dim, g.ffn, true)?,
            up: Linear::load_vb(vb, &format!("{p}.ffn_up"), g.dim, g.ffn, true)?,
            down: Linear::load_vb(vb, &format!("{p}.ffn_down"), g.ffn, g.dim, true)?,
            heads: g.heads,
        })
    }
    fn load(w: &Weights, p: &str, g: Geometry, keys: &mut BTreeSet<String>) -> Result<Self> {
        Ok(Self {
            n1: Norm::load(w, &format!("{p}.norm1"), g.dim, keys)?,
            n2: Norm::load(w, &format!("{p}.norm2"), g.dim, keys)?,
            qn: Norm::load(w, &format!("{p}.q_norm"), g.dim / g.heads, keys)?,
            kn: Norm::load(w, &format!("{p}.k_norm"), g.dim / g.heads, keys)?,
            qkv: Linear::load(w, &format!("{p}.qkv"), g.dim, 3 * g.dim, true, None, keys)?,
            o: Linear::load(w, &format!("{p}.proj"), g.dim, g.dim, true, None, keys)?,
            gate: Linear::load(w, &format!("{p}.ffn_gate"), g.dim, g.ffn, true, None, keys)?,
            up: Linear::load(w, &format!("{p}.ffn_up"), g.dim, g.ffn, true, None, keys)?,
            down: Linear::load(w, &format!("{p}.ffn_down"), g.ffn, g.dim, true, None, keys)?,
            heads: g.heads,
        })
    }
    fn forward(&self, x: &Tensor, r: &Tensor) -> Result<Tensor> {
        self.forward_with_edit_precision(x, r, false)
    }
    fn forward_with_edit_precision(&self, x: &Tensor, r: &Tensor, edit: bool) -> Result<Tensor> {
        let qkv = self.qkv.forward(&self.n1.forward(x)?)?;
        let (b, s, three) = qkv.dims3()?;
        let d = three / 3;
        let q = self
            .qn
            .forward(
                &qkv.narrow(2, 0, d)?
                    .reshape((b, s, self.heads, d / self.heads))?,
            )?
            .reshape((b, s, d))?;
        let k = self
            .kn
            .forward(
                &qkv.narrow(2, d, d)?
                    .reshape((b, s, self.heads, d / self.heads))?,
            )?
            .reshape((b, s, d))?;
        let attend = if edit {
            edit::text_attention
        } else {
            attention
        };
        let x =
            x.add(
                &self
                    .o
                    .forward(&attend(&q, &k, &qkv.narrow(2, 2 * d, d)?, r, self.heads)?)?,
            )?;
        let y = self.n2.forward(&x)?;
        let activation = if edit { edit::edit_situ } else { situ };
        Ok(x.add(
            &self
                .down
                .forward(&activation(&self.up.forward(&y)?, &self.gate.forward(&y)?)?)?,
        )?)
    }
    fn base_weight_bytes(&self) -> u64 {
        self.n1
            .bytes()
            .saturating_add(self.n2.bytes())
            .saturating_add(self.qn.bytes())
            .saturating_add(self.kn.bytes())
            .saturating_add(self.qkv.base_weight_bytes())
            .saturating_add(self.o.base_weight_bytes())
            .saturating_add(self.up.base_weight_bytes())
            .saturating_add(self.gate.base_weight_bytes())
            .saturating_add(self.down.base_weight_bytes())
    }
}
#[derive(Clone)]
struct Block {
    projection_pack: Option<FrozenProjectionPack>,
    n1: Norm,
    n2: Norm,
    qn: Norm,
    kn: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    up_gate: Linear,
    down: Linear,
    heads: usize,
}
impl Block {
    fn load_vb(vb: &candle_nn::VarBuilder<'_>, p: &str, g: Geometry) -> Result<Self> {
        let qkv_key = format!("{p}.proj.qkv.weight");
        let (q, k, v) = if vb.contains_tensor(&qkv_key) {
            let fused = vb.get((3 * g.dim, g.dim), &qkv_key)?;
            (
                Linear::from_weight_tensor(fused.narrow(0, 0, g.dim)?.contiguous()?),
                Linear::from_weight_tensor(fused.narrow(0, g.dim, g.dim)?.contiguous()?),
                Linear::from_weight_tensor(fused.narrow(0, 2 * g.dim, g.dim)?.contiguous()?),
            )
        } else {
            (
                Linear::load_vb(vb, &format!("{p}.proj.q"), g.dim, g.dim, false)?,
                Linear::load_vb(vb, &format!("{p}.proj.k"), g.dim, g.dim, false)?,
                Linear::load_vb(vb, &format!("{p}.proj.v"), g.dim, g.dim, false)?,
            )
        };
        Ok(Self {
            projection_pack: None,
            n1: Norm::load_vb(vb, &format!("{p}.norm1"), g.dim)?,
            n2: Norm::load_vb(vb, &format!("{p}.norm2"), g.dim)?,
            qn: Norm::load_vb(vb, &format!("{p}.q_norm"), g.dim / g.heads)?,
            kn: Norm::load_vb(vb, &format!("{p}.k_norm"), g.dim / g.heads)?,
            q,
            k,
            v,
            o: Linear::load_vb(vb, &format!("{p}.proj.o"), g.dim, g.dim, false)?,
            up_gate: Linear::load_vb(
                vb,
                &format!("{p}.proj.ffn_up_gate"),
                g.dim,
                2 * g.ffn,
                false,
            )?,
            down: Linear::load_vb(vb, &format!("{p}.proj.ffn_down"), g.ffn, g.dim, false)?,
            heads: g.heads,
        })
    }
    fn load(
        w: &Weights,
        p: &str,
        g: Geometry,
        a: Option<&Weights>,
        keys: &mut BTreeSet<String>,
    ) -> Result<Self> {
        Ok(Self {
            projection_pack: None,
            n1: Norm::load(w, &format!("{p}.norm1"), g.dim, keys)?,
            n2: Norm::load(w, &format!("{p}.norm2"), g.dim, keys)?,
            qn: Norm::load(w, &format!("{p}.q_norm"), g.dim / g.heads, keys)?,
            kn: Norm::load(w, &format!("{p}.k_norm"), g.dim / g.heads, keys)?,
            q: Linear::load(w, &format!("{p}.proj.q"), g.dim, g.dim, false, a, keys)?,
            k: Linear::load(w, &format!("{p}.proj.k"), g.dim, g.dim, false, a, keys)?,
            v: Linear::load(w, &format!("{p}.proj.v"), g.dim, g.dim, false, a, keys)?,
            o: Linear::load(w, &format!("{p}.proj.o"), g.dim, g.dim, false, a, keys)?,
            up_gate: Linear::load(
                w,
                &format!("{p}.proj.ffn_up_gate"),
                g.dim,
                2 * g.ffn,
                false,
                a,
                keys,
            )?,
            down: Linear::load(
                w,
                &format!("{p}.proj.ffn_down"),
                g.ffn,
                g.dim,
                false,
                a,
                keys,
            )?,
            heads: g.heads,
        })
    }
    fn forward(&self, x: &Tensor, r: &Tensor, m: &Tensor) -> Result<Tensor> {
        self.forward_with_pag(x, r, m, None)
    }
    fn forward_with_pag(
        &self,
        x: &Tensor,
        r: &Tensor,
        m: &Tensor,
        perturbed_video_len: Option<usize>,
    ) -> Result<Tensor> {
        self.forward_guided(
            x,
            r,
            m,
            perturbed_video_len.map_or(BlockGuidance::Ordinary, |video_len| BlockGuidance::Pag {
                video_len,
            }),
        )
    }
    fn forward_guided(
        &self,
        x: &Tensor,
        r: &Tensor,
        m: &Tensor,
        guidance: BlockGuidance<'_>,
    ) -> Result<Tensor> {
        let part = |i| m.i((.., i, ..))?.unsqueeze(1);
        let dtype = if x.dtype() == DType::F32 || m.dtype() == DType::F32 {
            DType::F32
        } else {
            x.dtype()
        };
        let y = self
            .n1
            .norm_modulate(x, &part(1)?, &part(0)?, dtype, self.q.dtype())?;
        let (b, s, d) = y.dims3()?;
        let (q, k, v) = if let Some(pack) = &self.projection_pack {
            candle_gen::train::profile::cohort_reuse("moss:frozen-projection-pack");
            let mut ys =
                Linear::forward_frozen_group(pack, &y, &[&self.q, &self.k, &self.v])?.into_iter();
            (ys.next().unwrap(), ys.next().unwrap(), ys.next().unwrap())
        } else {
            let [q, k, v] = Linear::forward_shared([&self.q, &self.k, &self.v], &y)?;
            (q, k, v)
        };
        let q = self
            .qn
            .forward(&q.reshape((b, s, self.heads, d / self.heads))?)?
            .reshape((b, s, d))?;
        let k = self
            .kn
            .forward(&k.reshape((b, s, self.heads, d / self.heads))?)?
            .reshape((b, s, d))?;
        let attended = match guidance {
            BlockGuidance::Ordinary => attention_with_pag(&q, &k, &v, r, self.heads, None)?,
            BlockGuidance::Pag { video_len } => {
                attention_with_pag(&q, &k, &v, r, self.heads, Some(video_len))?
            }
            BlockGuidance::Nag(nag) => nag_attention(&q, &k, &v, r, self.heads, nag)?,
        };
        let projected = self.o.forward(&attended)?;
        // Selective custom targets can widen Q without widening O (or vice versa). Promote
        // the actual multiplication/addition operands, never infer O's dtype from Q.
        let x = gated_residual(x, &projected, &part(2)?)?;
        let dtype = promoted(self.n2.out_dtype(x.dtype()), m.dtype());
        let y = self
            .n2
            .norm_modulate(&x, &part(4)?, &part(3)?, dtype, self.q.dtype())?;
        let hg = self.up_gate.forward(&y)?;
        let f = hg.dim(2)? / 2;
        let residual = self
            .down
            .forward(&situ(&hg.narrow(2, 0, f)?, &hg.narrow(2, f, f)?)?)?;
        gated_residual(&x, &residual, &part(5)?)
    }
}

impl candle_gen::train::block_swap::SwappableBlock for Block {
    fn base_weight_bytes(&self) -> u64 {
        self.n1
            .bytes()
            .saturating_add(self.n2.bytes())
            .saturating_add(self.qn.bytes())
            .saturating_add(self.kn.bytes())
            .saturating_add(self.q.base_weight_bytes())
            .saturating_add(self.k.base_weight_bytes())
            .saturating_add(self.v.base_weight_bytes())
            .saturating_add(self.o.base_weight_bytes())
            .saturating_add(self.up_gate.base_weight_bytes())
            .saturating_add(self.down.base_weight_bytes())
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.projection_pack = None;
        self.n1 = self.n1.to_device(&Device::Cpu)?;
        self.n2 = self.n2.to_device(&Device::Cpu)?;
        self.qn = self.qn.to_device(&Device::Cpu)?;
        self.kn = self.kn.to_device(&Device::Cpu)?;
        self.q.offload_base_to_host()?;
        self.k.offload_base_to_host()?;
        self.v.offload_base_to_host()?;
        self.o.offload_base_to_host()?;
        self.up_gate.offload_base_to_host()?;
        self.down.offload_base_to_host()?;
        Ok(())
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            projection_pack: None,
            n1: self.n1.to_device(device)?,
            n2: self.n2.to_device(device)?,
            qn: self.qn.to_device(device)?,
            kn: self.kn.to_device(device)?,
            q: self.q.stage_to_device(device)?,
            k: self.k.stage_to_device(device)?,
            v: self.v.stage_to_device(device)?,
            o: self.o.stage_to_device(device)?,
            up_gate: self.up_gate.stage_to_device(device)?,
            down: self.down.stage_to_device(device)?,
            heads: self.heads,
        })
    }
}

/// `(height, width, text tokens, dtype)` of a rotation table.
type RopeKey = (usize, usize, usize, DType);

#[derive(Clone)]
struct StreamedMossBlocks {
    stack: Arc<candle_gen::block_stack::CandleBlockStack>,
    paths: Vec<std::path::PathBuf>,
    device: Device,
    dtype: DType,
    g: Geometry,
    window_size: usize,
}

#[derive(Clone)]
pub(crate) struct Transformer {
    resident_bytes: u64,
    training_context: HashMap<candle_gen::candle_core::TensorId, Tensor>,
    training_rope: Vec<(RopeKey, Tensor)>,
    /// The last few inference tables: every step repeats the conditional and unconditional ones,
    /// and building one is host trigonometry over every token.
    inference_rope: Arc<Mutex<VecDeque<(RopeKey, Tensor)>>>,
    g: Geometry,
    video: Linear,
    text: Linear,
    text_blocks: Vec<TextBlock>,
    time1: Linear,
    time2: Linear,
    shared: Linear,
    head: Linear,
    layers: Vec<Block>,
    streamed: Option<StreamedMossBlocks>,
    norm: Norm,
    final_linear: Linear,
}
impl Transformer {
    /// Clone handles only; the training model and optimizer never receive the DMD overlay.
    pub(crate) fn dmd_preview(&self, lora: &Weights, replacements: &Weights) -> Result<Self> {
        let mut preview = self.clone();
        let g = self.g;
        let mut keys = BTreeSet::new();
        preview.attach_low_rank(lora)?;
        preview.time1 = Linear::load(
            replacements,
            "time_embedding.0",
            g.freq,
            g.dim,
            true,
            None,
            &mut keys,
        )?;
        preview.time2 = Linear::load(
            replacements,
            "time_embedding.2",
            g.dim,
            g.dim,
            true,
            None,
            &mut keys,
        )?;
        for (linear, prefix) in [
            (&mut preview.shared, "shared_block_modulation"),
            (&mut preview.head, "video_head_modulation"),
        ] {
            linear.base = candle_nn::Linear::new(
                linear.base.weight().to_dtype(DType::F32)?,
                Some(replacements.require(&format!("{prefix}.bias"))?),
            );
        }
        preview.freeze_residuals(true);
        Ok(preview)
    }
    /// Every linear an adapter may target, by its checkpoint path: the block projections, then the
    /// modules outside the blocks.
    fn adaptable(&self) -> Vec<(String, &Linear)> {
        let blocks = self.layers.iter().enumerate().flat_map(|(i, b)| {
            [
                ("q", &b.q),
                ("k", &b.k),
                ("v", &b.v),
                ("o", &b.o),
                ("ffn_up_gate", &b.up_gate),
                ("ffn_down", &b.down),
            ]
            .map(|(name, linear)| (format!("layers.{i}.proj.{name}"), linear))
        });
        let trunk = [
            ("time_embedding.0", &self.time1),
            ("time_embedding.2", &self.time2),
            ("shared_block_modulation", &self.shared),
            ("video_head_modulation", &self.head),
            ("final_linear_video", &self.final_linear),
        ]
        .map(|(name, linear)| (name.to_owned(), linear));
        blocks.chain(trunk).collect()
    }
    /// [`Self::adaptable`], mutably and in the same order.
    fn adaptable_mut(&mut self) -> Vec<(String, &mut Linear)> {
        let blocks = self.layers.iter_mut().enumerate().flat_map(|(i, b)| {
            [
                ("q", &mut b.q),
                ("k", &mut b.k),
                ("v", &mut b.v),
                ("o", &mut b.o),
                ("ffn_up_gate", &mut b.up_gate),
                ("ffn_down", &mut b.down),
            ]
            .map(|(name, linear)| (format!("layers.{i}.proj.{name}"), linear))
        });
        let trunk = [
            ("time_embedding.0", &mut self.time1),
            ("time_embedding.2", &mut self.time2),
            ("shared_block_modulation", &mut self.shared),
            ("video_head_modulation", &mut self.head),
            ("final_linear_video", &mut self.final_linear),
        ]
        .map(|(name, linear)| (name.to_owned(), linear));
        blocks.chain(trunk).collect()
    }
    /// Attach a published unmerged LoRA over the existing base handles. The base tensors are never
    /// modified, so [`Self::detach_low_rank`] restores the ordinary graph exactly. Every block
    /// projection is required; modules outside the blocks are adapted when the LoRA has them.
    pub(crate) fn attach_low_rank(&mut self, lora: &Weights) -> Result<()> {
        for block in &mut self.layers {
            // Packed ordinary forwards omit the DMD residual, so use the shared DMD forward.
            block.projection_pack = None;
        }
        for (name, linear) in self.adaptable_mut() {
            if !name.starts_with("layers.")
                && !lora.contains(&format!("{PEFT_KEY_PREFIX}{name}.lora_A.weight"))
            {
                continue;
            }
            let (output, input) = linear.base.weight_dims()?;
            linear.low_rank = Some(LowRank::load(lora, &name, input, output)?);
        }
        Ok(())
    }
    /// Drop the published LoRA and how its delta is rounded, leaving the loaded base.
    pub(crate) fn detach_low_rank(&mut self) {
        for (_, linear) in self.adaptable_mut() {
            linear.low_rank = None;
            linear.low_rank_in_base_dtype = false;
            linear.edit_low_rank = None;
        }
    }
    pub(crate) fn training_preparation_bytes(&self, inputs: &[(&Tensor, usize, usize)]) -> u64 {
        if !candle_gen::train::policy::cache_enabled() {
            return 0;
        }
        let mut ids = std::collections::HashSet::new();
        let mut geometry = std::collections::HashSet::new();
        let mut bytes = 0usize;
        for (context, h, w) in inputs {
            let tokens = context.dims()[1];
            if ids.insert(context.id()) {
                bytes += tokens * self.g.dim * 4;
            }
            if geometry.insert((*h, *w, tokens)) {
                bytes += (h * w + tokens)
                    * (self.g.dim / self.g.heads)
                    * self.video.dtype().size_in_bytes();
            }
        }
        bytes as u64
    }

    /// Called once after adapter installation/resume, only for existing cached captions.
    /// Uncached text remains uncached; previews and misses never extend run residency.
    pub(crate) fn prepare_training(&mut self, inputs: &[(&Tensor, usize, usize)]) -> Result<()> {
        if candle_gen::train::policy::projection_enabled() {
            for block in &mut self.layers {
                if block.projection_pack.is_none() {
                    block.projection_pack = Linear::prepare_frozen_group(&mut [
                        &mut block.q,
                        &mut block.k,
                        &mut block.v,
                    ])?;
                }
            }
        }
        self.training_context.clear();
        self.training_rope.clear();
        if !candle_gen::train::policy::cache_enabled() {
            return Ok(());
        }
        for (context, h, w) in inputs {
            let tokens = context.dim(1)?;
            let key = (*h, *w, tokens, self.video.dtype());
            if !self.training_rope.iter().any(|(k, _)| *k == key) {
                self.training_rope.push((
                    key,
                    rope(
                        *h,
                        *w,
                        tokens,
                        self.g.dim / self.g.heads,
                        self.video.dtype(),
                        self.device(),
                    )?,
                ));
            }
            if !self.training_context.contains_key(&context.id()) {
                let r = &self
                    .training_rope
                    .iter()
                    .find(|(k, _)| *k == key)
                    .unwrap()
                    .1;
                // The same arithmetic `loss_and_grads` gives an uncached caption.
                let text = candle_gen::fused_attention::with_materialized_attention(|| {
                    let mut text = self.project_context(context)?;
                    for block in &self.text_blocks {
                        text = block.forward(&text, &r.narrow(1, h * w, tokens)?)?;
                    }
                    Ok::<_, CandleError>(text)
                })?;
                if text.track_op() {
                    return Err(CandleError::Msg(
                        "MOSS cannot cache trainable text conditioning".into(),
                    ));
                }
                self.training_context.insert(context.id(), text);
            }
        }
        Ok(())
    }

    pub(crate) fn channels(&self) -> usize {
        self.g.channels
    }
    pub(crate) fn device(&self) -> &Device {
        self.video.base.device()
    }
    #[cfg(test)]
    pub(crate) fn immutable_base_tensor_id(&self) -> candle_gen::candle_core::TensorId {
        self.video.base.weight().id()
    }

    pub(crate) fn resident_bytes(&self) -> u64 {
        self.resident_bytes
            + self
                .training_context
                .values()
                .map(|t| (t.elem_count() * t.dtype().size_in_bytes()) as u64)
                .sum::<u64>()
            + self
                .training_rope
                .iter()
                .map(|(_, t)| (t.elem_count() * t.dtype().size_in_bytes()) as u64)
                .sum::<u64>()
            + self
                .adaptable()
                .iter()
                .map(|(_, l)| {
                    l.low_rank.as_ref().map_or(0, LowRank::bytes)
                        + l.edit_low_rank.as_ref().map_or(0, LowRank::bytes)
                        + l.residuals
                            .iter()
                            .map(crate::adapters::Residual::bytes)
                            .sum::<u64>()
                })
                .sum::<u64>()
    }
    pub(crate) fn load(w: &Weights, g: Geometry, adapter: Option<&Weights>) -> Result<Self> {
        let mut keys = BTreeSet::new();
        let mut result = Self {
            resident_bytes: 0,
            training_context: HashMap::new(),
            training_rope: Vec::new(),
            inference_rope: Arc::default(),
            g,
            video: Linear::load(
                w,
                "video_embedder",
                g.channels,
                g.dim,
                true,
                None,
                &mut keys,
            )?,
            text: Linear::load(
                w,
                "text_embedder.proj",
                g.text,
                g.dim,
                true,
                None,
                &mut keys,
            )?,
            text_blocks: (0..2)
                .map(|i| TextBlock::load(w, &format!("text_embedder.blocks.{i}"), g, &mut keys))
                .collect::<Result<_>>()?,
            time1: Linear::load(w, "time_embedding.0", g.freq, g.dim, true, None, &mut keys)?,
            time2: Linear::load(w, "time_embedding.2", g.dim, g.dim, true, None, &mut keys)?,
            shared: Linear::load(
                w,
                "shared_block_modulation",
                g.dim,
                6 * g.dim,
                true,
                None,
                &mut keys,
            )?,
            head: Linear::load(
                w,
                "video_head_modulation",
                g.dim,
                2 * g.dim,
                true,
                None,
                &mut keys,
            )?,
            layers: (0..g.layers)
                .map(|i| Block::load(w, &format!("layers.{i}"), g, adapter, &mut keys))
                .collect::<Result<_>>()?,
            streamed: None,
            norm: Norm::load(w, "final_norm_video", g.dim, &mut keys)?,
            final_linear: Linear::load(
                w,
                "final_linear_video",
                g.dim,
                g.channels,
                false,
                None,
                &mut keys,
            )?,
        };
        for key in &keys {
            result.resident_bytes += w.materialized_bytes(key)?;
        }
        // Derived RoPE bands are checkpoint-compatible but are reconstructed in source FP32.
        keys.insert("rope.bands".into());
        let extra: Vec<_> = w
            .keys()
            .filter(|k| !keys.contains(*k) && !w.is_checkpoint_companion(k))
            .collect();
        if !extra.is_empty() {
            return Err(CandleError::Msg(format!(
                "MOSS unconsumed transformer tensors {extra:?}"
            )));
        }
        Ok(result)
    }

    /// Load stem/head resident and stream `layers.0..g.layers` through `CandleBlockStack`
    /// (R4 bounded transformer residency, clean base only).
    pub(crate) fn load_streamed(
        paths: Vec<std::path::PathBuf>,
        g: Geometry,
        device: &Device,
        dtype: DType,
        window_size: usize,
    ) -> Result<Self> {
        let vb = candle_gen::mmap_var_builder(&paths, dtype, device)?;
        let layout = candle_gen::block_stack::BlockStackLayout::single_group(
            "moss_image_dit",
            candle_gen::block_stack::BlockGroupLayout::new(
                "layers",
                "layers.",
                candle_gen::block_stack::BlockGroupKind::SingleStream,
                g.layers,
            )
            .with_streamable(true),
        );
        let stack = Arc::new(candle_gen::block_stack::CandleBlockStack::new(layout)?);
        Ok(Self {
            resident_bytes: 0,
            training_context: HashMap::new(),
            training_rope: Vec::new(),
            inference_rope: Arc::default(),
            g,
            video: Linear::load_vb(&vb, "video_embedder", g.channels, g.dim, true)?,
            text: Linear::load_vb(&vb, "text_embedder.proj", g.text, g.dim, true)?,
            text_blocks: (0..2)
                .map(|i| TextBlock::load_vb(&vb, &format!("text_embedder.blocks.{i}"), g))
                .collect::<Result<_>>()?,
            time1: Linear::load_vb(&vb, "time_embedding.0", g.freq, g.dim, true)?,
            time2: Linear::load_vb(&vb, "time_embedding.2", g.dim, g.dim, true)?,
            shared: Linear::load_vb(&vb, "shared_block_modulation", g.dim, 6 * g.dim, true)?,
            head: Linear::load_vb(&vb, "video_head_modulation", g.dim, 2 * g.dim, true)?,
            layers: Vec::new(),
            streamed: Some(StreamedMossBlocks {
                stack,
                paths,
                device: device.clone(),
                dtype,
                g,
                window_size: window_size.max(1),
            }),
            norm: Norm::load_vb(&vb, "final_norm_video", g.dim)?,
            final_linear: Linear::load_vb(&vb, "final_linear_video", g.dim, g.channels, false)?,
        })
    }

    pub(crate) fn is_streamed(&self) -> bool {
        self.streamed.is_some()
    }
    #[cfg(test)]
    pub(crate) fn block_stream_dtype(&self) -> Result<DType> {
        let x = Tensor::ones((1, 2, self.g.dim), self.video.dtype(), self.device())?;
        let modulation = Tensor::ones((1, 6, self.g.dim), self.video.dtype(), self.device())?;
        let rotations = rope(
            1,
            1,
            1,
            self.g.dim / self.g.heads,
            self.video.dtype(),
            self.device(),
        )?;
        Ok(self.layers[0].forward(&x, &rotations, &modulation)?.dtype())
    }
    #[cfg(test)]
    pub(crate) fn adapter_scales(&self) -> Vec<f64> {
        self.adaptable()
            .into_iter()
            .flat_map(|(_, l)| &l.residuals)
            .map(crate::adapters::Residual::scale)
            .collect()
    }
    /// `(output, input)` of every adaptable linear.
    pub(crate) fn projection_shapes(&self) -> std::collections::BTreeMap<String, (usize, usize)> {
        self.adaptable()
            .into_iter()
            .map(|(path, l)| {
                let shape = l.base.weight_dims().expect("validated projection geometry");
                (path, shape)
            })
            .collect()
    }
    pub(crate) fn push_residual(
        &mut self,
        path: &str,
        residual: crate::adapters::Residual,
    ) -> Result<()> {
        let (_, linear) = self
            .adaptable_mut()
            .into_iter()
            .find(|(name, _)| name == path)
            .ok_or_else(|| {
                CandleError::Msg(format!("unknown MOSS transformer projection {path}"))
            })?;
        linear.residuals.push(residual);
        linear.residuals_in_base_dtype = !path.starts_with("layers.");
        Ok(())
    }
    pub(crate) fn validate_residuals(&self) -> Result<()> {
        for (_, linear) in self.adaptable() {
            for residual in &linear.residuals {
                residual.validate()?;
            }
        }
        Ok(())
    }
    pub(crate) fn keep_low_rank_in_base_dtype(&mut self) {
        for (_, linear) in self.adaptable_mut() {
            linear.low_rank_in_base_dtype = true;
        }
    }
    pub(crate) fn freeze_residuals(&mut self, freeze: bool) {
        for (_, linear) in self.adaptable_mut() {
            linear.residuals_frozen = freeze;
        }
    }
    pub(crate) fn clear_residuals(&mut self) {
        for (_, linear) in self.adaptable_mut() {
            linear.residuals.clear();
        }
    }
    /// Reuse the shared seeded factor initializer and lossless serializer without using its
    /// activation-dtype residual. The short-lived host proxies share frozen base handles only;
    /// the executable MOSS stack below retains raw FP32 master factors from the resulting set.
    pub(crate) fn training_adapter(
        &mut self,
        c: &candle_gen::gen_core::TrainingConfig,
    ) -> Result<candle_gen::train::lora::LoraSet> {
        use candle_gen::train::lora::{
            build_adapt_lokr_targets_peft, build_adapt_lora_targets, AdaptLoraHost,
        };
        struct InitHost(Vec<(String, candle_gen::quant::AdaptLinear)>);
        impl AdaptLoraHost for InitHost {
            fn visit_adapt_lora_mut(
                &mut self,
                f: &mut dyn FnMut(&str, &mut candle_gen::quant::AdaptLinear) -> Result<()>,
            ) -> Result<()> {
                for (name, l) in &mut self.0 {
                    f(name, l)?;
                }
                Ok(())
            }
        }
        let mut entries = Vec::new();
        for (i, b) in self.layers.iter().enumerate() {
            for (name, l) in [
                ("q", &b.q),
                ("k", &b.k),
                ("v", &b.v),
                ("o", &b.o),
                ("ffn_up_gate", &b.up_gate),
                ("ffn_down", &b.down),
            ] {
                entries.push((
                    format!("layers.{i}.proj.{name}"),
                    candle_gen::quant::AdaptLinear::from_dense(
                        l.base.clone(),
                        l.base.weight_dims()?.1,
                        l.base.weight_dims()?.0,
                    ),
                ));
            }
        }
        let paths = gen_core_moss_image::moss_image_training::target_paths(
            self.g.layers,
            &c.lora_target_modules,
        )?;
        let mut host = InitHost(entries);
        let set = match c.network_type {
            candle_gen::gen_core::NetworkType::Lora => {
                build_adapt_lora_targets(&mut host, &paths, c.rank, c.alpha, c.seed, self.device())?
            }
            candle_gen::gen_core::NetworkType::Lokr => build_adapt_lokr_targets_peft(
                &mut host,
                &paths,
                c.rank,
                c.alpha,
                c.decompose_factor,
                c.seed,
                self.device(),
            )?,
        };
        let lokr = set.kind == candle_gen::train::lora::AdapterKind::Lokr;
        let mut groups =
            std::collections::BTreeMap::<String, std::collections::BTreeMap<String, Tensor>>::new();
        let suffixes: &[&str] = if lokr {
            &candle_gen::gen_core::weightsmeta::LOKR_SUFFIXES
        } else {
            &[".lora_A.weight", ".lora_B.weight"]
        };
        for (name, var) in set.named_vars() {
            let (path, suffix) =
                candle_gen::gen_core::weightsmeta::split_factor_key(&name, suffixes)
                    .ok_or_else(|| CandleError::Msg("invalid MOSS factor key".into()))?;
            groups
                .entry(path.into())
                .or_default()
                .insert(suffix.into(), var.as_tensor().clone());
        }
        self.clear_residuals();
        let shapes = self.projection_shapes();
        // Portable MLX/import scaling divides in FP32, including non-binary alpha/rank.
        // Widen only the rounded scalar for Candle's affine API, not the division itself.
        let scale = f64::from(set.alpha / set.rank as f32);
        for (path, group) in groups {
            let (out, input) = shapes[&path];
            self.push_residual(
                &path,
                crate::adapters::Residual::from_group(&group, out, input, lokr, scale)?,
            )?;
        }
        Ok(set)
    }
    /// Frozen trunk (non-swapped) weight bytes for `SW-7433` block-residency planning.
    pub(crate) fn trunk_weight_bytes(&self) -> u64 {
        let text_blocks: u64 = self
            .text_blocks
            .iter()
            .map(TextBlock::base_weight_bytes)
            .sum();
        self.video
            .base_weight_bytes()
            .saturating_add(self.text.base_weight_bytes())
            .saturating_add(text_blocks)
            .saturating_add(self.time1.base_weight_bytes())
            .saturating_add(self.time2.base_weight_bytes())
            .saturating_add(self.shared.base_weight_bytes())
            .saturating_add(self.head.base_weight_bytes())
            .saturating_add(self.norm.bytes())
            .saturating_add(self.final_linear.base_weight_bytes())
    }

    /// Plan resident vs 1-block-window streamed training residency (`SW-7433`).
    pub(crate) fn block_residency_plan(
        &self,
        cfg: &candle_gen::gen_core::TrainingConfig,
        non_block_step_bytes: u64,
        budget_bytes: Option<u64>,
    ) -> Result<gen_core_train::block_residency::TrainerBlockResidencyPlan> {
        candle_gen::train::block_swap::plan_swappable_blocks(
            &self.layers,
            cfg,
            self.trunk_weight_bytes(),
            non_block_step_bytes,
            budget_bytes,
        )
    }

    /// Offload frozen transformer block base weights to host (`Device::Cpu`), keeping trainable
    /// adapter residuals on device (`SW-7433`).
    pub(crate) fn offload_blocks_to_host(&mut self) -> Result<u64> {
        candle_gen::train::block_swap::offload_blocks_to_host(&mut self.layers)
    }

    /// Restore frozen transformer block base weights onto the trunk device (e.g. for preview).
    pub(crate) fn restore_blocks_to_device(&mut self) -> Result<u64> {
        let device = self.device().clone();
        candle_gen::train::block_swap::restore_blocks_to_device(&mut self.layers, &device)
    }

    /// Full training step with explicit [`ResolvedBlockResidency`] (`SW-7433`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn loss_and_grads_with_residency(
        &self,
        x: &Tensor,
        time: f32,
        context: &Tensor,
        target: &Tensor,
        mask: Option<&Tensor>,
        mae: bool,
        checkpoint: bool,
        residency: gen_core_train::block_residency::ResolvedBlockResidency,
        vars: &[candle_gen::candle_core::Var],
        cancel: &CancelFlag,
    ) -> Result<(
        f32,
        candle_gen::candle_core::backprop::GradStore,
        Option<candle_gen::train::block_swap::BlockSwapDiagnostics>,
    )> {
        // Cover frozen front-end blocks and detached checkpoint stash forwards too: the
        // absence of tracked operands alone does not make these calls inference.
        candle_gen::fused_attention::with_materialized_attention(|| {
            self.loss_and_grads_inner(
                x, time, context, target, mask, mae, checkpoint, residency, vars, cancel,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn loss_and_grads_inner(
        &self,
        x: &Tensor,
        time: f32,
        context: &Tensor,
        target: &Tensor,
        mask: Option<&Tensor>,
        mae: bool,
        checkpoint: bool,
        residency: gen_core_train::block_residency::ResolvedBlockResidency,
        vars: &[candle_gen::candle_core::Var],
        cancel: &CancelFlag,
    ) -> Result<(
        f32,
        candle_gen::candle_core::backprop::GradStore,
        Option<candle_gen::train::block_swap::BlockSwapDiagnostics>,
    )> {
        use candle_gen::train::block_swap::{
            checkpointed_backward_with_block_swap, HostBlockWindow,
        };
        use candle_gen::train::gradient_checkpoint::{checkpointed_backward, Segment};
        check_cancel(cancel)?;
        let (batch, c, h, w) = x.dims4()?;
        let (cb, tokens, td) = context.dims3()?;
        if batch != 1
            || cb != 1
            || tokens == 0
            || td != self.g.text
            || c != self.g.channels
            || target.dims() != x.dims()
        {
            return Err(CandleError::Msg(
                "MOSS training latent/context/target geometry".into(),
            ));
        }
        let half = self.g.freq / 2;
        let features = if self.g.freq == 256 {
            gen_core_moss_image::moss_image::moss_time_features(time)?.to_vec()
        } else {
            let phase: Vec<_> = (0..half)
                .map(|i| f64::from(time) * 10000_f64.powf(-(i as f64) / half as f64))
                .collect();
            phase
                .iter()
                .map(|p| p.cos() as f32)
                .chain(phase.iter().map(|p| p.sin() as f32))
                .collect()
        };
        let t = Tensor::from_vec(features, (1, self.g.freq), x.device())?
            .to_dtype(self.time1.dtype())?;
        let t = self
            .time2
            .forward(&ordinary_time_silu(&self.time1.forward(&t)?)?)?
            .to_dtype(DType::F32)?;
        let m = self
            .shared
            .forward(&t.to_dtype(self.shared.dtype())?)?
            .reshape((1, 6, self.g.dim))?;
        let head = self
            .head
            .forward(&t.to_dtype(self.head.dtype())?)?
            .reshape((1, 2, self.g.dim))?;
        let video = x
            .reshape((1, c, h * w))?
            .transpose(1, 2)?
            .to_dtype(self.video.dtype())?
            .contiguous()?;
        let video = self.video.forward(&video)?;
        let r = match self
            .training_rope
            .iter()
            .find(|(key, _)| *key == (h, w, tokens, video.dtype()))
        {
            Some((_, r)) => {
                candle_gen::train::profile::cohort_reuse("moss:geometry-storage-hit");
                r.clone()
            }
            None => rope(
                h,
                w,
                tokens,
                self.g.dim / self.g.heads,
                video.dtype(),
                x.device(),
            )?,
        };
        let text = if let Some(text) = self.training_context.get(&context.id()) {
            candle_gen::train::profile::cohort_reuse("moss:frozen-caption-storage-hit");
            text.clone()
        } else {
            let mut text = self.project_context(context)?;
            for block in &self.text_blocks {
                text = block.forward(&text, &r.narrow(1, h * w, tokens)?)?;
            }
            text
        };
        let y = Tensor::cat(&[video, text], 1)?.detach();
        let finish = |y: &Tensor| -> Result<Tensor> {
            let y = self
                .norm
                .forward(&y.narrow(1, 0, h * w)?.to_dtype(self.norm.0.dtype())?)?;
            let dtype = if y.dtype() == DType::F32 || head.dtype() == DType::F32 {
                DType::F32
            } else {
                y.dtype()
            };
            let y = candle_gen::modulate::modulate(
                &y.to_dtype(dtype)?,
                &head.i((.., 1, ..))?.unsqueeze(1)?.to_dtype(dtype)?,
                &head.i((.., 0, ..))?.unsqueeze(1)?.to_dtype(dtype)?,
            )?;
            let pred = __model_proof_output!(self
                .final_linear
                .forward(&y.to_dtype(self.final_linear.dtype())?))?
            .transpose(1, 2)?
            .reshape((1, c, h, w))?;
            Ok(candle_gen::train::flow_match::weighted_velocity_loss(
                &pred, target, mask, mae,
            )?)
        };
        let (loss, grads, diag) = if residency.is_streamed() {
            let window = HostBlockWindow::new(&self.layers, x.device().clone(), residency);
            let mut segments: Vec<Segment<'_>> = Vec::with_capacity(self.layers.len() + 1);
            for i in 0..self.layers.len() {
                let r = &r;
                let m = &m;
                let window = &window;
                segments.push(Box::new(move |state| {
                    check_cancel(cancel)
                        .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
                    let block = window
                        .stage_block(i)
                        .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
                    let out = block
                        .forward(&state[0], r, m)
                        .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
                    Ok(vec![out])
                }));
            }
            segments.push(Box::new(|state| {
                Ok(vec![finish(&state[0]).map_err(|e| {
                    candle_gen::candle_core::Error::Msg(e.to_string())
                })?])
            }));
            let (loss, grads, _in_grads, diag) =
                checkpointed_backward_with_block_swap(&window, &segments, &[y], vars)?;
            (loss, grads, Some(diag))
        } else if checkpoint {
            let mut segments: Vec<Segment<'_>> = Vec::new();
            for block in &self.layers {
                let r = &r;
                let m = &m;
                segments.push(Box::new(move |state| {
                    check_cancel(cancel)
                        .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
                    Ok(vec![block.forward(&state[0], r, m).map_err(|e| {
                        candle_gen::candle_core::Error::Msg(e.to_string())
                    })?])
                }));
            }
            segments.push(Box::new(|state| {
                Ok(vec![finish(&state[0]).map_err(|e| {
                    candle_gen::candle_core::Error::Msg(e.to_string())
                })?])
            }));
            let (loss, grads) = checkpointed_backward(&segments, &[y], vars)?;
            (loss, grads, None)
        } else {
            let mut y = y;
            for block in &self.layers {
                check_cancel(cancel)?;
                y = block.forward(&y, &r, &m)?;
            }
            let loss = finish(&y)?;
            (loss.to_scalar::<f32>()?, loss.backward()?, None)
        };
        if !loss.is_finite() {
            return Err(CandleError::Msg("MOSS nonfinite loss".into()));
        }
        for var in vars {
            if let Some(g) = grads.get(var.as_tensor()) {
                crate::adapters::finite(g, "training gradient")?;
            }
        }
        check_cancel(cancel)?;
        Ok((loss, grads, diag))
    }
    /// [`rope`] for this model's head width on its device, remembered across steps.
    fn rope_table(&self, h: usize, w: usize, text: usize, dtype: DType) -> Result<Tensor> {
        const TABLES: usize = 8;
        let key = (h, w, text, dtype);
        let mut tables = self
            .inference_rope
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((_, table)) = tables.iter().find(|(k, _)| *k == key) {
            return Ok(table.clone());
        }
        let width = self.g.dim / self.g.heads;
        let table = rope(h, w, text, width, dtype, self.device())?;
        if tables.len() == TABLES {
            tables.pop_front();
        }
        tables.push_back((key, table.clone()));
        Ok(table)
    }

    pub(crate) fn project_context(&self, context: &Tensor) -> Result<Tensor> {
        self.text.forward(&context.to_dtype(self.text.dtype())?)
    }

    pub(crate) fn forward(
        &self,
        x: &Tensor,
        time: f32,
        context: &Tensor,
        mask: &[u8],
        skip: &[u32],
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        self.forward_with_pag(x, time, context, mask, skip, &[], cancel)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_pag(
        &self,
        x: &Tensor,
        time: f32,
        context: &Tensor,
        mask: &[u8],
        skip: &[u32],
        pag_layers: &[u32],
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        self.forward_inner(x, time, context, mask, skip, pag_layers, None, cancel)
    }

    /// One conditional forward under normalized attention guidance against `nag.negative`: the
    /// video rows are guided, both captions are refined and attended in one packed sequence.
    pub(crate) fn forward_nag(
        &self,
        x: &Tensor,
        time: f32,
        context: &Tensor,
        nag: NagText<'_>,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        let mask = vec![1; context.dim(1)?];
        self.forward_inner(x, time, context, &mask, &[], &[], Some(nag), cancel)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_inner(
        &self,
        x: &Tensor,
        time: f32,
        context: &Tensor,
        mask: &[u8],
        skip: &[u32],
        pag_layers: &[u32],
        nag: Option<NagText<'_>>,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        check_cancel(cancel)?;
        if let Some(nag) = nag {
            let (nb, rows, width) = nag.negative.dims3()?;
            if x.dim(0)? != 1 || nb != 1 || rows == 0 || width != self.g.text {
                return Err(CandleError::Msg(
                    "MOSS NAG needs one latent and a [1, N, text] negative caption".into(),
                ));
            }
            if !skip.is_empty() || !pag_layers.is_empty() {
                return Err(CandleError::Unsupported(
                    "MOSS NAG cannot be combined with skip-layer guidance or PAG".into(),
                ));
            }
        }
        let (batch, c, h, w) = x.dims4()?;
        let (cb, s, td) = context.dims3()?;
        if c != self.g.channels
            || cb != batch
            || td != self.g.text
            || mask.len() != batch * s
            || skip.iter().any(|i| *i as usize >= self.g.layers)
            || pag_layers.iter().any(|i| *i as usize >= self.g.layers)
        {
            return Err(CandleError::Msg("MOSS forward geometry/mask/skip".into()));
        }
        let video_len = h * w;
        let features = if self.g.freq == 256 {
            gen_core_moss_image::moss_image::moss_time_features(time)?.to_vec()
        } else {
            let half = self.g.freq / 2;
            let phase: Vec<_> = (0..half)
                .map(|i| f64::from(time) * 10000_f64.powf(-(i as f64) / half as f64))
                .collect();
            phase
                .iter()
                .map(|p| p.cos() as f32)
                .chain(phase.iter().map(|p| p.sin() as f32))
                .collect()
        };
        let t = Tensor::from_vec(features, (1, self.g.freq), x.device())?
            .to_dtype(self.time1.dtype())?;
        let t = self
            .time2
            .forward(&ordinary_time_silu(&self.time1.forward(&t)?)?)?
            .to_dtype(DType::F32)?;
        let m = self
            .shared
            .forward(&t.to_dtype(self.shared.dtype())?)?
            .reshape((1, 6, self.g.dim))?;
        let head = self
            .head
            .forward(&t.to_dtype(self.head.dtype())?)?
            .reshape((1, 2, self.g.dim))?;
        let mut result = Vec::with_capacity(batch);
        for b in 0..batch {
            check_cancel(cancel)?;
            let indices: Vec<u32> = mask[b * s..(b + 1) * s]
                .iter()
                .enumerate()
                .filter_map(|(i, v)| (*v == 1).then_some(i as u32))
                .collect();
            if indices.is_empty() || mask[b * s..(b + 1) * s].iter().any(|v| *v > 1) {
                return Err(CandleError::Msg("MOSS empty/nonbinary mask".into()));
            }
            let ctx = context.narrow(0, b, 1)?.index_select(
                &Tensor::from_vec(indices.clone(), indices.len(), x.device())?,
                1,
            )?;
            let video = x
                .narrow(0, b, 1)?
                .reshape((1, c, video_len))?
                .transpose(1, 2)?
                .to_dtype(self.video.dtype())?
                .contiguous()?;
            let video = self.video.forward(&video)?;
            let positive_rows = indices.len();
            let negative_rows = nag.map_or(0, |n| n.negative.dim(1).unwrap_or(0));
            let r = self.rope_table(h, w, positive_rows.max(negative_rows), video.dtype())?;
            // Caption refiners see only their own rows; their rope rows do not depend on the
            // caption length.
            let refine = |caption: &Tensor| -> Result<Tensor> {
                let rows = caption.dim(1)?;
                let mut text = self.project_context(caption)?;
                for block in &self.text_blocks {
                    check_cancel(cancel)?;
                    text = block.forward(&text, &r.narrow(1, video_len, rows)?)?;
                    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                        &candle_gen::exec_policy::CandleExecPolicy::new(x.device().clone()),
                    )?;
                    check_cancel(cancel)?;
                }
                Ok(text)
            };
            let text = refine(&ctx)?;
            let (mut y, r, layout) = match nag {
                None => (Tensor::cat(&[video, text], 1)?, r, None),
                Some(nag) => {
                    let negative = refine(nag.negative)?;
                    let (positive_rope, negative_rope) =
                        nag_caption_ropes(&r, video_len, positive_rows, negative_rows)?;
                    let rope = Tensor::cat(
                        &[&r.narrow(1, 0, video_len)?, &positive_rope, &negative_rope],
                        1,
                    )?;
                    let layout = NagLayout::joint([
                        NagSpan::target(video_len),
                        NagSpan::positive(positive_rows),
                        NagSpan::negative(negative_rows),
                    ])?;
                    (
                        Tensor::cat(&[video, text, negative], 1)?,
                        rope,
                        Some(layout),
                    )
                }
            };
            let guidance = |layer: usize| match (nag, layout.as_ref()) {
                (Some(nag), Some(layout)) => BlockGuidance::Nag(AttnNag {
                    layout,
                    config: nag.config,
                }),
                _ if pag_layers.contains(&(layer as u32)) => BlockGuidance::Pag { video_len },
                _ => BlockGuidance::Ordinary,
            };
            if let Some(streamed) = &self.streamed {
                let stack_cfg =
                    candle_gen::block_stack::BlockStackConfig::windowed(streamed.window_size);
                let (out, _diag) = candle_gen::block_stack::run_streamed(
                    &streamed.stack,
                    &streamed.device,
                    0,
                    &stack_cfg,
                    cancel,
                    y,
                    &mut candle_gen::block_stack::NoopBlockHooks,
                    || {
                        candle_gen::mmap_var_builder(
                            &streamed.paths,
                            streamed.dtype,
                            &streamed.device,
                        )
                    },
                    |vb, i| {
                        if skip.contains(&(i as u32)) {
                            Ok(None)
                        } else {
                            Ok(Some(Block::load_vb(
                                vb,
                                &format!("layers.{i}"),
                                streamed.g,
                            )?))
                        }
                    },
                    |block, cur_y, _kv, ctx| {
                        check_cancel(cancel)?;
                        let next_y = if let Some(block) = block {
                            let out =
                                block.forward_guided(&cur_y, &r, &m, guidance(ctx.local_index))?;
                            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                                &candle_gen::exec_policy::CandleExecPolicy::new(x.device().clone()),
                            )?;
                            out
                        } else {
                            cur_y
                        };
                        check_cancel(cancel)?;
                        Ok(next_y)
                    },
                )?;
                y = out;
            } else {
                for (i, block) in self.layers.iter().enumerate() {
                    check_cancel(cancel)?;
                    if !skip.contains(&(i as u32)) {
                        y = block.forward_guided(&y, &r, &m, guidance(i))?;
                        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                            &candle_gen::exec_policy::CandleExecPolicy::new(x.device().clone()),
                        )?;
                        check_cancel(cancel)?;
                    }
                }
            }
            let y = y.narrow(1, 0, video_len)?.to_dtype(self.norm.0.dtype())?;
            let normed = self.norm.out_dtype(y.dtype());
            let dtype = if normed == DType::F32 || head.dtype() == DType::F32 {
                DType::F32
            } else {
                normed
            };
            let y = self.norm.norm_modulate(
                &y,
                &head.i((.., 1, ..))?.unsqueeze(1)?,
                &head.i((.., 0, ..))?.unsqueeze(1)?,
                dtype,
                dtype,
            )?;
            result.push(
                self.final_linear
                    .forward(&y.to_dtype(self.final_linear.dtype())?)?
                    .transpose(1, 2)?
                    .reshape((1, c, h, w))?,
            );
        }
        Ok(Tensor::cat(&result, 0)?)
    }
}

/// Promote only source-mandated FP32 islands, then replace all six published tensors.
pub(crate) fn install_replacements(base: &Weights, replacements: &Weights) -> Result<Weights> {
    let mut out = base.clone();
    for key in base.keys() {
        if base.is_checkpoint_companion(key) {
            continue;
        }
        if replacements.contains(key) {
            out.replace_tensor(key.clone(), replacements.require(key)?);
        } else if [
            "time_embedding.",
            "shared_block_modulation.",
            "video_head_modulation.",
        ]
        .iter()
        .any(|prefix| key.starts_with(prefix))
        {
            out.replace_tensor(key.clone(), base.require(key)?.to_dtype(DType::F32)?);
        }
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) fn test_projection(
    w: &Weights,
    name: &str,
    dim: usize,
    adapter: Option<&Weights>,
    in_base_dtype: bool,
    input: &Tensor,
) -> Result<Tensor> {
    let mut linear = Linear::load(w, name, dim, dim, false, adapter, &mut BTreeSet::new())?;
    linear.low_rank_in_base_dtype = in_base_dtype;
    linear.forward(input)
}

#[cfg(test)]
pub(crate) fn test_norm(x: &Tensor, weight: Tensor) -> Result<Tensor> {
    Norm(weight).forward(x)
}

/// Sets the process-wide flash switch and restores it on drop.
#[cfg(all(test, feature = "cuda"))]
pub(crate) struct FlashToggle(bool);
#[cfg(all(test, feature = "cuda"))]
impl FlashToggle {
    pub(crate) fn set(enabled: bool) -> Self {
        let previous = candle_gen::fused_attention::flash_attention_enabled();
        candle_gen::fused_attention::set_flash_attention_enabled(enabled);
        Self(previous)
    }
}
#[cfg(all(test, feature = "cuda"))]
impl Drop for FlashToggle {
    fn drop(&mut self) {
        candle_gen::fused_attention::set_flash_attention_enabled(self.0);
    }
}

#[cfg(test)]
mod attention_layout_tests {
    use super::*;

    const SEQUENCE: usize = 5;
    const HEADS: usize = 3;
    const WIDTH: usize = 8;

    fn inputs(
        device: &Device,
        batch: usize,
        qk_dtype: DType,
        value_dtype: DType,
        rope_dtype: DType,
    ) -> (Tensor, Tensor, Tensor, Tensor) {
        let input = |offset: usize, dtype| {
            let values: Vec<f32> = (0..batch * SEQUENCE * HEADS * WIDTH)
                .map(|i| (((i * 7 + offset) % 29) as f32 - 14.) / 32.)
                .collect();
            Tensor::from_vec(values, (batch, SEQUENCE, HEADS * WIDTH), device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
        };
        (
            input(0, qk_dtype),
            input(3, qk_dtype),
            input(11, value_dtype),
            rope(1, 2, 3, WIDTH, rope_dtype, device).unwrap(),
        )
    }

    fn attention_value_operand(v: &Tensor, heads: usize) -> Result<Tensor> {
        let (b, s, d) = v.dims3()?;
        pack_value_operand(&v.reshape((b, s, heads, d / heads))?.transpose(1, 2)?)
    }

    fn attention_qk_operands(
        q: &Tensor,
        k: &Tensor,
        value_dtype: DType,
        r: &Tensor,
        heads: usize,
    ) -> Result<(Tensor, Tensor)> {
        pack_qk_operands(
            &rotated_heads(q, value_dtype, r, heads)?,
            &rotated_heads(k, value_dtype, r, heads)?,
        )
    }

    fn policies() -> [(DType, DType, DType); 4] {
        [
            (DType::BF16, DType::BF16, DType::BF16),
            (DType::F32, DType::BF16, DType::BF16),
            (DType::F32, DType::F32, DType::BF16),
            (DType::F32, DType::F32, DType::F32),
        ]
    }

    #[test]
    fn production_attention_operands_pack_each_head_for_both_matmuls() {
        for batch in [1, 2] {
            for (qk_dtype, value_dtype, rope_dtype) in policies() {
                let (q, k, v, r) = inputs(&Device::Cpu, batch, qk_dtype, value_dtype, rope_dtype);
                let (q, kt) = attention_qk_operands(&q, &k, v.dtype(), &r, HEADS).unwrap();
                let v = attention_value_operand(&v, HEADS).unwrap();
                // These are the actual operands consumed by attention, not a CPU numerical
                // proxy: CPU matmul accepts the interleaved strides that CUDA rejects.
                let packed = [HEADS * SEQUENCE * WIDTH, SEQUENCE * WIDTH, WIDTH, 1];
                assert_eq!(q.stride(), packed, "Q must pack its head matrices");
                assert_eq!(v.stride(), packed, "V must pack its head matrices");
                assert_eq!(
                    kt.stride(),
                    [HEADS * SEQUENCE * WIDTH, SEQUENCE * WIDTH, 1, WIDTH],
                    "K must pack its head matrices before its cuBLAS-supported transpose"
                );
                assert_eq!(q.dims(), [batch, HEADS, SEQUENCE, WIDTH]);
                assert_eq!(kt.dims(), [batch, HEADS, WIDTH, SEQUENCE]);
                assert_eq!(v.dims(), q.dims());
                for operand in [&q, &kt, &v] {
                    assert_eq!(operand.dtype(), DType::F32);
                }
            }
        }
    }

    // Raw Q/K/V and RoPE arithmetic only: no learned module or model weights.
    #[test]
    fn training_attention_matches_outputs_and_all_operand_gradients_without_score_tape() {
        use candle_gen::candle_core::Var;
        for batch in [1, 2] {
            for (qk_dtype, value_dtype, rope_dtype) in policies() {
                let (q, k, v, r) = inputs(&Device::Cpu, batch, qk_dtype, value_dtype, rope_dtype);
                let (q, k, v) = (
                    Var::from_tensor(&q).unwrap(),
                    Var::from_tensor(&k).unwrap(),
                    Var::from_tensor(&v).unwrap(),
                );
                let actual = attention(&q, &k, &v, &r, HEADS).unwrap();
                let (qh, kt) = attention_qk_operands(&q, &k, v.dtype(), &r, HEADS).unwrap();
                let vh = attention_value_operand(&v, HEADS).unwrap();
                let reference = candle_gen::attention::sdpa_budgeted_bhsd_materialized(
                    &qh,
                    &kt.transpose(2, 3).unwrap(),
                    &vh,
                    1.0 / (WIDTH as f64).sqrt(),
                    None,
                    |scores| candle_nn::ops::softmax(scores, candle_gen::candle_core::D::Minus1),
                    candle_gen::ATTN_SCORES_BUDGET,
                )
                .unwrap()
                .to_dtype(value_dtype)
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .reshape((batch, SEQUENCE, HEADS * WIDTH))
                .unwrap();
                let score_shape = [batch, HEADS, SEQUENCE, SEQUENCE];
                assert!(reference
                    .sorted_nodes()
                    .iter()
                    .any(|node| node.dims() == score_shape));
                assert!(
                    !actual
                        .sorted_nodes()
                        .iter()
                        .any(|node| node.dims() == score_shape),
                    "the attention owner must not retain a quadratic score tape"
                );
                let cotangent = Tensor::arange(
                    1f32,
                    (batch * SEQUENCE * HEADS * WIDTH + 1) as f32,
                    &Device::Cpu,
                )
                .unwrap()
                .reshape(actual.shape())
                .unwrap()
                .affine(1.0 / (batch * SEQUENCE * HEADS * WIDTH) as f64, 0.0)
                .unwrap();
                let loss = |output: &Tensor| {
                    output
                        .to_dtype(DType::F32)
                        .unwrap()
                        .mul(&cotangent)
                        .unwrap()
                        .sum_all()
                        .unwrap()
                };
                let actual_grads = loss(&actual).backward().unwrap();
                let reference_grads = loss(&reference).backward().unwrap();
                let tolerance = if value_dtype == DType::BF16 || qk_dtype == DType::BF16 {
                    0.003
                } else {
                    2e-5
                };
                for (label, a, b) in [
                    ("output", &actual, &reference),
                    (
                        "dq",
                        actual_grads.get(&q).unwrap(),
                        reference_grads.get(&q).unwrap(),
                    ),
                    (
                        "dk",
                        actual_grads.get(&k).unwrap(),
                        reference_grads.get(&k).unwrap(),
                    ),
                    (
                        "dv",
                        actual_grads.get(&v).unwrap(),
                        reference_grads.get(&v).unwrap(),
                    ),
                ] {
                    let a = a.to_dtype(DType::F32).unwrap();
                    let b = b.to_dtype(DType::F32).unwrap();
                    let delta = (&a - &b).unwrap();
                    let difference = delta
                        .abs()
                        .unwrap()
                        .max_all()
                        .unwrap()
                        .to_scalar::<f32>()
                        .unwrap();
                    let norm = |t: &Tensor| {
                        t.sqr()
                            .unwrap()
                            .sum_all()
                            .unwrap()
                            .sqrt()
                            .unwrap()
                            .to_scalar::<f32>()
                            .unwrap()
                    };
                    assert!(
                        norm(&a) > 0.0 && norm(&b) > 0.0,
                        "{label}: nonzero reference and actual work"
                    );
                    let relative = norm(&delta) / norm(&b);
                    let relative_tolerance =
                        if value_dtype == DType::BF16 || qk_dtype == DType::BF16 {
                            0.02
                        } else {
                            1e-4
                        };
                    assert!(
                        difference <= tolerance,
                        "{label}: {difference} > {tolerance}"
                    );
                    assert!(
                        relative <= relative_tolerance,
                        "{label}: relative L2 {relative} > {relative_tolerance}"
                    );
                }
            }
        }
    }

    #[test]
    fn nag_edit_negative_ropes_keep_the_positive_frame_and_the_negative_offsets() {
        let (h, w, head, heads) = (2, 3, 16, 1);
        let video = h * w;
        let cpu = &Device::Cpu;
        let bits = |t: &Tensor| -> Vec<u32> {
            t.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };
        let dot = |a: &Tensor, b: &Tensor| -> f32 {
            (a * b)
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        // `caption_rope(0, n)` is exactly the text part of the ordinary table.
        for rows in [1, 4, 9] {
            let table = rope(h, w, rows, head, DType::F32, cpu).unwrap();
            assert_eq!(
                bits(&caption_rope(0, rows, head, DType::F32, cpu).unwrap()),
                bits(&table.narrow(1, video, rows).unwrap())
            );
        }
        let q = Tensor::randn(0f32, 1., (1, video, heads, head), cpu).unwrap();
        for (positive, negative) in [(3, 5), (5, 3), (4, 4)] {
            // The video keeps the positive caption's ordinary rows, so the reference offsets of the
            // positive branch are those of an edit without NAG.
            let positive_table = rope(h, w, positive, head, DType::F32, cpu).unwrap();
            let shared_video = rotate(&q, &positive_table.narrow(1, 0, video).unwrap()).unwrap();
            let (refiner, joint) =
                nag_edit_negative_ropes(positive, negative, head, DType::F32, cpu).unwrap();
            let own = rope(h, w, negative, head, DType::F32, cpu).unwrap();
            assert_eq!(
                bits(&refiner),
                bits(&own.narrow(1, video, negative).unwrap())
            );
            let own_video = rotate(&q, &own.narrow(1, 0, video).unwrap()).unwrap();
            let k = Tensor::randn(0f32, 1., (1, negative, heads, head), cpu).unwrap();
            let shifted = rotate(&k, &joint).unwrap();
            let original = rotate(&k, &own.narrow(1, video, negative).unwrap()).unwrap();
            for v in 0..video {
                for t in 0..negative {
                    let a = dot(
                        &shared_video.narrow(1, v, 1).unwrap(),
                        &shifted.narrow(1, t, 1).unwrap(),
                    );
                    let b = dot(
                        &own_video.narrow(1, v, 1).unwrap(),
                        &original.narrow(1, t, 1).unwrap(),
                    );
                    assert!(
                        (a - b).abs() < 1e-4,
                        "{positive}/{negative} v{v} t{t}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn nag_caption_ropes_keep_every_text_to_video_offset() {
        // Rotated video-text scores at the later origin equal those of each caption's own table.
        let (h, w, head, heads) = (2, 3, 16, 1);
        let video = h * w;
        let dot = |a: &Tensor, b: &Tensor| -> f32 {
            (a * b)
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        let q = Tensor::randn(0f32, 1., (1, video, heads, head), &Device::Cpu).unwrap();
        for (positive, negative) in [(3, 5), (5, 3), (4, 4)] {
            let later = rope(h, w, positive.max(negative), head, DType::F32, &Device::Cpu).unwrap();
            let (pos_rope, neg_rope) =
                nag_caption_ropes(&later, video, positive, negative).unwrap();
            let shared_video = rotate(&q, &later.narrow(1, 0, video).unwrap()).unwrap();
            for (rows, caption_rope) in [(positive, &pos_rope), (negative, &neg_rope)] {
                let own = rope(h, w, rows, head, DType::F32, &Device::Cpu).unwrap();
                let own_video = rotate(&q, &own.narrow(1, 0, video).unwrap()).unwrap();
                let k = Tensor::randn(0f32, 1., (1, rows, heads, head), &Device::Cpu).unwrap();
                let shifted = rotate(&k, caption_rope).unwrap();
                let original = rotate(&k, &own.narrow(1, video, rows).unwrap()).unwrap();
                for v in 0..video {
                    for t in 0..rows {
                        let a = dot(
                            &shared_video.narrow(1, v, 1).unwrap(),
                            &shifted.narrow(1, t, 1).unwrap(),
                        );
                        let b = dot(
                            &own_video.narrow(1, v, 1).unwrap(),
                            &original.narrow(1, t, 1).unwrap(),
                        );
                        assert!(
                            (a - b).abs() < 1e-4,
                            "{positive}/{negative} v{v} t{t}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pag_attention_perturbs_video_and_preserves_text_and_edit_reference_kv() {
        let flatten = |x: &Tensor| {
            x.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        for batch in [1, 2] {
            for (qk_dtype, value_dtype, rope_dtype) in policies() {
                let (q, k, v, r) = inputs(&Device::Cpu, batch, qk_dtype, value_dtype, rope_dtype);
                let normal = attention(&q, &k, &v, &r, HEADS).unwrap();
                let perturbed = attention_with_pag(&q, &k, &v, &r, HEADS, Some(2)).unwrap();
                assert_eq!(perturbed.dims(), [batch, SEQUENCE, HEADS * WIDTH]);
                assert_eq!(perturbed.dtype(), value_dtype);
                assert_eq!(
                    flatten(&perturbed.narrow(1, 0, 2).unwrap()),
                    flatten(&v.narrow(1, 0, 2).unwrap()),
                    "T2I video query slice must bypass spatial SDPA and receive v_video"
                );
                assert_eq!(
                    flatten(&perturbed.narrow(1, 2, 3).unwrap()),
                    flatten(&normal.narrow(1, 2, 3).unwrap()),
                    "T2I text query slice must retain full SDPA over [video, text]"
                );
                assert_ne!(
                    flatten(&perturbed.narrow(1, 0, 2).unwrap()),
                    flatten(&normal.narrow(1, 0, 2).unwrap())
                );
                assert!(attention_with_pag(&q, &k, &v, &r, HEADS, Some(6)).is_err());
            }
        }

        // Edit body queries are [text (3), video (4)], while K/V splice reference (5) in middle:
        // K_all = [text_kv, reference_kv, video_kv], V_all = [text_v, reference_v, video_v].
        for dtype in [DType::BF16, DType::F32] {
            let make_4d = |seq: usize, offset: usize| {
                let values: Vec<f32> = (0..HEADS * seq * WIDTH)
                    .map(|i| (((i * 11 + offset) % 31) as f32 - 15.) / 16.)
                    .collect();
                Tensor::from_vec(values, (1, HEADS, seq, WIDTH), &Device::Cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            let q = make_4d(7, 1);
            let k = make_4d(7, 5);
            let v = make_4d(7, 9);
            let ref_kv_a = (make_4d(5, 13), make_4d(5, 17));
            let ref_kv_b = (make_4d(5, 21), make_4d(5, 25));

            let normal_a =
                edit::edit_body_attention(&q, &k, &v, &ref_kv_a, 3, false, None).unwrap();
            let normal_b =
                edit::edit_body_attention(&q, &k, &v, &ref_kv_b, 3, false, None).unwrap();
            let pert_a = edit::edit_body_attention(&q, &k, &v, &ref_kv_a, 3, true, None).unwrap();
            let pert_b = edit::edit_body_attention(&q, &k, &v, &ref_kv_b, 3, true, None).unwrap();

            assert_eq!(pert_a.dims(), [1, HEADS, 7, WIDTH]);
            assert_eq!(pert_a.dtype(), dtype);
            assert_eq!(
                flatten(&pert_a.narrow(2, 0, 3).unwrap()),
                flatten(&normal_a.narrow(2, 0, 3).unwrap()),
                "Edit text queries must retain full attention over [text_kv, ref_kv, video_kv]"
            );
            assert_ne!(
                flatten(&pert_a.narrow(2, 0, 3).unwrap()),
                flatten(&pert_b.narrow(2, 0, 3).unwrap()),
                "Edit text queries must continue to attend to cached reference_kv"
            );
            assert_eq!(
                flatten(&pert_a.narrow(2, 3, 4).unwrap()),
                flatten(&v.narrow(2, 3, 4).unwrap()),
                "Edit video queries must receive target-length v_video without shape mismatch"
            );
            assert_eq!(
                flatten(&pert_a.narrow(2, 3, 4).unwrap()),
                flatten(&pert_b.narrow(2, 3, 4).unwrap()),
                "Edit perturbed video queries must be independent of reference_kv"
            );
            assert_ne!(
                flatten(&normal_a.narrow(2, 3, 4).unwrap()),
                flatten(&normal_b.narrow(2, 3, 4).unwrap()),
                "Unperturbed edit blocks must attend to cached reference_kv on video queries"
            );
            assert!(edit::edit_body_attention(&q, &k, &v, &ref_kv_a, 8, true, None).is_err());
        }
    }

    /// The private MOSS text-to-image PAG split this crate carried before SW-F405, kept verbatim
    /// as the oracle of the shared [`AttnPerturbation::PagSpan`] route that replaced it.
    fn retired_attention_with_pag(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        r: &Tensor,
        heads: usize,
        perturbed_video_len: Option<usize>,
    ) -> Result<Tensor> {
        // The retired private value packer, verbatim.
        fn attention_value_operand(v: &Tensor, heads: usize) -> Result<Tensor> {
            let (b, s, d) = v.dims3()?;
            // The value GEMM has the same FP32 no-op-cast layout hazard as Q/K.
            Ok(v.reshape((b, s, heads, d / heads))?
                .transpose(1, 2)?
                .to_dtype(DType::F32)?
                .contiguous()?)
        }
        let (b, s, d) = q.dims3()?;
        let output_dtype = v.dtype();
        if let Some(video_len) = perturbed_video_len {
            if video_len > s {
                return Err(CandleError::Msg(
                    "MOSS PAG video token length out of bounds".into(),
                ));
            }
            let v_video = v.narrow(1, 0, video_len)?;
            let text_len = s - video_len;
            if text_len == 0 {
                return Ok(v_video.contiguous()?);
            }
            let (qh, kh) = (
                rotated_heads(q, output_dtype, r, heads)?,
                rotated_heads(k, output_dtype, r, heads)?,
            );
            if let Some(attn_text) = fused_inference_attention(
                &qh.narrow(2, video_len, text_len)?,
                &kh,
                &v.reshape((b, s, heads, d / heads))?.transpose(1, 2)?,
            )? {
                let attn_text = attn_text.transpose(1, 2)?.reshape((b, text_len, d))?;
                return Ok(Tensor::cat(&[&v_video, &attn_text], 1)?);
            }
            let (qh, kt) = pack_qk_operands(&qh, &kh)?;
            let vh = attention_value_operand(v, heads)?;
            let qh_text = qh.narrow(2, video_len, text_len)?.contiguous()?;
            let kh = kt.transpose(2, 3)?;
            let scale = 1.0 / ((d / heads) as f64).sqrt();
            let attn_text =
                candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_budgeted_materialized(
                    &qh_text,
                    &kh,
                    &vh,
                    scale,
                    None,
                    |scores| {
                        if scores.track_op() {
                            candle_nn::ops::softmax(scores, candle_gen::candle_core::D::Minus1)
                        } else {
                            candle_nn::ops::softmax_last_dim(scores)
                        }
                    },
                    active_attn_scores_budget(),
                )?
                .to_dtype(output_dtype)?
                .transpose(1, 2)?
                .reshape((b, text_len, d))?;
            return Ok(Tensor::cat(&[&v_video, &attn_text], 1)?);
        }
        let (qh, kh) = (
            rotated_heads(q, output_dtype, r, heads)?,
            rotated_heads(k, output_dtype, r, heads)?,
        );
        if let Some(out) = fused_inference_attention(
            &qh,
            &kh,
            &v.reshape((b, s, heads, d / heads))?.transpose(1, 2)?,
        )? {
            return Ok(out.transpose(1, 2)?.reshape((b, s, d))?);
        }
        // Explicit FP32 score and value accumulation, then round to the activation dtype.
        let (qh, kt) = pack_qk_operands(&qh, &kh)?;
        let vh = attention_value_operand(v, heads)?;
        let kh = kt.transpose(2, 3)?;
        let scale = 1.0 / ((d / heads) as f64).sqrt();
        if qh.track_op()
            || kh.track_op()
            || vh.track_op()
            || candle_gen::fused_attention::in_materialized_attention_scope()
        {
            let out = candle_gen::fused_attention::training_sdpa_standard_bhsd(
                &qh,
                &kh,
                &vh,
                scale,
                None,
                candle_gen::attention::AttentionPlan::budgeted(
                    candle_gen::attention::attention_budget_from_usize(active_attn_scores_budget()),
                ),
            )?;
            return Ok(out
                .to_dtype(output_dtype)?
                .transpose(1, 2)?
                .reshape((b, s, d))?);
        }
        if let Some(out) =
            candle_gen::fused_attention::try_training_sdpa_bhsd(&qh, &kh, &vh, scale, None)?
        {
            return Ok(out
                .to_dtype(output_dtype)?
                .transpose(1, 2)?
                .reshape((b, s, d))?);
        }
        if candle_gen::train::comparison::active_stage().is_some() {
            candle_gen::train::profile::cohort_reuse(
                "moss:preexisting-composable-reference-attention",
            );
        }
        // The optimized inference kernel uses apply_op1_no_bwd and severs every Q/K adapter
        // gradient. Recorded training/recomputation graphs must use differentiable FP32 softmax.
        let out =
            candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_budgeted_materialized(
                &qh,
                &kh,
                &vh,
                scale,
                None,
                |scores| {
                    if scores.track_op() {
                        candle_nn::ops::softmax(scores, candle_gen::candle_core::D::Minus1)
                    } else {
                        candle_nn::ops::softmax_last_dim(scores)
                    }
                },
                active_attn_scores_budget(),
            )?;
        Ok(out
            .to_dtype(output_dtype)?
            .transpose(1, 2)?
            .reshape((b, s, d))?)
    }

    fn bits(x: &Tensor) -> Vec<u32> {
        x.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// Video-first rows `[video, text]`: the shared leading span is bit-identical to the retired
    /// private split for every operand dtype policy, batch, span length (none, empty, partial,
    /// whole) and a query-chunking budget.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn shared_pag_span_is_bit_identical_to_the_retired_private_t2i_split() {
        for batch in [1, 2] {
            for (qk_dtype, value_dtype, rope_dtype) in policies() {
                let (q, k, v, r) = inputs(&Device::Cpu, batch, qk_dtype, value_dtype, rope_dtype);
                for budget in [None, Some(HEADS * SEQUENCE * 2)] {
                    for video in [None, Some(0), Some(2), Some(SEQUENCE)] {
                        let (retired, shared) = with_attention_budget(budget, || {
                            (
                                retired_attention_with_pag(&q, &k, &v, &r, HEADS, video).unwrap(),
                                __model_proof_output!(attention_with_pag(
                                    &q, &k, &v, &r, HEADS, video
                                ))
                                .unwrap(),
                            )
                        });
                        let case =
                            format!("{batch} {qk_dtype:?}/{value_dtype:?} {budget:?} {video:?}");
                        assert_eq!(retired.dims(), shared.dims(), "{case}");
                        assert_eq!(retired.dtype(), shared.dtype(), "{case}");
                        assert_eq!(bits(&retired), bits(&shared), "{case}");
                    }
                }
                assert!(attention_with_pag(&q, &k, &v, &r, HEADS, Some(SEQUENCE + 1)).is_err());

                // In a materialized-attention (training) scope the PAG text rows take the same
                // kernel as unperturbed attention, `heads_attention`, and the video rows their
                // values.
                let video = 2;
                let (shared, expected) =
                    candle_gen::fused_attention::with_materialized_attention(|| {
                        let (b, s, d) = q.dims3().unwrap();
                        let qh = rotated_heads(&q, value_dtype, &r, HEADS).unwrap();
                        let kh = rotated_heads(&k, value_dtype, &r, HEADS).unwrap();
                        let vh = v
                            .reshape((b, s, HEADS, d / HEADS))
                            .unwrap()
                            .transpose(1, 2)
                            .unwrap();
                        let text =
                            heads_attention(&qh.narrow(2, video, s - video).unwrap(), &kh, &vh)
                                .unwrap();
                        let values = vh.narrow(2, 0, video).unwrap().to_dtype(text.dtype());
                        let expected = Tensor::cat(&[&values.unwrap(), &text], 2)
                            .unwrap()
                            .transpose(1, 2)
                            .unwrap()
                            .reshape((b, s, d))
                            .unwrap();
                        (
                            attention_with_pag(&q, &k, &v, &r, HEADS, Some(video)).unwrap(),
                            expected,
                        )
                    });
                let case = format!("scope {batch} {qk_dtype:?}/{value_dtype:?}");
                assert_eq!(shared.dtype(), expected.dtype(), "{case}");
                assert_eq!(bits(&shared), bits(&expected), "{case}");
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::attention_layout_tests::shared_pag_span_is_bit_identical_to_the_retired_private_t2i_split"
        );
    }

    /// Every inference route (joint, PAG text queries, edit body) takes the fused kernel for every
    /// operand dtype policy and agrees with the materialized FP32 path; a training scope never does.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an explicitly admitted CUDA device and candle-gen/flash-attn; no model weights"]
    fn cuda_inference_attention_is_fused_and_training_is_not() {
        use candle_gen::fused_attention as fused;
        const H: usize = 24;
        const D: usize = H * 128;
        let (video, text) = (24 * 32, 64);
        let s = video + text;
        let device = Device::new_cuda(0).expect("admitted logical CUDA device 0");
        let random = |dims: &[usize], dtype| {
            Tensor::randn(0f32, 1f32, dims, &device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
        };
        let f32 = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
        let norm = |t: &Tensor| {
            let sum = t.sqr().unwrap().sum_all().unwrap();
            sum.to_scalar::<f32>().unwrap().sqrt()
        };
        for (qk, value, rope_dtype) in policies() {
            let (q, k, v) = (
                random(&[1, s, D], qk),
                random(&[1, s, D], qk),
                random(&[1, s, D], value),
            );
            let r = rope(24, 32, text, 128, rope_dtype, &device).unwrap();
            let heads = |t: &Tensor| {
                t.reshape((1, s, H, 128))
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .to_dtype(value)
                    .unwrap()
            };
            let (qh, kh, vh) = (heads(&q), heads(&k), heads(&v));
            let reference = (
                random(&[1, H, 96, 128], value),
                random(&[1, H, 96, 128], value),
            );
            let joint = || attention(&q, &k, &v, &r, H).unwrap();
            let pag = || attention_with_pag(&q, &k, &v, &r, H, Some(video)).unwrap();
            let edit =
                || edit::edit_body_attention(&qh, &kh, &vh, &reference, text, false, None).unwrap();
            let routes: [(&str, &dyn Fn() -> Tensor); 3] =
                [("joint", &joint), ("pag", &pag), ("edit", &edit)];
            for (route, run) in routes {
                let calls = |enabled| {
                    let _flash = FlashToggle::set(enabled);
                    let _ = fused::take_attention_path_counts();
                    (run(), fused::take_attention_path_counts().flash)
                };
                let (actual, on) = calls(true);
                let (expected, off) = calls(false);
                assert_eq!((on, off), (1, 0), "{route} {qk:?}/{value:?}");
                assert_eq!(actual.dtype(), value);
                assert_eq!(actual.dims(), expected.dims());
                let (actual, expected) = (f32(&actual), f32(&expected));
                let relative = norm(&(&actual - &expected).unwrap()) / norm(&expected);
                println!("{route} {qk:?}/{value:?}: relative L2 {relative}");
                assert!(relative < 0.01, "{route} {qk:?}/{value:?}: {relative}");
            }
            let _flash = FlashToggle::set(true);
            let _ = fused::take_attention_path_counts();
            fused::with_materialized_attention(|| {
                joint();
                pag();
                edit();
            });
            assert_eq!(fused::take_attention_path_counts().flash, 0, "training");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an explicitly admitted CUDA device; no model weights"]
    fn production_attention_cuda_accepts_ordinary_and_dmd_layouts() {
        let device = Device::new_cuda(0).expect("admitted logical CUDA device 0");
        // The materialized path's own GEMM layouts; the fused route has its own test above.
        let _flash = FlashToggle::set(false);
        for batch in [1, 2] {
            for (qk_dtype, value_dtype, rope_dtype) in policies() {
                let (q, k, v, r) = inputs(&device, batch, qk_dtype, value_dtype, rope_dtype);
                let actual = attention(&q, &k, &v, &r, HEADS).unwrap();
                let (q, k, v, r) = inputs(&Device::Cpu, batch, qk_dtype, value_dtype, rope_dtype);
                let expected = attention(&q, &k, &v, &r, HEADS).unwrap();
                assert_eq!(actual.dims(), [batch, SEQUENCE, HEADS * WIDTH]);
                assert_eq!(actual.dtype(), value_dtype);
                let flatten = |x: Tensor| {
                    x.to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                };
                let actual = flatten(actual);
                let expected = flatten(expected);
                assert_eq!(actual.len(), expected.len());
                let tolerance = if value_dtype == DType::BF16 {
                    0.005
                } else {
                    0.0001
                };
                for (actual, expected) in actual.into_iter().zip(expected) {
                    assert!(actual.is_finite() && expected.is_finite());
                    assert!((actual - expected).abs() <= tolerance);
                }
            }
        }
    }
}

mod edit;
pub(crate) use edit::{EditCache, EditConditioning};

/// SW-6129: the DiT `rotate` is the shared `candle_gen::rope::apply_rope`.
#[cfg(test)]
mod sw6129_rope_route_tests {
    use super::*;

    /// Deterministic xorshift values in [-2, 2) (no device RNG).
    fn values(dims: &[usize], seed: u64, device: &Device) -> Tensor {
        let n: usize = dims.iter().product();
        let mut s = seed | 1;
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 4.0 - 2.0) as f32
            })
            .collect();
        Tensor::from_vec(v, dims, device).unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// The former private rotate, verbatim.
    fn former_rotate(x: &Tensor, rope: &Tensor) -> Tensor {
        let half = x.dim(3).unwrap() / 2;
        let sin = rope.narrow(2, 0, half).unwrap().unsqueeze(2).unwrap();
        let cos = rope.narrow(2, half, half).unwrap().unsqueeze(2).unwrap();
        let sin = Tensor::cat(&[&sin, &sin], 3).unwrap();
        let cos = Tensor::cat(&[&cos, &cos], 3).unwrap();
        let paired = Tensor::cat(
            &[
                &x.narrow(3, half, half).unwrap().neg().unwrap(),
                &x.narrow(3, 0, half).unwrap(),
            ],
            3,
        )
        .unwrap();
        let dtype = x.dtype();
        x.broadcast_mul(&cos.to_dtype(dtype).unwrap())
            .unwrap()
            .add(&paired.broadcast_mul(&sin.to_dtype(dtype).unwrap()).unwrap())
            .unwrap()
    }

    /// The shared route equals the former rotate bit for bit on CPU for f32 / bf16 / f16 q/k and
    /// f32 / bf16 rope tables (incl. the widened-DMD f32 q against a bf16 rope).
    #[test]
    fn shared_rope_route_matches_the_former_private_chain() {
        let (h, w, text, hd) = (3usize, 4usize, 5usize, 64usize);
        let x32 = values(&[2, h * w + text, 3, hd], 7, &Device::Cpu);
        for rope_dtype in [DType::F32, DType::BF16] {
            let r = rope(h, w, text, hd, rope_dtype, &Device::Cpu).unwrap();
            for dtype in [DType::F32, DType::BF16, DType::F16] {
                let x = x32.to_dtype(dtype).unwrap();
                let got = rotate(&x, &r).unwrap();
                assert_eq!(got.dtype(), dtype);
                assert_eq!(
                    bits(&got),
                    bits(&former_rotate(&x, &r)),
                    "{dtype:?} / {rope_dtype:?}"
                );
            }
        }
    }

    /// SW-6129 CUDA smoke: moss-image rotate (bf16, [sin|cos] table) on CUDA device 0 takes the fused strided RoPE (every call counted
    /// `fused`) and is bit-identical to the same call with the kernel switch off (the shared
    /// reference chain) — the bf16 / production-dtype run the CPU goldens cannot see.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_rope_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::rope::ROPE_PATH;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ROPE_PATH.guard(Some(true));
        // 1024^2 (64x64 latent tokens) plus 256 text tokens, 24 heads x 128, bf16.
        let r = rope(64, 64, 256, 128, DType::BF16, &dev).unwrap();
        let q = values(&[1, 4096 + 256, 24, 128], 3, &dev)
            .to_dtype(DType::BF16)
            .unwrap();
        let k = values(&[1, 4096 + 256, 24, 128], 4, &dev)
            .to_dtype(DType::BF16)
            .unwrap();
        let run = || Tensor::cat(&[rotate(&q, &r).unwrap(), rotate(&k, &r).unwrap()], 0).unwrap();
        ROPE_PATH.set_enabled(Some(true));
        let start = ROPE_PATH.thread_counts();
        let fused = run();
        let on = ROPE_PATH.thread_counts().since(&start);
        assert_eq!((on.fused, on.reference_total()), (2, 0), "{on}");
        ROPE_PATH.set_enabled(Some(false));
        let start = ROPE_PATH.thread_counts();
        let reference = run();
        let off = ROPE_PATH.thread_counts().since(&start);
        assert_eq!(off.reference_for("disabled"), 2, "{off}");
        ROPE_PATH.set_enabled(Some(true));
        let (f, r) = (bits(&fused), bits(&reference));
        let mismatches = f.iter().zip(&r).filter(|(a, b)| a != b).count();
        println!("moss-image rotate (bf16, [sin|cos] table): {mismatches} of {} elements differ; on {on}, off {off}", f.len());
        assert_eq!(mismatches, 0);
    }
}

/// SW-6129: the MOSS-Image RMSNorm + AdaLN sites are the shared fused composable-chain AdaLN
/// ([`Norm::norm_modulate`]).
#[cfg(test)]
mod sw6129_adaln_route_tests {
    use super::*;

    /// Deterministic xorshift values in `[-amp, amp) + bias` (no device RNG).
    fn values(dims: &[usize], seed: u64, amp: f32, bias: f32, device: &Device) -> Tensor {
        let n: usize = dims.iter().product();
        let mut s = seed | 1;
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * amp + bias
            })
            .collect();
        Tensor::from_vec(v, dims, device).unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// Runs `run` with the fused AdaLN switch on, then off; asserts `calls` fused calls on, the
    /// same number of `disabled` references off, and bitwise-identical outputs; prints `what`.
    #[cfg(feature = "cuda")]
    fn assert_fused_and_bit_identical(what: &str, calls: u64, run: &dyn Fn() -> Tensor) {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::modulate::ADALN_PATH;
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ADALN_PATH.guard(Some(true));
        ADALN_PATH.set_enabled(Some(true));
        let start = ADALN_PATH.thread_counts();
        let fused = run();
        let on = ADALN_PATH.thread_counts().since(&start);
        assert_eq!((on.fused, on.reference_total()), (calls, 0), "{what}: {on}");
        ADALN_PATH.set_enabled(Some(false));
        let start = ADALN_PATH.thread_counts();
        let reference = run();
        let off = ADALN_PATH.thread_counts().since(&start);
        assert_eq!(off.reference_for("disabled"), calls, "{what}: {off}");
        ADALN_PATH.set_enabled(Some(true));
        let (f, r) = (bits(&fused), bits(&reference));
        let mismatches = f.iter().zip(&r).filter(|(a, b)| a != b).count();
        println!(
            "{what}: {mismatches} of {} elements differ; on {on}, off {off}",
            f.len()
        );
        assert_eq!(mismatches, 0, "{what}");
    }

    /// The former site, verbatim: `Norm::forward`, the promotion casts, the composable modulate.
    fn former(
        n: &Norm,
        x: &Tensor,
        scale: &Tensor,
        shift: &Tensor,
        m: DType,
        out: DType,
    ) -> Tensor {
        candle_gen::modulate::modulate(
            &n.forward_composable(x).unwrap().to_dtype(m).unwrap(),
            &scale.to_dtype(m).unwrap(),
            &shift.to_dtype(m).unwrap(),
        )
        .unwrap()
        .to_dtype(out)
        .unwrap()
    }

    /// The untracked [`Norm::forward`] and [`gated_residual`] are bit-identical to the former
    /// composable chains in every dtype mix a load can produce, and a gradient-carrying operand
    /// keeps the composable chain.
    fn assert_norm_and_gated_residual_match_the_former_chains() {
        let dev = Device::Cpu;
        let d = 256;
        let x32 = values(&[2, 5, d], 3, 3.0, 0.4, &dev);
        let y32 = values(&[2, 5, d], 9, 2.0, 0.0, &dev);
        let w32 = values(&[d], 4, 0.5, 1.0, &dev);
        let m32 = values(&[1, 1, d], 5, 0.5, 0.0, &dev);
        for xd in [DType::F32, DType::BF16] {
            let x = x32.to_dtype(xd).unwrap();
            for wd in [DType::F32, xd] {
                let n = Norm(w32.to_dtype(wd).unwrap());
                let got = n.forward(&x).unwrap();
                assert_eq!(got.dtype(), n.out_dtype(xd));
                assert_eq!(
                    bits(&got),
                    bits(&n.forward_composable(&x).unwrap()),
                    "norm x {xd:?} w {wd:?}"
                );
                let m = m32.to_dtype(wd).unwrap();
                for yd in [DType::F32, DType::BF16] {
                    let y = y32.to_dtype(yd).unwrap();
                    let product = promoted(yd, wd);
                    let residual = y
                        .to_dtype(product)
                        .unwrap()
                        .broadcast_mul(&m.to_dtype(product).unwrap())
                        .unwrap();
                    let out = promoted(xd, product);
                    let want = x
                        .to_dtype(out)
                        .unwrap()
                        .add(&residual.to_dtype(out).unwrap())
                        .unwrap();
                    let got = gated_residual(&x, &y, &m).unwrap();
                    assert_eq!(got.dtype(), out);
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "residual x {xd:?} y {yd:?} m {wd:?}"
                    );
                }
            }
        }
        let tracked = candle_gen::candle_core::Var::from_tensor(&x32).unwrap();
        let grads = Norm(w32)
            .forward(tracked.as_tensor())
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        assert!(grads.get(tracked.as_tensor()).is_some());
    }

    /// CPU: bit-identical to the former norm + modulate for f32 / bf16 / f16 streams, bf16 and f32
    /// ("FP32 island") norm weights, f32 / activation-dtype modulation and an output cast, D 3072.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn norm_modulate_matches_the_former_norm_and_modulate() {
        assert_norm_and_gated_residual_match_the_former_chains();
        let dev = Device::Cpu;
        let d = 3072;
        let x32 = values(&[2, 16, d], 3, 3.0, 0.4, &dev);
        let w32 = values(&[d], 4, 0.5, 1.0, &dev);
        for xd in [DType::F32, DType::BF16, DType::F16] {
            for wd in [DType::F32, xd] {
                let n = Norm(w32.to_dtype(wd).unwrap());
                let x = x32.to_dtype(xd).unwrap();
                for md in [n.out_dtype(xd), DType::F32] {
                    let scale = values(&[2, 1, d], 5, 0.5, 0.0, &dev).to_dtype(xd).unwrap();
                    let shift = values(&[2, 1, d], 7, 0.5, 0.0, &dev).to_dtype(xd).unwrap();
                    for out in [md, xd] {
                        let got =
                            __model_proof_output!(n.norm_modulate(&x, &scale, &shift, md, out))
                                .unwrap();
                        let want = former(&n, &x, &scale, &shift, md, out);
                        assert_eq!(got.dtype(), want.dtype());
                        assert_eq!(
                            bits(&got),
                            bits(&want),
                            "x {xd:?} w {wd:?} m {md:?} o {out:?}"
                        );
                    }
                }
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::sw6129_adaln_route_tests::norm_modulate_matches_the_former_norm_and_modulate");
    }

    /// SW-6129 CUDA smoke: MOSS-Image `norm_modulate` (bf16 `[1, 4352, 3072]`, a bf16 norm weight
    /// and an f32 "FP32 island" weight, bf16 modulation rows, bf16 output) and the plain `forward` of
    /// both norms are fused (4 calls) and bit-identical to the switch-off chain.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        let dev = Device::new_cuda(0).unwrap();
        let d = 3072;
        let bf = |t: Tensor| t.to_dtype(DType::BF16).unwrap();
        let x = bf(values(&[1, 4352, d], 11, 3.0, 0.3, &dev));
        let w = values(&[d], 12, 0.5, 1.0, &dev);
        let (n_bf, n_f32) = (Norm(bf(w.clone())), Norm(w));
        let scale = bf(values(&[1, 1, d], 13, 0.5, 0.0, &dev));
        let shift = bf(values(&[1, 1, d], 14, 0.5, 0.0, &dev));
        assert_fused_and_bit_identical(
            "moss norm + norm_modulate (bf16 [1,4352,3072], bf16 + f32 weight)",
            4,
            &|| {
                let a = __model_proof_output!(n_bf.norm_modulate(
                    &x,
                    &scale,
                    &shift,
                    DType::BF16,
                    DType::BF16
                ));
                let b = n_f32.norm_modulate(&x, &scale, &shift, DType::F32, DType::BF16);
                let c = n_bf.forward(&x).unwrap();
                let d = n_f32.forward(&x).unwrap().to_dtype(DType::BF16);
                Tensor::cat(&[&a.unwrap(), &b.unwrap(), &c, &d.unwrap()], 1).unwrap()
            },
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::sw6129_adaln_route_tests::cuda_bf16_adaln_route_is_fused_and_bit_identical");
    }
}
