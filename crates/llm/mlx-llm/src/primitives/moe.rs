//! The sparse Mixture-of-Experts feed-forward — the **one** routing module every MoE family in this
//! crate reaches (sc-24440): Qwen2-MoE and DeepSeek-V2 through the generic
//! [`CausalLm`](crate::models::CausalLm), Qwen3.6-MoE (`qwen3_5_moe`) through
//! [`Qwen35Model`](crate::models::Qwen35Model).
//!
//! Routing never leaves the device. The router's softmax, the top-k (`argpartition`), the
//! renormalization / routed scaling and the expert dispatch are all lazy MLX ops, so a decode
//! step's MoE layers add nothing that forces an evaluation mid-step — the router this replaced
//! read its probabilities back with `as_slice` once per layer to pick the experts on the host,
//! draining the GPU pipeline every layer.
//!
//! The routed experts are held **stacked** (`[experts, out, in]` per projection, dense or
//! group-wise quantized) and dispatched with `gather_mm` / `gather_qmm`: each (token, slot) pair
//! multiplies against the expert its index names, so only the routed experts' weights are read.
//! A checkpoint that stores gate‖up as one fused bank (Qwen3.6's `experts.gate_up_proj`,
//! `[experts, 2·inter, in]`) keeps it fused: one gathered matmul produces both halves and the
//! per-token **activations** are split, instead of splitting the bank into two weight copies at
//! load (sc-24446) — which held a second copy of ~44 GB of Qwen3.6-35B-A3B expert weights.
//! Prefill-sized batches sort the pairs by expert first (the `sorted_indices` fast path) and
//! unsort afterwards, exactly as mlx-lm's `SwitchGLU` does.

use mlx_rs::ops::indexing::take_along_axis;
use mlx_rs::ops::{
    add, argpartition_axis, argsort_axis, divide, floor_divide, gather_mm, gather_qmm, maximum,
    multiply, negative, quantize, sigmoid, softmax_axis, split_sections, stack_axis, sum_axis,
};
use mlx_rs::{ops::indexing::IndexOp, Array, Dtype};

use crate::decode::step_profile;
use crate::error::{Error, Result};
use crate::primitives::activation::{gelu_tanh, ActivationRole};
use crate::primitives::decode_kernels;
#[cfg(test)]
use crate::primitives::nn::linear;
use crate::primitives::nn::{rms_norm_unscaled, sigmoid_fp32, silu, silu_fp32};
use crate::primitives::projection::{infer_mlx_affine_geometry, Projection, QuantGrid, QuantSpec};
use crate::primitives::quant::{in_compute_dtype, quantize_on_stored_grid};

/// Whether `key` names a stacked 3-D expert projection bank (`experts.gate_up_proj` or
/// `experts.down_proj`, covering both `.mlp.experts.*` and Gemma 4's `.experts.*`).
pub(crate) fn is_stacked_expert_key(key: &str) -> bool {
    key.ends_with(".experts.gate_up_proj") || key.ends_with(".experts.down_proj")
}

/// Gating activation applied inside [`GateUp`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GateUpActivation {
    /// SwiGLU (`silu(gate) * up`), used by Qwen2-MoE / DeepSeek-V2 / Qwen3.5-MoE / Qwen4.
    #[default]
    Silu,
    /// GeGLU (`gelu_pytorch_tanh(gate) * up`) under [`ActivationRole`], used by Gemma 4 MoE.
    GeluApprox(ActivationRole),
}

/// Routed (token, slot) pairs at or above this count are sorted by expert before the gathered
/// matmuls — mlx-lm's `SwitchGLU` threshold. Below it (every single-sequence decode step) the
/// indices go in unsorted, as the router produced them.
const SORT_THRESHOLD: i32 = 64;

/// One routed-expert projection, stacked across the bank: expert `e`'s `[out, in]` weight is
/// slice `e` of the leading axis.
#[derive(Debug)]
pub enum SwitchLinear {
    /// Dense `[experts, out, in]` weights, dispatched with `gather_mm`.
    Dense {
        /// The stacked weight.
        weight: Array,
    },
    /// Original per-expert source operators, indexed in the same order as the router.
    Source {
        parts: Vec<Projection>,
        shape: [i32; 2],
    },
    /// Group-wise quantized weights (`[experts, out, packed]` plus per-group scales / biases),
    /// dispatched with `gather_qmm`.
    Quantized {
        /// Packed quantized weight.
        weight: Array,
        /// Per-group scales.
        scales: Array,
        /// Per-group biases (zero-points).
        biases: Array,
        /// Elements per quantization group.
        group_size: i32,
        /// Bits per weight.
        bits: i32,
    },
}

impl SwitchLinear {
    /// From a dense stacked `[experts, out, in]` weight, quantized group-wise (per expert row,
    /// the same groups a per-expert quantize forms) when `quant` is set.
    pub fn load(weight: Array, quant: Option<QuantSpec>) -> Result<Self> {
        match quant {
            None => Ok(Self::Dense { weight }),
            Some(q) => {
                let (weight, scales, biases) = match q.grid {
                    QuantGrid::Computed => quantize(&weight, q.group_size, q.bits)?,
                    QuantGrid::Stored => quantize_on_stored_grid(&weight, q.group_size, q.bits)?,
                };
                Ok(Self::Quantized {
                    weight,
                    scales,
                    biases,
                    group_size: q.group_size,
                    bits: q.bits,
                })
            }
        }
    }

    /// Retain the slices of a publisher's [experts, output, input] FP8 bank.
    pub(crate) fn from_checkpoint(
        w: &(impl mlx_layers::MlxWeightSource + ?Sized),
        key: &str,
        shape: [i32; 3],
        dense: impl FnOnce() -> Result<Array>,
        quant: Option<QuantSpec>,
    ) -> Result<Self> {
        if let Some(bank) = Self::from_scalar_source(w, key, shape, false, None)? {
            return Ok(bank);
        }
        let weight = dense()?;
        if weight.shape() != shape {
            return Err(Error::Config(format!(
                "{key}: expected {shape:?}, got {:?}",
                weight.shape()
            )));
        }
        Self::load(weight, quant)
    }

    /// A bank of `shape` stored quantized: `{key}.weight`, `{key}.scales` and `{key}.biases`.
    pub(crate) fn from_stored(
        w: &(impl mlx_layers::MlxWeightSource + ?Sized),
        key: &str,
        [experts, out, input]: [i32; 3],
        spec: QuantSpec,
        compute: Dtype,
    ) -> Result<Self> {
        if spec.group_size <= 0
            || !matches!(spec.bits, 4 | 8)
            || input <= 0
            || input % spec.group_size != 0
        {
            return Err(Error::Config(format!(
                "{key}: invalid affine quantization Q{} group {} for input width {input}",
                spec.bits, spec.group_size
            )));
        }
        let part = |name: &str, width: i32| -> Result<Array> {
            let full_key = format!("{key}.{name}");
            let part = w
                .get(&full_key)
                .ok_or_else(|| Error::MissingTensor(full_key.clone()))?;
            let expected = [experts, out, width];
            if part.shape() != expected {
                return Err(Error::Config(format!(
                    "{full_key}: expected {expected:?} for Q{} in groups of {}, got {:?}",
                    spec.bits,
                    spec.group_size,
                    part.shape()
                )));
            }
            Ok(part.clone())
        };
        let groups = input / spec.group_size;
        let per_word = 32 / spec.bits;
        Ok(Self::Quantized {
            weight: part("weight", input / per_word)?,
            scales: in_compute_dtype(part("scales", groups)?, compute)?,
            biases: in_compute_dtype(part("biases", groups)?, compute)?,
            group_size: spec.group_size,
            bits: spec.bits,
        })
    }

    /// Load a stacked `[experts, out, input]` expert bank from a checkpoint, keeping pre-quantized
    /// MLX banks (`{key}.{weight,scales,biases}`) and native FP8 banks quantized in memory, and
    /// quantizing dense banks on load when `quant` is `Some`.
    pub(crate) fn from_bank(
        w: &(impl mlx_layers::MlxWeightSource + ?Sized),
        key: &str,
        [experts, out, input]: [i32; 3],
        weight_dtype: Dtype,
        quant: Option<QuantSpec>,
        stored_quant: Option<QuantSpec>,
    ) -> Result<Self> {
        let scales_key = format!("{key}.scales");
        if w.peek(&scales_key).is_some() {
            let w_key = format!("{key}.weight");
            let b_key = format!("{key}.biases");
            let weight = w
                .get(&w_key)
                .ok_or_else(|| Error::MissingTensor(w_key.clone()))?;
            let scales = w
                .get(&scales_key)
                .ok_or_else(|| Error::MissingTensor(scales_key.clone()))?;
            let biases = w
                .get(&b_key)
                .ok_or_else(|| Error::MissingTensor(b_key.clone()))?;
            let ws = weight.shape();
            let ss = scales.shape();
            let bs = biases.shape();
            let spec = (ws.len() == 3
                && ss.len() == 3
                && bs == ss
                && ws[0] == experts
                && ss[0] == experts
                && ws[1] == out
                && ss[1] == out)
                .then(|| infer_mlx_affine_geometry(&ws[1..], &ss[1..], &bs[1..], Some(input), stored_quant))
                .flatten()
                .ok_or_else(|| {
                    Error::Config(format!(
                        "cannot infer MLX affine quantization geometry for expert bank `{key}`: \
                         weight={ws:?}, scales={ss:?}, biases={bs:?}, expected=[{experts}, {out}, {input}], hint={stored_quant:?}"
                    ))
                })?;
            return Self::from_stored(w, key, [experts, out, input], spec, weight_dtype);
        }
        Self::from_checkpoint(
            w,
            key,
            [experts, out, input],
            || {
                let raw = w
                    .get(key)
                    .or_else(|| w.get(&format!("{key}.weight")))
                    .ok_or_else(|| Error::MissingTensor(key.to_owned()))?;
                if raw.dtype() == weight_dtype {
                    Ok(raw.clone())
                } else {
                    Ok(raw.as_dtype(weight_dtype)?)
                }
            },
            quant,
        )
    }

    /// Bind source scalar FP8 bank axes in declared architecture order. Some publishers
    /// store each expert in input-major order and keep a separate per-expert bias.
    pub fn from_scalar_source(
        w: &(impl mlx_layers::MlxWeightSource + ?Sized),
        key: &str,
        shape: [i32; 3],
        input_major: bool,
        bias: Option<&Array>,
    ) -> Result<Option<Self>> {
        use mlx_layers::ComfyQuantFormat;
        if let Some(blob) = w.get(&format!("{key}.comfy_quant")) {
            let desc = mlx_layers::convrot_int8::descriptor(blob, key)?;
            if !matches!(
                desc.format,
                ComfyQuantFormat::Float8E4M3Fn | ComfyQuantFormat::Float8E5M2
            ) {
                return Err(Error::Config(format!(
                    "{key}: stacked source requires a scalar FP8 scale for the entire expert bank"
                )));
            }
            let codes = w.require(key)?;
            let [e, n, k] = shape;
            let (rows, cols) = if input_major { (k, n) } else { (n, k) };
            if codes.shape() != [e, rows, cols]
                || shape.iter().any(|n| *n <= 0)
                || bias.is_some_and(|b| b.shape() != [e, n])
            {
                return Err(Error::Config(format!(
                    "{key}: invalid expert bank geometry"
                )));
            }
            let scales = w.get(&format!("{key}.weight_scale")).cloned();
            let input = w.get(&format!("{key}.input_scale")).cloned();
            let observation = w.observation(key);
            let all_rows = e.checked_mul(rows).ok_or_else(|| {
                Error::Config(format!("{key}: expert bank exceeds MLX row range"))
            })?;
            let matrix = mlx_layers::fp8::Fp8Linear::from_source(
                desc.format,
                codes.reshape(&[all_rows, cols])?,
                scales,
                input,
                &[all_rows as usize, cols as usize],
                None,
                desc.full_precision_matrix_mult,
            )?;
            let mut parts = Vec::with_capacity(e as usize);
            for i in 0..e {
                let mut op = matrix.slice_rows(i * rows, (i + 1) * rows)?;
                if input_major {
                    op = op.transposed_scalar()?;
                }
                if let Some(bias) = bias {
                    op.set_bias(bias.index(i))?;
                }
                if let Some(obs) = &observation {
                    op.observe(obs.expert(i as usize, rows as usize, cols as usize)?)?;
                }
                parts.push(Projection::Native(mlx_layers::NativeProjection::Fp8(op)));
            }
            w.native_bound();
            return Ok(Some(Self::Source {
                parts,
                shape: [n, k],
            }));
        }
        Ok(None)
    }

    /// Project ordered active token groups with a shared router boundary vector.
    pub fn project_sorted(&self, x: &Array, idx: &Array, offsets: &[i32]) -> Result<Array> {
        if offsets.len() != self.num_experts() + 1
            || offsets.first() != Some(&0)
            || offsets.last().copied() != x.shape().first().copied()
            || offsets.windows(2).any(|s| s[1] < s[0])
        {
            return Err(Error::Config("invalid source expert boundaries".into()));
        }
        self.forward(x, idx, true, Some(offsets))
    }

    /// Stack per-expert projections (a checkpoint that stores each expert under its own key).
    ///
    /// Every part must share one representation: all dense, or all quantized with one group size
    /// and bit width, and none may carry an additive bias (no MoE checkpoint has expert biases).
    /// A mixed bank, or a Prism one, has no gathered kernel and is refused at load.
    pub fn stack(parts: Vec<Projection>) -> Result<Self> {
        let Some(first) = parts.first() else {
            return Err(Error::Config(
                "an MoE expert bank needs at least one expert".into(),
            ));
        };
        if parts.iter().any(|p| matches!(p, Projection::Native(_))) {
            let shape = first.expert_shape()?;
            for p in &parts {
                if p.expert_shape()? != shape {
                    return Err(Error::Config(
                        "routed experts disagree on input/output geometry".into(),
                    ));
                }
            }
            return Ok(Self::Source { parts, shape });
        }
        match first {
            Projection::Dense { .. } => {
                let mut weights = Vec::with_capacity(parts.len());
                for p in &parts {
                    match p {
                        Projection::Dense { weight, bias: None } => weights.push(weight),
                        _ => return Err(mixed_bank()),
                    }
                }
                Ok(Self::Dense {
                    weight: stack_axis(&weights, 0)?,
                })
            }
            Projection::Quantized(q0) => {
                let (group_size, bits) = (q0.group_size, q0.bits);
                let (mut ws, mut ss, mut bs) = (Vec::new(), Vec::new(), Vec::new());
                for p in &parts {
                    match p {
                        Projection::Quantized(q)
                            if q.group_size == group_size && q.bits == bits && q.bias.is_none() =>
                        {
                            ws.push(&q.weight);
                            ss.push(&q.scales);
                            bs.push(&q.biases);
                        }
                        _ => return Err(mixed_bank()),
                    }
                }
                Ok(Self::Quantized {
                    weight: stack_axis(&ws, 0)?,
                    scales: stack_axis(&ss, 0)?,
                    biases: stack_axis(&bs, 0)?,
                    group_size,
                    bits,
                })
            }
            Projection::Native(_) => unreachable!("source bank handled above"),
            Projection::Prism(_) => Err(Error::Unsupported(
                "Prism packed MoE experts have no gathered matmul".into(),
            )),
            Projection::Adapted(_) => Err(Error::Unsupported(
                "adapted MoE experts have no gathered matmul".into(),
            )),
        }
    }

    /// `x @ weight[idx]ᵀ` for every index: `x` `[.., 1, in]` broadcast against `idx`'s shape,
    /// giving `[.., 1, out]` per index.
    fn forward(
        &self,
        x: &Array,
        idx: &Array,
        sorted: bool,
        offsets: Option<&[i32]>,
    ) -> Result<Array> {
        self.forward_with_upcast(x, idx, sorted, offsets, false)
    }

    /// [`Self::forward`] with optional transient upcasting of compact weights / affine scales to
    /// `x.dtype()` when compute precision is wider than resident weight storage.
    fn forward_with_upcast(
        &self,
        x: &Array,
        idx: &Array,
        sorted: bool,
        offsets: Option<&[i32]>,
        upcast: bool,
    ) -> Result<Array> {
        Ok(match self {
            Self::Source { parts, .. } => {
                let offsets = offsets.ok_or_else(|| {
                    Error::Config("source expert bank requires sorted router offsets".into())
                })?;
                let mut outputs = Vec::new();
                for (p, span) in parts.iter().zip(offsets.windows(2)) {
                    if span[0] < span[1] {
                        let slice = x.index(span[0]..span[1]);
                        outputs.push(if upcast {
                            p.forward_upcast(&slice)?
                        } else {
                            p.forward(&slice)?
                        });
                    }
                }
                mlx_rs::ops::concatenate_axis(&outputs.iter().collect::<Vec<_>>(), 0)?
            }
            Self::Dense { weight } => {
                // MLX's CPU backend only implements `GatherMM` in `Float32`; widen transiently on
                // CPU streams while keeping native BF16/F16 on Metal GPU streams.
                if x.dtype() != Dtype::Float32
                    && !crate::primitives::stream_is_gpu(&mlx_rs::Stream::task_local_or_default())
                {
                    let out_dt = x.dtype();
                    let xf32 = x.as_dtype(Dtype::Float32)?;
                    let wf32 = weight.as_dtype(Dtype::Float32)?;
                    gather_mm(&xf32, wf32.swap_axes(-1, -2)?, None, idx, sorted)?
                        .as_dtype(out_dt)?
                } else {
                    let w = if upcast && weight.dtype() != x.dtype() {
                        weight.as_dtype(x.dtype())?
                    } else {
                        weight.clone()
                    };
                    gather_mm(x, w.swap_axes(-1, -2)?, None, idx, sorted)?
                }
            }
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => {
                let dt = x.dtype();
                let s = if upcast && scales.dtype() != dt {
                    scales.as_dtype(dt)?
                } else {
                    scales.clone()
                };
                let b = if upcast && biases.dtype() != dt {
                    biases.as_dtype(dt)?
                } else {
                    biases.clone()
                };
                gather_qmm(
                    x,
                    weight,
                    &s,
                    &b,
                    None,
                    idx,
                    true,
                    *group_size,
                    *bits,
                    sorted,
                )?
            }
        })
    }

    fn forward_with_lora(
        &self,
        x: &Array,
        idx: &Array,
        sorted: bool,
        offsets: Option<&[i32]>,
        upcast: bool,
        lora: Option<&ExpertLora>,
    ) -> Result<Array> {
        let out = self.forward_with_upcast(x, idx, sorted, offsets, upcast)?;
        match lora {
            Some(lora) if lora.scale != 0.0 => {
                Ok(add(&out, lora.residual(x, idx, sorted, out.dtype())?)?)
            }
            _ => Ok(out),
        }
    }

    /// The experts stacked on the leading axis.
    pub fn num_experts(&self) -> usize {
        match self {
            Self::Source { parts, .. } => parts.len(),
            Self::Dense { weight } | Self::Quantized { weight, .. } => {
                weight.shape().first().copied().unwrap_or(0) as usize
            }
        }
    }

    /// Whether the bank is quantized.
    pub fn is_quantized(&self) -> bool {
        matches!(self, Self::Quantized { .. } | Self::Source { .. })
    }

    /// Affine quantization parameters when stored/loaded as [`SwitchLinear::Quantized`].
    pub fn quant_spec(&self) -> Option<QuantSpec> {
        match self {
            Self::Quantized {
                group_size, bits, ..
            } => Some(QuantSpec {
                group_size: *group_size,
                bits: *bits,
                grid: QuantGrid::Computed,
            }),
            Self::Dense { .. } | Self::Source { .. } => None,
        }
    }

    /// Output rows per expert (`out` of `[experts, out, in]`).
    fn out_features(&self) -> i32 {
        match self {
            Self::Source { shape, .. } => shape[0],
            Self::Dense { weight } | Self::Quantized { weight, .. } => {
                weight.shape().get(1).copied().unwrap_or(0)
            }
        }
    }

    /// The arrays the bank holds, for load-time materialization (sc-24446).
    pub(crate) fn push_arrays(&self, out: &mut Vec<Array>) {
        match self {
            Self::Source { parts, .. } => {
                for p in parts {
                    p.push_arrays(out);
                }
            }
            Self::Dense { weight } => out.push(weight.clone()),
            Self::Quantized {
                weight,
                scales,
                biases,
                ..
            } => out.extend([weight.clone(), scales.clone(), biases.clone()]),
        }
    }
}

/// PEFT ParamWrapper stores A in expert/rank order and B in rank/expert order.
#[derive(Debug)]
pub(crate) struct ExpertLora {
    a: Array, // [expert, in, rank]
    b: Array, // [expert, rank, out]
    scale: f32,
}

impl ExpertLora {
    pub(crate) fn new(a: &Array, b: &Array, experts: i32, rank: i32, scale: f32) -> Result<Self> {
        Ok(Self {
            a: a.reshape(&[experts, rank, a.shape()[1]])?.swap_axes(1, 2)?,
            // PEFT interleaves experts on B's last axis. Pack this once in the
            // adapter materialization group so gather_mm can read its matrix rows directly.
            b: crate::primitives::nn::contiguous(
                &b.reshape(&[b.shape()[0], rank, experts])?
                    .transpose_axes(&[2, 1, 0])?,
            )?,
            scale,
        })
    }

    fn residual(&self, x: &Array, idx: &Array, sorted: bool, dtype: Dtype) -> Result<Array> {
        let compute_dt = if self.a.dtype() != Dtype::Float32
            && !crate::primitives::stream_is_gpu(&mlx_rs::Stream::task_local_or_default())
        {
            Dtype::Float32
        } else {
            self.a.dtype()
        };
        let x = x.as_dtype(compute_dt)?;
        let a = if self.a.dtype() == compute_dt {
            self.a.clone()
        } else {
            self.a.as_dtype(compute_dt)?
        };
        let b = if self.b.dtype() == compute_dt {
            self.b.clone()
        } else {
            self.b.as_dtype(compute_dt)?
        };
        let low = gather_mm(&x, &a, None, idx, sorted)?;
        let delta = gather_mm(&low, &b, None, idx, sorted)?;
        Ok(
            multiply(&delta, Array::from_f32(self.scale).as_dtype(delta.dtype())?)?
                .as_dtype(dtype)?,
        )
    }
}

/// The routed experts' gate and up projections.
#[derive(Debug)]
pub enum GateUp {
    /// One bank over gate‖up rows (`[experts, 2·inter, in]`, gate rows first) — the layout
    /// Qwen3.6 and Gemma 4 26B-A4B ship as `experts.gate_up_proj`. One gathered matmul yields
    /// `[.., 2·inter]`, split into gate and up per token.
    Fused(SwitchLinear),
    /// Separate gate and up banks (per-expert checkpoints, stacked at load).
    Split {
        /// The gate bank `[experts, inter, in]`.
        gate: SwitchLinear,
        /// The up bank `[experts, inter, in]`.
        up: SwitchLinear,
    },
}

impl GateUp {
    /// `act(gate) * up` for `x` routed through `idx`.
    #[allow(clippy::too_many_arguments)]
    fn forward_gated(
        &self,
        x: &Array,
        idx: &Array,
        sorted: bool,
        offsets: Option<&[i32]>,
        qwen4: bool,
        activation: GateUpActivation,
        upcast: bool,
        lora: Option<&ExpertLora>,
    ) -> Result<Array> {
        let apply = |gate: &Array, up: &Array| -> Result<Array> {
            match activation {
                GateUpActivation::Silu => silu_times(gate, up, qwen4),
                GateUpActivation::GeluApprox(role) => Ok(multiply(&gelu_tanh(gate, role)?, up)?),
            }
        };
        match self {
            Self::Fused(bank) => {
                let gu = bank.forward_with_lora(x, idx, sorted, offsets, upcast, lora)?;
                if qwen4 && activation == GateUpActivation::Silu {
                    if let Some(out) = decode_kernels::silu_times(&gu, None)? {
                        return Ok(out);
                    }
                }
                let halves = split_sections(&gu, &[bank.out_features() / 2], -1)?;
                apply(&halves[0], &halves[1])
            }
            Self::Split { gate, up } => {
                let mut g = gate.forward_with_upcast(x, idx, sorted, offsets, upcast)?;
                let mut u = up.forward_with_upcast(x, idx, sorted, offsets, upcast)?;
                if let Some(lora) = lora {
                    if lora.scale != 0.0 {
                        let delta = lora.residual(x, idx, sorted, g.dtype())?;
                        let halves = split_sections(&delta, &[gate.out_features()], -1)?;
                        g = add(&g, &halves[0])?;
                        u = add(&u, &halves[1])?;
                    }
                }
                apply(&g, &u)
            }
        }
    }

    /// Underlying [`SwitchLinear`] bank(s) in deterministic order.
    pub fn banks(&self) -> Vec<(&'static str, &SwitchLinear)> {
        match self {
            Self::Fused(bank) => vec![("gate_up", bank)],
            Self::Split { gate, up } => vec![("gate", gate), ("up", up)],
        }
    }
}

fn mixed_bank() -> Error {
    Error::Unsupported(
        "MoE experts must share one representation (all dense, or all quantized with one group \
         size / bit width, without bias) to be dispatched with a gathered matmul"
            .into(),
    )
}

/// `silu(gate) * up`, as [`SparseMoe::for_qwen4`] says.
fn silu_times(gate: &Array, up: &Array, qwen4: bool) -> Result<Array> {
    if !qwen4 {
        return Ok(multiply(&silu(gate)?, up)?);
    }
    match decode_kernels::silu_times(gate, Some(up))? {
        Some(out) => Ok(out),
        None => Ok(multiply(&silu_fp32(gate)?, up)?),
    }
}

/// `x` through `projection`, as [`SparseMoe::for_qwen4`] says.
fn project(projection: &Projection, x: &Array, qwen4: bool) -> Result<Array> {
    match qwen4 {
        true => projection.forward_with_dense(x, decode_kernels::linear),
        false => projection.forward(x),
    }
}

/// A SwiGLU MLP over three projections — the always-on shared expert.
#[derive(Debug)]
pub struct SwiGlu {
    /// Gate projection.
    pub gate: Projection,
    /// Up projection.
    pub up: Projection,
    /// Down projection.
    pub down: Projection,
}

impl SwiGlu {
    fn forward(&self, x: &Array, qwen4: bool) -> Result<Array> {
        let gate = project(&self.gate, x, qwen4)?;
        let up = project(&self.up, x, qwen4)?;
        project(&self.down, &silu_times(&gate, &up, qwen4)?, qwen4)
    }

    /// The arrays the three projections hold, for load-time materialization (sc-24446).
    pub(crate) fn push_arrays(&self, out: &mut Vec<Array>) {
        for p in [&self.gate, &self.up, &self.down] {
            p.push_arrays(out);
        }
    }
}

/// How the router turns probabilities into expert weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeRouting {
    /// Experts each token is routed to.
    pub experts_per_tok: usize,
    /// Renormalize the top-k probabilities to sum to 1 (Qwen3.6-MoE; Qwen2-MoE when its config
    /// says so). Otherwise they are multiplied by `routed_scaling_factor`.
    pub norm_topk_prob: bool,
    /// Multiplier on the un-normalized routed weights (DeepSeek-V2); `1.0` for Qwen2-MoE. Ignored
    /// when `norm_topk_prob`.
    pub routed_scaling_factor: f32,
}

/// A sparse Mixture-of-Experts FFN: a softmax router over the stacked routed experts (top-k per
/// token) plus an always-on shared expert, optionally sigmoid-gated (Qwen2-MoE, Qwen3.6-MoE) or
/// added ungated (DeepSeek-V2). `n_group` / `topk_group` group-limited routing (DeepSeek-V2-236B /
/// V3) is not modelled — V2-Lite uses plain greedy top-k.
#[derive(Debug)]
pub struct SparseMoe {
    /// Router weight `[experts, hidden]`.
    router: Projection,
    gate_up: GateUp,
    down: SwitchLinear,
    num_experts: usize,
    pub(crate) gate_up_lora: Option<ExpertLora>,
    pub(crate) down_lora: Option<ExpertLora>,
    pub(crate) shared: Box<SwiGlu>,
    /// Shared-expert sigmoid gate `[1, hidden]`; `None` ⇒ the shared expert is added ungated.
    shared_gate: Option<Projection>,
    routing: MoeRouting,
    qwen4: bool,
}

impl SparseMoe {
    /// Assemble the block. `router` is `[experts, hidden]`; `gate` / `up` / `down` are the stacked
    /// routed-expert projections (`[experts, inter, hidden]` / `[experts, hidden, inter]`). A bank
    /// whose expert count disagrees with the router's rows is refused: the gathered matmuls would
    /// index past it without complaint.
    pub fn new(
        router: Array,
        gate: SwitchLinear,
        up: SwitchLinear,
        down: SwitchLinear,
        shared: SwiGlu,
        shared_gate: Option<Array>,
        routing: MoeRouting,
    ) -> Result<Self> {
        Self::with_gate_up(
            Projection::load(router, None)?,
            GateUp::Split { gate, up },
            down,
            shared,
            shared_gate.map(|w| Projection::load(w, None)).transpose()?,
            routing,
        )
    }

    /// Assemble the block over a **fused** gate‖up bank `[experts, 2·inter, hidden]` (gate rows
    /// first — Qwen3.6's `experts.gate_up_proj`), dispatched as one gathered matmul whose output
    /// is split per token. A bank with an odd row count has no gate/up split and is refused.
    pub fn fused(
        router: Array,
        gate_up: SwitchLinear,
        down: SwitchLinear,
        shared: SwiGlu,
        shared_gate: Option<Array>,
        routing: MoeRouting,
    ) -> Result<Self> {
        if gate_up.out_features() % 2 != 0 || gate_up.out_features() == 0 {
            return Err(Error::Config(format!(
                "a fused MoE gate_up bank needs an even, non-zero row count (gate ‖ up), got {}",
                gate_up.out_features()
            )));
        }
        Self::with_gate_up(
            Projection::load(router, None)?,
            GateUp::Fused(gate_up),
            down,
            shared,
            shared_gate.map(|w| Projection::load(w, None)).transpose()?,
            routing,
        )
    }

    pub(crate) fn with_gate_up(
        router: Projection,
        gate_up: GateUp,
        down: SwitchLinear,
        shared: SwiGlu,
        shared_gate: Option<Projection>,
        routing: MoeRouting,
    ) -> Result<Self> {
        let num_experts = router.expert_shape()?[0] as usize;
        if matches!(&gate_up, GateUp::Fused(bank) if bank.out_features()==0 || bank.out_features()%2!=0)
        {
            return Err(Error::Config(
                "fused gate/up requires an even nonzero output width".into(),
            ));
        }
        if num_experts == 0 {
            return Err(Error::Config(
                "an MoE router needs at least one expert".into(),
            ));
        }
        let mut banks = gate_up.banks();
        banks.push(("down", &down));
        for (name, bank) in banks {
            if bank.num_experts() != num_experts {
                return Err(Error::Config(format!(
                    "an MoE router over {num_experts} experts needs as many {name} experts, got {}",
                    bank.num_experts()
                )));
            }
        }
        Ok(Self {
            router,
            gate_up,
            down,
            num_experts,
            shared: Box::new(shared),
            gate_up_lora: None,
            down_lora: None,
            shared_gate,
            routing,
            qwen4: false,
        })
    }

    /// Run as Qwen4 does, which other models do not, so that their outputs stay what they are. The
    /// block runs the kernels of [`decode_kernels`] where they apply. The SiLU of every expert and the shared expert's sigmoid are computed in
    /// f32 and rounded once, as in Transformers; MLX otherwise rounds after each step inside them,
    /// which in bf16 is 1.6 to 1.8 times the error. Qwen4 always divides the chosen experts' weights
    /// by their sum.
    pub(crate) fn for_qwen4(mut self) -> Self {
        debug_assert!(self.routing.norm_topk_prob);
        self.qwen4 = true;
        self
    }

    /// The routed-expert count.
    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    /// Whether the routed experts are quantized.
    pub fn is_quantized(&self) -> bool {
        self.down.is_quantized()
    }

    pub(crate) fn expert_projection_shape(&self, gate_up: bool) -> Result<[i32; 2]> {
        let hidden = self.router.expert_shape()?[1];
        let inter = match &self.gate_up {
            GateUp::Fused(bank) => bank.out_features() / 2,
            GateUp::Split { gate, .. } => gate.out_features(),
        };
        Ok(if gate_up {
            [2 * inter, hidden]
        } else {
            [self.down.out_features(), inter]
        })
    }

    #[cfg(all(test, feature = "model-inference-proof"))]
    pub(crate) fn probe_routed_lora(
        &self,
        gate_up: bool,
        x: &Array,
        ids: &Array,
    ) -> Result<(Array, Array)> {
        let (bank, lora) = if gate_up {
            let GateUp::Fused(bank) = &self.gate_up else {
                return Err(Error::Config(
                    "proof requires the published fused expert bank".into(),
                ));
            };
            (bank, self.gate_up_lora.as_ref())
        } else {
            (&self.down, self.down_lora.as_ref())
        };
        let packed = &lora.expect("installed routed factors").b;
        let &[_, rank, out] = packed.shape() else {
            panic!("expected an expert B bank")
        };
        assert_eq!(
            packed.strides(),
            &[rank as usize * out as usize, out as usize, 1]
        );
        Ok((
            bank.forward(x, ids, false, None)?,
            bank.forward_with_lora(x, ids, false, None, false, lora)?,
        ))
    }

    pub(crate) fn push_adapter_arrays(&self, out: &mut Vec<Array>) {
        self.for_each_shared_projection(&mut |p| p.push_adapter_arrays(out));
        for lora in [&self.gate_up_lora, &self.down_lora].into_iter().flatten() {
            out.extend([lora.a.clone(), lora.b.clone()]);
        }
    }

    /// Whether gate and up are dispatched as one fused bank.
    pub fn is_fused(&self) -> bool {
        matches!(self.gate_up, GateUp::Fused(_))
    }

    /// The always-on shared expert's projections.
    pub(crate) fn for_each_shared_projection(&self, f: &mut dyn FnMut(&Projection)) {
        for p in [&self.shared.gate, &self.shared.up, &self.shared.down] {
            f(p);
        }
    }

    /// Every array the block holds, for load-time materialization (sc-24446).
    pub(crate) fn push_arrays(&self, out: &mut Vec<Array>) {
        self.router.push_arrays(out);
        for (_, bank) in self.gate_up.banks() {
            bank.push_arrays(out);
        }
        self.down.push_arrays(out);
        self.shared.push_arrays(out);
        if let Some(g) = &self.shared_gate {
            g.push_arrays(out);
        }
    }

    /// Route every token on the device: the top-k expert indices `[t, k]` (uint32) and their
    /// weights `[t, k]` (f32), from `xf` `[t, hidden]`.
    pub fn route(&self, xf: &Array) -> Result<(Array, Array)> {
        let k = self.routing.experts_per_tok.clamp(1, self.num_experts) as i32;
        let logits = project(&self.router, xf, self.qwen4)?; // [t, E]
        if self.qwen4 {
            if let Some(routed) = decode_kernels::route_experts(&logits, k)? {
                return Ok(routed);
            }
        }
        let probs = softmax_axis(logits.as_dtype(Dtype::Float32)?, -1, true)?;
        // The k largest probabilities (unordered) sit in the first k positions of a partition.
        let part = argpartition_axis(negative(&probs)?, k - 1, -1)?;
        let inds = if k as usize == self.num_experts {
            part
        } else {
            split_sections(&part, &[k], -1)?.swap_remove(0)
        };
        let top = take_along_axis(&probs, &inds, -1)?; // [t, k]
        let weights = if self.routing.norm_topk_prob {
            let denom = sum_axis(&top, -1, true)?;
            let denom = maximum(&denom, Array::from_f32(f32::MIN_POSITIVE))?;
            divide(&top, &denom)?
        } else {
            multiply(&top, Array::from_f32(self.routing.routed_scaling_factor))?
        };
        Ok((inds, weights))
    }

    /// The routed experts' SwiGLU outputs `[t, k, hidden]` for `xf` `[t, hidden]` and `inds`
    /// `[t, k]`.
    fn experts(&self, xf: &Array, inds: &Array) -> Result<Array> {
        dispatch_experts(
            xf,
            inds,
            &self.gate_up,
            &self.down,
            self.num_experts,
            self.qwen4,
            GateUpActivation::Silu,
            false,
            self.gate_up_lora.as_ref(),
            self.down_lora.as_ref(),
        )
    }

    /// The block's output for `x` `[batch, seq, hidden]`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let sh = x.shape();
        let (b, s, h) = (sh[0], sh[1], sh[2]);
        let dtype = x.dtype();
        let xf = x.reshape(&[b * s, h])?;

        let part = step_profile::part("experts: routing");
        let (inds, weights) = self.route(&xf)?;
        step_profile::end(part, &[&inds, &weights])?;
        let part = step_profile::part("experts: the chosen ones");
        let y = self.experts(&xf, &inds)?; // [t, k, h]
        step_profile::end(part, &[&y])?;

        let part = step_profile::part("experts: the shared one and the sum");
        let shared = self.shared.forward(&xf, self.qwen4)?;
        let gate = self
            .shared_gate
            .as_ref()
            .map(|g| project(g, &xf, self.qwen4))
            .transpose()?;
        let joined = match &gate {
            Some(gate) if self.qwen4 => decode_kernels::join_experts(&y, &weights, &shared, gate)?,
            _ => None,
        };
        let out = match joined {
            Some(out) => out,
            None => {
                let w = weights.as_dtype(dtype)?.expand_dims(-1)?; // [t, k, 1]
                let routed = sum_axis(&multiply(&y, &w)?, 1, false)?; // [t, h]
                let shared = match &gate {
                    Some(gate) if self.qwen4 => multiply(&shared, &sigmoid_fp32(gate)?)?,
                    Some(gate) => multiply(&shared, &sigmoid(gate)?)?,
                    None => shared,
                };
                add(&routed, &shared)?
            }
        }
        .reshape(&[b, s, h])?;
        step_profile::end(part, &[&out])?;
        Ok(out)
    }

    /// Differentiable, immutable-base forward with functional LoRA overlays on routed experts
    /// (`gate_up_lora`, `down_lora`) and shared expert projections (`shared_gate_lora`,
    /// `shared_up_lora`, `shared_down_lora`). Base weights and router weights stay frozen; callers
    /// run under [`mlx_layers::OpMode::Composable`] so every op stays pure differentiable MLX.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_differentiable(
        &self,
        x: &Array,
        gate_up_lora: Option<&ExpertLora>,
        down_lora: Option<&ExpertLora>,
        shared_gate_lora: Option<(&Array, &Array, f32)>,
        shared_up_lora: Option<(&Array, &Array, f32)>,
        shared_down_lora: Option<(&Array, &Array, f32)>,
    ) -> Result<Array> {
        let sh = x.shape();
        let (b, s, h) = (sh[0], sh[1], sh[2]);
        let dtype = x.dtype();
        let xf = x.reshape(&[b * s, h])?;

        let (inds, weights) = self.route(&xf)?;
        // Expert routing indices are discrete integer selections; detach them so `gather_mm`
        // differentiates cleanly wrt activations and expert LoRA weights without requesting a
        // VJP wrt indices.
        let inds = mlx_rs::stop_gradient(&inds)?;
        let y = dispatch_experts(
            &xf,
            &inds,
            &self.gate_up,
            &self.down,
            self.num_experts,
            self.qwen4,
            GateUpActivation::Silu,
            false,
            gate_up_lora,
            down_lora,
        )?;

        let shared_gate_out =
            project_with_lora(&self.shared.gate, &xf, self.qwen4, shared_gate_lora)?;
        let shared_up_out = project_with_lora(&self.shared.up, &xf, self.qwen4, shared_up_lora)?;
        let shared_act = silu_times(&shared_gate_out, &shared_up_out, self.qwen4)?;
        let shared =
            project_with_lora(&self.shared.down, &shared_act, self.qwen4, shared_down_lora)?;

        let gate = self
            .shared_gate
            .as_ref()
            .map(|g| project(g, &xf, self.qwen4))
            .transpose()?;
        let w = weights.as_dtype(dtype)?.expand_dims(-1)?; // [t, k, 1]
        let routed = sum_axis(&multiply(&y, &w)?, 1, false)?; // [t, h]
        let shared = match &gate {
            Some(gate) if self.qwen4 => multiply(&shared, &sigmoid_fp32(gate)?)?,
            Some(gate) => multiply(&shared, &sigmoid(gate)?)?,
            None => shared,
        };
        Ok(add(&routed, &shared)?.reshape(&[b, s, h])?)
    }

    /// Whether any inference adapter is attached to the shared or routed experts.
    pub(crate) fn has_attached_adapters(&self) -> bool {
        self.gate_up_lora.is_some()
            || self.down_lora.is_some()
            || self.shared.gate.adapter_count() > 0
            || self.shared.up.adapter_count() > 0
            || self.shared.down.adapter_count() > 0
    }

    /// Whether every base matrix in this MoE block is a dense BF16 tensor (unquantized).
    pub(crate) fn is_dense_bf16(&self) -> bool {
        let bank_bf16 = |b: &SwitchLinear| matches!(b, SwitchLinear::Dense { weight } if weight.dtype() == Dtype::Bfloat16);
        let proj_bf16 = |p: &Projection| matches!(p, Projection::Dense { weight, .. } if weight.dtype() == Dtype::Bfloat16);
        proj_bf16(&self.router)
            && self.gate_up.banks().into_iter().all(|(_, b)| bank_bf16(b))
            && bank_bf16(&self.down)
            && proj_bf16(&self.shared.gate)
            && proj_bf16(&self.shared.up)
            && proj_bf16(&self.shared.down)
            && self.shared_gate.as_ref().is_none_or(proj_bf16)
    }
}

fn project_with_lora(
    projection: &Projection,
    x: &Array,
    qwen4: bool,
    lora: Option<(&Array, &Array, f32)>,
) -> Result<Array> {
    let base = project(projection, x, qwen4)?;
    let Some((lora_a, lora_b, scale)) = lora else {
        return Ok(base);
    };
    if scale == 0.0 {
        return Ok(base);
    }
    let x_a = if x.dtype() == lora_a.dtype() {
        x.clone()
    } else {
        x.as_dtype(lora_a.dtype())?
    };
    let low = mlx_rs::ops::matmul(&x_a, lora_a.t())?;
    let delta = mlx_rs::ops::matmul(&low, lora_b.t())?;
    let scaled = multiply(&delta, Array::from_f32(scale).as_dtype(delta.dtype())?)?;
    let residual = if scaled.dtype() == base.dtype() {
        scaled
    } else {
        scaled.as_dtype(base.dtype())?
    };
    Ok(add(&base, &residual)?)
}

/// Shared routed-expert gathered-matmul dispatch for both [`SparseMoe`] (SwiGLU) and
/// [`Gemma4Moe`] (GeGLU): sorts `(token, slot)` pairs by expert when `t * k >= SORT_THRESHOLD`
/// (or when backed by [`SwitchLinear::Source`]), and runs direct unsorted `gather_mm` /
/// `gather_qmm` for small decode steps.
#[allow(clippy::too_many_arguments)]
fn dispatch_experts(
    xf: &Array,
    inds: &Array,
    gate_up: &GateUp,
    down: &SwitchLinear,
    num_experts: usize,
    qwen4: bool,
    activation: GateUpActivation,
    upcast: bool,
    gate_up_lora: Option<&ExpertLora>,
    down_lora: Option<&ExpertLora>,
) -> Result<Array> {
    let sh = inds.shape();
    let (t, k) = (sh[0], sh[1]);
    let h = xf.shape()[1];
    let has_source = gate_up
        .banks()
        .iter()
        .any(|(_, bank)| matches!(bank, SwitchLinear::Source { .. }))
        || matches!(down, SwitchLinear::Source { .. });
    let run = |x: &Array, idx: &Array, sorted: bool, offsets: Option<&[i32]>| -> Result<Array> {
        let gated = gate_up.forward_gated(
            x,
            idx,
            sorted,
            offsets,
            qwen4,
            activation,
            upcast,
            gate_up_lora,
        )?;
        down.forward_with_lora(&gated, idx, sorted, offsets, upcast, down_lora)
    };
    if has_source || t * k >= SORT_THRESHOLD {
        let flat = mlx_rs::stop_gradient(inds.flatten(None, None)?)?; // [t*k]
        let order = mlx_rs::stop_gradient(argsort_axis(&flat, 0)?)?;
        let inverse = mlx_rs::stop_gradient(argsort_axis(&order, 0)?)?;
        let rows = mlx_rs::stop_gradient(floor_divide(
            &order,
            Array::from_int(k).as_dtype(order.dtype())?,
        )?)?;
        let xs = xf.reshape(&[t, 1, h])?.take_axis(&rows, 0)?; // [t*k, 1, h]
        let idx = mlx_rs::stop_gradient(flat.take_axis(&order, 0)?)?;
        let boundaries = has_source
            .then(|| routed_offsets(&idx, num_experts))
            .transpose()?;
        let y = run(&xs, &idx, true, boundaries.as_deref())?; // [t*k, 1, h]
        Ok(y.take_axis(&inverse, 0)?.reshape(&[t, k, h])?)
    } else {
        let x = xf.reshape(&[t, 1, 1, h])?;
        Ok(run(&x, inds, false, None)?.reshape(&[t, k, h])?) // [t, k, 1, h] → [t, k, h]
    }
}

/// Captured intermediates from [`Gemma4Moe::forward_with_trace`] for routing parity verification.
#[derive(Debug, Clone)]
pub struct Gemma4RouterTrace {
    /// Raw linear scores `[t, E]` after unscaled norm + `router.scale * H^-0.5`.
    pub router_logits: Array,
    /// Softmax probabilities `[t, E]` in `Float32`.
    pub router_probs: Array,
    /// Descending top-k expert indices `[t, k]`.
    pub topk_indices: Array,
    /// Normalized top-k weights scaled by `per_expert_scale` `[t, k]` in `Float32`.
    pub topk_weights: Array,
}

/// Gemma 4 Mixture-of-Experts router and GeGLU routed experts (`enable_moe_block: true`, 26B-A4B).
///
/// Unlike [`SparseMoe`], Gemma 4's router consumes the *un-normed* post-attention residual `r`
/// (applying its own scale-free RMSNorm, learned `router.scale`, and `hidden_size^-0.5`), while
/// its routed experts consume `pre_feedforward_layernorm_2(r)` and apply `gelu_pytorch_tanh(gate)
/// * up` (`GeGLU`) before `post_feedforward_layernorm_2` combines alongside the parallel dense MLP.
#[derive(Debug)]
pub struct Gemma4Moe {
    router_proj: Projection,
    router_scale: Array,
    per_expert_scale: Array,
    gate_up: GateUp,
    down: SwitchLinear,
    hidden_size: i32,
    num_experts: usize,
    top_k: usize,
    activation: GateUpActivation,
    upcast: bool,
}

impl Gemma4Moe {
    /// Assemble a Gemma 4 MoE router + expert bank and validate matching geometry across all parts.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        router_proj: Projection,
        router_scale: Array,
        per_expert_scale: Array,
        gate_up: GateUp,
        down: SwitchLinear,
        hidden_size: i32,
        top_k: usize,
        activation: GateUpActivation,
        upcast: bool,
    ) -> Result<Self> {
        let proj_shape = router_proj.expert_shape()?;
        let num_experts = proj_shape[0] as usize;
        if hidden_size <= 0 || proj_shape[1] != hidden_size {
            return Err(Error::Config(format!(
                "gemma4 router.proj shape {proj_shape:?} does not match hidden_size {hidden_size}"
            )));
        }
        if num_experts == 0 || top_k == 0 || top_k > num_experts {
            return Err(Error::Config(format!(
                "gemma4 moe invalid num_experts={num_experts} top_k={top_k}"
            )));
        }
        if router_scale.shape() != [hidden_size] {
            return Err(Error::Config(format!(
                "gemma4 router.scale expected [{hidden_size}], got {:?}",
                router_scale.shape()
            )));
        }
        if per_expert_scale.shape() != [num_experts as i32] {
            return Err(Error::Config(format!(
                "gemma4 router.per_expert_scale expected [{num_experts}], got {:?}",
                per_expert_scale.shape()
            )));
        }
        if matches!(&gate_up, GateUp::Fused(bank) if bank.out_features() == 0 || bank.out_features() % 2 != 0)
        {
            return Err(Error::Config(
                "gemma4 fused experts.gate_up_proj requires an even non-zero row count".into(),
            ));
        }
        let mut banks = gate_up.banks();
        banks.push(("down", &down));
        for (name, bank) in banks {
            if bank.num_experts() != num_experts {
                return Err(Error::Config(format!(
                    "gemma4 moe router over {num_experts} experts needs as many {name} experts, got {}",
                    bank.num_experts()
                )));
            }
        }
        Ok(Self {
            router_proj,
            router_scale,
            per_expert_scale,
            gate_up,
            down,
            hidden_size,
            num_experts,
            top_k,
            activation,
            upcast,
        })
    }

    /// The routed-expert count (`num_experts`).
    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    /// Experts activated per token (`top_k_experts`).
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Gate/up routed expert bank (`Fused` or `Split`).
    pub fn gate_up(&self) -> &GateUp {
        &self.gate_up
    }

    /// Down projection routed expert bank.
    pub fn down(&self) -> &SwitchLinear {
        &self.down
    }

    /// Router projection (`router.proj`).
    pub fn router_proj(&self) -> &Projection {
        &self.router_proj
    }

    /// Whether every routed expert bank (`gate_up` and `down`) stays quantized in memory.
    pub fn is_quantized(&self) -> bool {
        self.down.is_quantized()
            && self
                .gate_up
                .banks()
                .iter()
                .all(|(_, bank)| bank.is_quantized())
    }

    /// Every array the block holds, for load-time materialization (sc-24446).
    pub(crate) fn push_arrays(&self, out: &mut Vec<Array>) {
        self.router_proj.push_arrays(out);
        out.push(self.router_scale.clone());
        out.push(self.per_expert_scale.clone());
        for (_, bank) in self.gate_up.banks() {
            bank.push_arrays(out);
        }
        self.down.push_arrays(out);
    }

    /// Route flattened post-attention residuals `r_flat` `[t, hidden]` through Gemma 4's
    /// scale-free RMSNorm + scaled router projection, returning `(inds, weights)` in descending
    /// probability order (`[t, k]`, `[t, k]` f32) plus optional trace tensors.
    fn route_inner(
        &self,
        r_flat: &Array,
        eps: f32,
        capture: bool,
    ) -> Result<(Array, Array, Option<Gemma4RouterTrace>)> {
        let t = r_flat.shape()[0];
        let normed = rms_norm_unscaled(r_flat, eps)?;
        let dt = normed.dtype();
        let root = Array::from_f32((self.hidden_size as f32).powf(-0.5)).as_dtype(dt)?;
        let scale = if self.router_scale.dtype() == dt {
            self.router_scale.clone()
        } else {
            self.router_scale.as_dtype(dt)?
        };
        let scaled = multiply(&multiply(&normed, &scale)?, &root)?;
        let logits = if self.upcast {
            self.router_proj.forward_upcast(&scaled)?
        } else {
            self.router_proj.forward(&scaled)?
        };
        let probs = softmax_axis(logits.as_dtype(Dtype::Float32)?, -1, true)?;

        let k = self.top_k.clamp(1, self.num_experts) as i32;
        let part = argpartition_axis(negative(&probs)?, k - 1, -1)?;
        let unsort_inds = if k as usize == self.num_experts {
            part
        } else {
            split_sections(&part, &[k], -1)?.swap_remove(0)
        };
        let unsort_top = take_along_axis(&probs, &unsort_inds, -1)?;
        // Sort the selected k slots descending by probability to match `torch.topk(..., sorted=True)`.
        let order = argsort_axis(negative(&unsort_top)?, -1)?;
        let inds = take_along_axis(&unsort_inds, &order, -1)?;
        let top = take_along_axis(&unsort_top, &order, -1)?;

        let denom = sum_axis(&top, -1, true)?;
        let denom = maximum(&denom, Array::from_f32(f32::MIN_POSITIVE))?;
        let norm_top = divide(&top, &denom)?;
        let expert_scales = self
            .per_expert_scale
            .take_axis(&inds.flatten(None, None)?, 0)?
            .reshape(&[t, k])?
            .as_dtype(Dtype::Float32)?;
        let weights = multiply(&norm_top, &expert_scales)?;

        let trace = capture.then(|| Gemma4RouterTrace {
            router_logits: logits,
            router_probs: probs,
            topk_indices: inds.clone(),
            topk_weights: weights.clone(),
        });
        Ok((inds, weights, trace))
    }

    /// Route `r_flat` `[t, hidden]` to `(topk_indices, topk_weights)`.
    pub fn route(&self, r_flat: &Array, eps: f32) -> Result<(Array, Array)> {
        let (inds, weights, _) = self.route_inner(r_flat, eps, false)?;
        Ok((inds, weights))
    }

    /// Run router on `r` `[batch, seq, hidden]` and routed experts on `x_experts` `[batch, seq,
    /// hidden]` (already passed through `pre_feedforward_layernorm_2`), returning the un-normed
    /// MoE output `[batch, seq, hidden]`.
    pub fn forward(&self, r: &Array, x_experts: &Array, eps: f32) -> Result<Array> {
        let (out, _) = self.forward_inner(r, x_experts, eps, false)?;
        Ok(out)
    }

    /// Identical math to [`Self::forward`], additionally returning [`Gemma4RouterTrace`].
    pub fn forward_with_trace(
        &self,
        r: &Array,
        x_experts: &Array,
        eps: f32,
    ) -> Result<(Array, Gemma4RouterTrace)> {
        let (out, trace) = self.forward_inner(r, x_experts, eps, true)?;
        Ok((out, trace.expect("trace requested")))
    }

    fn forward_inner(
        &self,
        r: &Array,
        x_experts: &Array,
        eps: f32,
        capture: bool,
    ) -> Result<(Array, Option<Gemma4RouterTrace>)> {
        let sh = r.shape();
        if sh.len() != 3 || x_experts.shape() != sh || sh[2] != self.hidden_size {
            return Err(Error::Config(format!(
                "gemma4 moe shape mismatch: r={sh:?}, x_experts={:?}, hidden_size={}",
                x_experts.shape(),
                self.hidden_size
            )));
        }
        let (b, s, h) = (sh[0], sh[1], sh[2]);
        let dtype = x_experts.dtype();
        let r_flat = r.reshape(&[b * s, h])?;
        let x_flat = x_experts.reshape(&[b * s, h])?;

        let part = step_profile::part("gemma4 experts: routing");
        let (inds, weights, trace) = self.route_inner(&r_flat, eps, capture)?;
        step_profile::end(part, &[&inds, &weights])?;

        let part = step_profile::part("gemma4 experts: the chosen ones");
        let y = dispatch_experts(
            &x_flat,
            &inds,
            &self.gate_up,
            &self.down,
            self.num_experts,
            false,
            self.activation,
            self.upcast,
            None,
            None,
        )?; // [t, k, h]
        step_profile::end(part, &[&y])?;

        let part = step_profile::part("gemma4 experts: weighted sum");
        let w = weights.expand_dims(-1)?; // [t, k, 1] Float32
        let weighted = if dtype == Dtype::Float32 {
            multiply(&y, &w)?
        } else {
            multiply(&y.as_dtype(Dtype::Float32)?, &w)?.as_dtype(dtype)?
        };
        let out = sum_axis(&weighted, 1, false)?.reshape(&[b, s, h])?;
        step_profile::end(part, &[&out])?;
        Ok((out, trace))
    }
}

// Read only E+1 boundaries for the three operators, regardless of prompt length. Token data,
// sorted IDs, and expert operands stay on device. Each active expert receives a contiguous batch.
pub fn routed_offsets(ids: &Array, experts: usize) -> Result<Vec<i32>> {
    use mlx_layers::KernelLaunch;
    use mlx_rs::fast::MetalKernel;
    thread_local! {static KERNEL:std::cell::RefCell<Option<MetalKernel>>=const{std::cell::RefCell::new(None)};}
    const SOURCE: &str = r#"
    uint e=thread_position_in_grid.x;
    if(e<=uint(E)){
        uint lo=0,hi=uint(P);
        while(lo<hi){uint mid=lo+(hi-lo)/2u;if(uint(ids[mid])<e){lo=mid+1u;}else{hi=mid;}}
        offsets[e]=int(lo);
    }"#;
    let count = i32::try_from(experts + 1)
        .map_err(|_| Error::Config("expert count exceeds Metal indexing".into()))?;
    let pairs = i32::try_from(ids.size())
        .map_err(|_| Error::Config("token routes exceed Metal indexing".into()))?;
    let offsets = KERNEL.with(|cell| -> Result<Array> {
        let mut cache = cell.borrow_mut();
        if cache.is_none() {
            *cache = Some(MetalKernel::with_options(
                "sc_routed_offsets_v1",
                &["ids"],
                &["offsets"],
                SOURCE,
                "",
                true,
                false,
            )?);
        }
        Ok(cache
            .as_ref()
            .unwrap()
            .apply()
            .inputs([ids])
            .output_shape([count], Dtype::Int32)
            .template_arg("E", count - 1)
            .template_arg("P", pairs)
            .launch("sc_routed_offsets_v1", &[ids], [count, 1, 1], [32, 1, 1])?
            .run()?
            .remove(0))
    })?;
    {
        use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
        mlx_layers::exec_policy::MlxExecPolicy::new().materialize(&offsets)?;
    }
    let offsets = offsets.as_slice::<i32>().to_vec();
    if offsets.first() != Some(&0) || offsets.last() != Some(&pairs) {
        return Err(Error::Config("routed expert ID outside bank".into()));
    }
    Ok(offsets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::sampler::{SplitMix64, TokenRng};

    #[test]
    fn routed_peft_b_is_packed_once_in_expert_rank_output_order() {
        crate::primitives::kv_cache::testing::on_cpu(|| {
            let a = Array::from_slice(&[0f32; 8], &[4, 2]);
            let b = Array::from_slice(&(0..12).map(|n| n as f32).collect::<Vec<_>>(), &[3, 4]);
            let lora = ExpertLora::new(&a, &b, 2, 2, 1.0).unwrap();
            lora.b.eval().unwrap();
            assert_eq!(lora.b.shape(), &[2, 2, 3]);
            assert_eq!(lora.b.strides(), &[6, 3, 1]);
            assert_eq!(
                lora.b.as_slice::<f32>(),
                &[0., 4., 8., 2., 6., 10., 1., 5., 9., 3., 7., 11.]
            );
        });
    }

    fn randn(shape: &[i32], rng: &mut SplitMix64) -> Array {
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * 0.4).collect();
        Array::from_slice(&data, shape)
    }

    fn host(a: &Array) -> Vec<f32> {
        a.as_dtype(Dtype::Float32)
            .unwrap()
            .as_slice::<f32>()
            .to_vec()
    }

    /// A small f32 block with `e` experts, per-expert dense weights kept for the reference.
    struct Fixture {
        moe: SparseMoe,
        router: Vec<f32>,
        experts: Vec<[Array; 3]>,
        shared: [Array; 3],
        shared_gate: Array,
        h: i32,
    }

    fn fixture(
        e: i32,
        h: i32,
        inter: i32,
        routing: MoeRouting,
        quant: Option<QuantSpec>,
    ) -> Fixture {
        let mut rng = SplitMix64::new(0x2444_0100);
        let router = randn(&[e, h], &mut rng);
        let experts: Vec<[Array; 3]> = (0..e)
            .map(|_| {
                [
                    randn(&[inter, h], &mut rng),
                    randn(&[inter, h], &mut rng),
                    randn(&[h, inter], &mut rng),
                ]
            })
            .collect();
        let shared = [
            randn(&[inter, h], &mut rng),
            randn(&[inter, h], &mut rng),
            randn(&[h, inter], &mut rng),
        ];
        let shared_gate = randn(&[1, h], &mut rng);
        let bank = |i: usize| {
            SwitchLinear::stack(
                experts
                    .iter()
                    .map(|w| Projection::load(w[i].clone(), quant).unwrap())
                    .collect(),
            )
            .unwrap()
        };
        let moe = SparseMoe::new(
            router.clone(),
            bank(0),
            bank(1),
            bank(2),
            SwiGlu {
                gate: Projection::load(shared[0].clone(), None).unwrap(),
                up: Projection::load(shared[1].clone(), None).unwrap(),
                down: Projection::load(shared[2].clone(), None).unwrap(),
            },
            Some(shared_gate.clone()),
            routing,
        )
        .unwrap();
        Fixture {
            router: host(&router),
            moe,
            experts,
            shared,
            shared_gate,
            h,
        }
    }

    /// The textbook block on the host, token by token: softmax → top-k → renormalize or scale →
    /// Σ wᵢ·SwiGLUᵢ(x) + σ(x·g)·SwiGLU_shared(x).
    fn reference(f: &Fixture, x: &[f32], routing: MoeRouting) -> Vec<f32> {
        let h = f.h as usize;
        let e = f.experts.len();
        let dense = |w: &Array| (host(w), w.shape()[0] as usize, w.shape()[1] as usize);
        let mv = |(w, out, inn): &(Vec<f32>, usize, usize), v: &[f32]| -> Vec<f32> {
            (0..*out)
                .map(|o| (0..*inn).map(|i| w[o * inn + i] * v[i]).sum())
                .collect()
        };
        let swiglu = |ws: &[Array; 3], v: &[f32]| -> Vec<f32> {
            let (g, u, d) = (dense(&ws[0]), dense(&ws[1]), dense(&ws[2]));
            let a: Vec<f32> = mv(&g, v)
                .iter()
                .zip(mv(&u, v))
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            mv(&d, &a)
        };
        let gate = host(&f.shared_gate);
        let mut out = Vec::new();
        for v in x.chunks(h) {
            let logits: Vec<f32> = (0..e)
                .map(|j| (0..h).map(|i| f.router[j * h + i] * v[i]).sum())
                .collect();
            let m = logits.iter().copied().fold(f32::MIN, f32::max);
            let exps: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|p| p / sum).collect();
            let mut idx: Vec<usize> = (0..e).collect();
            idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
            let top = &idx[..routing.experts_per_tok];
            let denom: f32 = top.iter().map(|&j| probs[j]).sum();
            let mut acc = vec![0.0f32; h];
            for &j in top {
                let w = if routing.norm_topk_prob {
                    probs[j] / denom
                } else {
                    probs[j] * routing.routed_scaling_factor
                };
                for (a, y) in acc.iter_mut().zip(swiglu(&f.experts[j], v)) {
                    *a += w * y;
                }
            }
            let sg = 1.0 / (1.0 + (-(0..h).map(|i| gate[i] * v[i]).sum::<f32>()).exp());
            for (a, y) in acc.iter_mut().zip(swiglu(&f.shared, v)) {
                *a += sg * y;
            }
            out.extend(acc);
        }
        out
    }

    const NORM: MoeRouting = MoeRouting {
        experts_per_tok: 2,
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
    };

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// Both dispatch shapes (unsorted decode, sorted prefill) and both routing branches match the
    /// textbook block.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn sparse_moe_matches_the_reference_block() {
        for routing in [
            MoeRouting {
                experts_per_tok: 2,
                norm_topk_prob: true,
                routed_scaling_factor: 1.0,
            },
            MoeRouting {
                experts_per_tok: 3,
                norm_topk_prob: false,
                routed_scaling_factor: 2.5,
            },
        ] {
            let f = fixture(8, 32, 16, routing, None);
            // t = 1 (decode, unsorted) and t = 40 (t·k ≥ 64: the sorted path).
            for t in [1, 40] {
                let mut rng = SplitMix64::new(0x2444_0200 + t as u64);
                let x = randn(&[1, t, f.h], &mut rng);
                let got = host(&f.moe.forward(&x).unwrap());
                let want = reference(&f, &host(&x), routing);
                let d = max_diff(&got, &want);
                assert!(d < 1e-4, "t={t} {routing:?}: max abs diff {d}");
            }
        }
        crate::model_inference_device::record_model_inference_device();
        println!("\nMODEL_INFERENCE_BODY_COMPLETED primitives::moe::tests::sparse_moe_matches_the_reference_block");
    }

    /// A quantized bank (gather_qmm) matches the same block with each expert quantized on its own
    /// (quantized_matmul) — the representation the per-expert router ran.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn quantized_bank_matches_per_expert_quantized_experts() {
        let routing = MoeRouting {
            experts_per_tok: 2,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
        };
        let q = QuantSpec::q8();
        let f = fixture(8, 64, 64, routing, Some(q));
        assert!(f.moe.is_quantized());
        for t in [1, 40] {
            let mut rng = SplitMix64::new(0x2444_0300 + t as u64);
            let x = randn(&[t, f.h], &mut rng);
            let (inds, weights) = f.moe.route(&x).unwrap();
            let (inds_h, w_h) = (
                inds.as_dtype(Dtype::Int32)
                    .unwrap()
                    .as_slice::<i32>()
                    .to_vec(),
                host(&weights),
            );
            let got = host(&f.moe.forward(&x.reshape(&[1, t, f.h]).unwrap()).unwrap());
            // Per-expert quantized experts, accumulated on the host with the router's own picks.
            let per: Vec<[Projection; 3]> = f
                .experts
                .iter()
                .map(|ws| ws.clone().map(|w| Projection::load(w, Some(q)).unwrap()))
                .collect();
            let shared = host(&f.moe.shared.forward(&x, false).unwrap());
            let sg = host(&sigmoid(linear(&x, &f.shared_gate, None).unwrap()).unwrap());
            let h = f.h as usize;
            let mut want = vec![0.0f32; t as usize * h];
            for ti in 0..t as usize {
                let row = x
                    .take_axis(Array::from_slice(&[ti as i32], &[1]), 0)
                    .unwrap();
                for s in 0..2 {
                    let e = inds_h[ti * 2 + s] as usize;
                    let p = &per[e];
                    let g = silu(&p[0].forward(&row).unwrap()).unwrap();
                    let u = p[1].forward(&row).unwrap();
                    let y = host(&p[2].forward(&multiply(&g, &u).unwrap()).unwrap());
                    for i in 0..h {
                        want[ti * h + i] += w_h[ti * 2 + s] * y[i];
                    }
                }
                for i in 0..h {
                    want[ti * h + i] += sg[ti] * shared[ti * h + i];
                }
            }
            let d = max_diff(&got, &want);
            assert!(d < 1e-4, "t={t}: max abs diff {d}");
        }
        crate::model_inference_device::record_model_inference_device();
        println!("\nMODEL_INFERENCE_BODY_COMPLETED primitives::moe::tests::quantized_bank_matches_per_expert_quantized_experts");
    }

    /// sc-24446: a fused gate‖up bank (Qwen3.6's `experts.gate_up_proj`) dispatched as ONE
    /// gathered matmul whose output is split per token is bit-identical to the gate and up banks
    /// the loader used to cut out of it — dense f32 and bf16, Q8 and Q4, on the unsorted decode
    /// shape (t = 1) and the sorted prefill shape (t·k ≥ 64).
    ///
    /// MUTATION: swap the halves in `GateUp::swiglu` (gate ↔ up), and every case goes RED.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a_fused_gate_up_bank_matches_the_split_banks_exactly() {
        let (e, h, inter) = (8, 64, 64);
        let routing = MoeRouting {
            experts_per_tok: 2,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
        };
        for dtype in [Dtype::Float32, Dtype::Bfloat16] {
            for quant in [None, Some(QuantSpec::q8()), Some(QuantSpec::q4())] {
                let mut rng = SplitMix64::new(0x2444_6100);
                let cast = |a: Array| a.as_dtype(dtype).unwrap();
                let router = cast(randn(&[e, h], &mut rng));
                let gate_up = cast(randn(&[e, 2 * inter, h], &mut rng));
                let down = cast(randn(&[e, h, inter], &mut rng));
                let shared: [Array; 3] = [
                    cast(randn(&[inter, h], &mut rng)),
                    cast(randn(&[inter, h], &mut rng)),
                    cast(randn(&[h, inter], &mut rng)),
                ];
                let shared_gate = cast(randn(&[1, h], &mut rng));
                let swiglu = || SwiGlu {
                    gate: Projection::load(shared[0].clone(), None).unwrap(),
                    up: Projection::load(shared[1].clone(), None).unwrap(),
                    down: Projection::load(shared[2].clone(), None).unwrap(),
                };
                let fused = SparseMoe::fused(
                    router.clone(),
                    SwitchLinear::load(gate_up.clone(), quant).unwrap(),
                    SwitchLinear::load(down.clone(), quant).unwrap(),
                    swiglu(),
                    Some(shared_gate.clone()),
                    routing,
                )
                .unwrap();
                let halves = split_sections(&gate_up, &[inter], 1).unwrap();
                let split = SparseMoe::new(
                    router,
                    SwitchLinear::load(halves[0].clone(), quant).unwrap(),
                    SwitchLinear::load(halves[1].clone(), quant).unwrap(),
                    SwitchLinear::load(down, quant).unwrap(),
                    swiglu(),
                    Some(shared_gate),
                    routing,
                )
                .unwrap();
                assert!(fused.is_fused() && !split.is_fused());
                for t in [1, 40] {
                    let mut rng = SplitMix64::new(0x2444_6200 + t as u64);
                    let x = cast(randn(&[1, t, h], &mut rng));
                    let (a, b) = (
                        host(&fused.forward(&x).unwrap()),
                        host(&split.forward(&x).unwrap()),
                    );
                    assert!(a.iter().any(|v| v.abs() > 1e-3), "non-degenerate output");
                    assert_eq!(a, b, "{dtype:?} {quant:?} t={t}: fused != split");
                }
            }
        }
        crate::model_inference_device::record_model_inference_device();
        println!("\nMODEL_INFERENCE_BODY_COMPLETED primitives::moe::tests::a_fused_gate_up_bank_matches_the_split_banks_exactly");
    }

    /// A fused bank with no even gate/up split is refused at load.
    #[test]
    fn a_fused_bank_with_an_odd_row_count_is_refused() {
        let mut rng = SplitMix64::new(7);
        let (e, h) = (4, 64);
        let shared = || SwiGlu {
            gate: Projection::load(randn(&[64, h], &mut SplitMix64::new(3)), None).unwrap(),
            up: Projection::load(randn(&[64, h], &mut SplitMix64::new(4)), None).unwrap(),
            down: Projection::load(randn(&[h, 64], &mut SplitMix64::new(5)), None).unwrap(),
        };
        let odd = SparseMoe::fused(
            randn(&[e, h], &mut rng),
            SwitchLinear::load(randn(&[e, 63, h], &mut rng), None).unwrap(),
            SwitchLinear::load(randn(&[e, h, 31], &mut rng), None).unwrap(),
            shared(),
            None,
            NORM,
        );
        assert!(matches!(odd, Err(Error::Config(_))));
    }

    /// Mixed and Prism banks are refused at load, never dispatched on a wrong kernel.
    #[test]
    fn a_mixed_bank_is_refused() {
        let mut rng = SplitMix64::new(1);
        let w = randn(&[64, 64], &mut rng);
        let parts = vec![
            Projection::load(w.clone(), None).unwrap(),
            Projection::load(w, Some(QuantSpec::q8())).unwrap(),
        ];
        assert!(matches!(
            SwitchLinear::stack(parts),
            Err(Error::Unsupported(_))
        ));
    }

    /// A router whose row count disagrees with the expert banks is refused at load (dense and
    /// quantized banks alike), never handed to `gather_mm` / `gather_qmm` as an out-of-range index.
    #[test]
    fn a_router_that_disagrees_with_the_bank_is_refused() {
        let mut rng = SplitMix64::new(2);
        let (e, h, inter) = (4, 64, 64);
        for quant in [None, Some(QuantSpec::q8())] {
            let bank = |rng: &mut SplitMix64, out: i32, inn: i32| {
                SwitchLinear::load(randn(&[e, out, inn], rng), quant).unwrap()
            };
            let shared = || SwiGlu {
                gate: Projection::load(randn(&[inter, h], &mut SplitMix64::new(3)), None).unwrap(),
                up: Projection::load(randn(&[inter, h], &mut SplitMix64::new(4)), None).unwrap(),
                down: Projection::load(randn(&[h, inter], &mut SplitMix64::new(5)), None).unwrap(),
            };
            let (gate, up, down) = (
                bank(&mut rng, inter, h),
                bank(&mut rng, inter, h),
                bank(&mut rng, h, inter),
            );
            let short = SparseMoe::new(
                randn(&[e - 1, h], &mut rng),
                gate,
                up,
                down,
                shared(),
                None,
                NORM,
            );
            assert!(
                matches!(short, Err(Error::Config(_))),
                "{quant:?}: a router one row short is accepted"
            );
            let whole = SparseMoe::new(
                randn(&[e, h], &mut rng),
                bank(&mut rng, inter, h),
                bank(&mut rng, inter, h),
                bank(&mut rng, h, inter),
                shared(),
                None,
                NORM,
            );
            assert!(whole.is_ok(), "{quant:?}: a matching router is refused");
        }
    }

    #[test]
    fn stacked_expert_key_matches_qwen35_and_gemma4() {
        assert!(is_stacked_expert_key(
            "model.language_model.layers.0.experts.gate_up_proj"
        ));
        assert!(is_stacked_expert_key(
            "model.language_model.layers.29.experts.down_proj"
        ));
        assert!(is_stacked_expert_key(
            "model.language_model.layers.0.mlp.experts.gate_up_proj"
        ));
        assert!(is_stacked_expert_key(
            "model.language_model.layers.0.mlp.experts.down_proj"
        ));
        assert!(!is_stacked_expert_key(
            "model.layers.0.mlp.experts.0.gate_proj.weight"
        ));
    }

    #[test]
    fn gemma4_moe_refuses_mismatched_router_and_bank_shapes() {
        let mut rng = SplitMix64::new(0x7408);
        let (e, h, mi) = (8, 64, 32);
        let mk_ok = |rng: &mut SplitMix64| {
            (
                Projection::load(randn(&[e, h], rng), None).unwrap(),
                randn(&[h], rng),
                randn(&[e], rng),
                GateUp::Fused(SwitchLinear::load(randn(&[e, 2 * mi, h], rng), None).unwrap()),
                SwitchLinear::load(randn(&[e, h, mi], rng), None).unwrap(),
            )
        };
        let (rp, rs, pes, gu, dn) = mk_ok(&mut rng);
        assert!(Gemma4Moe::new(
            rp,
            rs,
            pes,
            gu,
            dn,
            h,
            4,
            GateUpActivation::GeluApprox(ActivationRole::LlmDecode),
            false,
        )
        .is_ok());

        // Bad router_scale width
        let (rp, _, pes, gu, dn) = mk_ok(&mut rng);
        assert!(matches!(
            Gemma4Moe::new(
                rp,
                randn(&[h - 1], &mut rng),
                pes,
                gu,
                dn,
                h,
                4,
                GateUpActivation::GeluApprox(ActivationRole::LlmDecode),
                false,
            ),
            Err(Error::Config(_))
        ));

        // Bad per_expert_scale length
        let (rp, rs, _, gu, dn) = mk_ok(&mut rng);
        assert!(matches!(
            Gemma4Moe::new(
                rp,
                rs,
                randn(&[e - 1], &mut rng),
                gu,
                dn,
                h,
                4,
                GateUpActivation::GeluApprox(ActivationRole::LlmDecode),
                false,
            ),
            Err(Error::Config(_))
        ));

        // top_k > num_experts
        let (rp, rs, pes, gu, dn) = mk_ok(&mut rng);
        assert!(matches!(
            Gemma4Moe::new(
                rp,
                rs,
                pes,
                gu,
                dn,
                h,
                (e + 1) as usize,
                GateUpActivation::GeluApprox(ActivationRole::LlmDecode),
                false,
            ),
            Err(Error::Config(_))
        ));

        // Mismatched down expert count
        let (rp, rs, pes, gu, _) = mk_ok(&mut rng);
        let bad_dn = SwitchLinear::load(randn(&[e - 1, h, mi], &mut rng), None).unwrap();
        assert!(matches!(
            Gemma4Moe::new(
                rp,
                rs,
                pes,
                gu,
                bad_dn,
                h,
                4,
                GateUpActivation::GeluApprox(ActivationRole::LlmDecode),
                false,
            ),
            Err(Error::Config(_))
        ));
    }
}
