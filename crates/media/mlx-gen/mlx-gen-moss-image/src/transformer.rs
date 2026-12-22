//! Frozen MOSS graph. No FLUX DiT/scheduler or ordinary cast-down adapter abstraction is used.
use crate::adapters::Lokr;
use crate::precision::{attention_edit_bf16, attention_fp32, linear_fp32};
use gen_core_moss_image::moss_image::{
    moss_time_features, MossImageConfig, DMD2_TRUNK_MODULES, PEFT_KEY_PREFIX,
};
use mlx_gen::adapters::{AdaptableHost, AdaptableLinear, Adapter};
use mlx_gen::attention::{
    slice_axis, AttentionOp, AttnInputs, AttnMask, AttnPerturbation, AttnPolicy, AttnScale,
};
use mlx_gen::gen_core::attention::PagSpan;
use mlx_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan, NagTextShift};
use mlx_gen::gen_core::NagConfig;
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, Result};
use mlx_rs::ops::{add, concatenate_axis, divide, multiply, rsqrt, sigmoid, tanh};
use mlx_rs::{Array, Dtype};

#[derive(Clone)]
pub(crate) struct Geometry {
    pub dim: i32,
    pub ffn: i32,
    pub heads: i32,
    pub layers: usize,
    pub text: i32,
    pub freq: i32,
    pub channels: i32,
}
impl From<&MossImageConfig> for Geometry {
    fn from(c: &MossImageConfig) -> Self {
        Self {
            dim: c.dim as i32,
            ffn: c.ffn_dim as i32,
            heads: c.num_heads as i32,
            layers: c.num_layers,
            text: c.text_dim as i32,
            freq: c.freq_dim as i32,
            channels: c.latent_channels as i32,
        }
    }
}
fn constant(value: f32, dtype: Dtype) -> Result<Array> {
    Ok(Array::from_slice(&[value], &[1]).as_dtype(dtype)?)
}
fn scale(x: &Array, v: f32) -> Result<Array> {
    Ok(multiply(x, constant(v, x.dtype())?)?)
}
fn shaped(w: &Weights, key: &str, shape: &[i32]) -> Result<Array> {
    let a = w.require(key)?;
    if a.shape() != shape {
        return Err(Error::Msg(format!(
            "MOSS tensor {key}: expected {shape:?}, got {:?}",
            a.shape()
        )));
    }
    Ok(a.clone())
}
pub(crate) fn check(cancel: &CancelFlag) -> Result<()> {
    if cancel.is_cancelled() {
        Err(Error::Canceled)
    } else {
        Ok(())
    }
}

thread_local! {
    static REQUEST_ATTN_BUDGET: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
}

/// Scope an explicit attention score-element budget for MLX MOSS-Image DiT attention.
pub(crate) fn with_attention_budget<T>(budget: Option<u64>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<u64>);
    impl Drop for Guard {
        fn drop(&mut self) {
            REQUEST_ATTN_BUDGET.set(self.0);
        }
    }
    let previous = REQUEST_ATTN_BUDGET.replace(budget);
    let _guard = Guard(previous);
    f()
}

fn active_attn_policy() -> AttnPolicy<'static> {
    match REQUEST_ATTN_BUDGET.get() {
        Some(budget) => AttnPolicy::dense().with_plan(mlx_gen::AttentionPlan::budgeted(
            mlx_gen::gen_core::attention::AttentionBudget::from_score_elements(budget, true),
        )),
        None => AttnPolicy::dense(),
    }
}

pub(crate) fn situ(hidden: &Array, gate: &Array) -> Result<Array> {
    let a = multiply(
        scale(&tanh(&divide(gate, constant(4.0, gate.dtype())?)?)?, 4.0)?,
        sigmoid(gate)?,
    )?;
    let b = scale(
        &tanh(&divide(hidden, constant(25.0, hidden.dtype())?)?)?,
        25.0,
    )?;
    Ok(multiply(a, b)?)
}
#[derive(Clone)]
struct Norm {
    weight: Array,
}
impl Norm {
    fn bytes(&self) -> u64 {
        self.weight.nbytes() as u64
    }
    fn load(w: &Weights, key: &str, n: i32) -> Result<Self> {
        Ok(Self {
            weight: shaped(w, key, &[n])?,
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        let f = x.as_dtype(Dtype::Float32)?;
        let variance = multiply(&f, &f)?.mean_axis(-1, true)?;
        let normalized = multiply(&f, rsqrt(add(variance, constant(1e-6, Dtype::Float32)?)?)?)?
            .as_dtype(x.dtype())?;
        Ok(multiply(normalized, &self.weight)?)
    }
}
#[derive(Clone)]
pub(crate) struct Projection {
    weight: Array,
    native_compute: Option<Dtype>,
    bias: Option<Array>,
    adapter: Option<(Array, Array, f32)>,
    // Adapter routing only; its shared base handle is never used or mutated by this graph.
    custom: AdaptableLinear,
    lokr: Vec<Lokr>,
    /// Round adapter residuals to the base dtype. Set outside the blocks, where an FP32 sum would
    /// widen the time modulation and with it the arithmetic of every block.
    residuals_in_base_dtype: bool,
    /// Round the low-rank delta to the base dtype and add it there, as the published edit and
    /// four-step loaders do. Distillation modes choose through
    /// `MossImageAcceleration::rounds_lora_residual`; otherwise the sum is promoted to FP32.
    low_rank_in_base_dtype: bool,
    /// The frozen edit adapter, stacked on any published distillation LoRA in `adapter`. Its delta
    /// is always rounded to the base dtype and added there, as the published edit loader does.
    edit_adapter: Option<(Array, Array)>,
    edit_fused_bias: bool,
}
impl Projection {
    fn load(w: &Weights, p: &str, input: i32, output: i32, bias: bool) -> Result<Self> {
        let weight = shaped(w, &format!("{p}.weight"), &[output, input])?;
        let native = mlx_gen::quant::native_lin(w, p, false)?;
        Ok(Self {
            native_compute: native.as_ref().map(|_| Dtype::Bfloat16),
            weight: weight.clone(),
            bias: if bias {
                Some(shaped(w, &format!("{p}.bias"), &[output])?)
            } else {
                None
            },
            adapter: None,
            lokr: Vec::new(),
            residuals_in_base_dtype: !p.starts_with("layers."),
            custom: native.unwrap_or_else(|| AdaptableLinear::dense(weight, None)),
            low_rank_in_base_dtype: false,
            edit_adapter: None,
            edit_fused_bias: false,
        })
    }
    fn dtype(&self) -> Dtype {
        self.native_compute.unwrap_or_else(|| self.weight.dtype())
    }
    fn base_weight_bytes(&self) -> u64 {
        (self.weight.nbytes() as u64)
            .saturating_add(self.bias.as_ref().map_or(0, |b| b.nbytes() as u64))
    }
    pub(crate) fn forward(&self, x: &Array) -> Result<Array> {
        let cast = x.as_dtype(self.dtype())?;
        let base = if let Some(fp8) = self.custom.fp8_base() {
            fp8.forward_with_bias(&cast, self.bias.as_ref())
                .map_err(|e| Error::Msg(e.to_string()))?
        } else if let Some(native) = self.custom.convrot_base() {
            native.forward_with_bias(&cast, self.bias.as_ref())?
        } else if self.weight.dtype() == Dtype::Float32 {
            let projected = linear_fp32(&cast, &self.weight)?;
            match &self.bias {
                Some(bias) => add(projected, bias)?,
                None => projected,
            }
        } else if let Some(b) = &self.bias {
            if self.edit_fused_bias {
                // Pinned Metal GEMV addmm casts its dot to BF16 before bias addition.
                // Upstream nn.Linear rounds once after FP32 accumulation plus bias.
                add(
                    linear_fp32(
                        &cast.as_dtype(Dtype::Float32)?,
                        &self.weight.as_dtype(Dtype::Float32)?,
                    )?,
                    b.as_dtype(Dtype::Float32)?,
                )?
                .as_dtype(self.weight.dtype())?
            } else {
                mlx_gen::nn::linear(&cast, &self.weight, b)?
            }
        } else {
            cast.matmul(self.weight.t())?
        };
        let mut base = base;
        if let Some((down, up, scale)) = &self.adapter {
            base = add_low_rank(x, base, down, up, *scale, self.low_rank_in_base_dtype)?;
        }
        if let Some((down, up)) = &self.edit_adapter {
            base = add_low_rank(x, base, down, up, 1.0, true)?;
        }
        let base_dtype = base.dtype();
        for adapter in self.custom.adapters() {
            if adapter.is_disabled() {
                continue;
            }
            let input = x.as_dtype(Dtype::Float32)?;
            // Match training/reload FP32 residual arithmetic, not generic host narrowing or TF32.
            // The supplied DMD residual remains an independent frozen stack.
            let residual = match adapter {
                Adapter::Lora { a, b, scale } => {
                    self::scale(&linear_fp32(&linear_fp32(&input, &a.t())?, &b.t())?, *scale)?
                }
                Adapter::Lokr { delta, scale } => {
                    self::scale(&linear_fp32(&input, delta)?, *scale)?
                }
                Adapter::LokrStructured { .. } => {
                    return Err(Error::Unsupported(
                        "MOSS custom adapters require dense FP32 LoKr reconstruction".into(),
                    ))
                }
            };
            base = add(base.as_dtype(Dtype::Float32)?, residual)?;
        }
        for adapter in &self.lokr {
            if let Some(residual) = adapter.residual(x)? {
                base = add(base.as_dtype(Dtype::Float32)?, residual)?;
            }
        }
        if self.residuals_in_base_dtype {
            base = base.as_dtype(base_dtype)?;
        }
        Ok(base)
    }
    fn cast(&mut self, dtype: Dtype) -> Result<()> {
        if self.native_compute.is_some() {
            self.native_compute = Some(dtype);
            return Ok(());
        }
        self.weight = self.weight.as_dtype(dtype)?;
        self.bias = self.bias.as_ref().map(|b| b.as_dtype(dtype)).transpose()?;
        // Cast before installing trainable factors; keep the host's shared handle current so
        // FP32 training does not retain a second idle BF16 copy of every backbone projection.
        self.custom = AdaptableLinear::dense(self.weight.clone(), None);
        Ok(())
    }
    fn sync_routing_base(&mut self) {
        // Routing and execution share one frozen allocation, including DMD replacements.
        let adapters = self.custom.adapters().to_vec();
        self.custom = AdaptableLinear::dense(self.weight.clone(), None);
        self.custom.set_adapters(adapters);
    }
    fn replace_weight_bias(&mut self, weight: Array, bias: Option<Array>) {
        self.native_compute = None;
        self.weight = weight;
        self.bias = bias;
        self.sync_routing_base();
    }
    fn widen(&mut self) -> Result<()> {
        if self.native_compute.is_some() {
            return self.cast(Dtype::Float32);
        }
        self.weight = self.weight.as_dtype(Dtype::Float32)?;
        self.bias = self
            .bias
            .as_ref()
            .map(|b| b.as_dtype(Dtype::Float32))
            .transpose()?;
        self.sync_routing_base();
        Ok(())
    }
    /// Install one target of a PEFT-format LoRA whose alpha equals its rank, widened to FP32.
    fn install_peft(&mut self, w: &Weights, p: &str) -> Result<()> {
        let factor = |name: &str| -> Result<Array> {
            Ok(w.require(&format!("{PEFT_KEY_PREFIX}{p}.{name}.weight"))?
                .as_dtype(Dtype::Float32)?)
        };
        let (down, up) = (factor("lora_A")?, factor("lora_B")?);
        let (output, input) = (self.weight.shape()[0], self.weight.shape()[1]);
        let rank = down.shape().first().copied().unwrap_or(0);
        if rank == 0 || down.shape() != [rank, input] || up.shape() != [output, rank] {
            return Err(Error::Unsupported(format!(
                "invalid MOSS PEFT low-rank projection {p}"
            )));
        }
        self.adapter = Some((down, up, 1.0));
        Ok(())
    }
    fn install(&mut self, w: &Weights, p: &str, rank: i32) -> Result<()> {
        let prefix = format!("diffusion_model.{p}");
        let down = shaped(
            w,
            &format!("{prefix}.lora_down.weight"),
            &[rank, self.weight.shape()[1]],
        )?;
        let up = shaped(
            w,
            &format!("{prefix}.lora_up.weight"),
            &[self.weight.shape()[0], rank],
        )?;
        let alpha = w
            .require(&format!("{prefix}.alpha"))?
            .as_dtype(Dtype::Float32)?;
        mlx_gen::exec_policy::materialize(&alpha)?;
        let values = alpha
            .try_as_slice::<f32>()
            .map_err(|e| Error::Msg(e.to_string()))?;
        if values.len() != 1
            || values[0] != rank as f32
            || down.dtype() != Dtype::Float32
            || up.dtype() != Dtype::Float32
        {
            return Err(Error::Unsupported(
                "invalid MOSS FP32 low-rank projection".into(),
            ));
        }
        self.adapter = Some((down, up, values[0] / rank as f32));
        Ok(())
    }
}
/// `base` plus one low-rank delta of `x`: rounded to the base dtype and added there when
/// `in_base_dtype`, otherwise computed and summed in FP32.
fn add_low_rank(
    x: &Array,
    base: Array,
    down: &Array,
    up: &Array,
    scale: f32,
    in_base_dtype: bool,
) -> Result<Array> {
    Ok(if in_base_dtype {
        let residual = if down.dtype() == Dtype::Float32 {
            // FP32 factors must not enter the NAX TF32 GEMM path.
            linear_fp32(&linear_fp32(&x.as_dtype(Dtype::Float32)?, down)?, up)?
        } else {
            x.as_dtype(down.dtype())?.matmul(down.t())?.matmul(up.t())?
        };
        add(
            &base,
            self::scale(&residual, scale)?.as_dtype(base.dtype())?,
        )?
    } else {
        // The original input's FP32 values feed the residual; only the backbone is narrowed.
        let residual = linear_fp32(&linear_fp32(&x.as_dtype(Dtype::Float32)?, down)?, up)?;
        add(
            base.as_dtype(Dtype::Float32)?,
            self::scale(&residual, scale)?,
        )?
    })
}
fn qk_norm(x: &Array, norm: &Norm, g: &Geometry) -> Result<Array> {
    let s = x.shape();
    Ok(norm
        .forward(&x.reshape(&[s[0], s[1], g.heads, g.dim / g.heads])?)?
        .reshape(s)?)
}
pub(crate) fn rope(height: i32, width: i32, text: i32, head: i32) -> Result<Array> {
    if height < 1 || width < 1 || text < 1 || head % 8 != 0 {
        return Err(Error::Msg("invalid MOSS RoPE geometry".into()));
    }
    let bands = head / 8;
    let mut data = Vec::with_capacity(((height * width + text) * head) as usize);
    for token in 0..height * width + text {
        let coordinates = if token < height * width {
            [
                0.0,
                text as f32,
                (token / width) as f32 - (height - 1) as f32 / 2.0,
                (token % width) as f32 - (width - 1) as f32 / 2.0,
            ]
        } else {
            [0.0, (token - height * width) as f32, 0.0, 0.0]
        };
        for sine in [true, false] {
            for coordinate in coordinates {
                for band in 0..bands {
                    let frequency = 1.0 / 10000_f32.powf(band as f32 / bands as f32);
                    let phase = coordinate * frequency;
                    data.push(if sine { phase.sin() } else { phase.cos() });
                }
            }
        }
    }
    Ok(Array::from_slice(&data, &[1, height * width + text, head]))
}
fn rotate(x: &Array, rope: &Array) -> Result<Array> {
    let d = x.shape()[3];
    let half = d / 2;
    let sin = slice_axis(rope, 2, 0, half)?.expand_dims(2)?;
    let cos = slice_axis(rope, 2, half, half)?.expand_dims(2)?;
    let sin = concatenate_axis(&[&sin, &sin], -1)?;
    let cos = concatenate_axis(&[&cos, &cos], -1)?;
    // The packed `[sin | cos]` table is unpacked and tiled above (MOSS layout); the rotation is the
    // shared eager cos/sin route (SW-6140), `RopeStyle::RotateHalf` with no casts — the same
    // `x·cos + cat(−x2, x1)·sin` chain as this crate's private copy (its `x2·(−1)` is the same bits
    // as `−x2`). 4-axis positions, so there is no fused `fast::rope` route.
    mlx_gen::qkv::apply_rope_eager(
        x,
        mlx_gen::qkv::RopeTables::new(&cos, &sin),
        mlx_gen::qkv::RopeStyle::RotateHalf,
        mlx_gen::qkv::RotationAxes::TokenMajor,
        None,
        mlx_gen::qkv::RopeDtype::Promoted,
    )
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention(
    q: &Array,
    k: &Array,
    v: &Array,
    rope: &Array,
    g: &Geometry,
    cancel: &CancelFlag,
    training: bool,
    edit: bool,
    perturbed_video_len: Option<i32>,
) -> Result<Array> {
    let shape = [q.shape()[0], q.shape()[1], g.heads, g.dim / g.heads];
    let q = rotate(&q.reshape(&shape)?, rope)?
        .as_dtype(v.dtype())?
        .transpose_axes(&[0, 2, 1, 3])?;
    let k = rotate(&k.reshape(&shape)?, rope)?
        .as_dtype(v.dtype())?
        .transpose_axes(&[0, 2, 1, 3])?;
    let v = v.reshape(&shape)?.transpose_axes(&[0, 2, 1, 3])?;
    let scale = 1.0 / (g.dim as f32 / g.heads as f32).sqrt();
    let value_dtype = v.dtype();
    // CPU BF16 fast SDPA and explicit FP32 SDPA do not round identically. Use
    // the same differentiable computation for CPU deployment and training, then
    // restore the value dtype at their shared O-projection boundary. The Metal
    // inference fast path below is deliberately unchanged.
    let cpu_bf16 =
        value_dtype == Dtype::Bfloat16 && mlx_rs::Device::try_default()? == mlx_rs::Device::cpu();
    let sdpa = |query: &Array, k: &Array, v: &Array| -> Result<Array> {
        if edit {
            edit_attention(query, k, v, g, cancel)
        } else if training || cpu_bf16 {
            // Explicit differentiable SDPA: no evaluation of traced adapter activations.
            AttentionOp::attend_gemv_fp32_bhsd(query, k, v, scale)
        } else if v.dtype() == Dtype::Float32 {
            attention_fp32(query, k, v, scale, cancel)
        } else {
            AttentionOp::attend_bhsd(query, k, v, scale, AttnMask::None, active_attn_policy())
        }
    };
    // PAG perturbs the leading video rows of `[video, text]` through the shared op: they take
    // their own values, while the text rows attend over every key with this crate's kernel.
    let perturbation = match perturbed_video_len {
        None => AttnPerturbation::None,
        Some(video_len) => AttnPerturbation::PagSpan(PagSpan::leading(
            usize::try_from(video_len)
                .map_err(|_| Error::Msg("MOSS PAG video token length out of bounds".into()))?,
        )),
    };
    let out = AttentionOp::attend_with_kernel(
        AttnInputs::new(&q, &k, &v),
        active_attn_policy().with_perturbation(perturbation),
        |rows| sdpa(rows.q, rows.k, rows.v),
    )?;
    Ok(out
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[shape[0], shape[1], g.dim])?)
}
/// Normalized attention guidance over `[B, H, S, W]` heads through the shared op; `nag` maps the
/// packed query and key rows to their guidance branches.
pub(crate) fn nag_heads_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    nag: AttnNag<'_>,
) -> Result<Array> {
    mlx_gen::nag::attend(
        AttnInputs::new(q, k, v).with_nag(nag),
        active_attn_policy().with_scale(AttnScale::Explicit(scale)),
    )
}
/// Joint NAG self-attention on `[B, S, D]` rows `[video, positive text, negative text]`.
fn nag_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    rope: &Array,
    g: &Geometry,
    nag: AttnNag<'_>,
) -> Result<Array> {
    let shape = [q.shape()[0], q.shape()[1], g.heads, g.dim / g.heads];
    let q = rotate(&q.reshape(&shape)?, rope)?
        .as_dtype(v.dtype())?
        .transpose_axes(&[0, 2, 1, 3])?;
    let k = rotate(&k.reshape(&shape)?, rope)?
        .as_dtype(v.dtype())?
        .transpose_axes(&[0, 2, 1, 3])?;
    let v = v.reshape(&shape)?.transpose_axes(&[0, 2, 1, 3])?;
    let scale = 1.0 / (g.dim as f32 / g.heads as f32).sqrt();
    Ok(nag_heads_attention(&q, &k, &v, scale, nag)?
        .as_dtype(v.dtype())?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[shape[0], shape[1], g.dim])?)
}
/// One single-stream block's attention: ordinary, video-perturbed (PAG), or NAG-guided.
#[derive(Clone, Copy)]
pub(crate) enum BlockAttention<'a> {
    Ordinary,
    Pag { video_len: i32 },
    Nag(AttnNag<'a>),
}
impl From<Option<i32>> for BlockAttention<'_> {
    fn from(perturbed_video_len: Option<i32>) -> Self {
        perturbed_video_len.map_or(Self::Ordinary, |video_len| Self::Pag { video_len })
    }
}
/// Negative captions that normalized attention guidance steers away from, one per context.
#[derive(Clone, Copy)]
pub(crate) struct NagTexts<'a> {
    /// Negative caption embeds `[1, N, text]`, every row valid, one per positive context.
    pub negatives: &'a [Array],
    /// Active, resolved NAG settings.
    pub config: &'a NagConfig,
}
/// Caption rope rows for a text-to-image NAG pair, whose media origin follows the caption length:
/// both captions move to the later origin ([`NagTextShift::later_origin`]), so the rotated video
/// rows are one set shared by both branches and every text-to-video offset is kept. `table` is the
/// [`rope`] table at the longer caption length. Edits use [`nag_edit_negative_ropes`].
pub(crate) fn nag_caption_ropes(
    table: &Array,
    video_len: i32,
    positive: i32,
    negative: i32,
) -> Result<(Array, Array)> {
    let shift = NagTextShift::later_origin(positive as usize, negative as usize);
    Ok((
        slice_axis(table, 1, video_len + shift.positive as i32, positive)?,
        slice_axis(table, 1, video_len + shift.negative as i32, negative)?,
    ))
}
/// Caption rows of the [`rope`] table at temporal positions `start..start + rows`, built the same
/// way: the text rows of `rope(h, w, text, head)` are `caption_rope(0, text, head)`. `start` may
/// be negative.
pub(crate) fn caption_rope(start: i64, rows: i32, head: i32) -> Result<Array> {
    if rows < 1 || head % 8 != 0 {
        return Err(Error::Msg("invalid MOSS caption RoPE geometry".into()));
    }
    let bands = head / 8;
    let mut data = Vec::with_capacity((rows * head) as usize);
    for row in 0..rows {
        let coordinates = [0.0, (start + i64::from(row)) as f32, 0.0, 0.0];
        for sine in [true, false] {
            for coordinate in coordinates {
                for band in 0..bands {
                    let frequency = 1.0 / 10000_f32.powf(band as f32 / bands as f32);
                    let phase = coordinate * frequency;
                    data.push(if sine { phase.sin() } else { phase.cos() });
                }
            }
        }
    }
    Ok(Array::from_slice(&data, &[1, rows, head]))
}
/// Rope rows of an edit's NAG negative caption: `(refiner, joint)`, in float32. The edit
/// references carry absolute positions, so the video and the positive caption keep their ordinary
/// table ([`NagTextShift::keep_positive`]) and only the negative caption moves, keeping its own
/// text-to-video offsets. Its refiner rows are those of the negative caption alone.
pub(crate) fn nag_edit_negative_ropes(
    positive: i32,
    negative: i32,
    head: i32,
) -> Result<(Array, Array)> {
    let shift = NagTextShift::keep_positive(positive as usize, negative as usize);
    Ok((
        caption_rope(0, negative, head)?,
        caption_rope(shift, negative, head)?,
    ))
}
#[derive(Clone)]
struct TextBlock {
    edit_precision: bool,
    n1: Norm,
    n2: Norm,
    qn: Norm,
    kn: Norm,
    qkv: Projection,
    proj: Projection,
    up: Projection,
    gate: Projection,
    down: Projection,
}
impl TextBlock {
    fn load(w: &Weights, p: &str, g: &Geometry) -> Result<Self> {
        Ok(Self {
            edit_precision: false,
            n1: Norm::load(w, &format!("{p}.norm1.weight"), g.dim)?,
            n2: Norm::load(w, &format!("{p}.norm2.weight"), g.dim)?,
            qn: Norm::load(w, &format!("{p}.q_norm.weight"), g.dim / g.heads)?,
            kn: Norm::load(w, &format!("{p}.k_norm.weight"), g.dim / g.heads)?,
            qkv: Projection::load(w, &format!("{p}.qkv"), g.dim, 3 * g.dim, true)?,
            proj: Projection::load(w, &format!("{p}.proj"), g.dim, g.dim, true)?,
            up: Projection::load(w, &format!("{p}.ffn_up"), g.dim, g.ffn, true)?,
            gate: Projection::load(w, &format!("{p}.ffn_gate"), g.dim, g.ffn, true)?,
            down: Projection::load(w, &format!("{p}.ffn_down"), g.ffn, g.dim, true)?,
        })
    }
    fn forward(
        &self,
        x: &Array,
        rope: &Array,
        g: &Geometry,
        cancel: &CancelFlag,
        training: bool,
    ) -> Result<Array> {
        let qkv = self.qkv.forward(&self.n1.forward(x)?)?;
        let q = qk_norm(&slice_axis(&qkv, 2, 0, g.dim)?, &self.qn, g)?;
        let k = qk_norm(&slice_axis(&qkv, 2, g.dim, g.dim)?, &self.kn, g)?;
        let v = slice_axis(&qkv, 2, 2 * g.dim, g.dim)?;
        let x = add(
            x,
            self.proj.forward(&attention(
                &q,
                &k,
                &v,
                rope,
                g,
                cancel,
                training,
                self.edit_precision,
                None,
            )?)?,
        )?;
        let y = self.n2.forward(&x)?;
        let hidden = self.up.forward(&y)?;
        let gate = self.gate.forward(&y)?;
        let activated = if self.edit_precision {
            edit_situ(&hidden, &gate)?
        } else {
            situ(&hidden, &gate)?
        };
        Ok(add(&x, self.down.forward(&activated)?)?)
    }
    fn base_weight_bytes(&self) -> u64 {
        self.n1
            .bytes()
            .saturating_add(self.n2.bytes())
            .saturating_add(self.qn.bytes())
            .saturating_add(self.kn.bytes())
            .saturating_add(self.qkv.base_weight_bytes())
            .saturating_add(self.proj.base_weight_bytes())
            .saturating_add(self.up.base_weight_bytes())
            .saturating_add(self.gate.base_weight_bytes())
            .saturating_add(self.down.base_weight_bytes())
    }
}
#[derive(Clone)]
pub(crate) struct Block {
    n1: Norm,
    n2: Norm,
    qn: Norm,
    kn: Norm,
    projections: Vec<Projection>,
}
#[cfg(test)]
static TRAINING_BLOCK_FORWARDS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
impl Block {
    fn load(w: &Weights, i: usize, g: &Geometry) -> Result<Self> {
        let p = format!("layers.{i}");
        let mut projections = Vec::new();
        for (name, input, output) in [
            ("q", g.dim, g.dim),
            ("k", g.dim, g.dim),
            ("v", g.dim, g.dim),
            ("o", g.dim, g.dim),
            ("ffn_up_gate", g.dim, 2 * g.ffn),
            ("ffn_down", g.ffn, g.dim),
        ] {
            projections.push(Projection::load(
                w,
                &format!("{p}.proj.{name}"),
                input,
                output,
                false,
            )?);
        }
        Ok(Self {
            n1: Norm::load(w, &format!("{p}.norm1.weight"), g.dim)?,
            n2: Norm::load(w, &format!("{p}.norm2.weight"), g.dim)?,
            qn: Norm::load(w, &format!("{p}.q_norm.weight"), g.dim / g.heads)?,
            kn: Norm::load(w, &format!("{p}.k_norm.weight"), g.dim / g.heads)?,
            projections,
        })
    }
    fn forward_checkpointed(
        &self,
        x: &Array,
        rope: &Array,
        modulation: &Array,
        g: &Geometry,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        let mut inputs = vec![x.clone(), rope.clone(), modulation.clone()];
        for projection in &self.projections {
            for adapter in projection.custom.adapters() {
                match adapter {
                    Adapter::Lora { a, b, .. } => inputs.extend([a.clone(), b.clone()]),
                    _ => {
                        return Err(Error::Unsupported(
                            "MOSS checkpoints require raw LoKr factors, never dense deltas".into(),
                        ))
                    }
                }
            }
            for lokr in &projection.lokr {
                inputs.extend(lokr.arrays().into_iter().cloned());
            }
        }
        let mut segment = mlx_rs::transforms::checkpoint(|arrays: &[Array]| {
            let mut block = self.clone();
            let mut cursor = 3;
            for projection in &mut block.projections {
                let mut adapters = Vec::new();
                for adapter in projection.custom.adapters() {
                    match adapter {
                        Adapter::Lora { scale, .. } => {
                            adapters.push(Adapter::Lora {
                                a: arrays[cursor].clone(),
                                b: arrays[cursor + 1].clone(),
                                scale: *scale,
                            });
                            cursor += 2;
                        }
                        _ => {
                            return Err(mlx_rs::error::Exception::custom(
                                "dense LoKr entered MOSS checkpoint",
                            ))
                        }
                    }
                }
                projection.custom.set_training_adapters(adapters);
                projection.lokr = projection
                    .lokr
                    .iter()
                    .map(|lokr| lokr.rebound(arrays, &mut cursor))
                    .collect();
            }
            if cursor != arrays.len() {
                return Err(mlx_rs::error::Exception::custom(
                    "MOSS raw factor checkpoint arity mismatch",
                ));
            }
            Ok(vec![block
                .forward(
                    &arrays[0],
                    &arrays[1],
                    &arrays[2],
                    g,
                    cancel,
                    true,
                    BlockAttention::Ordinary,
                )
                .map_err(|e| {
                    mlx_rs::error::Exception::custom(e.to_string())
                })?])
        });
        let mut output = segment(&inputs)?;
        if output.len() != 1 {
            return Err(Error::Msg(
                "MOSS checkpoint returned wrong output count".into(),
            ));
        }
        Ok(output.remove(0))
    }
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Array,
        rope: &Array,
        modulation: &Array,
        g: &Geometry,
        cancel: &CancelFlag,
        training: bool,
        guidance: BlockAttention<'_>,
    ) -> Result<Array> {
        #[cfg(test)]
        if training {
            TRAINING_BLOCK_FORWARDS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        let m =
            |i| -> Result<Array> { Ok(slice_axis(modulation, 1, i, 1)?.reshape(&[1, 1, g.dim])?) };
        let modulate_fn = if training {
            mlx_gen::nn::modulate_eager
        } else {
            mlx_gen::nn::modulate
        };
        let y = modulate_fn(&self.n1.forward(x)?, &m(1)?, &m(0)?, true)?
            .as_dtype(self.projections[0].dtype())?;
        let q = qk_norm(&self.projections[0].forward(&y)?, &self.qn, g)?;
        let k = qk_norm(&self.projections[1].forward(&y)?, &self.kn, g)?;
        let v = self.projections[2].forward(&y)?;
        let attended = match guidance {
            BlockAttention::Nag(nag) => nag_attention(&q, &k, &v, rope, g, nag)?,
            BlockAttention::Ordinary => {
                attention(&q, &k, &v, rope, g, cancel, training, false, None)?
            }
            BlockAttention::Pag { video_len } => attention(
                &q,
                &k,
                &v,
                rope,
                g,
                cancel,
                training,
                false,
                Some(video_len),
            )?,
        };
        let a = self.projections[3].forward(&attended)?;
        let x = if training {
            add(x, multiply(a, m(2)?)?)?
        } else {
            mlx_gen::nn::gated(x, &m(2)?, &a)?
        };
        let y = modulate_fn(&self.n2.forward(&x)?, &m(4)?, &m(3)?, true)?
            .as_dtype(self.projections[0].dtype())?;
        let fused = self.projections[4].forward(&y)?;
        let hidden = slice_axis(&fused, 2, 0, g.ffn)?;
        let gate = slice_axis(&fused, 2, g.ffn, g.ffn)?;
        let ff_out = self.projections[5].forward(&situ(&hidden, &gate)?)?;
        if training {
            Ok(add(x, multiply(ff_out, m(5)?)?)?)
        } else {
            mlx_gen::nn::gated(&x, &m(5)?, &ff_out)
        }
    }

    pub(crate) fn base_weight_bytes(&self) -> u64 {
        let projs: u64 = self
            .projections
            .iter()
            .map(Projection::base_weight_bytes)
            .sum();
        self.n1
            .bytes()
            .saturating_add(self.n2.bytes())
            .saturating_add(self.qn.bytes())
            .saturating_add(self.kn.bytes())
            .saturating_add(projs)
    }

    pub(crate) fn cast(&mut self, dtype: Dtype, cancel: &CancelFlag) -> Result<()> {
        for norm in [&mut self.n1, &mut self.n2, &mut self.qn, &mut self.kn] {
            check(cancel)?;
            norm.weight = norm.weight.as_dtype(dtype)?;
        }
        for p in &mut self.projections {
            check(cancel)?;
            p.cast(dtype)?;
        }
        Ok(())
    }

    pub(crate) fn install_training_adapter(
        &mut self,
        index: usize,
        adapter: &mlx_gen::train::lora::TrainAdapter,
        params: &mlx_gen::train::lora::LoraParams,
        alpha: f32,
        rank: f32,
    ) -> Result<()> {
        if !rank.is_finite() || rank <= 0. || !alpha.is_finite() {
            return Err(Error::Unsupported(
                "MOSS training adapter scaling is invalid".into(),
            ));
        }
        let prefix = format!("layers.{index}.proj.");
        match adapter {
            mlx_gen::train::lora::TrainAdapter::Lora { targets } => {
                for t in targets {
                    if let Some(name) = t.path.strip_prefix(&prefix) {
                        if let Some(slot) = ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]
                            .iter()
                            .position(|n| *n == name)
                        {
                            self.projections[slot].lokr.clear();
                        }
                    }
                }
                struct BlockHost<'a> {
                    index: usize,
                    block: &'a mut Block,
                }
                impl AdaptableHost for BlockHost<'_> {
                    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
                        match path {
                            ["layers", idx, "proj", name]
                                if idx.parse::<usize>().ok() == Some(self.index) =>
                            {
                                let slot = ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]
                                    .iter()
                                    .position(|n| n == name)?;
                                self.block.projections.get_mut(slot).map(|p| &mut p.custom)
                            }
                            _ => None,
                        }
                    }
                    fn adaptable_paths(&self) -> Vec<String> {
                        ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]
                            .into_iter()
                            .map(|name| format!("layers.{}.proj.{name}", self.index))
                            .collect()
                    }
                    fn lycoris_dtype(&self) -> Dtype {
                        Dtype::Float32
                    }
                }
                let mut host = BlockHost { index, block: self };
                for t in targets {
                    if t.path.starts_with(&prefix) {
                        mlx_gen::train::lora::install_training_lora_as(
                            &mut host,
                            params,
                            std::slice::from_ref(t),
                            alpha,
                            Some(Dtype::Float32),
                        )?;
                    }
                }
            }
            mlx_gen::train::lora::TrainAdapter::Lokr { .. } => {
                for path in adapter.paths() {
                    let Some(name) = path.strip_prefix(&prefix) else {
                        continue;
                    };
                    let slot = ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]
                        .iter()
                        .position(|n| *n == name)
                        .ok_or_else(|| Error::Msg("MOSS training path disappeared".into()))?;
                    let projection = &mut self.projections[slot];
                    let mut group = std::collections::BTreeMap::new();
                    for suffix in mlx_gen::gen_core::weightsmeta::LOKR_SUFFIXES {
                        if let Some(array) = params.get(format!("{path}{suffix}").as_str()) {
                            group.insert(suffix.trim_start_matches('.').to_owned(), array.clone());
                        }
                    }
                    let lokr = Lokr::from_group(&group, projection.weight.shape(), alpha / rank)?;
                    projection.custom.set_training_adapters(Vec::new());
                    projection.lokr = vec![lokr];
                }
            }
        }
        Ok(())
    }
}
struct StreamedMossBlocks {
    stack: mlx_gen::block_stack::MlxBlockStack,
    paths: Vec<std::path::PathBuf>,
    dtype: Dtype,
    g: Geometry,
    window_size: usize,
}

fn open_streamed_shards(paths: &[std::path::PathBuf], cancel: &CancelFlag) -> Result<Weights> {
    let source_dir = paths
        .first()
        .and_then(|p| p.parent())
        .unwrap_or_else(|| std::path::Path::new("."));
    Weights::from_paths_cancelable(paths, source_dir, cancel)
}

fn load_streamed_block(w: &mut Weights, idx: usize, g: &Geometry, dtype: Dtype) -> Result<Block> {
    let key = format!("layers.{idx}.proj.qkv.weight");
    if w.peek(&key).is_some() {
        let targets = ["q", "k", "v"].map(|part| format!("layers.{idx}.proj.{part}.weight"));
        if let Some(projection) = w.source_projection(&key)? {
            w.insert_split_projection(&key, projection, &targets)?;
        } else {
            use mlx_rs::ops::indexing::IndexOp;
            let fused = w.require(&key)?.clone();
            let width = g.dim;
            for (part, target) in targets.iter().enumerate() {
                let start = part as i32 * width;
                w.insert(target, fused.index((start..start + width, ..)));
            }
        }
        let base = key.trim_end_matches(".weight");
        for suffix in [".weight", ".weight_scale", ".comfy_quant", ".input_scale"] {
            w.remove(&format!("{base}{suffix}"));
        }
    }
    let mut block = Block::load(w, idx, g)?;
    if dtype == Dtype::Float32 {
        block.n1.weight = block.n1.weight.as_dtype(Dtype::Float32)?;
        block.n2.weight = block.n2.weight.as_dtype(Dtype::Float32)?;
        block.qn.weight = block.qn.weight.as_dtype(Dtype::Float32)?;
        block.kn.weight = block.kn.weight.as_dtype(Dtype::Float32)?;
        for proj in &mut block.projections {
            proj.cast(Dtype::Float32)?;
        }
    }
    w.remove_accessed();
    Ok(block)
}

#[derive(Clone)]
pub(crate) struct Transformer {
    pub(crate) training: bool,
    pub(crate) training_checkpoint: bool,
    pub(crate) custom_reports: Vec<mlx_gen::gen_core::AdapterApplyReport>,
    pub(crate) custom_owned_bytes: u64,
    owned_weight_bytes: u64,
    g: Geometry,
    video: Projection,
    text: Projection,
    text_blocks: Vec<TextBlock>,
    time1: Projection,
    time2: Projection,
    modulation: Projection,
    head: Projection,
    blocks: Vec<Block>,
    streamed: Option<std::sync::Arc<StreamedMossBlocks>>,
    norm: Norm,
    output: Projection,
}
impl Transformer {
    pub(crate) fn load(w: &Weights, g: Geometry) -> Result<Self> {
        let _ = shaped(w, "rope.bands", &[g.dim / g.heads / 8])?;
        let blocks = (0..g.layers)
            .map(|i| Block::load(w, i, &g))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            training: false,
            training_checkpoint: false,
            custom_reports: Vec::new(),
            custom_owned_bytes: 0,
            owned_weight_bytes: 0,
            video: Projection::load(w, "video_embedder", g.channels, g.dim, true)?,
            text: Projection::load(w, "text_embedder.proj", g.text, g.dim, true)?,
            text_blocks: (0..2)
                .map(|i| TextBlock::load(w, &format!("text_embedder.blocks.{i}"), &g))
                .collect::<Result<_>>()?,
            time1: Projection::load(w, "time_embedding.0", g.freq, g.dim, true)?,
            time2: Projection::load(w, "time_embedding.2", g.dim, g.dim, true)?,
            modulation: Projection::load(w, "shared_block_modulation", g.dim, 6 * g.dim, true)?,
            head: Projection::load(w, "video_head_modulation", g.dim, 2 * g.dim, true)?,
            norm: Norm::load(w, "final_norm_video.weight", g.dim)?,
            output: Projection::load(w, "final_linear_video", g.dim, g.channels, false)?,
            blocks,
            streamed: None,
            g,
        })
    }

    /// Load stem/head resident and stream `layers.0..g.layers` through `MlxBlockStack`
    /// (R4 bounded transformer residency, clean base only).
    pub(crate) fn load_streamed(
        paths: Vec<std::path::PathBuf>,
        g: Geometry,
        dtype: Dtype,
        window_size: usize,
        cancel: &CancelFlag,
    ) -> Result<Self> {
        let mut w = open_streamed_shards(&paths, cancel)?;
        let _ = shaped(&w, "rope.bands", &[g.dim / g.heads / 8])?;
        let mut video = Projection::load(&w, "video_embedder", g.channels, g.dim, true)?;
        let mut text = Projection::load(&w, "text_embedder.proj", g.text, g.dim, true)?;
        let mut text_blocks = (0..2)
            .map(|i| TextBlock::load(&w, &format!("text_embedder.blocks.{i}"), &g))
            .collect::<Result<Vec<_>>>()?;
        let mut time1 = Projection::load(&w, "time_embedding.0", g.freq, g.dim, true)?;
        let mut time2 = Projection::load(&w, "time_embedding.2", g.dim, g.dim, true)?;
        let mut modulation =
            Projection::load(&w, "shared_block_modulation", g.dim, 6 * g.dim, true)?;
        let mut head = Projection::load(&w, "video_head_modulation", g.dim, 2 * g.dim, true)?;
        let mut norm = Norm::load(&w, "final_norm_video.weight", g.dim)?;
        let mut output = Projection::load(&w, "final_linear_video", g.dim, g.channels, false)?;
        if dtype == Dtype::Float32 {
            video.cast(Dtype::Float32)?;
            text.cast(Dtype::Float32)?;
            for tb in &mut text_blocks {
                tb.n1.weight = tb.n1.weight.as_dtype(Dtype::Float32)?;
                tb.n2.weight = tb.n2.weight.as_dtype(Dtype::Float32)?;
                tb.qn.weight = tb.qn.weight.as_dtype(Dtype::Float32)?;
                tb.kn.weight = tb.kn.weight.as_dtype(Dtype::Float32)?;
                tb.qkv.cast(Dtype::Float32)?;
                tb.proj.cast(Dtype::Float32)?;
                tb.up.cast(Dtype::Float32)?;
                tb.gate.cast(Dtype::Float32)?;
                tb.down.cast(Dtype::Float32)?;
            }
            time1.cast(Dtype::Float32)?;
            time2.cast(Dtype::Float32)?;
            modulation.cast(Dtype::Float32)?;
            head.cast(Dtype::Float32)?;
            norm.weight = norm.weight.as_dtype(Dtype::Float32)?;
            output.cast(Dtype::Float32)?;
        }
        w.materialize_accessed()?;
        w.remove_accessed();
        let layout = mlx_gen::block_stack::BlockStackLayout::single_group(
            "moss_image_dit",
            mlx_gen::block_stack::BlockGroupLayout::new(
                "layers",
                "layers.",
                mlx_gen::block_stack::BlockGroupKind::SingleStream,
                g.layers,
            )
            .with_streamable(true),
        );
        let stack = mlx_gen::block_stack::MlxBlockStack::new(layout)?;
        let streamed = std::sync::Arc::new(StreamedMossBlocks {
            stack,
            paths,
            dtype,
            g: g.clone(),
            window_size: window_size.max(1),
        });
        Ok(Self {
            training: false,
            training_checkpoint: false,
            custom_reports: Vec::new(),
            custom_owned_bytes: 0,
            owned_weight_bytes: 0,
            video,
            text,
            text_blocks,
            time1,
            time2,
            modulation,
            head,
            norm,
            output,
            blocks: Vec::new(),
            streamed: Some(streamed),
            g,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn is_streamed(&self) -> bool {
        self.streamed.is_some()
    }

    pub(crate) fn geometry(&self) -> &Geometry {
        &self.g
    }

    pub(crate) fn has_resident_blocks(&self) -> bool {
        !self.blocks.is_empty()
    }

    pub(crate) fn block_weight_bytes(&self) -> Vec<u64> {
        self.blocks.iter().map(Block::base_weight_bytes).collect()
    }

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
            .saturating_add(self.modulation.base_weight_bytes())
            .saturating_add(self.head.base_weight_bytes())
            .saturating_add(self.norm.bytes())
            .saturating_add(self.output.base_weight_bytes())
    }

    /// Plan resident vs 1-block-window streamed training residency (`SW-7433`).
    pub(crate) fn block_residency_plan(
        &self,
        cfg: &mlx_gen::TrainingConfig,
        non_block_step_bytes: u64,
        budget_bytes: Option<u64>,
    ) -> Result<gen_core_train::block_residency::TrainerBlockResidencyPlan> {
        mlx_gen::train::block_swap::plan_block_residency(
            cfg,
            self.trunk_weight_bytes(),
            self.block_weight_bytes(),
            non_block_step_bytes,
            budget_bytes,
        )
    }

    /// Release resident transformer blocks for 1-block-window streamed training (`SW-7433`).
    pub(crate) fn release_blocks_for_streaming(&mut self) {
        self.blocks.clear();
        mlx_rs::memory::clear_cache();
    }

    /// Reload all transformer blocks from disk (e.g. before resident preview rendering).
    pub(crate) fn restore_blocks_from_source(
        &mut self,
        source: &mlx_gen::train::block_swap::LazyBlockWeights,
        dtype: Dtype,
        cancel: &CancelFlag,
    ) -> Result<()> {
        let view = source.open_view()?;
        let mut blocks = Vec::with_capacity(self.g.layers);
        for i in 0..self.g.layers {
            check(cancel)?;
            let mut blk = Block::load(&view, i, &self.g)?;
            blk.cast(dtype, cancel)?;
            blocks.push(blk);
        }
        self.blocks = blocks;
        self.materialize_owned(cancel)
    }

    /// Load a single transformer block from lazy disk weights (or clone resident block `index`).
    pub(crate) fn load_streamed_block(
        &self,
        source: Option<&mlx_gen::train::block_swap::LazyBlockWeights>,
        index: usize,
        dtype: Dtype,
        cancel: &CancelFlag,
    ) -> Result<Block> {
        if let Some(src) = source {
            let view = src.open_view()?;
            let mut blk = Block::load(&view, index, &self.g)?;
            blk.cast(dtype, cancel)?;
            Ok(blk)
        } else {
            self.blocks.get(index).cloned().ok_or_else(|| {
                Error::Msg(format!(
                    "MOSS block {index} unavailable: resident blocks released without lazy source"
                ))
            })
        }
    }

    /// Compute trunk pre-block activations `(x, rope, modulation, head, h, w, video_len)` for
    /// 1-block-window streamed training (`SW-7433`).
    #[allow(clippy::type_complexity)]
    pub(crate) fn train_pre_blocks(
        &self,
        latents: &Array,
        time_val: f32,
        context: &Array,
        cancel: &CancelFlag,
    ) -> Result<(Array, Array, Array, Array, i32, i32, i32)> {
        check(cancel)?;
        let g = &self.g;
        let shape = latents.shape();
        if shape.len() != 4 || shape[0] != 1 || shape[1] != g.channels {
            return Err(Error::Msg(
                "MOSS streamed training latent shape mismatch".into(),
            ));
        }
        let (h, w) = (shape[2], shape[3]);
        let video_len = h * w;
        let features = if g.freq == 256 {
            moss_time_features(time_val)?.to_vec()
        } else {
            let half = g.freq / 2;
            let mut f = Vec::with_capacity(g.freq as usize);
            for sin in [false, true] {
                for i in 0..half {
                    let phase = time_val as f64 * 10000_f64.powf(-(i as f64) / half as f64);
                    f.push(if sin {
                        phase.sin() as f32
                    } else {
                        phase.cos() as f32
                    });
                }
            }
            f
        };
        let time = self
            .time1
            .forward(&Array::from_slice(&features, &[1, g.freq]))?;
        let time = self
            .time2
            .forward(&ordinary_time_silu(&time, true)?)?
            .as_dtype(Dtype::Float32)?;
        let modulation = self.modulation.forward(&time)?.reshape(&[1, 6, g.dim])?;
        let head = self.head.forward(&time)?.reshape(&[1, 2, g.dim])?;
        let video = slice_axis(latents, 0, 0, 1)?
            .transpose_axes(&[0, 2, 3, 1])?
            .reshape(&[1, video_len, g.channels])?;
        let video = self.video.forward(&video)?;
        let context_len = context.shape()[1];
        let rope = rope(h, w, context_len, g.dim / g.heads)?.as_dtype(video.dtype())?;
        let text_rope = slice_axis(&rope, 1, video_len, context_len)?;
        let mut text = self.text.forward(context)?;
        for block in &self.text_blocks {
            check(cancel)?;
            text = block.forward(&text, &text_rope, g, cancel, true)?;
        }
        let x = concatenate_axis(&[&video, &text], 1)?;
        Ok((x, rope, modulation, head, h, w, video_len))
    }

    /// Compute trunk post-block velocity prediction from the final block hidden state (`SW-7433`).
    pub(crate) fn train_post_blocks(
        &self,
        x: &Array,
        head: &Array,
        h: i32,
        w: i32,
        video_len: i32,
    ) -> Result<Array> {
        let g = &self.g;
        let x = self
            .norm
            .forward(&slice_axis(x, 1, 0, video_len)?.as_dtype(self.norm.weight.dtype())?)?;
        let scale_head = slice_axis(head, 1, 1, 1)?;
        let shift_head = slice_axis(head, 1, 0, 1)?;
        let x = add(
            multiply(x, add(&scale_head, constant(1.0, head.dtype())?)?)?,
            shift_head,
        )?;
        Ok(self
            .output
            .forward(&x)?
            .reshape(&[1, h, w, g.channels])?
            .transpose_axes(&[0, 3, 1, 2])?)
    }

    /// Execute one streamed transformer block with its block-local trainable adapter factors
    /// installed (`SW-7433`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_train_block(
        index: usize,
        block: &mut Block,
        state: &[Array],
        rope: &Array,
        modulation: &Array,
        g: &Geometry,
        adapter: &mlx_gen::train::lora::TrainAdapter,
        block_params: &mlx_gen::train::lora::LoraParams,
        alpha: f32,
        rank: f32,
        cancel: &CancelFlag,
    ) -> Result<Vec<Array>> {
        block.install_training_adapter(index, adapter, block_params, alpha, rank)?;
        let out = block.forward(
            &state[0],
            rope,
            modulation,
            g,
            cancel,
            true,
            BlockAttention::Ordinary,
        )?;
        Ok(vec![out])
    }
    fn projection_mut(&mut self, path: &[&str]) -> Option<&mut Projection> {
        match path {
            ["layers", index, "proj", name] => {
                let index = index.parse::<usize>().ok()?;
                let projection = ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]
                    .iter()
                    .position(|n| n == name)?;
                self.blocks.get_mut(index)?.projections.get_mut(projection)
            }
            ["time_embedding", "0"] => Some(&mut self.time1),
            ["time_embedding", "2"] => Some(&mut self.time2),
            ["shared_block_modulation"] => Some(&mut self.modulation),
            ["video_head_modulation"] => Some(&mut self.head),
            ["final_linear_video"] => Some(&mut self.output),
            _ => None,
        }
    }
    /// Every projection an adapter may target: those of the blocks, then those outside them.
    fn adaptable_projections(&self) -> impl Iterator<Item = &Projection> {
        self.blocks
            .iter()
            .flat_map(|block| &block.projections)
            .chain([
                &self.time1,
                &self.time2,
                &self.modulation,
                &self.head,
                &self.output,
            ])
    }
    pub(crate) fn push_lokr(&mut self, path: &str, lokr: Lokr) -> Result<()> {
        let parts: Vec<_> = path.split('.').collect();
        self.projection_mut(&parts)
            .ok_or_else(|| Error::Unsupported(format!("unknown MOSS LoKr projection {path}")))?
            .lokr
            .push(lokr);
        Ok(())
    }
    pub(crate) fn install_training_adapter(
        &mut self,
        adapter: &mlx_gen::train::lora::TrainAdapter,
        params: &mlx_gen::train::lora::LoraParams,
        alpha: f32,
        rank: f32,
    ) -> Result<()> {
        if !rank.is_finite() || rank <= 0. || !alpha.is_finite() {
            return Err(Error::Unsupported(
                "MOSS training adapter scaling is invalid".into(),
            ));
        }
        match adapter {
            mlx_gen::train::lora::TrainAdapter::Lora { .. } => {
                for path in adapter.paths() {
                    let parts: Vec<_> = path.split('.').collect();
                    self.projection_mut(&parts)
                        .ok_or_else(|| Error::Msg("MOSS training path disappeared".into()))?
                        .lokr
                        .clear();
                }
                adapter.install(self, params, alpha, rank, Dtype::Float32)?;
            }
            mlx_gen::train::lora::TrainAdapter::Lokr { .. } => {
                for path in adapter.paths() {
                    let parts: Vec<_> = path.split('.').collect();
                    let projection = self
                        .projection_mut(&parts)
                        .ok_or_else(|| Error::Msg("MOSS training path disappeared".into()))?;
                    let mut group = std::collections::BTreeMap::new();
                    for suffix in mlx_gen::gen_core::weightsmeta::LOKR_SUFFIXES {
                        if let Some(array) = params.get(format!("{path}{suffix}").as_str()) {
                            group.insert(suffix.trim_start_matches('.').to_owned(), array.clone());
                        }
                    }
                    let lokr = Lokr::from_group(&group, projection.weight.shape(), alpha / rank)?;
                    projection.custom.set_training_adapters(Vec::new());
                    projection.lokr = vec![lokr];
                }
            }
        }
        Ok(())
    }
    pub(crate) fn clear_custom_adapters(&mut self) {
        for path in self.adaptable_paths() {
            let parts: Vec<_> = path.split('.').collect();
            if let Some(projection) = self.projection_mut(&parts) {
                projection.custom.set_adapters(Vec::new());
                projection.lokr.clear();
            }
        }
        self.custom_reports.clear();
        self.custom_owned_bytes = 0;
    }

    pub(crate) fn materialize_custom(&mut self) -> Result<()> {
        let mut bytes = 0u64;
        for projection in self.adaptable_projections() {
            projection.custom.materialize_adapters()?;
            for adapter in projection.custom.adapters() {
                crate::adapters::validate_lora(adapter)?;
                if let Adapter::Lora { a, b, .. } = adapter {
                    bytes = bytes
                        .checked_add((a.nbytes() + b.nbytes()) as u64)
                        .ok_or_else(|| Error::Msg("MOSS adapter residency overflow".into()))?;
                }
            }
            for lokr in &projection.lokr {
                lokr.materialize_and_validate()?;
                for array in lokr.arrays() {
                    bytes = bytes
                        .checked_add(array.nbytes() as u64)
                        .ok_or_else(|| Error::Msg("MOSS adapter residency overflow".into()))?;
                }
            }
        }
        self.custom_owned_bytes = bytes;
        Ok(())
    }
    #[cfg(test)]
    fn raw_lokr_bytes(&self) -> usize {
        self.adaptable_projections()
            .flat_map(|p| &p.lokr)
            .flat_map(|l| l.arrays())
            .map(|a| a.nbytes())
            .sum()
    }
    #[cfg(test)]
    pub(crate) fn cast_training_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.cast_training_weights_with_cancel(dtype, &CancelFlag::new())
    }
    pub(crate) fn cast_training_weights_with_cancel(
        &mut self,
        dtype: Dtype,
        cancel: &CancelFlag,
    ) -> Result<()> {
        check(cancel)?;
        for p in [
            &mut self.video,
            &mut self.text,
            &mut self.time1,
            &mut self.time2,
            &mut self.modulation,
            &mut self.head,
            &mut self.output,
        ] {
            check(cancel)?;
            p.cast(dtype)?;
        }
        self.norm.weight = self.norm.weight.as_dtype(dtype)?;
        for block in &mut self.text_blocks {
            for norm in [&mut block.n1, &mut block.n2, &mut block.qn, &mut block.kn] {
                check(cancel)?;
                norm.weight = norm.weight.as_dtype(dtype)?;
            }
            for p in [
                &mut block.qkv,
                &mut block.proj,
                &mut block.up,
                &mut block.gate,
                &mut block.down,
            ] {
                check(cancel)?;
                p.cast(dtype)?;
            }
        }
        for block in &mut self.blocks {
            for norm in [&mut block.n1, &mut block.n2, &mut block.qn, &mut block.kn] {
                check(cancel)?;
                norm.weight = norm.weight.as_dtype(dtype)?;
            }
            for p in &mut block.projections {
                check(cancel)?;
                p.cast(dtype)?;
            }
        }
        self.materialize_owned(cancel)
    }
    fn owned_arrays(&self) -> Vec<&Array> {
        self.weight_arrays(true)
    }
    #[cfg(feature = "test-support")]
    pub(crate) fn frozen_training_arrays(&self) -> Vec<Array> {
        self.weight_arrays(false).into_iter().cloned().collect()
    }
    fn weight_arrays(&self, include_adapter: bool) -> Vec<&Array> {
        let mut arrays = vec![&self.norm.weight];
        let mut projections = vec![
            &self.video,
            &self.text,
            &self.time1,
            &self.time2,
            &self.modulation,
            &self.head,
            &self.output,
        ];
        for block in &self.text_blocks {
            arrays.extend([
                &block.n1.weight,
                &block.n2.weight,
                &block.qn.weight,
                &block.kn.weight,
            ]);
            projections.extend([&block.qkv, &block.proj, &block.up, &block.gate, &block.down]);
        }
        for block in &self.blocks {
            arrays.extend([
                &block.n1.weight,
                &block.n2.weight,
                &block.qn.weight,
                &block.kn.weight,
            ]);
            projections.extend(&block.projections);
        }
        let mut rotation_groups = std::collections::HashSet::new();
        for projection in projections {
            if let Some(fp8) = projection.custom.fp8_base() {
                arrays.extend([fp8.scales(), fp8.input_scale()]);
            }
            if let Some(native) = projection.custom.convrot_base() {
                arrays.push(native.scales());
                if rotation_groups.insert(native.descriptor().rotation_group) {
                    arrays.push(native.rotation());
                }
            }
            arrays.push(&projection.weight);
            arrays.extend(projection.bias.as_ref());
            if include_adapter {
                if let Some((down, up, _)) = &projection.adapter {
                    arrays.extend([down, up]);
                }
                if let Some((down, up)) = &projection.edit_adapter {
                    arrays.extend([down, up]);
                }
            }
        }
        arrays
    }
    /// Evaluate retained weight casts before publishing residency credit. Scalar alpha and the
    /// regenerated RoPE bands are not retained weight buffers and receive no credit.
    pub(crate) fn materialize_owned(&mut self, cancel: &CancelFlag) -> Result<()> {
        let mut owned_weight_bytes = 0u64;
        for array in self.owned_arrays() {
            check(cancel)?;
            mlx_gen::exec_policy::materialize(array)?;
            owned_weight_bytes = owned_weight_bytes.saturating_add(array.nbytes() as u64);
        }
        check(cancel)?;
        self.owned_weight_bytes = owned_weight_bytes;
        Ok(())
    }
    pub(crate) fn resident_bytes(&self) -> u64 {
        self.owned_weight_bytes
            .saturating_add(self.custom_owned_bytes)
    }
    pub(crate) fn install_dmd(
        &mut self,
        lora: &Weights,
        replacements: &Weights,
        rank: i32,
    ) -> Result<()> {
        self.time1.widen()?;
        self.time2.widen()?;
        self.modulation.widen()?;
        self.head.widen()?;
        for (projection, prefix) in [
            (&mut self.time1, "time_embedding.0"),
            (&mut self.time2, "time_embedding.2"),
        ] {
            let weight = shaped(
                replacements,
                &format!("{prefix}.weight"),
                projection.weight.shape(),
            )?;
            let bias = projection
                .bias
                .as_ref()
                .ok_or_else(|| Error::Msg("missing time bias".into()))?;
            let bias = Some(shaped(
                replacements,
                &format!("{prefix}.bias"),
                bias.shape(),
            )?);
            projection.replace_weight_bias(weight, bias);
        }
        self.modulation.bias = Some(shaped(
            replacements,
            "shared_block_modulation.bias",
            &[6 * self.g.dim],
        )?);
        self.head.bias = Some(shaped(
            replacements,
            "video_head_modulation.bias",
            &[2 * self.g.dim],
        )?);
        self.install_distillation_lora(lora, rank, false)
    }

    /// Install only the published residuals. Standard flow uses the original time/modulation.
    pub(crate) fn install_distillation_lora(
        &mut self,
        lora: &Weights,
        rank: i32,
        in_base_dtype: bool,
    ) -> Result<()> {
        for (index, block) in self.blocks.iter_mut().enumerate() {
            for (projection, name) in
                block
                    .projections
                    .iter_mut()
                    .zip(["q", "k", "v", "o", "ffn_up_gate", "ffn_down"])
            {
                projection.install(lora, &format!("layers.{index}.proj.{name}"), rank)?;
                projection.low_rank_in_base_dtype = in_base_dtype;
            }
        }
        Ok(())
    }
    /// Install the PEFT-format DMD2 LoRA over every block projection and `trunk`.
    pub(crate) fn install_peft_lora(&mut self, lora: &Weights, trunk: &[&str]) -> Result<()> {
        for path in self.adaptable_paths() {
            if !path.starts_with("layers.") && !trunk.contains(&path.as_str()) {
                continue;
            }
            let parts: Vec<_> = path.split('.').collect();
            let projection = self
                .projection_mut(&parts)
                .ok_or_else(|| Error::Msg(format!("MOSS projection {path} disappeared")))?;
            projection.install_peft(lora, &path)?;
            projection.low_rank_in_base_dtype = true;
        }
        Ok(())
    }
    pub(crate) fn forward(
        &self,
        latents: &Array,
        times: &[f32],
        contexts: &[Array],
        skip: &[u32],
        cancel: &CancelFlag,
    ) -> Result<Array> {
        self.forward_with_pag(latents, times, contexts, skip, &[], cancel)
    }
    pub(crate) fn forward_with_pag(
        &self,
        latents: &Array,
        times: &[f32],
        contexts: &[Array],
        skip: &[u32],
        pag_layers: &[u32],
        cancel: &CancelFlag,
    ) -> Result<Array> {
        self.forward_inner(latents, times, contexts, skip, pag_layers, None, cancel)
    }
    /// One conditional forward under normalized attention guidance against `nag.negatives`: the
    /// video rows are guided, both captions are refined and attended in one packed sequence.
    pub(crate) fn forward_nag(
        &self,
        latents: &Array,
        times: &[f32],
        contexts: &[Array],
        nag: NagTexts<'_>,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        self.forward_inner(latents, times, contexts, &[], &[], Some(nag), cancel)
    }
    #[allow(clippy::too_many_arguments)]
    fn forward_inner(
        &self,
        latents: &Array,
        times: &[f32],
        contexts: &[Array],
        skip: &[u32],
        pag_layers: &[u32],
        nag: Option<NagTexts<'_>>,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        check(cancel)?;
        if let Some(nag) = nag {
            if nag.negatives.len() != contexts.len()
                || nag
                    .negatives
                    .iter()
                    .any(|n| n.ndim() != 3 || n.shape()[0] != 1 || n.shape()[1] == 0)
            {
                return Err(Error::Msg(
                    "MOSS NAG needs one [1, N, text] negative caption per context".into(),
                ));
            }
            if self.training || !skip.is_empty() || !pag_layers.is_empty() {
                return Err(Error::Unsupported(
                    "MOSS NAG is inference-only and runs without skip-layer guidance or PAG".into(),
                ));
            }
        }
        let g = &self.g;
        let shape = latents.shape();
        if shape.len() != 4
            || shape[1] != g.channels
            || contexts.len() != shape[0] as usize
            || !(times.len() == 1 || times.len() == contexts.len())
            || skip.iter().any(|i| *i as usize >= g.layers)
            || pag_layers.iter().any(|i| *i as usize >= g.layers)
        {
            return Err(Error::Msg("MOSS forward shape/time/skip mismatch".into()));
        }
        let (h, w) = (shape[2], shape[3]);
        let video_len = h * w;
        let mut outputs = Vec::new();
        for (index, context) in contexts.iter().enumerate() {
            check(cancel)?;
            let t = times[if times.len() == 1 { 0 } else { index }];
            let features = if g.freq == 256 {
                moss_time_features(t)?.to_vec()
            } else {
                let half = g.freq / 2;
                let mut f = Vec::with_capacity(g.freq as usize);
                for sin in [false, true] {
                    for i in 0..half {
                        let phase = t as f64 * 10000_f64.powf(-(i as f64) / half as f64);
                        f.push(if sin {
                            phase.sin() as f32
                        } else {
                            phase.cos() as f32
                        });
                    }
                }
                f
            };
            let time = self
                .time1
                .forward(&Array::from_slice(&features, &[1, g.freq]))?;
            let time = self
                .time2
                .forward(&ordinary_time_silu(&time, self.training)?)?
                .as_dtype(Dtype::Float32)?;
            let modulation = self.modulation.forward(&time)?.reshape(&[1, 6, g.dim])?;
            let head = self.head.forward(&time)?.reshape(&[1, 2, g.dim])?;
            let video = slice_axis(latents, 0, index as i32, 1)?
                .transpose_axes(&[0, 2, 3, 1])?
                .reshape(&[1, video_len, g.channels])?;
            let video = self.video.forward(&video)?;
            let context_len = context.shape()[1];
            let negative = nag.map(|n| &n.negatives[index]);
            let negative_len = negative.map_or(0, |n| n.shape()[1]);
            let rope = rope(h, w, context_len.max(negative_len), g.dim / g.heads)?
                .as_dtype(video.dtype())?;
            // Caption refiners see only their own rows; their rope rows do not depend on the
            // caption length.
            let refine = |caption: &Array| -> Result<Array> {
                let text_rope = slice_axis(&rope, 1, video_len, caption.shape()[1])?;
                let mut text = self.text.forward(caption)?;
                for block in &self.text_blocks {
                    check(cancel)?;
                    text = block.forward(&text, &text_rope, g, cancel, self.training)?;
                    if !self.training {
                        mlx_gen::exec_policy::materialize(&text)?;
                    }
                    check(cancel)?;
                }
                Ok(text)
            };
            let text = refine(context)?;
            let (mut x, rope, layout) = match negative {
                None => (concatenate_axis(&[&video, &text], 1)?, rope, None),
                Some(negative) => {
                    let negative_text = refine(negative)?;
                    let (positive_rope, negative_rope) =
                        nag_caption_ropes(&rope, video_len, context_len, negative_len)?;
                    let rope = concatenate_axis(
                        &[
                            &slice_axis(&rope, 1, 0, video_len)?,
                            &positive_rope,
                            &negative_rope,
                        ],
                        1,
                    )?;
                    let layout = NagLayout::joint([
                        NagSpan::target(video_len as usize),
                        NagSpan::positive(context_len as usize),
                        NagSpan::negative(negative_len as usize),
                    ])?;
                    (
                        concatenate_axis(&[&video, &text, &negative_text], 1)?,
                        rope,
                        Some(layout),
                    )
                }
            };
            let guidance = |layer: usize| match (nag, layout.as_ref()) {
                (Some(nag), Some(layout)) => BlockAttention::Nag(AttnNag {
                    layout,
                    config: nag.config,
                }),
                _ if pag_layers.contains(&(layer as u32)) => BlockAttention::Pag { video_len },
                _ => BlockAttention::Ordinary,
            };
            if let Some(streamed) = &self.streamed {
                let stack_cfg =
                    mlx_gen::block_stack::BlockStackConfig::windowed(streamed.window_size);
                let paths = &streamed.paths;
                let s_g = &streamed.g;
                let s_dtype = streamed.dtype;
                let (out, _diag) = mlx_gen::block_stack::run_weights_streamed(
                    &streamed.stack,
                    0,
                    &stack_cfg,
                    cancel,
                    x,
                    &mut mlx_gen::block_stack::NoopBlockHooks,
                    || open_streamed_shards(paths, cancel),
                    |w, idx| {
                        if skip.contains(&(idx as u32)) {
                            Ok(None)
                        } else {
                            load_streamed_block(w, idx, s_g, s_dtype).map(Some)
                        }
                    },
                    mlx_gen::exec_policy::materialize,
                    |block, cur_x, _kv, ctx| {
                        check(cancel)?;
                        if let Some(block) = block {
                            block.forward(
                                &cur_x,
                                &rope,
                                &modulation,
                                g,
                                cancel,
                                false,
                                guidance(ctx.local_index),
                            )
                        } else {
                            Ok(cur_x)
                        }
                    },
                )?;
                x = out;
            } else {
                for (i, block) in self.blocks.iter().enumerate() {
                    check(cancel)?;
                    if !skip.contains(&(i as u32)) {
                        let guidance = guidance(i);
                        x = if self.training_checkpoint
                            && matches!(guidance, BlockAttention::Ordinary)
                        {
                            block.forward_checkpointed(&x, &rope, &modulation, g, cancel)?
                        } else {
                            block.forward(
                                &x,
                                &rope,
                                &modulation,
                                g,
                                cancel,
                                self.training,
                                guidance,
                            )?
                        };
                        if !self.training {
                            mlx_gen::exec_policy::materialize(&x)?;
                        }
                    }
                }
            }
            let x = self
                .norm
                .forward(&slice_axis(&x, 1, 0, video_len)?.as_dtype(self.norm.weight.dtype())?)?;
            let scale_head = slice_axis(&head, 1, 1, 1)?;
            let shift_head = slice_axis(&head, 1, 0, 1)?;
            let x = add(
                multiply(x, add(&scale_head, constant(1.0, head.dtype())?)?)?,
                shift_head,
            )?;
            let out = self
                .output
                .forward(&x)?
                .reshape(&[1, h, w, g.channels])?
                .transpose_axes(&[0, 3, 1, 2])?;
            if !self.training {
                mlx_gen::exec_policy::materialize(&out)?;
            }
            outputs.push(out);
        }
        check(cancel)?;
        let refs: Vec<_> = outputs.iter().collect();
        Ok(concatenate_axis(&refs, 0)?)
    }
}

impl AdaptableHost for Transformer {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        self.projection_mut(path).map(|p| &mut p.custom)
    }
    fn adaptable_paths(&self) -> Vec<String> {
        (0..self.blocks.len())
            .flat_map(|i| {
                ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]
                    .into_iter()
                    .map(move |name| format!("layers.{i}.proj.{name}"))
            })
            .chain(DMD2_TRUNK_MODULES.map(str::to_owned))
            .chain(["final_linear_video".to_owned()])
            .collect()
    }
    fn lycoris_dtype(&self) -> Dtype {
        Dtype::Float32
    }
}

/// Borrowed from one immutable renderer and scoped to one sampling call. No cross-request reuse.
type EditKeyValue = (Array, Array);
pub(crate) struct EditCache {
    keys_values: Vec<EditKeyValue>,
}
pub(crate) struct EditConditioning<'a> {
    pub context: &'a Array,
    pub references: &'a [Array],
    pub cache: Option<&'a EditCache>,
}
struct EditBodyInput<'a> {
    rope: &'a Array,
    modulation: &'a Array,
    geometry: &'a Geometry,
    text: i32,
    perturb_video: bool,
    nag: Option<AttnNag<'a>>,
}
/// Edit body self-attention: queries `[text, video]` over keys and values
/// `[text, reference, video]`, the request's cached reference rows having no queries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn edit_body_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    reference: &EditKeyValue,
    text: i32,
    perturb_video: bool,
    nag: Option<AttnNag<'_>>,
    g: &Geometry,
    cancel: &CancelFlag,
) -> Result<Array> {
    let video_len = v.shape()[2] - text;
    if text < 0 || video_len < 0 {
        return Err(Error::Msg(
            "MOSS edit body text/video length mismatch".into(),
        ));
    }
    let insert = |body: &Array, ref_part: &Array| -> Result<Array> {
        Ok(concatenate_axis(
            &[
                &slice_axis(body, 2, 0, text)?,
                ref_part,
                &slice_axis(body, 2, text, body.shape()[2] - text)?,
            ],
            2,
        )?)
    };
    let k_all = insert(k, &reference.0)?;
    let v_all = insert(v, &reference.1)?;
    if let Some(nag) = nag {
        let scale = 1.0 / (g.dim as f32 / g.heads as f32).sqrt();
        return Ok(nag_heads_attention(q, &k_all, &v_all, scale, nag)?.as_dtype(v.dtype())?);
    }
    // PAG perturbs the video rows through the shared op: they take their own values, past the
    // key-only reference rows, while the text rows attend over every key with the edit kernel.
    let perturbation = if perturb_video {
        let (text, video_len) = (text as usize, video_len as usize);
        let references = reference.1.shape()[2].max(0) as usize;
        AttnPerturbation::PagSpan(PagSpan::new(text, video_len, text + references))
    } else {
        AttnPerturbation::None
    };
    AttentionOp::attend_with_kernel(
        AttnInputs::new(q, &k_all, &v_all),
        AttnPolicy::dense().with_perturbation(perturbation),
        |rows| edit_attention(rows.q, rows.k, rows.v, g, cancel),
    )
}
impl Block {
    fn edit_qkv(
        &self,
        x: &Array,
        rope: &Array,
        modulation: &Array,
        g: &Geometry,
    ) -> Result<(Array, Array, Array)> {
        let m =
            |i| -> Result<Array> { Ok(slice_axis(modulation, 1, i, 1)?.reshape(&[1, 1, g.dim])?) };
        let y = mlx_gen::nn::modulate(&self.n1.forward(x)?, &m(1)?, &m(0)?, true)?
            .as_dtype(self.projections[0].dtype())?;
        let shape = [1, x.shape()[1], g.heads, g.dim / g.heads];
        let q = qk_norm(&self.projections[0].forward(&y)?, &self.qn, g)?.reshape(&shape)?;
        let k = qk_norm(&self.projections[1].forward(&y)?, &self.kn, g)?.reshape(&shape)?;
        let v = self.projections[2]
            .forward(&y)?
            .reshape(&shape)?
            .transpose_axes(&[0, 2, 1, 3])?;
        Ok((
            rotate(&q, rope)?
                .as_dtype(v.dtype())?
                .transpose_axes(&[0, 2, 1, 3])?,
            rotate(&k, rope)?
                .as_dtype(v.dtype())?
                .transpose_axes(&[0, 2, 1, 3])?,
            v,
        ))
    }
    fn edit_finish(
        &self,
        x: &Array,
        attention: &Array,
        modulation: &Array,
        g: &Geometry,
    ) -> Result<Array> {
        let m =
            |i| -> Result<Array> { Ok(slice_axis(modulation, 1, i, 1)?.reshape(&[1, 1, g.dim])?) };
        let attention =
            attention
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[1, x.shape()[1], g.dim])?;
        let x = mlx_gen::nn::gated(x, &m(2)?, &self.projections[3].forward(&attention)?)?;
        let y = mlx_gen::nn::modulate(&self.n2.forward(&x)?, &m(4)?, &m(3)?, true)?
            .as_dtype(self.projections[0].dtype())?;
        let fused = self.projections[4].forward(&y)?;
        let ff_out = self.projections[5].forward(&edit_situ(
            &slice_axis(&fused, 2, 0, g.ffn)?,
            &slice_axis(&fused, 2, g.ffn, g.ffn)?,
        )?)?;
        mlx_gen::nn::gated(&x, &m(5)?, &ff_out)
    }
    fn edit_reference(
        &self,
        x: &Array,
        rope: &Array,
        modulation: &Array,
        g: &Geometry,
        cancel: &CancelFlag,
    ) -> Result<(Array, EditKeyValue)> {
        check(cancel)?;
        let (q, k, v) = self.edit_qkv(x, rope, modulation, g)?;
        let output = edit_attention(&q, &k, &v, g, cancel)?;
        let next = self.edit_finish(x, &output, modulation, g)?;
        mlx_gen::exec_policy::materialize_all([&next, &k, &v])?;
        check(cancel)?;
        Ok((next, (k, v)))
    }
    fn edit_body(
        &self,
        x: &Array,
        reference: &EditKeyValue,
        input: EditBodyInput<'_>,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        let EditBodyInput {
            rope,
            modulation,
            geometry: g,
            text,
            perturb_video,
            nag,
        } = input;
        check(cancel)?;
        let (q, k, v) = self.edit_qkv(x, rope, modulation, g)?;
        let output =
            edit_body_attention(&q, &k, &v, reference, text, perturb_video, nag, g, cancel)?;
        let next = self.edit_finish(x, &output, modulation, g)?;
        mlx_gen::exec_policy::materialize(&next)?;
        check(cancel)?;
        Ok(next)
    }
}
fn edit_situ(hidden: &Array, gate: &Array) -> Result<Array> {
    if hidden.dtype() == Dtype::Float32 {
        return situ(hidden, gate);
    }
    // Each source unary op computes in F32 then rounds once. Evaluate at these
    // boundaries so widened intermediates cannot accumulate across the two branches.
    let dtype = hidden.dtype();
    let unary = |x: &Array, operation: &dyn Fn(Array) -> Result<Array>| -> Result<Array> {
        let widened = x.as_dtype(Dtype::Float32)?;
        let result = operation(widened)?;
        let rounded = result.as_dtype(dtype)?;
        mlx_gen::exec_policy::materialize(&rounded)?;
        Ok(rounded)
    };
    let divide_then_tanh = |x: &Array, divisor: f32| -> Result<Array> {
        let divided = unary(x, &|a| Ok(divide(a, constant(divisor, Dtype::Float32)?)?))?;
        unary(&divided, &|a| Ok(tanh(a)?))
    };
    let gated = {
        let gate_tanh = divide_then_tanh(gate, 4.0)?;
        let sigmoid = unary(gate, &|a| Ok(sigmoid(a)?))?;
        let gated = multiply(scale(&gate_tanh, 4.0)?, sigmoid)?;
        mlx_gen::exec_policy::materialize(&gated)?;
        gated
    };
    Ok(multiply(
        gated,
        scale(&divide_then_tanh(hidden, 25.0)?, 25.0)?,
    )?)
}

fn ordinary_time_silu(x: &Array, training: bool) -> Result<Array> {
    // Author nn.SiLU evaluates BF16 inputs in FP32 and rounds only its output.
    // Preserve the existing primitive training path and fast inference path.
    let input = if x.dtype() == Dtype::Bfloat16 {
        x.as_dtype(Dtype::Float32)?
    } else {
        x.clone()
    };
    let output = if training || mlx_rs::Device::try_default()? == mlx_rs::Device::cpu() {
        multiply(&input, sigmoid(&input)?)?
    } else {
        mlx_rs::fast::silu_exact(&input)?
    };
    Ok(output.as_dtype(x.dtype())?)
}

fn edit_silu(x: &Array) -> Result<Array> {
    // nn.SiLU computes the activation in FP32 then rounds once to the input dtype.
    // The backend's BF16 silu_exact instead preserves eager sigmoid/multiply rounding.
    Ok(mlx_rs::fast::silu_exact(x.as_dtype(Dtype::Float32)?)?.as_dtype(x.dtype())?)
}
fn edit_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Geometry,
    cancel: &CancelFlag,
) -> Result<Array> {
    let scale = 1.0 / (g.dim as f32 / g.heads as f32).sqrt();
    if v.dtype() == Dtype::Float32 {
        attention_fp32(q, k, v, scale, cancel)
    } else {
        attention_edit_bf16(q, k, v, cancel)
    }
}
impl Transformer {
    fn enable_edit_precision(&mut self) {
        for projection in [
            &mut self.time1,
            &mut self.time2,
            &mut self.modulation,
            &mut self.head,
            &mut self.video,
            &mut self.text,
            &mut self.output,
        ] {
            projection.edit_fused_bias = true;
        }
        for block in &mut self.text_blocks {
            block.edit_precision = true;
            for projection in [
                &mut block.qkv,
                &mut block.proj,
                &mut block.up,
                &mut block.gate,
                &mut block.down,
            ] {
                projection.edit_fused_bias = true;
            }
        }
    }
    pub(crate) fn install_edit(&mut self, w: &Weights, rank: i32) -> Result<()> {
        self.enable_edit_precision();
        for (index, block) in self.blocks.iter_mut().enumerate() {
            for (projection, name) in
                block
                    .projections
                    .iter_mut()
                    .zip(["q", "k", "v", "o", "ffn_up_gate", "ffn_down"])
            {
                let prefix = format!("layers.{index}.proj.{name}");
                let a = shaped(
                    w,
                    &format!("{prefix}.lora_A"),
                    &[rank, projection.weight.shape()[1]],
                )?;
                let b = shaped(
                    w,
                    &format!("{prefix}.lora_B"),
                    &[projection.weight.shape()[0], rank],
                )?;
                if a.dtype() != Dtype::Bfloat16 || b.dtype() != Dtype::Bfloat16 {
                    return Err(Error::Unsupported(
                        "MOSS edit requires BF16 A/B tensors".into(),
                    ));
                }
                // Its own slot: a distillation LoRA in `adapter` (8-step, 4-step, DMD2) stays.
                projection.edit_adapter = Some((a, b));
            }
        }
        Ok(())
    }
    fn edit_time(&self, normalized: f32) -> Result<(Array, Array)> {
        if !normalized.is_finite() || !(0.0..=1.0).contains(&normalized) {
            return Err(Error::Unsupported(
                "MOSS edit time must be normalized in [0,1]".into(),
            ));
        }
        let half = self.g.freq / 2;
        let mut features = Vec::new();
        for sin in [false, true] {
            for band in 0..half {
                let phase =
                    (normalized * 1000.0) as f64 * 10000_f64.powf(-(band as f64) / half as f64);
                features.push(if sin {
                    phase.sin() as f32
                } else {
                    phase.cos() as f32
                });
            }
        }
        let time = self
            .time2
            .forward(&edit_silu(
                &self
                    .time1
                    .forward(&Array::from_slice(&features, &[1, self.g.freq]))?,
            )?)?
            .as_dtype(Dtype::Float32)?;
        Ok((
            self.modulation
                .forward(&time)?
                .reshape(&[1, 6, self.g.dim])?,
            self.head.forward(&time)?.reshape(&[1, 2, self.g.dim])?,
        ))
    }
    fn edit_reference_inputs(&self, references: &[Array]) -> Result<(Array, Array)> {
        let mut tokens = Vec::new();
        let mut ropes = Vec::new();
        for (index, reference) in references.iter().enumerate() {
            let shape = reference.shape();
            if shape.len() != 4
                || shape[0] != 1
                || shape[1] != self.g.channels
                || shape[2] < 1
                || shape[3] < 1
            {
                return Err(Error::Unsupported(
                    "invalid MOSS edit reference latent".into(),
                ));
            }
            let (h, w) = (shape[2], shape[3]);
            let value =
                self.video
                    .forward(&reference.transpose_axes(&[0, 2, 3, 1])?.reshape(&[
                        1,
                        h * w,
                        self.g.channels,
                    ])?)?;
            let head = self.g.dim / self.g.heads;
            let mut phases = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    for sine in [true, false] {
                        for coordinate in [
                            index as f32 + 1.0,
                            0.0,
                            y as f32 - (h - 1) as f32 / 2.0,
                            x as f32 - (w - 1) as f32 / 2.0,
                        ] {
                            for band in 0..head / 8 {
                                let phase =
                                    coordinate / 10000_f32.powf(band as f32 / (head / 8) as f32);
                                phases.push(if sine { phase.sin() } else { phase.cos() });
                            }
                        }
                    }
                }
            }
            ropes.push(Array::from_slice(&phases, &[1, h * w, head]).as_dtype(value.dtype())?);
            tokens.push(value);
        }
        if tokens.is_empty() {
            return Err(Error::Unsupported("MOSS edit requires references".into()));
        }
        Ok((
            concatenate_axis(&tokens.iter().collect::<Vec<_>>(), 1)?,
            concatenate_axis(&ropes.iter().collect::<Vec<_>>(), 1)?,
        ))
    }
    pub(crate) fn prepare_edit_cache(
        &self,
        references: &[Array],
        cancel: &CancelFlag,
    ) -> Result<EditCache> {
        check(cancel)?;
        let (mut prefix, rope) = self.edit_reference_inputs(references)?;
        let (modulation, _) = self.edit_time(0.0)?;
        let mut keys_values = Vec::new();
        for block in &self.blocks {
            let (next, kv) = block.edit_reference(&prefix, &rope, &modulation, &self.g, cancel)?;
            prefix = next;
            keys_values.push(kv);
        }
        Ok(EditCache { keys_values })
    }
    #[cfg(test)]
    pub(crate) fn forward_edit(
        &self,
        latent: &Array,
        time: f32,
        conditioning: EditConditioning<'_>,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        self.forward_edit_with_pag(latent, time, conditioning, &[], &[], cancel)
    }
    /// One edit forward that skips the body update of the `skip` layers (skip-layer guidance and
    /// the unconditional skipped layers) and perturbs the attention of the `pag_layers`. The
    /// reference prefix still runs every layer: later layers read its keys and values.
    pub(crate) fn forward_edit_with_pag(
        &self,
        latent: &Array,
        time: f32,
        conditioning: EditConditioning<'_>,
        skip: &[u32],
        pag_layers: &[u32],
        cancel: &CancelFlag,
    ) -> Result<Array> {
        self.forward_edit_inner(latent, time, conditioning, skip, pag_layers, None, cancel)
    }
    /// One conditional edit forward under normalized attention guidance against `negative`. The
    /// body packs `[positive text, video, negative text]`; the reference keys and values are
    /// context of both branches and the video rows are guided.
    pub(crate) fn forward_edit_nag(
        &self,
        latent: &Array,
        time: f32,
        conditioning: EditConditioning<'_>,
        negative: &Array,
        config: &NagConfig,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        self.forward_edit_inner(
            latent,
            time,
            conditioning,
            &[],
            &[],
            Some((negative, config)),
            cancel,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn forward_edit_inner(
        &self,
        latent: &Array,
        time: f32,
        conditioning: EditConditioning<'_>,
        skip: &[u32],
        pag_layers: &[u32],
        nag: Option<(&Array, &NagConfig)>,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        let EditConditioning {
            context,
            references,
            cache,
        } = conditioning;
        check(cancel)?;
        let g = &self.g;
        let s = latent.shape();
        if s.len() != 4
            || s[0] != 1
            || s[1] != g.channels
            || context.ndim() != 3
            || context.shape()[0] != 1
            || context.shape()[1] < 1
            || context.shape()[2] != g.text
            || skip.iter().any(|i| *i as usize >= self.blocks.len())
            || pag_layers.iter().any(|i| *i as usize >= self.blocks.len())
            || nag.is_some_and(|(n, _)| {
                n.ndim() != 3 || n.shape()[0] != 1 || n.shape()[1] < 1 || n.shape()[2] != g.text
            })
            || (nag.is_some() && !(pag_layers.is_empty() && skip.is_empty()))
        {
            return Err(Error::Unsupported(
                "MOSS edit latent/context shape mismatch".into(),
            ));
        }
        let (h, w, text_len) = (s[2], s[3], context.shape()[1]);
        let negative_len = nag.map_or(0, |(n, _)| n.shape()[1]);
        let video = self
            .video
            .forward(
                &latent
                    .transpose_axes(&[0, 2, 3, 1])?
                    .reshape(&[1, h * w, g.channels])?,
            )?;

        // The positive caption keeps the ordinary table: the reference rows carry absolute
        // positions, so moving the video would change the positive branch's video-to-reference
        // offsets.
        let original = rope(h, w, text_len, g.dim / g.heads)?.as_dtype(video.dtype())?;
        let refine = |caption: &Array, text_rope: &Array| -> Result<Array> {
            let mut text = self.text.forward(caption)?;
            for block in &self.text_blocks {
                check(cancel)?;
                text = block.forward(&text, text_rope, g, cancel, false)?;
                mlx_gen::exec_policy::materialize(&text)?;
            }
            Ok(text)
        };
        let text_rope = slice_axis(&original, 1, h * w, text_len)?;
        let text = refine(context, &text_rope)?;
        let video_rope = slice_axis(&original, 1, 0, h * w)?;
        let (mut body, body_rope, layout) = match nag {
            None => (
                concatenate_axis(&[&text, &video], 1)?,
                concatenate_axis(&[&text_rope, &video_rope], 1)?,
                None,
            ),
            Some((negative, _)) => {
                let (refine_rope, negative_rope) =
                    nag_edit_negative_ropes(text_len, negative_len, g.dim / g.heads)?;
                let negative_text = refine(negative, &refine_rope.as_dtype(video.dtype())?)?;
                let negative_rope = negative_rope.as_dtype(video.dtype())?;
                let references = match cache {
                    Some(cache) => cache.keys_values[0].0.shape()[2],
                    None => references.iter().map(|r| r.shape()[2] * r.shape()[3]).sum(),
                } as usize;
                let (text_rows, video_rows) = (text_len as usize, (h * w) as usize);
                let layout = NagLayout::new(
                    [
                        NagSpan::positive(text_rows),
                        NagSpan::target(video_rows),
                        NagSpan::negative(negative_len as usize),
                    ],
                    [
                        NagSpan::positive(text_rows),
                        NagSpan::shared(references),
                        NagSpan::target(video_rows),
                        NagSpan::negative(negative_len as usize),
                    ],
                )?;
                (
                    concatenate_axis(&[&text, &video, &negative_text], 1)?,
                    concatenate_axis(&[&text_rope, &video_rope, &negative_rope], 1)?,
                    Some(layout),
                )
            }
        };
        let (modulation, head) = self.edit_time(time)?;
        let mut uncached = if cache.is_none() {
            Some(self.edit_reference_inputs(references)?)
        } else {
            None
        };
        let (reference_modulation, _) = self.edit_time(0.0)?;
        for (index, block) in self.blocks.iter().enumerate() {
            let temporary;
            let reference = if let Some(cache) = cache {
                &cache.keys_values[index]
            } else {
                let (prefix, rope) = uncached
                    .as_mut()
                    .ok_or_else(|| Error::Msg("missing edit prefix".into()))?;
                let (next, kv) =
                    block.edit_reference(prefix, rope, &reference_modulation, g, cancel)?;
                *prefix = next;
                temporary = kv;
                &temporary
            };
            if skip.contains(&(index as u32)) {
                continue;
            }

            body = block.edit_body(
                &body,
                reference,
                EditBodyInput {
                    rope: &body_rope,
                    modulation: &modulation,
                    geometry: g,
                    text: text_len,
                    perturb_video: pag_layers.contains(&(index as u32)),
                    nag: nag
                        .zip(layout.as_ref())
                        .map(|((_, config), layout)| AttnNag { layout, config }),
                },
                cancel,
            )?;
        }

        let output = self
            .norm
            .forward(&slice_axis(&body, 1, text_len, h * w)?.as_dtype(self.norm.weight.dtype())?)?;

        let output = add(
            multiply(
                output,
                add(slice_axis(&head, 1, 1, 1)?, constant(1.0, head.dtype())?)?,
            )?,
            slice_axis(&head, 1, 0, 1)?,
        )?;

        let output = self.output.forward(&output)?;

        let output = output
            .reshape(&[1, h, w, g.channels])?
            .transpose_axes(&[0, 3, 1, 2])?;

        mlx_gen::exec_policy::materialize(&output)?;
        check(cancel)?;
        Ok(output)
    }
}

#[cfg(test)]
fn checked_delta(a: &[f32], shape: &[i32], b: &[f32], expected_shape: &[i32]) -> f32 {
    assert_eq!(shape, expected_shape, "oracle shape");
    assert_eq!(a.len(), b.len(), "oracle count");
    assert_eq!(
        shape
            .iter()
            .map(|d| usize::try_from(*d).unwrap())
            .product::<usize>(),
        a.len(),
        "oracle shape/count"
    );
    assert!(
        a.iter().chain(b).all(|v| v.is_finite()),
        "nonfinite oracle value"
    );
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max)
}

// Unit/fixture test modules, kept beside (not inside) the production code (sc-27444).
#[cfg(test)]
mod author_fixture_tests;
#[cfg(test)]
mod edit_fixture_tests;
#[cfg(test)]
mod oracle_cpu_tests;
#[cfg(test)]
mod pag_oracle_tests;
#[cfg(test)]
mod review_fix_tests;
#[cfg(test)]
mod review_publication_tests;
#[cfg(test)]
mod review_structured_math_tests;
#[cfg(test)]
mod training_bf16_cpu_tests;
#[cfg(test)]
mod training_graph_tests;
#[cfg(test)]
mod training_projection_tests;

#[cfg(test)]
mod nag_rope_tests {
    use super::*;

    fn values(a: &Array) -> Vec<f32> {
        crate::pipeline::logical_f32_readback(a).unwrap()
    }

    fn normal(shape: &[i32], seed: u64) -> Array {
        mlx_rs::random::normal::<f32>(shape, None, None, Some(&mlx_rs::random::key(seed).unwrap()))
            .unwrap()
    }

    /// `[1, S, 1, D]` rows rotated by `rope`, read back one row per position.
    fn rotated_rows(x: &Array, rope: &Array) -> Vec<Vec<f32>> {
        let head = x.shape()[3] as usize;
        values(&rotate(x, rope).unwrap())
            .chunks_exact(head)
            .map(<[f32]>::to_vec)
            .collect()
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn nag_edit_negative_ropes_keep_the_positive_frame_and_the_negative_offsets() {
        let (h, w, head) = (2, 3, 16);
        let video = h * w;
        // `caption_rope(0, n)` is exactly the text part of the ordinary table.
        for rows in [1, 4, 9] {
            let table = rope(h, w, rows, head).unwrap();
            assert_eq!(
                values(&caption_rope(0, rows, head).unwrap()),
                values(&slice_axis(&table, 1, video, rows).unwrap())
            );
        }
        let q = normal(&[1, video, 1, head], 1);
        for (positive, negative) in [(3, 5), (5, 3), (4, 4)] {
            // The video keeps the positive caption's ordinary rows, so the reference offsets of the
            // positive branch are those of an edit without NAG.
            let positive_table = rope(h, w, positive, head).unwrap();
            let shared_video = rotated_rows(&q, &slice_axis(&positive_table, 1, 0, video).unwrap());
            let (refiner, joint) = nag_edit_negative_ropes(positive, negative, head).unwrap();
            let own = rope(h, w, negative, head).unwrap();
            assert_eq!(
                values(&refiner),
                values(&slice_axis(&own, 1, video, negative).unwrap())
            );
            let own_video = rotated_rows(&q, &slice_axis(&own, 1, 0, video).unwrap());
            let k = normal(&[1, negative, 1, head], 2);
            let shifted = rotated_rows(&k, &joint);
            let original = rotated_rows(&k, &slice_axis(&own, 1, video, negative).unwrap());
            for v in 0..video as usize {
                for t in 0..negative as usize {
                    let a = dot(&shared_video[v], &shifted[t]);
                    let b = dot(&own_video[v], &original[t]);
                    assert!(
                        (a - b).abs() < 1e-4,
                        "{positive}/{negative} v{v} t{t}: {a} vs {b}"
                    );
                }
            }
        }
    }
}
